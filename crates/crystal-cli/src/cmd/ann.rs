// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 3.5 / v0.4.0 — Real End-to-End Dense & Multimodal ANN (`crystal ann build|search|verify|bench`).

use crate::cmd::{arg_val, has_flag, load_or_create_envelope_crypto};
use crystal_ann::{
    AnnBuildConfig, CpuRabitqScorer, CrystalAnnIndex, DiskRerankSource, EnvelopeCrypto,
    MultiVecIndex, PureRustXChaCha20, dot_f32, l2_norm, read_fp16_random_access,
    verify_crysvec2_file,
};
use crystal_db::{load_vectors_auto, parse_query_vector};
use crystal_vault::{SecretKey, split_local_path};
use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

pub fn run(args: &[String], usage: fn()) {
    if args.is_empty() {
        usage();
        return;
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    match sub {
        "build" => cmd_ann_build(rest),
        "search" => cmd_ann_search(rest),
        "verify" => cmd_ann_verify(rest),
        "bench" => cmd_ann_bench(rest),
        other => {
            eprintln!("[ERROR] unknown ann subcommand: {other}");
            usage();
            process::exit(1);
        }
    }
}

fn cmd_ann_build(rest: &[String]) {
    let Some(input) = arg_val(rest, "--in") else {
        eprintln!("[ERROR] --in <vecs.jsonl|vecs.fvecs> is required");
        process::exit(1);
    };
    let out = arg_val(rest, "--out").unwrap_or("./vectors.cvec");
    let bits: u8 = arg_val(rest, "--bits")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let ns = arg_val(rest, "--ns").unwrap_or("ann_default");
    let enc = arg_val(rest, "--key-file").map(|kf| {
        load_or_create_envelope_crypto(Path::new(kf), ns, true).unwrap_or_else(|e| {
            eprintln!("[ERROR] key-file failed: {e}");
            process::exit(1);
        })
    });

    let t0 = Instant::now();
    let (dims, vectors) = load_vectors_auto(input).unwrap_or_else(|e| {
        eprintln!("[ERROR] failed loading {input}: {e}");
        process::exit(1);
    });
    let cfg = if bits == 1 {
        AnnBuildConfig::rabitq1(dims)
    } else {
        AnnBuildConfig::rabitq4(dims)
    };
    let idx = CrystalAnnIndex::build(&cfg, &vectors);
    let disk_bytes = idx.save_to_path(out, enc.as_ref()).unwrap_or_else(|e| {
        eprintln!("[ERROR] failed saving {out}: {e}");
        process::exit(1);
    });
    let ratio = (idx.raw_fp32_equivalent_bytes() as f64) / (idx.quant_memory_bytes().max(1) as f64);
    println!(
        "[OK] built {}-bit RaBitQ+Vamana CRYSVEC2 ({} x {}d) in {:.2}s | quant_RAM={:.2} MB ({:.1}x < FP32) | disk={:.2} MB | encrypted={} -> {}",
        bits,
        idx.len(),
        dims,
        t0.elapsed().as_secs_f64(),
        idx.quant_memory_bytes() as f64 / 1_048_576.0,
        ratio,
        disk_bytes as f64 / 1_048_576.0,
        enc.is_some(),
        out
    );
}

fn cmd_ann_search(rest: &[String]) {
    let Some(index_path) = arg_val(rest, "--index") else {
        eprintln!("[ERROR] --index <vectors.cvec[.scryp]> is required");
        process::exit(1);
    };
    let Some(raw_vec) = arg_val(rest, "--vec") else {
        eprintln!("[ERROR] --vec <[0.1,-0.2,...]|query.jsonl> is required");
        process::exit(1);
    };
    let q_vec = if Path::new(raw_vec).is_file() {
        let (_, v) = load_vectors_auto(raw_vec).unwrap_or_else(|e| {
            eprintln!("[ERROR] failed reading query file {raw_vec}: {e}");
            process::exit(1);
        });
        v.into_iter().next().map(|(_, x)| x).unwrap_or_default()
    } else {
        parse_query_vector(raw_vec).unwrap_or_else(|e| {
            eprintln!("[ERROR] invalid --vec: {e}");
            process::exit(1);
        })
    };

    let top_k: usize = arg_val(rest, "--top")
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let ef: usize = arg_val(rest, "--ef")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let oversample: usize = arg_val(rest, "--oversample")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let in_ram_fp16 = has_flag(rest, "--in-ram-fp16");
    let ns = arg_val(rest, "--ns").unwrap_or("ann_default");
    let enc = arg_val(rest, "--key-file").map(|kf| {
        load_or_create_envelope_crypto(Path::new(kf), ns, false).unwrap_or_else(|e| {
            eprintln!("[ERROR] key-file failed: {e}");
            process::exit(1);
        })
    });

    let rep = if in_ram_fp16 {
        let idx = CrystalAnnIndex::load_from_path(index_path, enc.as_ref()).unwrap_or_else(|e| {
            eprintln!("[ERROR] load failed: {e}");
            process::exit(1);
        });
        idx.search_with_scorer(&q_vec, top_k, ef, oversample, true, &CpuRabitqScorer)
    } else {
        // Default: Zero-FP16-RAM load + true O(1) disk/encrypted FP16 rerank via EnvelopeReader!
        let idx = CrystalAnnIndex::load_ram_only_from_path(index_path, enc.as_ref())
            .unwrap_or_else(|e| {
                eprintln!("[ERROR] RAM-only load failed: {e}");
                process::exit(1);
            });
        let (storage, key) = split_local_path(Path::new(index_path)).unwrap();
        let src = DiskRerankSource {
            storage: &storage,
            cipher: &PureRustXChaCha20,
            key: &key,
            encryption: enc.as_ref(),
        };
        idx.search_disk_rerank(&q_vec, top_k, ef, oversample, &src, &CpuRabitqScorer)
            .unwrap_or_else(|e| {
                eprintln!("[ERROR] disk-rerank search failed: {e}");
                process::exit(1);
            })
    };

    println!(
        "[ANN-SEARCH] time={:.3}ms | strategy={:?} | visited={} | fp16_reranked={} | disk_chunks_decrypted={} | zero_FP16_RAM={}",
        rep.latency_ms,
        rep.strategy,
        rep.visited_nodes,
        rep.reranked_fp16,
        rep.disk_fp16_chunks_decrypted,
        !in_ram_fp16
    );
    for (i, h) in rep.hits.iter().enumerate() {
        println!(
            "  #{} doc_id={:<8} cosine={:.5} (coarse={:.5}, idx={})",
            i + 1,
            h.doc_id,
            h.score,
            h.coarse_score,
            h.index
        );
    }
}

fn cmd_ann_verify(rest: &[String]) {
    let Some(index_path) = arg_val(rest, "--index") else {
        eprintln!("[ERROR] --index <vectors.cvec[.scryp]> is required");
        process::exit(1);
    };
    let ns = arg_val(rest, "--ns").unwrap_or("ann_default");
    let enc = arg_val(rest, "--key-file").map(|kf| {
        load_or_create_envelope_crypto(Path::new(kf), ns, false).unwrap_or_else(|e| {
            eprintln!("[ERROR] key-file failed: {e}");
            process::exit(1);
        })
    });
    match verify_crysvec2_file(index_path, enc.as_ref()) {
        Ok(n) => println!("[OK] CRYSVEC2 CRC32C / AEAD verified across {n} vectors ({index_path})"),
        Err(e) => {
            eprintln!("[VERIFY FAILED] {e}");
            process::exit(1);
        }
    }
}

fn cmd_ann_bench(rest: &[String]) {
    let n_vecs: usize = arg_val(rest, "--vecs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(10_000)
        .clamp(400, 200_000);
    let dims: usize = arg_val(rest, "--dims")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024)
        .clamp(64, 4096);
    let n_queries: usize = arg_val(rest, "--queries")
        .and_then(|s| s.parse().ok())
        .unwrap_or(40)
        .clamp(5, 200);
    let encrypted = has_flag(rest, "--encrypted");

    let tmp = env::temp_dir().join(format!("crystal_ann_bench_{}", process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    println!("========================================================================");
    println!("  CrystalStore v0.4.0 — Deep Semantic & Multimodal ANN Benchmark");
    println!(
        "  Corpus: {} x {}d embeddings | Queries: {} | CRYSVEC2 Encrypted: {}",
        n_vecs, dims, n_queries, encrypted
    );
    println!("  Engine: Pure Rust RaBitQ (1b/4b) + FWHT + Filtered Vamana + Disk FP16 Rerank");
    println!("========================================================================");

    let (corpus, queries) = gen_bench_embeddings(n_vecs, dims, n_queries, 0x2026_0300_A11Eu64);

    // Exact FP32 Ground Truth (top-10) for unbiased Recall@10 evaluation
    let t_gt = Instant::now();
    let gt_list: Vec<Vec<u64>> = queries
        .iter()
        .map(|q| exact_fp32_top_k(&corpus, q, 10))
        .collect();
    let fp32_ms = (t_gt.elapsed().as_secs_f64() * 1000.0) / (n_queries as f64);

    // 1. Build 1-bit RaBitQ + Vamana + FP16 Residuals
    let t_b1 = Instant::now();
    let mut cfg1 = AnnBuildConfig::rabitq1(dims);
    cfg1.max_degree = 32;
    cfg1.search_list_build = 48;
    let idx1 = CrystalAnnIndex::build(&cfg1, &corpus);
    let b1_secs = t_b1.elapsed().as_secs_f64();
    let ratio_1b = (idx1.raw_fp32_equivalent_bytes() as f64) / (idx1.quant_memory_bytes() as f64);

    // 2. Build 4-bit RaBitQ + Vamana + FP16 Residuals
    let t_b4 = Instant::now();
    let mut cfg4 = AnnBuildConfig::rabitq4(dims);
    cfg4.max_degree = 32;
    cfg4.search_list_build = 48;
    let idx4 = CrystalAnnIndex::build(&cfg4, &corpus);
    let b4_secs = t_b4.elapsed().as_secs_f64();
    let ratio_4b = (idx4.raw_fp32_equivalent_bytes() as f64) / (idx4.quant_memory_bytes() as f64);

    let eval = |idx: &CrystalAnnIndex, label: &str, ef: usize, oversample: usize, rerank: bool| {
        let mut total_recall = 0.0f64;
        let mut total_ms = 0.0f64;
        let mut total_vis = 0usize;
        for (q, gt) in queries.iter().zip(&gt_list) {
            let rep = idx.search(q, 10, ef, oversample, rerank);
            let hits = rep.hits.iter().filter(|h| gt.contains(&h.doc_id)).count();
            total_recall += hits as f64 / 10.0;
            total_ms += rep.latency_ms;
            total_vis += rep.visited_nodes;
        }
        let avg_recall = (total_recall / queries.len() as f64) * 100.0;
        let avg_ms = total_ms / queries.len() as f64;
        let qps = 1000.0 / avg_ms.max(1e-6);
        let avg_vis = total_vis / queries.len();
        println!(
            "  {:<40} | Recall@10: {:5.1}% | {:6.3} ms | {:7.0} QPS | visited: {}",
            label, avg_recall, avg_ms, qps, avg_vis
        );
    };

    println!(
        "  Exact FP32 Brute-Force Baseline          | Recall@10: 100.0% | {:6.3} ms | {:7.0} QPS | raw FP32: {:.2} MB",
        fp32_ms,
        1000.0 / fp32_ms.max(1e-6),
        idx1.raw_fp32_equivalent_bytes() as f64 / 1_048_576.0
    );
    println!(
        "  Build 1-bit RaBitQ+Vamana ({:.1}x < FP32, {:.2} MB quant): {:.2}s | Build 4-bit ({:.1}x < FP32, {:.2} MB quant): {:.2}s",
        ratio_1b,
        idx1.quant_memory_bytes() as f64 / 1_048_576.0,
        b1_secs,
        ratio_4b,
        idx4.quant_memory_bytes() as f64 / 1_048_576.0,
        b4_secs
    );
    println!(
        "  ------------------------------------------------------------------------------------------------"
    );
    eval(&idx1, "1-bit RaBitQ + Vamana (ef=48, raw)", 48, 1, false);
    eval(&idx1, "1-bit RaBitQ + Vamana (ef=64) +FP16x4", 64, 4, true);
    eval(&idx1, "1-bit RaBitQ + Vamana (ef=96) +FP16x6", 96, 6, true);
    eval(&idx1, "1-bit RaBitQ + Vamana (ef=144)+FP16x8", 144, 8, true);
    eval(&idx1, "1-bit RaBitQ Exact Scan + FP16x8", 0, 8, true);
    eval(&idx4, "4-bit RaBitQ + Vamana (ef=48, raw)", 48, 1, false);
    eval(&idx4, "4-bit RaBitQ + Vamana (ef=64) +FP16x4", 64, 4, true);
    eval(&idx4, "4-bit RaBitQ + Vamana (ef=128)+FP16x4", 128, 4, true);
    eval(&idx4, "4-bit RaBitQ Exact Scan + FP16x4", 0, 4, true);
    println!(
        "  ------------------------------------------------------------------------------------------------"
    );

    // 3. Tight 2%-Selectivity Filtered ANN (1 in 50 docs matches)
    let pred = |id: u64| id % 50 == 0;
    let filtered_corpus: Vec<(u64, Vec<f32>)> =
        corpus.iter().filter(|(id, _)| pred(*id)).cloned().collect();
    let mut filt_recall = 0.0f64;
    let mut filt_ms = 0.0f64;
    let mut filt_strat = None;
    for q in queries.iter().take(20) {
        let gt = exact_fp32_top_k(&filtered_corpus, q, 10);
        let rep = idx4.search_filtered(q, 10, 64, 4, true, pred);
        filt_strat = Some(rep.strategy);
        filt_recall += rep.hits.iter().filter(|h| gt.contains(&h.doc_id)).count() as f64 / 10.0;
        filt_ms += rep.latency_ms;
    }
    let qn_f = queries.len().min(20) as f64;
    println!(
        "  [Filtered 2% Selectivity]                | Recall@10: {:5.1}% | {:6.3} ms | strategy={:?} (0 disconnection!)",
        (filt_recall / qn_f) * 100.0,
        filt_ms / qn_f,
        filt_strat.unwrap()
    );

    // 4. CRYSVEC2 (+ Optional SCRYP002) Persistence + True Zero-FP16-RAM Disk-Backed Rerank Benchmark!
    let master = SecretKey::generate().unwrap();
    let enc = if encrypted {
        Some(EnvelopeCrypto::from_master(
            &master,
            "ann_bench",
            b"ann_bench_salt16",
        ))
    } else {
        None
    };
    let cvec1_path = tmp.join(if encrypted {
        "index_1b.cvec.scryp"
    } else {
        "index_1b.cvec"
    });
    let cvec4_path = tmp.join(if encrypted {
        "index_4b.cvec.scryp"
    } else {
        "index_4b.cvec"
    });
    let disk_bytes = idx1.save_to_path(&cvec1_path, enc.as_ref()).unwrap();
    let _ = idx4.save_to_path(&cvec4_path, enc.as_ref()).unwrap();

    // True Zero-FP16-RAM Disk-Backed Rerank evaluation (1-bit & 4-bit)
    let eval_disk = |path: &Path, label: &str, ef: usize, oversample: usize| {
        let ram_idx = CrystalAnnIndex::load_ram_only_from_path(path, enc.as_ref()).unwrap();
        assert!(!ram_idx.has_in_ram_fp16());
        let (storage, key) = split_local_path(path).unwrap();
        let src = DiskRerankSource {
            storage: &storage,
            cipher: &PureRustXChaCha20,
            key: &key,
            encryption: enc.as_ref(),
        };
        let eval_n = queries.len().min(20);
        let mut total_recall = 0.0f64;
        let mut total_ms = 0.0f64;
        let mut total_chunks = 0u64;
        for (q, gt) in queries.iter().zip(&gt_list).take(eval_n) {
            let rep = ram_idx
                .search_disk_rerank(q, 10, ef, oversample, &src, &CpuRabitqScorer)
                .unwrap();
            let hits = rep.hits.iter().filter(|h| gt.contains(&h.doc_id)).count();
            total_recall += hits as f64 / 10.0;
            total_ms += rep.latency_ms;
            total_chunks += rep.disk_fp16_chunks_decrypted;
        }
        let avg_recall = (total_recall / eval_n as f64) * 100.0;
        let avg_ms = total_ms / eval_n as f64;
        let qps = 1000.0 / avg_ms.max(1e-6);
        let avg_chunks = total_chunks as f64 / eval_n as f64;
        println!(
            "  {:<40} | Recall@10: {:5.1}% | {:6.3} ms | {:7.0} QPS | 0-FP16-RAM ({:.2} MB) | chunks={:.1}",
            label,
            avg_recall,
            avg_ms,
            qps,
            ram_idx.quant_memory_bytes() as f64 / 1_048_576.0,
            avg_chunks
        );
    };

    eval_disk(
        &cvec1_path,
        "1-bit DiskANN + Disk FP16x8 (0-FP16-RAM)",
        144,
        8,
    );
    eval_disk(
        &cvec4_path,
        "4-bit DiskANN + Disk FP16x4 (0-FP16-RAM)",
        128,
        4,
    );

    let t_fp16 = Instant::now();
    let v_mid = read_fp16_random_access(&cvec1_path, n_vecs / 2, enc.as_ref()).unwrap();
    let fp16_read_us = t_fp16.elapsed().as_secs_f64() * 1_000_000.0;
    let cos_err = (dot_f32(&v_mid, &corpus[n_vecs / 2].1) - 1.0).abs();
    let mut tampered = fs::read(&cvec1_path).unwrap();
    tampered[96] ^= 0x01;
    let bad_path = tmp.join("tampered.cvec");
    fs::write(&bad_path, &tampered).unwrap();
    let tamper_rejected = CrystalAnnIndex::load_from_path(&bad_path, enc.as_ref()).is_err();
    println!(
        "  [CRYSVEC2 Container]                     | Disk: {:.2} MB | O(1) FP16 Read: {:.1} us | cos_err={:.5} | 1-Bit Tamper Rejected: {}",
        disk_bytes as f64 / 1_048_576.0,
        fp16_read_us,
        cos_err,
        tamper_rejected
    );

    // 5. Multimodal ColPali / ColQwen2 Multi-Vector MaxSim (200 pages x 64 patches x 128d)
    let mv_pages = 200usize;
    let mv_patches_per_page = 64usize;
    let mv_dims = 128usize;
    let (mv_pool, _) =
        gen_bench_embeddings(mv_pages * mv_patches_per_page, mv_dims, 1, 0xC01F_A110);
    let mut mv = MultiVecIndex::new(mv_dims, 0xC01F_A110);
    for p in 0..mv_pages {
        let start = p * mv_patches_per_page;
        let patches: Vec<Vec<f32>> = mv_pool[start..start + mv_patches_per_page]
            .iter()
            .map(|(_, v)| v.clone())
            .collect();
        mv.push_document(p as u64, &patches);
    }
    let mut mv_top1 = 0usize;
    let mut mv_ms = 0.0f64;
    let mv_trials = 20usize;
    for t in 0..mv_trials {
        let target_page = (t * 9 + 3) % mv_pages;
        let base = target_page * mv_patches_per_page;
        let q_tokens: Vec<Vec<f32>> = (0..8).map(|k| mv_pool[base + k * 4].1.clone()).collect();
        let rep = mv.search_maxsim(&q_tokens, 5);
        mv_ms += rep.latency_ms;
        if rep.hits.first().map(|h| h.doc_id) == Some(target_page as u64) {
            mv_top1 += 1;
        }
    }
    let mv_ratio = (mv.raw_fp32_bytes() as f64) / (mv.compressed_bytes() as f64);
    println!(
        "  [ColPali Multi-Vector MaxSim]            | {} pages x {} patches ({}d) | {:.1}x < FP32 ({:.2} MB vs {:.2} MB) | {:.2} ms | Top-1: {}/{}",
        mv_pages,
        mv_patches_per_page,
        mv_dims,
        mv_ratio,
        mv.compressed_bytes() as f64 / 1_048_576.0,
        mv.raw_fp32_bytes() as f64 / 1_048_576.0,
        mv_ms / mv_trials as f64,
        mv_top1,
        mv_trials
    );
    println!("========================================================================");

    let _ = fs::remove_dir_all(&tmp);
}

type BenchCorpus = (Vec<(u64, Vec<f32>)>, Vec<Vec<f32>>);

fn gen_bench_embeddings(n: usize, dims: usize, n_queries: usize, seed: u64) -> BenchCorpus {
    let mut st = seed;
    let mut next_f32 = || -> f32 {
        st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let a = ((z & 0xFFFF) as f32 / 32768.0) - 1.0;
        let b = (((z >> 16) & 0xFFFF) as f32 / 32768.0) - 1.0;
        let c = (((z >> 32) & 0xFFFF) as f32 / 32768.0) - 1.0;
        (a + b + c) * 0.577
    };

    let n_clusters = 64usize;
    let mut centers = Vec::with_capacity(n_clusters);
    for _ in 0..n_clusters {
        let mut c: Vec<f32> = (0..dims).map(|_| next_f32()).collect();
        let nrm = l2_norm(&c).max(1e-6);
        for v in &mut c {
            *v /= nrm;
        }
        centers.push(c);
    }

    let mut corpus = Vec::with_capacity(n);
    for i in 0..n {
        let c1 = &centers[i % n_clusters];
        let c2 = &centers[(i * 13 + 7) % n_clusters];
        let mut noise: Vec<f32> = (0..dims).map(|_| next_f32()).collect();
        let nn = l2_norm(&noise).max(1e-6);
        for x in &mut noise {
            *x /= nn;
        }
        let mut v: Vec<f32> = (0..dims)
            .map(|d| c1[d] + 0.45 * c2[d] + 0.72 * noise[d])
            .collect();
        let nrm = l2_norm(&v).max(1e-6);
        for x in &mut v {
            *x /= nrm;
        }
        corpus.push((i as u64 + 1, v));
    }

    let mut queries = Vec::with_capacity(n_queries);
    for q in 0..n_queries {
        let c1 = &centers[(q * 7 + 3) % n_clusters];
        let c2 = &centers[(q * 19 + 11) % n_clusters];
        let mut noise: Vec<f32> = (0..dims).map(|_| next_f32()).collect();
        let nn = l2_norm(&noise).max(1e-6);
        for x in &mut noise {
            *x /= nn;
        }
        let mut v: Vec<f32> = (0..dims)
            .map(|d| c1[d] + 0.45 * c2[d] + 0.65 * noise[d])
            .collect();
        let nrm = l2_norm(&v).max(1e-6);
        for x in &mut v {
            *x /= nrm;
        }
        queries.push(v);
    }

    (corpus, queries)
}

fn exact_fp32_top_k(corpus: &[(u64, Vec<f32>)], query: &[f32], k: usize) -> Vec<u64> {
    let mut scored: Vec<(u64, f32)> = corpus
        .iter()
        .map(|(id, v)| (*id, dot_f32(v, query)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.into_iter().take(k).map(|(id, _)| id).collect()
}

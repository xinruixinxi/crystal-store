// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unified `crystal db` command powered by `crystal-db` (`CrystalDb`):
//! One directory, one CLI, fusing Private Encrypted Vault + LSM BM25 + 0-VRAM HDC + Disk-Backed ANN.

use crate::cmd::{
    arg_val, has_flag, load_or_create_envelope_crypto, parse_tags, walk_collect_docs,
};
use crystal_ann::QuantMode;
use crystal_db::{CrystalDb, CrystalDbConfig, HitChannel, UnifiedQuery, parse_query_vector};
use crystal_vault::NewRecord;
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
    let dir = arg_val(rest, "--dir").unwrap_or("./crystal_db");
    let ns = arg_val(rest, "--ns").unwrap_or("default");

    let mut cfg = CrystalDbConfig::new(ns);
    if let Some(kf) = arg_val(rest, "--key-file") {
        let create = matches!(sub, "ingest" | "add" | "attach-vecs" | "init");
        match load_or_create_envelope_crypto(Path::new(kf), ns, create) {
            Ok(enc) => cfg = cfg.with_encryption(enc),
            Err(e) => {
                eprintln!("[ERROR] key-file failed: {e}");
                process::exit(1);
            }
        }
    }

    let mut db = match CrystalDb::open(dir, cfg) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[ERROR] open CrystalDb failed: {e}");
            process::exit(1);
        }
    };

    match sub {
        "init" => {
            let st = db.stats();
            println!(
                "[OK] initialized CrystalDb at {} (ns={}, encrypted={})",
                st.root_dir.display(),
                st.namespace,
                st.encrypted_envelope
            );
        }
        "ingest" => {
            let src = Path::new(arg_val(rest, "--src").unwrap_or("."));
            let tag = arg_val(rest, "--tag").unwrap_or("docs");
            let flush: usize = arg_val(rest, "--flush")
                .and_then(|s| s.parse().ok())
                .unwrap_or(2000);
            let skip_hdc = has_flag(rest, "--no-hdc");

            let t0 = Instant::now();
            let mut docs = Vec::new();
            walk_collect_docs(src, src, &mut docs);
            let ing = db.ingest_lsm_docs(tag, &docs, flush).unwrap_or_else(|e| {
                eprintln!("[ERROR] ingest failed: {e}");
                process::exit(1);
            });

            if skip_hdc {
                println!(
                    "[OK] CrystalDb ingested {} docs ({} dup skipped) -> {} shards | Router={} terms in {:.2}s",
                    ing.docs_ingested,
                    ing.duplicates_skipped,
                    ing.shards_flushed,
                    ing.router_unique_terms,
                    t0.elapsed().as_secs_f64()
                );
            } else {
                let hdc = db.rebuild_hdc().unwrap_or_else(|e| {
                    eprintln!("[ERROR] HDC index build failed: {e}");
                    process::exit(1);
                });
                println!(
                    "[OK] CrystalDb ingested {} docs ({} dup skipped) -> {} shards | Router={} terms | HDC={} vecs ({:.2} MB) in {:.2}s",
                    ing.docs_ingested,
                    ing.duplicates_skipped,
                    ing.shards_flushed,
                    ing.router_unique_terms,
                    hdc.vectors_indexed,
                    hdc.disk_bytes as f64 / 1_048_576.0,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        "add" => {
            let mut rec = NewRecord::new(
                arg_val(rest, "--cat").unwrap_or("private/notes"),
                arg_val(rest, "--title").unwrap_or(""),
                arg_val(rest, "--body").unwrap_or(""),
            )
            .with_tags(parse_tags(arg_val(rest, "--tags")));
            if let Some(ov) = arg_val(rest, "--override") {
                rec = rec.with_override(ov);
            }
            match db.upsert_private(rec) {
                Ok(id) => {
                    println!("[OK] private encrypted Vault doc_id={id} sealed inside SCRYP002")
                }
                Err(e) => {
                    eprintln!("[ERROR] {e}");
                    process::exit(1);
                }
            }
        }
        "attach-vecs" => {
            let Some(input) = arg_val(rest, "--in") else {
                eprintln!("[ERROR] --in <vecs.jsonl|vecs.fvecs> is required");
                process::exit(1);
            };
            let bits: u8 = arg_val(rest, "--bits")
                .and_then(|s| s.parse().ok())
                .unwrap_or(4);
            let mode = if bits == 1 {
                QuantMode::Rabitq1
            } else {
                QuantMode::Rabitq4
            };
            let rep = db
                .attach_embeddings_from_file(input, mode)
                .unwrap_or_else(|e| {
                    eprintln!("[ERROR] attach-vecs failed: {e}");
                    process::exit(1);
                });
            println!(
                "[OK] attached {} x {}d {:?} vectors | disk={:.2} MB | quant_RAM={:.2} MB | encrypted={} | zero_FP16_RAM={}",
                rep.vector_count,
                rep.dims,
                rep.mode,
                rep.disk_bytes as f64 / 1_048_576.0,
                rep.quant_ram_bytes as f64 / 1_048_576.0,
                rep.encrypted,
                rep.ram_only_fp16
            );
        }
        "search" => {
            let q_text = arg_val(rest, "--q").map(str::to_string);
            let q_vec = arg_val(rest, "--vec").map(|raw| {
                parse_query_vector(raw).unwrap_or_else(|e| {
                    eprintln!("[ERROR] invalid --vec: {e}");
                    process::exit(1);
                })
            });
            if q_text.is_none() && q_vec.is_none() {
                eprintln!("[ERROR] pass --q <TEXT> and/or --vec <[0.1,...]>");
                process::exit(1);
            }
            let top_k: usize = arg_val(rest, "--top")
                .and_then(|s| s.parse().ok())
                .unwrap_or(10);
            let ef: usize = arg_val(rest, "--ef")
                .and_then(|s| s.parse().ok())
                .unwrap_or(64);
            let oversample: usize = arg_val(rest, "--oversample")
                .and_then(|s| s.parse().ok())
                .unwrap_or(4);

            let req = UnifiedQuery {
                text: q_text,
                embedding: q_vec,
                category_prefix: arg_val(rest, "--cat").map(str::to_string),
                top_k,
                ef_search: ef,
                oversample,
                rrf_k: 60.0,
            };
            let rep = db.query(&req).unwrap_or_else(|e| {
                eprintln!("[ERROR] query failed: {e}");
                process::exit(1);
            });
            println!(
                "[CRYSTAL-DB] time={:.2}ms | vault={} bm25={} hdc={} ann={} | suppressed={} | disk_fp16_chunks={}",
                rep.query_ms,
                rep.private_hits,
                rep.bm25_hits,
                rep.hdc_hits,
                rep.ann_hits,
                rep.suppressed_by_tombstone,
                rep.ann_disk_fp16_chunks_decrypted
            );
            for (i, h) in rep.hits.iter().enumerate() {
                let chs: Vec<&str> = h
                    .channels
                    .iter()
                    .map(|c| match c {
                        HitChannel::PrivateVault => "VAULT",
                        HitChannel::LsmBm25 => "BM25",
                        HitChannel::HdcSemantic => "HDC",
                        HitChannel::DenseAnn => "ANN",
                    })
                    .collect();
                let cos = h
                    .ann_cosine
                    .map(|c| format!(" cos={c:.4}"))
                    .unwrap_or_default();
                println!(
                    "  #{} [{}] doc={} rrf={:.4}{} [{}] {} — {}",
                    i + 1,
                    chs.join("+"),
                    h.doc_id,
                    h.rrf_score,
                    cos,
                    h.category,
                    h.title,
                    h.snippet
                );
            }
        }
        "stats" => {
            let st = db.stats();
            println!(
                "CrystalDb Stats (dir={}, ns={}, encrypted={}):\n  Vault : active={} tombstones={} disk={}B\n  LSM   : shards={} docs={} cold={:.2}MB ({:.2}x) router={}\n  HDC   : {} vectors (4096-bit, 0 MB VRAM)\n  ANN   : {} x {}d | quant_RAM={:.2}MB | fp16_in_ram={}",
                st.root_dir.display(),
                st.namespace,
                st.encrypted_envelope,
                st.vault.active_docs,
                st.vault.tombstones,
                st.vault.encrypted_file_bytes,
                st.lsm.total_shards,
                st.lsm.total_docs,
                st.lsm.cold_bytes as f64 / 1_048_576.0,
                st.lsm.cold_compression_ratio,
                st.lsm.has_valid_router,
                st.hdc_vectors,
                st.ann_vectors,
                st.ann_dims,
                st.ann_quant_ram_bytes as f64 / 1_048_576.0,
                st.ann_fp16_in_ram
            );
        }
        "verify" => {
            let rep = db.verify_all().unwrap_or_else(|e| {
                eprintln!("[VERIFY FAILED] {e}");
                process::exit(1);
            });
            println!(
                "[OK] ALL 4 ENGINES VERIFIED: vault_chunks={} | lsm_shards={} | hdc_vecs={} | ann_vecs={}",
                rep.vault_chunks_verified,
                rep.lsm_shards_verified,
                rep.hdc_vectors_verified,
                rep.ann_vectors_verified
            );
        }
        other => {
            eprintln!("[ERROR] unknown db subcommand: {other}");
            usage();
            process::exit(1);
        }
    }
}

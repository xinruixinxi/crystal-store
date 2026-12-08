// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 3 — Zero-VRAM 4096-Bit Binary HDC (`crystal hdc ...`).

use crate::cmd::arg_val;
use crystal_hdc::{
    HdcEncoder, HdcVectorStore, build_lsm_hdc_index, hybrid_semantic_search,
    resolve_hdc_index_path, verify_hdc_file,
};
use crystal_lsm::CrystalLsmReader;
use std::path::Path;
use std::process;

pub fn run(args: &[String], usage: fn()) {
    if args.is_empty() {
        usage();
        return;
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    let dir = arg_val(rest, "--dir").unwrap_or("./lsm_data");
    let encoder = HdcEncoder::new();

    match sub {
        "index" => {
            let rep = build_lsm_hdc_index(dir, &encoder, None, None).unwrap();
            println!(
                "[OK] indexed {} 4096-bit HDC vectors ({:.2} MB, 512B/doc) in {:.2}s ({:.0} docs/s) -> {}",
                rep.vectors_indexed,
                rep.disk_bytes as f64 / 1_048_576.0,
                rep.elapsed_secs,
                rep.docs_per_sec,
                rep.output_path.display()
            );
        }
        "verify" => {
            let path = resolve_hdc_index_path(Path::new(dir))
                .unwrap_or_else(|| Path::new(dir).join("GLOBAL_HDC.chdc"));
            let cnt = verify_hdc_file(&path, None).unwrap();
            println!(
                "[OK] verified CRYSHDC1 CRC32C integrity across {} 4096-bit vectors ({})",
                cnt,
                path.display()
            );
        }
        "search" => {
            let q = arg_val(rest, "--q").unwrap_or("");
            let top = arg_val(rest, "--top")
                .and_then(|s| s.parse().ok())
                .unwrap_or(10);
            let path = resolve_hdc_index_path(Path::new(dir))
                .unwrap_or_else(|| Path::new(dir).join("GLOBAL_HDC.chdc"));
            let store = HdcVectorStore::load_from_path(&path, None).unwrap();
            let reader = CrystalLsmReader::open(dir).unwrap();
            let q_hv = encoder.encode_query(q);
            let rep = store.search(&q_hv, top);
            println!(
                "[HDC-SEARCH] scanned={} vecs in {:.2}ms ({:.2}M vec/s, 0 MB VRAM)",
                rep.scanned_vectors, rep.scan_ms, rep.million_vecs_per_sec
            );
            for (i, h) in rep.hits.iter().enumerate() {
                if let Ok(doc) = reader.zoom_doc(h.doc_ref.shard_id, h.doc_ref.local_idx) {
                    let snip: String = doc.body.chars().take(140).collect();
                    println!(
                        "  #{} [sim={:.3} hamming={}/4096 shard={} idx={}] [{}] {} — {}",
                        i + 1,
                        h.similarity,
                        h.hamming_distance,
                        h.doc_ref.shard_id,
                        h.doc_ref.local_idx,
                        doc.category,
                        doc.title,
                        snip
                    );
                }
            }
        }
        "hybrid" => {
            let q = arg_val(rest, "--q").unwrap_or("");
            let top = arg_val(rest, "--top")
                .and_then(|s| s.parse().ok())
                .unwrap_or(10);
            let path = resolve_hdc_index_path(Path::new(dir))
                .unwrap_or_else(|| Path::new(dir).join("GLOBAL_HDC.chdc"));
            let store = HdcVectorStore::load_from_path(&path, None).unwrap();
            let reader = CrystalLsmReader::open(dir).unwrap();
            let rep = hybrid_semantic_search(
                &reader,
                &store,
                &encoder,
                q,
                arg_val(rest, "--source"),
                arg_val(rest, "--cat"),
                top,
            )
            .unwrap();
            println!(
                "[HDC-HYBRID] total={:.2}ms (hdc_scan={:.2}ms) | bm25_cands={} | hdc_scanned={} | hits={}",
                rep.total_ms,
                rep.hdc_scan_ms,
                rep.bm25_candidates,
                rep.hdc_scanned,
                rep.hits.len()
            );
            for (i, h) in rep.hits.iter().enumerate() {
                println!(
                    "  #{} [fused={:.4} bm25={:.2} hdc_sim={:.3} hamming={}] [{}] {} — {}",
                    i + 1,
                    h.fused_score,
                    h.bm25_score,
                    h.hdc_similarity,
                    h.hamming_distance,
                    h.category,
                    h.title,
                    h.snippet
                );
            }
        }
        other => {
            eprintln!("[ERROR] unknown hdc subcommand: {}", other);
            usage();
            process::exit(1);
        }
    }
}

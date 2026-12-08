// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 2 — Immutable 3-Tier LSM Shards (`crystal lsm ...`) & Hybrid Overlay (`crystal hybrid ...`).

use crate::cmd::{arg_val, has_flag, walk_collect_docs};
use crystal_lsm::{
    CrystalLsmReader, HitOrigin, HybridStore, LsmShardWriter, MergeOptions, build_global_bloom,
    build_global_term_router, compact_small_shards, merge_batch,
};
use std::path::Path;
use std::process;
use std::time::Instant;

pub fn run_lsm(args: &[String], usage: fn()) {
    if args.is_empty() {
        usage();
        return;
    }
    let sub = args[0].as_str();
    let rest = &args[1..];

    match sub {
        "ingest-dir" => {
            let src = Path::new(arg_val(rest, "--src").unwrap_or("."));
            let out = Path::new(arg_val(rest, "--out").unwrap_or("./lsm_data"));
            let tag = arg_val(rest, "--tag").unwrap_or("code");
            let flush: usize = arg_val(rest, "--flush")
                .and_then(|s| s.parse().ok())
                .unwrap_or(2000);

            let t0 = Instant::now();
            let mut docs = Vec::new();
            walk_collect_docs(src, src, &mut docs);
            let mut writer = LsmShardWriter::open(out, tag, flush).unwrap();
            let mut files_ingested = 0usize;
            for d in docs {
                if writer.push_doc(d).is_ok() {
                    files_ingested += 1;
                }
            }
            writer.finish().unwrap();
            let (_, _, b_ms) = build_global_bloom(out).unwrap();
            let r_rep = build_global_term_router(out).unwrap();
            println!(
                "[OK] ingested {} files ({} dup skipped) -> {} shards in {:.2}s | Bloom={:.1}ms | Router={} terms",
                files_ingested,
                writer.duplicates_skipped,
                writer.flushed_shards.len(),
                t0.elapsed().as_secs_f64(),
                b_ms,
                r_rep.unique_term_hashes
            );
        }
        "search" => {
            let dir = arg_val(rest, "--dir").unwrap_or("./lsm_data");
            let q = arg_val(rest, "--q").unwrap_or("");
            let top = arg_val(rest, "--top")
                .and_then(|s| s.parse().ok())
                .unwrap_or(10);
            let reader = CrystalLsmReader::open(dir).unwrap();
            let rep = reader
                .search(q, arg_val(rest, "--source"), arg_val(rest, "--cat"), top)
                .unwrap();
            println!(
                "[LSM-SEARCH] time={:.2}ms | router={} | shards={} (skipped={}, probed={}) | hits={}",
                rep.query_ms,
                rep.used_term_router,
                rep.total_shards,
                rep.skipped_shards,
                rep.probed_shards,
                rep.hits.len()
            );
            for (i, h) in rep.hits.iter().enumerate() {
                println!(
                    "  #{} [shard={} idx={} score={:.2}] [{}] {} — {}",
                    i + 1,
                    h.shard_id,
                    h.local_idx,
                    h.score,
                    h.category,
                    h.title,
                    h.snippet
                );
            }
        }
        "zoom" => {
            let dir = arg_val(rest, "--dir").unwrap_or("./lsm_data");
            let sid: u32 = arg_val(rest, "--shard")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            let idx: u32 = arg_val(rest, "--idx")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let reader = CrystalLsmReader::open(dir).unwrap();
            let doc = reader.zoom_doc(sid, idx).unwrap();
            println!(
                "[doc={} cat={}] {}\n\n{}",
                doc.doc_id, doc.category, doc.title, doc.body
            );
        }
        "merge" => {
            let master = Path::new(arg_val(rest, "--master").unwrap_or("./master_lsm"));
            let from = Path::new(arg_val(rest, "--from").unwrap_or("./batch_lsm"));
            let opts = MergeOptions {
                move_shards: has_flag(rest, "--move"),
                dry_run: has_flag(rest, "--dry-run"),
                rebuild_indexes: true,
                force_duplicate: has_flag(rest, "--force"),
            };
            let rep = merge_batch(master, from, &opts, None).unwrap();
            println!(
                "[MERGE] skipped={} | shards=+{} | docs=+{} | new_fps=+{} | {:.2}s",
                rep.skipped_already_merged,
                rep.shards_merged,
                rep.docs_merged,
                rep.new_fps_added,
                rep.elapsed_secs
            );
        }
        "compact" => {
            let dir = Path::new(arg_val(rest, "--dir").unwrap_or("./lsm_data"));
            let max_s: u32 = arg_val(rest, "--max-small")
                .and_then(|s| s.parse().ok())
                .unwrap_or(500);
            let target: usize = arg_val(rest, "--target")
                .and_then(|s| s.parse().ok())
                .unwrap_or(8000);
            let rep = compact_small_shards(dir, max_s, target, None).unwrap();
            println!(
                "[COMPACT] shards {} -> {} | merged {} small -> {} dense ({} docs) in {:.2}s",
                rep.shards_before,
                rep.shards_after,
                rep.small_shards_merged,
                rep.new_dense_shards,
                rep.docs_compacted,
                rep.elapsed_secs
            );
        }
        "stats" => {
            let dir = arg_val(rest, "--dir").unwrap_or("./lsm_data");
            let reader = CrystalLsmReader::open(dir).unwrap();
            let st = reader.stats();
            println!(
                "LSM Stats: shards={} (encrypted={}) | docs={} | raw={:.2}MB | cold={:.2}MB ({:.2}x) | warm={:.2}MB | hot={:.2}MB | router={}",
                st.total_shards,
                st.encrypted_shards,
                st.total_docs,
                st.raw_bytes as f64 / 1_048_576.0,
                st.cold_bytes as f64 / 1_048_576.0,
                st.cold_compression_ratio,
                st.warm_bytes as f64 / 1_048_576.0,
                st.hot_bytes as f64 / 1_048_576.0,
                st.has_valid_router
            );
        }
        "verify" => {
            let dir = arg_val(rest, "--dir").unwrap_or("./lsm_data");
            let reader = CrystalLsmReader::open(dir).unwrap();
            let ok = reader.verify_all().unwrap();
            println!(
                "[OK] verified CRC32C / AEAD integrity across all {} shards.",
                ok
            );
        }
        other => {
            eprintln!("[ERROR] unknown lsm subcommand: {}", other);
            process::exit(1);
        }
    }
}

pub fn run_hybrid(args: &[String], usage: fn()) {
    if args.is_empty() || args[0] != "search" {
        usage();
        return;
    }
    let rest = &args[1..];
    let lsm = arg_val(rest, "--lsm").unwrap_or("./lsm_data");
    let vault = arg_val(rest, "--vault").unwrap_or("./vault_data");
    let ns = arg_val(rest, "--ns").unwrap_or("default");
    let q = arg_val(rest, "--q").unwrap_or("");
    let top = arg_val(rest, "--top")
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);

    let store = HybridStore::open(lsm, vault, ns, None).unwrap();
    let rep = store.search(q, arg_val(rest, "--cat"), top).unwrap();
    println!(
        "[HYBRID-SEARCH] private={} | public={} | suppressed_by_tombstone={}",
        rep.private_hits, rep.public_hits, rep.suppressed_by_tombstone
    );
    for (i, h) in rep.hits.iter().enumerate() {
        let tag = match &h.origin {
            HitOrigin::PrivateVault { namespace } => format!("PRIVATE:{}", namespace),
            HitOrigin::PublicLsm {
                shard_id,
                source_tag,
            } => format!("LSM:{}:#{}", source_tag, shard_id),
        };
        println!(
            "  #{} [{}] [{}] {} — {}",
            i + 1,
            tag,
            h.category,
            h.title,
            h.snippet
        );
    }
}

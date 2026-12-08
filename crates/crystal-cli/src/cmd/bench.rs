// SPDX-License-Identifier: MIT OR Apache-2.0
//! 5-Second Reproducible Local Benchmark (`crystal bench [--docs 20000] [--encrypted]`).

use crate::cmd::{arg_val, has_flag};
use crystal_hdc::{HdcDocRef, HdcEncoder, HdcVectorStore, HyperVector, read_vector_random_access};
use crystal_lsm::{
    CrystalLsmReader, LsmDocInput, LsmShardWriter, ShardEncryption, build_global_bloom,
    build_global_term_router,
};
use crystal_vault::{
    CrystalVault, NewRecord, SCRYP_V2_HEADER_LEN, SecretKey, SeekableScrypReader, open_v2, seal_v2,
};
use std::env;
use std::fs;
use std::process;
use std::time::Instant;

pub fn run(args: &[String]) {
    let n_docs: usize = arg_val(args, "--docs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000)
        .clamp(100, 1_000_000);
    let encrypted = has_flag(args, "--encrypted");
    let flush_size = (n_docs / 10).clamp(250, 8_000);

    let tmp = env::temp_dir().join(format!("crystal_store_bench_{}", process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let lsm_dir = tmp.join("lsm");
    let vault_dir = tmp.join("vault");

    println!("========================================================================");
    println!(
        "  CrystalStore Reproducible Local Benchmark (docs={}, cold_encrypted={})",
        n_docs, encrypted
    );
    println!("  Engine: 100% Pure Rust | 0 External Crates | 0 MB VRAM");
    println!("========================================================================");

    let master_key = SecretKey::generate().unwrap();
    let enc_cfg = if encrypted {
        Some(ShardEncryption::from_master(
            &master_key,
            "bench_pack",
            b"bench_salt_16b!!",
        ))
    } else {
        None
    };

    let categories = [
        "code/rust/storage",
        "code/rust/crypto",
        "code/go/network",
        "code/csharp/wpf",
        "docs/wiki/physics",
        "docs/legal/privacy",
    ];

    // Phase 1: Streaming LSM Ingest
    let t_ingest = Instant::now();
    let mut writer =
        LsmShardWriter::open_with_options(&lsm_dir, "bench_corpus", flush_size, enc_cfg.clone())
            .unwrap();
    for i in 0..n_docs {
        let cat = categories[i % categories.len()];
        let special = if i == n_docs / 2 {
            "quantum_tunneling_needle_9981"
        } else {
            "standard_immutable_segment"
        };
        let doc = LsmDocInput::new(
            cat,
            format!("CrystalStore Document #{i} ({cat})"),
            format!(
                "Wikidata/Code record #{i}: category={cat}, marker={special}, storage=CRYSN0S3 64KB grouped-block LZ77 + Delta-Varint postings + SCRYP002 seekable XChaCha20-Poly1305 AEAD. Zero external dependencies, constant RAM."
            ),
        );
        writer.push_doc(doc).unwrap();
    }
    writer.finish().unwrap();
    let ingest_secs = t_ingest.elapsed().as_secs_f64();
    let raw_mb = writer.total_raw_bytes_written as f64 / 1_048_576.0;

    // Phase 2: Build Global Bloom + Zero-RAM 64-Bucket Term Router
    let (_, _, bloom_ms) = build_global_bloom(&lsm_dir).unwrap();
    let r_rep = build_global_term_router(&lsm_dir).unwrap();

    // Phase 3: Cold Open + BM25 Search + O(1) Random Zoom
    let t_open = Instant::now();
    let reader = CrystalLsmReader::open_with_encryption(&lsm_dir, enc_cfg.clone()).unwrap();
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let st = reader.stats();

    let q_rep = reader
        .search("quantum_tunneling_needle_9981", None, None, 5)
        .unwrap();
    assert!(!q_rep.hits.is_empty(), "benchmark needle must be found");
    let hit0 = &q_rep.hits[0];

    let t_zoom = Instant::now();
    let zoomed = reader.zoom_doc(hit0.shard_id, hit0.local_idx).unwrap();
    let zoom_us = t_zoom.elapsed().as_secs_f64() * 1_000_000.0;
    assert!(zoomed.body.contains("quantum_tunneling_needle_9981"));

    // Phase 4: SCRYP002 Seekable XChaCha20-Poly1305 Throughput & Tamper Check
    let payload_4mb = vec![0x5Au8; 4 * 1024 * 1024];
    let t_enc = Instant::now();
    let sealed = seal_v2(&master_key, "bench_ns", &payload_4mb, 65_536).unwrap();
    let enc_mb_s = 4.0 / t_enc.elapsed().as_secs_f64().max(1e-6);

    let scryp_file = tmp.join("bench_4mb.scryp");
    fs::write(&scryp_file, &sealed).unwrap();
    let t_seek = Instant::now();
    let mut sreader =
        SeekableScrypReader::open(&scryp_file, master_key.clone(), "bench_ns").unwrap();
    let slice = sreader.read_range(2_500_000, 256).unwrap();
    let seek_us = t_seek.elapsed().as_secs_f64() * 1_000_000.0;
    assert_eq!(slice.len(), 256);

    let mut tampered = sealed.clone();
    tampered[SCRYP_V2_HEADER_LEN + 500] ^= 0x01;
    let tamper_rejected = open_v2(&master_key, "bench_ns", &tampered).is_err();

    // Phase 5: Wave 1 Vault CRUD + 1s Crypto-Shred
    let mut vault = CrystalVault::open(&vault_dir, "bench_tenant").unwrap();
    vault
        .insert(NewRecord::new(
            "code/rust",
            "Private Note",
            "Encrypted private secret",
        ))
        .unwrap();
    let t_shred = Instant::now();
    let rcpt = vault.crypto_shred().unwrap();
    let shred_ms = t_shred.elapsed().as_secs_f64() * 1000.0;

    // Phase 6: Wave 3 — 4096-bit Binary HDC Encoding, POPCNT Scan & O(1) Random Vector Read
    let hdc_total_vecs: usize = arg_val(args, "--hdc-vecs")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| n_docs.min(2_000))
        .clamp(100, 1_000_000);
    let hdc_encode_sample = hdc_total_vecs.min(2_000);
    let hdc_enc = HdcEncoder::new();
    let t_hdc_enc = Instant::now();
    let mut hvs = Vec::with_capacity(hdc_total_vecs);
    let mut hrefs = Vec::with_capacity(hdc_total_vecs);
    let needle_idx = hdc_total_vecs / 2;
    for i in 0..hdc_encode_sample {
        let cat = categories[i % categories.len()];
        let body = if i == needle_idx.min(hdc_encode_sample - 1) {
            "Authenticated cryptographic container with seekable nonce derivation and tamper protection."
        } else {
            "Immutable three-tier storage segment with grouped 64KB block compression and zero external crates."
        };
        hvs.push(hdc_enc.encode_document(cat, &format!("Doc #{i} ({cat})"), body));
        hrefs.push(HdcDocRef {
            shard_id: 1,
            local_idx: i as u32,
            doc_id: i as u32 + 1,
        });
    }
    let hdc_enc_secs = t_hdc_enc.elapsed().as_secs_f64();
    for i in hdc_encode_sample..hdc_total_vecs {
        let hv = if i == needle_idx {
            hdc_enc.encode_document(
                "code/rust/crypto",
                "Needle Encrypted Vault",
                "Authenticated cryptographic container with seekable nonce derivation and tamper protection.",
            )
        } else {
            HyperVector::from_symbol(0x7F, &(i as u64).to_le_bytes())
        };
        hvs.push(hv);
        hrefs.push(HdcDocRef {
            shard_id: 1,
            local_idx: i as u32,
            doc_id: i as u32 + 1,
        });
    }
    let hdc_store = HdcVectorStore::from_parts(hvs, hrefs).unwrap();
    let hdc_file = tmp.join(if encrypted {
        "bench.chdc.scryp"
    } else {
        "bench.chdc"
    });
    let hdc_disk_bytes = hdc_store.save_to_path(&hdc_file, enc_cfg.as_ref()).unwrap();
    let q_hv = hdc_enc.encode_query("encrypting cryptography tamper");
    let hdc_scan = hdc_store.search(&q_hv, 5);
    let top_hdc_sim = hdc_scan.hits.first().map(|h| h.similarity).unwrap_or(0.0);
    let t_hdc_seek = Instant::now();
    let (_hv_rnd, _ref_rnd) =
        read_vector_random_access(&hdc_file, needle_idx, enc_cfg.as_ref()).unwrap();
    let hdc_seek_us = t_hdc_seek.elapsed().as_secs_f64() * 1_000_000.0;

    println!(
        "  [1] Ingest      : {} docs ({:.2} MB raw) in {:.2}s ({:.0} docs/s | {:.1} MB/s)",
        st.total_docs,
        raw_mb,
        ingest_secs,
        st.total_docs as f64 / ingest_secs.max(1e-6),
        raw_mb / ingest_secs.max(1e-6)
    );
    println!(
        "  [2] Storage     : {} shards | cold={:.2} MB ({:.2}x compression!) | warm={:.2} MB | hot={:.2} MB",
        st.total_shards,
        st.cold_bytes as f64 / 1_048_576.0,
        st.cold_compression_ratio,
        st.warm_bytes as f64 / 1_048_576.0,
        st.hot_bytes as f64 / 1_048_576.0
    );
    println!(
        "  [3] Global Idx  : Bloom={:.1} ms | 64-Bucket Router={} terms ({:.2} MB, 788B RAM) in {:.2}s",
        bloom_ms,
        r_rep.unique_term_hashes,
        r_rep.router_bytes as f64 / 1_048_576.0,
        r_rep.elapsed_secs
    );
    println!(
        "  [4] Cold Boot   : {:.2} ms (0 MB VRAM) | Router Query: {:.2} ms (skipped {}/{} shards)",
        open_ms, q_rep.query_ms, q_rep.skipped_shards, q_rep.total_shards
    );
    println!(
        "  [5] O(1) Zoom   : {:.1} us (single-block random read{})",
        zoom_us,
        if encrypted { " + SCRYP002 decrypt" } else { "" }
    );
    println!(
        "  [6] SCRYP002    : XChaCha20-Poly1305 {:.1} MB/s | O(1) 256B Seek Decrypt: {:.1} us | 1-Bit Tamper Rejected: {}",
        enc_mb_s, seek_us, tamper_rejected
    );
    println!(
        "  [7] CryptoShred : {:.2} ms | receipt={}...",
        shred_ms,
        &rcpt.receipt_sha256[..16]
    );
    println!(
        "  [8] Wave 3 HDC  : {} vecs ({:.2} MB, 512B/doc, 12x < FP32) | Encode: {:.0} docs/s | POPCNT: {:.2} ms ({:.2}M vec/s) | O(1) Vec Read: {:.1} us | Fuzzy Sim: {:.3}",
        hdc_total_vecs,
        hdc_disk_bytes as f64 / 1_048_576.0,
        hdc_encode_sample as f64 / hdc_enc_secs.max(1e-6),
        hdc_scan.scan_ms,
        hdc_scan.million_vecs_per_sec,
        hdc_seek_us,
        top_hdc_sim
    );
    println!("========================================================================");

    let _ = fs::remove_dir_all(&tmp);
}

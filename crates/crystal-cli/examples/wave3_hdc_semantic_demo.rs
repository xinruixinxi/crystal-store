// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 3 (`crystal-hdc`) End-to-End Semantic Retrieval Example:
//! - Builds an encrypted Wave 2 LSM corpus (`CRYSN0S3` + `SCRYP002`)
//! - Builds a 4096-bit (`512 B/doc`) `CRYSHDC1` binary hypervector index sealed with `SCRYP002`
//! - Demonstrates a morphological/fuzzy query where exact BM25 finds 0 hits, while Wave 3 HDC
//!   rescues the right document at `0 MB VRAM` and reads single encrypted vectors in `O(1)`.

use crystal_hdc::{
    HdcEncoder, HdcVectorStore, build_lsm_hdc_index, hybrid_semantic_search,
    read_vector_random_access, verify_hdc_file,
};
use crystal_lsm::{
    CrystalLsmReader, LsmDocInput, LsmShardWriter, ShardEncryption, build_global_bloom,
    build_global_term_router,
};
use crystal_vault::SecretKey;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::env::temp_dir().join("crystal_store_wave3_hdc_demo");
    let _ = fs::remove_dir_all(&root);
    let lsm_dir = root.join("lsm");

    // 1. Create SCRYP002-encrypted Wave 2 LSM shards
    let master_key = SecretKey::generate()?;
    let enc = ShardEncryption::from_master(&master_key, "wave3_demo", b"wave3_salt_16b!!");

    let mut w = LsmShardWriter::open_with_options(&lsm_dir, "kb", 32, Some(enc.clone()))?;
    w.push_doc(LsmDocInput::new(
        "code/rust/crypto",
        "Authenticated Encrypted Container",
        "Uses cryptographic XChaCha20-Poly1305 chunks with tamper verification and zero plaintext.",
    ))?;
    w.push_doc(LsmDocInput::new(
        "code/rust/storage",
        "Three-Tier Immutable LSM Shards",
        "Grouped 64 KiB LZ77 compression with 788-byte RAM 64-bucket global term routing.",
    ))?;
    w.push_doc(LsmDocInput::new(
        "docs/security/cn",
        "二进制加密存储与密钥秒级销毁",
        "通过分块认证加密与盐值覆写，在毫秒内完成合规级密码学销毁。",
    ))?;
    w.finish()?;
    build_global_bloom(&lsm_dir)?;
    build_global_term_router(&lsm_dir)?;

    // 2. Build Wave 3 encrypted 4096-bit HDC index (`GLOBAL_HDC.chdc.scryp`)
    let encoder = HdcEncoder::new();
    let brep = build_lsm_hdc_index(&lsm_dir, &encoder, Some(&enc), Some(&enc))?;
    println!(
        "[Wave 3 Build] {} 4096-bit vectors ({} B/doc, encrypted={}) -> {} ({} bytes)",
        brep.vectors_indexed,
        crystal_hdc::HDC_BYTES,
        brep.encrypted,
        brep.output_path.display(),
        brep.disk_bytes
    );

    // 3. Verify integrity & O(1) random single-vector decryption
    verify_hdc_file(&brep.output_path, Some(&enc))?;
    let (hv0, ref0) = read_vector_random_access(&brep.output_path, 0, Some(&enc))?;
    println!(
        "[Wave 3 O(1) Read] Vector #0 decrypted directly from SCRYP002: {:?}, ref={:?}",
        hv0, ref0
    );

    // 4. Morphological query where exact BM25 returns 0 hits -> Wave 3 HDC rescues it!
    let reader = CrystalLsmReader::open_with_encryption(&lsm_dir, Some(enc.clone()))?;
    let hdc_store = HdcVectorStore::load_from_path(&brep.output_path, Some(&enc))?;
    let rep = hybrid_semantic_search(
        &reader,
        &hdc_store,
        &encoder,
        "encrypting cryptography",
        None,
        None,
        3,
    )?;
    println!(
        "[Wave 3 Hybrid] query=\"{}\" | bm25_cands={} | hdc_scanned={} in {:.3} ms",
        rep.query, rep.bm25_candidates, rep.hdc_scanned, rep.hdc_scan_ms
    );
    for (i, h) in rep.hits.iter().enumerate() {
        println!(
            "  #{} [fused={:.4} bm25={:.2} hdc_sim={:.3} hamming={}/4096] {}",
            i + 1,
            h.fused_score,
            h.bm25_score,
            h.hdc_similarity,
            h.hamming_distance,
            h.title
        );
    }
    assert_eq!(rep.bm25_candidates, 0);
    assert_eq!(rep.hits[0].title, "Authenticated Encrypted Container");

    let _ = fs::remove_dir_all(&root);
    Ok(())
}

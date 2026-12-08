// SPDX-License-Identifier: MIT OR Apache-2.0
//! # `crystal-lsm` (Wave 2 of `crystal-store`)
//!
//! Zero-dependency pure-Rust 3-tier immutable LSM shard storage engine with:
//! - **64 KiB Grouped-Block Cold Compression (`CRYSN0S3`)** + O(1) random doc seek
//! - **Optional `SCRYP002` Seekable AEAD Encrypted Cold Layer** (powered by `crystal-vault`)
//! - **CRC32C Bit-Rot Protection** on every shard file (`CRYSHS02`, `CRYSPOST`, `CRYSN0S3`)
//! - **Zero-RAM 64-Bucket Exact Term Router (`CKGRTR01`)** (only 788 bytes resident in RAM!)
//! - **128-Bit Cross-Shard Deduplication (`CKDEDUP1`)**
//! - **Lossless Multi-Machine Merge (`merge_batch`)** & **Tiered Compaction (`compact_small_shards`)**
//! - **`HybridStore`**: Unifies Wave 1 private encrypted CRUD vault + Wave 2 public LSM with Tombstone Overrides!

pub mod codec;
pub mod hybrid;
pub mod merge;
pub mod router;
pub mod shard;

pub use codec::{
    BLOOM_BYTES, crc32c, fast_lz77_compress, fast_lz77_decompress, fnv1a_64,
    normalized_content_fp128, tokenize_bilingual,
};
pub use hybrid::{HitOrigin, HybridHit, HybridQueryReport, HybridStore};
pub use merge::{CompactLsmReport, MergeOptions, MergeReport, compact_small_shards, merge_batch};
pub use router::{
    CrystalLsmReader, GlobalTermRouter, LsmQueryReport, LsmSearchHit, LsmStoreStats,
    TermRouterBuildReport, build_global_bloom, build_global_term_router,
};
pub use shard::{
    ColdDocument, LsmDocInput, LsmShardWriter, MAGIC_COLD_V3, MAGIC_DEDUP, MAGIC_HOT_V2,
    MAGIC_POST_V2, ShardEncryption, ShardMeta, load_dedup_index, load_shard_manifest,
    read_all_cold_docs, read_cold_doc_from_storage, read_cold_doc_random_access,
    verify_shard_integrity,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crystal_vault::{NewRecord, SecretKey};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "crystal_lsm_test_{}_{}",
            tag,
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn wave2_plain_and_encrypted_shards_router_merge_compact_and_hybrid_overlay() {
        let root = tmp_dir("e2e");
        let master = root.join("master_lsm");
        let worker_b = root.join("worker_b_lsm");
        let vault_root = root.join("private_vaults");

        // 1. Ingest into Master (plaintext 64KB grouped blocks) + verify 128-bit dedup skips duplicate
        {
            let mut w = LsmShardWriter::open(&master, "docs", 20).unwrap();
            for i in 0..45 {
                w.push_doc(LsmDocInput::new(
                    "code/rust/storage",
                    format!("LSM Shard Guide #{i}"),
                    format!(
                        "CrystalStore shard #{i} uses 64KB grouped-block CRYSN0S3 compression and zero-RAM term routing. Legacy timeout is 30s."
                    ),
                ))
                .unwrap();
            }
            // Push duplicate -> must be skipped
            let dup = w
                .push_doc(LsmDocInput::new(
                    "code/rust/storage",
                    "LSM Shard Guide #0",
                    "CrystalStore shard #0 uses 64KB grouped-block CRYSN0S3 compression and zero-RAM term routing. Legacy timeout is 30s.",
                ))
                .unwrap();
            assert!(dup.is_none());
            assert_eq!(w.duplicates_skipped, 1);
            w.finish().unwrap();
            assert_eq!(w.flushed_shards.len(), 3); // 20 + 20 + 5
        }

        // 2. Ingest into independent Worker B with SCRYP002 Encrypted Cold Layer!
        let enc_key = SecretKey::generate().unwrap();
        let enc = ShardEncryption::from_master(&enc_key, "pro_code_pack", b"salt_0123456789a");
        {
            let mut wb =
                LsmShardWriter::open_with_options(&worker_b, "code_pro", 16, Some(enc.clone()))
                    .unwrap();
            for i in 0..18 {
                wb.push_doc(LsmDocInput::new(
                    "code/rust/crypto",
                    format!("Encrypted Seekable Pack #{i}"),
                    format!("XChaCha20-Poly1305 chunked AEAD random access doc #{i} with zero plaintext on disk."),
                ))
                .unwrap();
            }
            wb.finish().unwrap();
            assert!(wb.flushed_shards[0].encrypted_cold);
        }

        // Verify worker_b cold file has ZERO plaintext on disk!
        let enc_seg = worker_b
            .join("segments")
            .join("seg_000001_code_pro")
            .join("cold_n0.crys.scryp");
        let raw_enc = fs::read(&enc_seg).unwrap();
        assert!(raw_enc.starts_with(b"SCRYP002"));
        assert!(!raw_enc.windows(9).any(|w| w == b"XChaCha20"));

        // 3. Lossless Multi-Machine Merge (worker_b -> master) + idempotent replay guard!
        let mrep = merge_batch(&master, &worker_b, &MergeOptions::default(), Some(&enc)).unwrap();
        assert!(!mrep.skipped_already_merged);
        assert_eq!(mrep.shards_merged, 2);
        assert_eq!(mrep.docs_merged, 18);

        let mrep2 = merge_batch(&master, &worker_b, &MergeOptions::default(), Some(&enc)).unwrap();
        assert!(mrep2.skipped_already_merged);

        // 4. Open unified CrystalLsmReader -> verify Term Router + Encrypted O(1) zoom + CRC32C/AEAD audit!
        let reader = CrystalLsmReader::open_with_encryption(&master, Some(enc.clone())).unwrap();
        assert_eq!(reader.verify_all().unwrap(), 5);
        assert!(reader.stats().has_valid_router);
        assert_eq!(reader.stats().total_docs, 63);
        assert_eq!(reader.stats().encrypted_shards, 2);

        let q = reader
            .search("XChaCha20 random access", None, Some("code/rust/crypto"), 5)
            .unwrap();
        assert!(q.used_term_router);
        assert!(!q.hits.is_empty());
        assert_eq!(q.hits[0].category, "code/rust/crypto");

        let zoomed = reader
            .zoom_doc(q.hits[0].shard_id, q.hits[0].local_idx)
            .unwrap();
        assert!(zoomed.body.contains("XChaCha20-Poly1305"));

        // 5. Tiered Compaction of small shards (<= 20 docs)
        let crep = compact_small_shards(&master, 20, 64, Some(enc.clone())).unwrap();
        assert!(crep.shards_after < crep.shards_before);
        let reader_after =
            CrystalLsmReader::open_with_encryption(&master, Some(enc.clone())).unwrap();
        assert_eq!(reader_after.stats().total_docs, 63);
        assert_eq!(reader_after.verify_all().unwrap(), crep.shards_after);

        // 6. Hybrid Overlay (Wave 1 Private Encrypted Vault + Wave 2 Public LSM + Tombstone Override!)
        let mut hybrid = HybridStore::open(&master, &vault_root, "acme_corp", Some(enc)).unwrap();
        hybrid
            .vault
            .insert(
                NewRecord::new(
                    "code/rust/storage",
                    "Internal Timeout Policy (Override)",
                    "Use 5s timeout for CrystalStore LSM shard queries in production.",
                )
                .with_override("legacy timeout is 30s"),
            )
            .unwrap();

        let hrep = hybrid
            .search("CrystalStore shard timeout", Some("code/rust/storage"), 5)
            .unwrap();
        assert_eq!(hrep.private_hits, 1);
        assert!(hrep.suppressed_by_tombstone >= 1);
        assert!(matches!(
            hrep.hits[0].origin,
            HitOrigin::PrivateVault { .. }
        ));
        assert!(hrep.hits[0].title.contains("Internal Timeout Policy"));

        let _ = fs::remove_dir_all(&root);
    }
}

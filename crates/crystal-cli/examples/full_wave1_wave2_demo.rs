// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end runnable example uniting Wave 1 (`crystal-vault`) + Wave 2 (`crystal-lsm`).

use crystal_lsm::{
    HitOrigin, HybridStore, LsmDocInput, LsmShardWriter, MergeOptions, ShardEncryption,
    build_global_bloom, build_global_term_router, merge_batch,
};
use crystal_vault::{NewRecord, RecordPatch, SecretKey};
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::env::temp_dir().join("crystal_store_wave1_wave2_demo");
    let _ = fs::remove_dir_all(&root);
    let master_lsm = root.join("master_lsm");
    let worker_lsm = root.join("worker_lsm");
    let vault_dir = root.join("private_vaults");

    // 1. Wave 2: Ingest public immutable LSM shards on Master (64KB grouped-block CRYSN0S3)
    let mut w = LsmShardWriter::open(&master_lsm, "public_docs", 50)?;
    w.push_doc(LsmDocInput::new(
        "code/rust/http",
        "Default HTTP Timeout",
        "Public docs recommend default HTTP timeout of 30 seconds for legacy REST gateways.",
    ))?;
    w.push_doc(LsmDocInput::new(
        "code/rust/storage",
        "Zero-RAM Term Router",
        "GLOBAL_TERM_ROUTER.cidx partitions 200M+ term hashes into 64 sorted buckets using only 788 bytes of RAM.",
    ))?;
    w.finish()?;
    build_global_bloom(&master_lsm)?;
    build_global_term_router(&master_lsm)?;

    // 2. Wave 2 + Wave 1: Independent Worker builds a SCRYP002-encrypted shard & merges losslessly!
    let pack_key = SecretKey::generate()?;
    let enc = ShardEncryption::from_master(&pack_key, "enterprise_pack", b"demo_salt_16byte");
    let mut wb = LsmShardWriter::open_with_options(&worker_lsm, "pro_pack", 50, Some(enc.clone()))?;
    wb.push_doc(LsmDocInput::new(
        "code/rust/crypto",
        "Seekable XChaCha20-Poly1305",
        "Every 64KB chunk is independently authenticated with chunk index + final flag in AAD.",
    ))?;
    wb.finish()?;
    let mrep = merge_batch(
        &master_lsm,
        &worker_lsm,
        &MergeOptions::default(),
        Some(&enc),
    )?;
    println!(
        "[Wave 2 Merge] Merged +{} encrypted shard(s) ({} doc) into master with 0 bytes modified on old shards.",
        mrep.shards_merged, mrep.docs_merged
    );

    // 3. Wave 1 + Wave 2 Hybrid Overlay: Private Encrypted Vault overrides stale public timeout!
    let mut hybrid = HybridStore::open(&master_lsm, &vault_dir, "acme_team", Some(enc))?;
    let r = hybrid.vault.insert(
        NewRecord::new(
            "code/rust/http",
            "ACME Internal HTTP Timeout (Override)",
            "ACME production gateway enforces strict 3-second HTTP timeout with circuit breaker.",
        )
        .with_tags(["policy", "http"])
        .with_override("default http timeout of 30 seconds"),
    )?;
    hybrid.vault.update(
        r.doc_id,
        RecordPatch {
            tags: Some(vec!["policy".into(), "http".into(), "prod".into()]),
            ..Default::default()
        },
    )?;

    let rep = hybrid.search("HTTP timeout gateway", Some("code/rust"), 5)?;
    println!(
        "[Hybrid Search] private={} public={} suppressed_by_tombstone={}",
        rep.private_hits, rep.public_hits, rep.suppressed_by_tombstone
    );
    for h in &rep.hits {
        println!("  -> {:?} | [{}] {}", h.origin, h.category, h.title);
    }
    assert!(matches!(rep.hits[0].origin, HitOrigin::PrivateVault { .. }));
    assert_eq!(rep.suppressed_by_tombstone, 1);

    // 4. 1-Second Crypto-Shred private tenant data (public LSM untouched!)
    let rcpt = hybrid.vault.crypto_shred()?;
    println!(
        "[Wave 1 Shred] Shredded tenant `acme_team` ({} record) | receipt={}",
        rcpt.purged_records, rcpt.receipt_sha256
    );

    let _ = fs::remove_dir_all(&root);
    Ok(())
}

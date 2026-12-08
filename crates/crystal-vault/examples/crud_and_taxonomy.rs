// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end runnable example demonstrating Wave 1 (`crystal-vault`):
//! - Encrypted `SCRYP002` binary store creation (zero plaintext on disk)
//! - Full CRUD (Create / Read / Update / Soft-Delete / Restore / Hard-Delete / Compact)
//! - Hierarchical taxonomy (`a/b/c`), batch subtree rename, normalized tags, ranked search
//! - Seekable `O(1)` AEAD range read & tamper verification
//! - Portable export & 1-second Crypto-Shredding

use crystal_vault::{
    CrystalVault, NewRecord, QueryFilter, RecordPatch, SecretKey, SeekableScrypReader, SortOrder,
    open_v2, seal_v2,
};
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let demo_dir = std::env::temp_dir().join("crystal_vault_example_demo");
    let _ = fs::remove_dir_all(&demo_dir);

    println!("=== 1. Open Encrypted Vault (HKDF-SHA256 + XChaCha20-Poly1305) ===");
    let mut vault = CrystalVault::open(&demo_dir, "demo_workspace")?;

    println!("=== 2. Create Records with Hierarchical Categories & Tags ===");
    let batch = vault.insert_batch(vec![
        NewRecord::new(
            "code/rust/storage",
            "Seekable AEAD Chunk Format",
            "SCRYP002 splits ciphertext into 64 KiB authenticated chunks so random reads never decrypt the whole file.",
        )
        .with_tags(["rust", "crypto", "storage"])
        .with_meta("status", "stable"),
        NewRecord::new(
            "code/rust/async",
            "Structured Concurrency Notes",
            "Always cancel child tasks cleanly and bound channels to avoid unbounded memory growth.",
        )
        .with_tags(["rust", "async"]),
        NewRecord::new(
            "docs/architecture/roadmap",
            "CrystalStore Progressive Open-Source Roadmap",
            "Wave 1 + Wave 2 ship zero-dep SCRYP002 encryption, CRUD/taxonomy, and 3-tier LSM shards; Wave 3 adds Neuro-SBC-HDC.",
        )
        .with_tags(["roadmap", "oss", "crystal-store"]),
    ])?;
    println!("Inserted {} encrypted records.", batch.len());

    println!("\n=== 3. Inspect Hierarchical Category Tree ===");
    for c in vault.list_categories() {
        let indent = "  ".repeat(c.depth.saturating_sub(1));
        println!(
            "{}{} (direct={}, subtree={}, {} bytes)",
            indent, c.path, c.direct_docs, c.subtree_docs, c.subtree_bytes
        );
    }

    println!("\n=== 4. Query by Subtree + Ranked Search ===");
    let rust_docs = vault.query(&QueryFilter {
        category_prefix: Some("code/rust".into()),
        sort: SortOrder::DocIdAsc,
        ..Default::default()
    });
    println!("Records under `code/rust`: {}", rust_docs.total_matched);

    for hit in vault.search("SCRYP002 roadmap", Some("docs"), 5) {
        println!(
            "  Hit doc_id={} score={:.2} [{}] {}",
            hit.doc_id, hit.score, hit.category, hit.title
        );
    }

    println!("\n=== 5. Update Record & Batch Rename Category Subtree ===");
    let updated = vault.update(
        1,
        RecordPatch {
            title: Some("SCRYP002 Seekable AEAD Binary Spec".into()),
            ..Default::default()
        },
    )?;
    println!(
        "Updated doc_id=1 -> v{}: {}",
        updated.version, updated.title
    );
    let moved = vault.rename_category_prefix("code/rust", "engineering/rust")?;
    println!(
        "Moved {} records from `code/rust` -> `engineering/rust`.",
        moved
    );

    println!("\n=== 6. Soft-Delete, Restore, Compact & Integrity Audit ===");
    vault.soft_delete(2)?;
    println!("After soft_delete(2), active={}", vault.stats().active_docs);
    vault.restore(2)?;
    println!("After restore(2), active={}", vault.stats().active_docs);
    vault.soft_delete(2)?;
    let cmp = vault.compact()?;
    println!(
        "Compact purged {} tombstone(s); disk bytes {} -> {}",
        cmp.purged_tombstones, cmp.bytes_before, cmp.bytes_after
    );
    let hdr = vault.verify_integrity()?;
    println!(
        "SCRYP002 AEAD verified: chunks={}, plaintext={}B",
        hdr.chunk_count, hdr.total_plaintext_len
    );

    println!("\n=== 7. Low-Level Seekable O(1) Random-Access AEAD Range Read ===");
    let raw_key = SecretKey::generate()?;
    let big_blob = vec![b'S'; 100_000];
    let sealed = seal_v2(&raw_key, "pack_demo", &big_blob, 16_384)?;
    let raw_file = demo_dir.join("seekable_pack.scryp");
    fs::write(&raw_file, &sealed)?;
    let mut reader = SeekableScrypReader::open(&raw_file, raw_key.clone(), "pack_demo")?;
    let slice = reader.read_range(40_000, 128)?;
    assert_eq!(slice.len(), 128);
    assert_eq!(open_v2(&raw_key, "pack_demo", &sealed)?.len(), 100_000);
    println!("Random-access decrypted 128 bytes at offset 40,000 without decrypting full file.");

    println!("\n=== 8. 1-Second Crypto-Shred ===");
    let rcpt = vault.crypto_shred()?;
    println!(
        "Shredded namespace `{}` ({} records), audit receipt SHA-256: {}",
        rcpt.namespace, rcpt.purged_records, rcpt.receipt_sha256
    );

    let _ = fs::remove_dir_all(&demo_dir);
    Ok(())
}

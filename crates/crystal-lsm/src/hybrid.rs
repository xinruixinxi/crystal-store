// SPDX-License-Identifier: MIT OR Apache-2.0
//! `HybridStore` — Unifies **Wave 1** (`CrystalVault`: Private Encrypted CRUD + Hierarchical
//! Taxonomy + Tombstone Overrides) with **Wave 2** (`CrystalLsmReader`: Massive Immutable
//! 3-Tier LSM Shards + Zero-RAM Term Router) into a single seamless retrieval engine.
//!
//! - Domain B (Private Encrypted Vault) ALWAYS ranks ahead of Domain A (Public LSM).
//! - Any Domain B record with `overrides_key` logically suppresses matching stale Domain A hits
//!   for that tenant without modifying a single byte of immutable Domain A shards!

use crate::router::{CrystalLsmReader, LsmSearchHit};
use crate::shard::ShardEncryption;
use crystal_vault::{CrystalVault, QueryFilter, VaultError};
use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HitOrigin {
    PrivateVault { namespace: String },
    PublicLsm { shard_id: u32, source_tag: String },
}

#[derive(Debug, Clone)]
pub struct HybridHit {
    pub origin: HitOrigin,
    pub doc_id: u64,
    pub score: f32,
    pub category: String,
    pub title: String,
    pub snippet: String,
    pub overrides_key: Option<String>,
}

#[derive(Debug, Clone)]
pub struct HybridQueryReport {
    pub query: String,
    pub private_hits: usize,
    pub public_hits: usize,
    pub suppressed_by_tombstone: usize,
    pub hits: Vec<HybridHit>,
}

/// Unified Wave 1 (Private Encrypted CRUD Vault) + Wave 2 (Immutable Multi-Shard LSM) engine.
pub struct HybridStore {
    pub lsm: CrystalLsmReader,
    pub vault: CrystalVault,
}

impl HybridStore {
    pub fn open(
        lsm_dir: impl AsRef<Path>,
        vault_root: impl AsRef<Path>,
        namespace: &str,
        lsm_encryption: Option<ShardEncryption>,
    ) -> Result<Self, VaultError> {
        let lsm = CrystalLsmReader::open_with_encryption(lsm_dir, lsm_encryption)?;
        let vault = CrystalVault::open(vault_root, namespace)?;
        Ok(Self { lsm, vault })
    }

    /// Search private encrypted Domain B first, then immutable Domain A LSM with Tombstone filtering.
    pub fn search(
        &self,
        query: &str,
        category_prefix: Option<&str>,
        top_k: usize,
    ) -> Result<HybridQueryReport, VaultError> {
        // 1. Collect active Tombstone Override keys from private vault
        let all_private = self.vault.query(&QueryFilter::default()).items;
        let tombstones: HashSet<String> = all_private
            .iter()
            .filter_map(|r| r.overrides_key.as_ref().map(|k| k.to_ascii_lowercase()))
            .collect();

        // 2. Search private encrypted vault (Priority 1)
        let priv_raw = self.vault.search(query, category_prefix, top_k);
        let mut hits = Vec::with_capacity(top_k);
        for h in priv_raw {
            let ov = self
                .vault
                .get(h.doc_id)
                .and_then(|r| r.overrides_key.clone());
            hits.push(HybridHit {
                origin: HitOrigin::PrivateVault {
                    namespace: self.vault.namespace().to_string(),
                },
                doc_id: h.doc_id,
                score: h.score + 100.0, // private domain priority boost
                category: h.category,
                title: h.title,
                snippet: h.snippet,
                overrides_key: ov,
            });
        }
        let private_hits = hits.len();

        // 3. Search immutable LSM Domain A, applying tenant-scoped tombstone suppression
        let mut suppressed = 0usize;
        let mut public_hits = 0usize;
        if hits.len() < top_k {
            let need = top_k - hits.len();
            let rep = self
                .lsm
                .search(query, None, category_prefix, need + tombstones.len() + 4)?;
            for lh in rep.hits {
                if is_suppressed(&lh, &tombstones) {
                    suppressed += 1;
                    continue;
                }
                hits.push(HybridHit {
                    origin: HitOrigin::PublicLsm {
                        shard_id: lh.shard_id,
                        source_tag: lh.source_tag,
                    },
                    doc_id: lh.doc_id as u64,
                    score: lh.score,
                    category: lh.category,
                    title: lh.title,
                    snippet: lh.snippet,
                    overrides_key: None,
                });
                public_hits += 1;
                if hits.len() >= top_k {
                    break;
                }
            }
        }

        Ok(HybridQueryReport {
            query: query.to_string(),
            private_hits,
            public_hits,
            suppressed_by_tombstone: suppressed,
            hits,
        })
    }
}

fn is_suppressed(hit: &LsmSearchHit, tombstones: &HashSet<String>) -> bool {
    if tombstones.is_empty() {
        return false;
    }
    let hay = format!("{} {}", hit.title, hit.snippet).to_ascii_lowercase();
    tombstones.iter().any(|tk| hay.contains(tk))
}

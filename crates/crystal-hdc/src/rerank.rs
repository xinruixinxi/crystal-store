// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave 2 (`crystal-lsm`) + Wave 3 (`crystal-hdc`) Bridge:
//! - Build `GLOBAL_HDC.chdc` (or `GLOBAL_HDC.chdc.scryp`) over any immutable LSM directory.
//! - Hybrid BM25 + 4096-bit HDC Reciprocal Rank Fusion (RRF) semantic retrieval at 0 MB VRAM.

use crate::encoder::HdcEncoder;
use crate::store::{HdcDocRef, HdcVectorStore};
use crystal_lsm::{CrystalLsmReader, ShardEncryption, load_shard_manifest, read_all_cold_docs};
use crystal_vault::category_matches_prefix;
use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const HDC_PLAIN_FILE: &str = "GLOBAL_HDC.chdc";
pub const HDC_ENC_FILE: &str = "GLOBAL_HDC.chdc.scryp";

#[derive(Debug, Clone)]
pub struct HdcBuildReport {
    pub vectors_indexed: usize,
    pub disk_bytes: u64,
    pub encrypted: bool,
    pub elapsed_secs: f64,
    pub docs_per_sec: f64,
    pub output_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct SemanticHit {
    pub shard_id: u32,
    pub local_idx: u32,
    pub doc_id: u32,
    pub fused_score: f32,
    pub bm25_score: f32,
    pub hdc_similarity: f32,
    pub hamming_distance: u32,
    pub category: String,
    pub title: String,
    pub snippet: String,
}

#[derive(Debug, Clone)]
pub struct SemanticQueryReport {
    pub query: String,
    pub bm25_candidates: usize,
    pub hdc_scanned: usize,
    pub total_ms: f64,
    pub hdc_scan_ms: f64,
    pub hits: Vec<SemanticHit>,
}

/// Resolve the active HDC vector index path inside an LSM directory.
pub fn resolve_hdc_index_path(lsm_dir: &Path) -> Option<PathBuf> {
    let enc = lsm_dir.join(HDC_ENC_FILE);
    if enc.exists() {
        return Some(enc);
    }
    let plain = lsm_dir.join(HDC_PLAIN_FILE);
    if plain.exists() {
        return Some(plain);
    }
    None
}

/// Build a 4096-bit `CRYSHDC1` vector index (`GLOBAL_HDC.chdc[.scryp]`) across all shards in `lsm_dir`.
pub fn build_lsm_hdc_index(
    lsm_dir: impl AsRef<Path>,
    encoder: &HdcEncoder,
    lsm_encryption: Option<&ShardEncryption>,
    hdc_encryption: Option<&ShardEncryption>,
) -> io::Result<HdcBuildReport> {
    let t0 = Instant::now();
    let dir = lsm_dir.as_ref();
    let shards = load_shard_manifest(dir)?;
    let total_docs: usize = shards.iter().map(|s| s.doc_count as usize).sum();

    let mut vectors = Vec::with_capacity(total_docs);
    let mut refs = Vec::with_capacity(total_docs);

    for meta in &shards {
        let seg_dir = dir.join("segments").join(&meta.name);
        let docs = read_all_cold_docs(&seg_dir, lsm_encryption)?;
        for (local_idx, doc) in docs.iter().enumerate() {
            let hv = encoder.encode_document(&doc.category, &doc.title, &doc.body);
            vectors.push(hv);
            refs.push(HdcDocRef {
                shard_id: meta.shard_id,
                local_idx: local_idx as u32,
                doc_id: doc.doc_id,
            });
        }
    }

    let store = HdcVectorStore::from_parts(vectors, refs)?;
    let out_path = if hdc_encryption.is_some() {
        dir.join(HDC_ENC_FILE)
    } else {
        dir.join(HDC_PLAIN_FILE)
    };
    let disk_bytes = store.save_to_path(&out_path, hdc_encryption)?;
    let elapsed_secs = t0.elapsed().as_secs_f64();

    Ok(HdcBuildReport {
        vectors_indexed: store.len(),
        disk_bytes,
        encrypted: hdc_encryption.is_some(),
        elapsed_secs,
        docs_per_sec: store.len() as f64 / elapsed_secs.max(1e-6),
        output_path: out_path,
    })
}

/// Hybrid Wave 2 (BM25 Global Router) + Wave 3 (4096-bit HDC POPCNT) Reciprocal Rank Fusion search.
///
/// Even if exact lexical BM25 misses morphological variants or fuzzy queries, Wave 3 HDC
/// seamlessly surfaces top semantic matches at `0 MB VRAM` and `O(1)` cold zoom.
pub fn hybrid_semantic_search(
    reader: &CrystalLsmReader,
    hdc_store: &HdcVectorStore,
    encoder: &HdcEncoder,
    query: &str,
    source_prefix: Option<&str>,
    category_prefix: Option<&str>,
    top_k: usize,
) -> io::Result<SemanticQueryReport> {
    let t0 = Instant::now();
    let cand_k = (top_k * 4).clamp(16, 128);

    // 1. Wave 2: Routed BM25 lexical recall
    let bm25_rep = reader.search(query, source_prefix, category_prefix, cand_k)?;
    let bm25_candidates = bm25_rep.hits.len();

    // 2. Wave 3: 4096-bit HDC POPCNT scan
    let q_hv = encoder.encode_query(query);
    let hdc_rep = hdc_store.search(&q_hv, cand_k);

    // 3. Fuse via Reciprocal Rank Fusion (RRF, k=40) + normalized HDC similarity bonus
    #[derive(Clone, Copy)]
    struct FusedEntry {
        fused_score: f32,
        bm25_score: f32,
        hdc_sim: f32,
        hamming_dist: u32,
        doc_id: u32,
    }
    const RRF_K: f32 = 40.0;
    let mut fused: HashMap<(u32, u32), FusedEntry> = HashMap::new();

    for (rank, h) in bm25_rep.hits.iter().enumerate() {
        let rrf = 1.0 / (RRF_K + (rank + 1) as f32);
        fused.insert(
            (h.shard_id, h.local_idx),
            FusedEntry {
                fused_score: rrf * 1.15,
                bm25_score: h.score,
                hdc_sim: 0.0,
                hamming_dist: 2048,
                doc_id: h.doc_id,
            },
        );
    }

    for (rank, h) in hdc_rep.hits.iter().enumerate() {
        let rrf = 1.0 / (RRF_K + (rank + 1) as f32);
        let sim_bonus = h.similarity.max(0.0) * 0.08;
        let key = (h.doc_ref.shard_id, h.doc_ref.local_idx);
        fused
            .entry(key)
            .and_modify(|e| {
                e.fused_score += rrf + sim_bonus;
                e.hdc_sim = h.similarity;
                e.hamming_dist = h.hamming_distance;
            })
            .or_insert(FusedEntry {
                fused_score: rrf + sim_bonus,
                bm25_score: 0.0,
                hdc_sim: h.similarity,
                hamming_dist: h.hamming_distance,
                doc_id: h.doc_ref.doc_id,
            });
    }

    let mut ranked: Vec<((u32, u32), FusedEntry)> = fused.into_iter().collect();
    ranked.sort_by(|a, b| b.1.fused_score.total_cmp(&a.1.fused_score));

    let mut hits = Vec::with_capacity(top_k);
    for ((shard_id, local_idx), entry) in ranked {
        if hits.len() >= top_k {
            break;
        }
        if let Ok(doc) = reader.zoom_doc(shard_id, local_idx) {
            if let Some(cat_pre) = category_prefix {
                if !category_matches_prefix(&doc.category, cat_pre) {
                    continue;
                }
            }
            let snippet: String = doc.body.chars().take(180).collect();
            hits.push(SemanticHit {
                shard_id,
                local_idx,
                doc_id: entry.doc_id,
                fused_score: entry.fused_score,
                bm25_score: entry.bm25_score,
                hdc_similarity: entry.hdc_sim,
                hamming_distance: entry.hamming_dist,
                category: doc.category,
                title: doc.title,
                snippet,
            });
        }
    }

    Ok(SemanticQueryReport {
        query: query.to_string(),
        bm25_candidates,
        hdc_scanned: hdc_rep.scanned_vectors,
        total_ms: t0.elapsed().as_secs_f64() * 1000.0,
        hdc_scan_ms: hdc_rep.scan_ms,
        hits,
    })
}

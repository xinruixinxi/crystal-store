// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multimodal Late-Interaction Multi-Vector `MaxSim` Engine (ColPali / ColQwen2 / ColBERT).
//!
//! Compresses each page's or document's patch/token vectors (e.g. `128d` visual/text patches)
//! via FWHT-rotated **1-bit RaBitQ (`16 B/patch` — `32×` smaller than FP32!)** and computes
//! hardware-POPCNT asymmetric `MaxSim(Q, D) = (1 / |Q|) * Σ_i max_j sim(q_i, p_j)`.

use crate::fwht::FwhtRotator;
use crate::rabitq::{Rabitq1Code, RabitqQueryBitPlanes};
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct MultiVecHit {
    pub doc_idx: usize,
    pub doc_id: u64,
    pub maxsim_score: f32,
    pub patch_count: usize,
}

#[derive(Debug, Clone)]
pub struct MultiVecSearchReport {
    pub docs_scanned: usize,
    pub patches_scanned: usize,
    pub latency_ms: f64,
    pub hits: Vec<MultiVecHit>,
}

/// Contiguous 1-bit RaBitQ multi-vector store (`32×` compressed ColPali / ColBERT patches).
#[derive(Debug, Clone)]
pub struct MultiVecIndex {
    pub rotator: FwhtRotator,
    pub doc_ids: Vec<u64>,
    /// Start offset in `patches` for each doc (`doc_offsets.len() == doc_ids.len() + 1`).
    pub doc_offsets: Vec<usize>,
    pub patches: Vec<Rabitq1Code>,
}

impl MultiVecIndex {
    pub fn new(patch_dims: usize, seed: u64) -> Self {
        Self {
            rotator: FwhtRotator::new(patch_dims, seed),
            doc_ids: Vec::new(),
            doc_offsets: vec![0],
            patches: Vec::new(),
        }
    }

    /// Add one multimodal page/document containing `doc_patches` patch/token embeddings.
    pub fn push_document(&mut self, doc_id: u64, doc_patches: &[Vec<f32>]) {
        self.doc_ids.push(doc_id);
        for p in doc_patches {
            self.patches.push(Rabitq1Code::encode(&self.rotator, p));
        }
        self.doc_offsets.push(self.patches.len());
    }

    pub fn doc_count(&self) -> usize {
        self.doc_ids.len()
    }

    pub fn total_patches(&self) -> usize {
        self.patches.len()
    }

    pub fn compressed_bytes(&self) -> usize {
        self.patches.iter().map(Rabitq1Code::byte_size).sum()
    }

    pub fn raw_fp32_bytes(&self) -> usize {
        self.patches.len() * self.rotator.orig_dims * 4
    }

    /// Compute ColPali / ColBERT late-interaction `MaxSim` over all stored multi-vector docs
    /// using 4-bit query bit-plane POPCNT against 1-bit RaBitQ patches (`32×` smaller than FP32).
    pub fn search_maxsim(&self, query_tokens: &[Vec<f32>], top_k: usize) -> MultiVecSearchReport {
        let t0 = Instant::now();
        if query_tokens.is_empty() || self.doc_ids.is_empty() || top_k == 0 {
            return MultiVecSearchReport {
                docs_scanned: 0,
                patches_scanned: 0,
                latency_ms: 0.0,
                hits: Vec::new(),
            };
        }

        let prepared_q: Vec<RabitqQueryBitPlanes> = query_tokens
            .iter()
            .map(|q| RabitqQueryBitPlanes::prepare(&self.rotator, q).0)
            .collect();
        let inv_q = 1.0 / (prepared_q.len() as f32);

        let mut scored: Vec<MultiVecHit> = Vec::with_capacity(self.doc_ids.len());
        for doc_idx in 0..self.doc_ids.len() {
            let start = self.doc_offsets[doc_idx];
            let end = self.doc_offsets[doc_idx + 1];
            let slice = &self.patches[start..end];
            if slice.is_empty() {
                continue;
            }
            let mut sum_max = 0.0f32;
            for qp in &prepared_q {
                let mut best_p = f32::NEG_INFINITY;
                for p in slice {
                    let s = p.estimate_cosine_asymmetric(qp);
                    if s > best_p {
                        best_p = s;
                    }
                }
                sum_max += best_p;
            }
            scored.push(MultiVecHit {
                doc_idx,
                doc_id: self.doc_ids[doc_idx],
                maxsim_score: sum_max * inv_q,
                patch_count: slice.len(),
            });
        }

        scored.sort_by(|a, b| b.maxsim_score.total_cmp(&a.maxsim_score));
        scored.truncate(top_k);

        MultiVecSearchReport {
            docs_scanned: self.doc_ids.len(),
            patches_scanned: self.patches.len(),
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            hits: scored,
        }
    }
}

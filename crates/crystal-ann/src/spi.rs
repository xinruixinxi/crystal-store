// SPDX-License-Identifier: MIT OR Apache-2.0
//! Vector Scoring SPI (`VectorScorer`) + Re-Exports of Foundational `crystal-vault` SPI Traits.
//!
//! All storage/encryption traits (`BlockStorage`, `AeadCipher`, `KeyProvider`, `EnvelopeReader`)
//! live in the foundational `crystal-vault` crate so `crystal-vault`, `crystal-lsm`,
//! `crystal-hdc`, `crystal-ann`, and `crystal-db` share ONE single SPI bedrock with zero duplication.
//!
//! `crystal-ann` adds [`VectorScorer`] — genuinely invoked inside `CrystalAnnIndex`'s Vamana
//! beam search, exact RaBitQ fallback, and FP16 reranking hot paths!

use crate::fp16::dot_f32_f16_bytes;
use crate::rabitq::{Rabitq1Code, Rabitq4Code, RabitqQueryBitPlanes};

pub use crystal_vault::{
    AeadCipher, BlockStorage, CODEC_RANGE_ENTERPRISE_MIN, CODEC_RANGE_OSS_MAX, EnvelopeCrypto,
    EnvelopeReader, KeyProvider, LocalFsStorage, LocalMasterKeyProvider, MemoryBlockStorage,
    PureRustXChaCha20, read_envelope, write_envelope,
};

/// Backwards-compatible alias for [`LocalMasterKeyProvider`].
pub type StaticKeyProvider = LocalMasterKeyProvider;

/// Pluggable ANN vector distance/similarity scorer (`CpuRabitqScorer` in OSS;
/// AVX-512 VPOPCNTDQ / CUDA 1-bit BMMA / Metal SIMD in Enterprise).
///
/// Actively executed by [`crate::CrystalAnnIndex`] during Vamana traversal,
/// exact RaBitQ fallback scans, and FP16 residual reranking.
pub trait VectorScorer: Send + Sync {
    fn scorer_name(&self) -> &'static str;

    /// Score a single 1-bit RaBitQ code against pre-computed 4-bit-plane query.
    fn score_rabitq1(&self, query: &RabitqQueryBitPlanes, code: &Rabitq1Code) -> f32;

    /// Score a single 4-bit RaBitQ code against rotated float query.
    fn score_rabitq4(&self, rot_q: &[f32], q_sum: f32, code: &Rabitq4Code) -> f32;

    /// Score a unit-normalized FP32 query against a packed IEEE-754 FP16 vector slice.
    fn score_fp16_bytes(&self, unit_query: &[f32], fp16_bytes: &[u8]) -> f32 {
        dot_f32_f16_bytes(unit_query, fp16_bytes)
    }

    /// Batch-score 1-bit RaBitQ codes (enterprise GPU/SIMD implementations override this for bulk scans).
    fn score_rabitq1_batch(
        &self,
        query: &RabitqQueryBitPlanes,
        codes: &[Rabitq1Code],
        out_scores: &mut Vec<f32>,
    ) {
        out_scores.clear();
        out_scores.reserve(codes.len());
        for c in codes {
            out_scores.push(self.score_rabitq1(query, c));
        }
    }

    /// Batch-score 4-bit RaBitQ codes.
    fn score_rabitq4_batch(
        &self,
        rot_q: &[f32],
        q_sum: f32,
        codes: &[Rabitq4Code],
        out_scores: &mut Vec<f32>,
    ) {
        out_scores.clear();
        out_scores.reserve(codes.len());
        for c in codes {
            out_scores.push(self.score_rabitq4(rot_q, q_sum, c));
        }
    }
}

/// Default zero-dependency CPU POPCNT asymmetric `1-bit DB × 4-bit Query` & integer `4-bit` RaBitQ scorer.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuRabitqScorer;

impl VectorScorer for CpuRabitqScorer {
    fn scorer_name(&self) -> &'static str {
        "cpu_popcnt_rabitq_4plane"
    }

    #[inline]
    fn score_rabitq1(&self, query: &RabitqQueryBitPlanes, code: &Rabitq1Code) -> f32 {
        code.estimate_cosine_asymmetric(query)
    }

    #[inline]
    fn score_rabitq4(&self, rot_q: &[f32], q_sum: f32, code: &Rabitq4Code) -> f32 {
        code.estimate_cosine_f32(rot_q, q_sum)
    }
}

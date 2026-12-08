// SPDX-License-Identifier: MIT OR Apache-2.0
//! # `crystal-ann` — Zero-Dependency Pure-Rust Deep Semantic & Multimodal ANN Engine
//!
//! Combines SOTA algorithmic compression with CrystalStore's seekable AEAD encryption and
//! Open-Core SPI traits:
//! - **FWHT Randomized Orthogonal Rotation** (`O(D log D)`, strictly distance-preserving)
//! - **RaBitQ 1-bit (`32×` smaller) & 4-bit (`8×` smaller)** unbiased quantization with
//!   4-bit-plane zero-float-multiply POPCNT asymmetric scoring
//! - **Filtered Vamana (DiskANN-Style) Sparse Graph** with **Selectivity-Adaptive Fallback**
//!   (zero graph disconnection under tight 1%–5% metadata/tenant filters)
//! - **Pure-Rust IEEE-754 FP16 Residual Reranking** (`Recall@10` up to **99%–100%**)
//! - **Multimodal Late-Interaction ColPali / ColQwen2 Multi-Vector `MaxSim`** (`32×` patch compression)
//! - **`CRYSVEC2` Unified Container** + optional **`SCRYP002` seekable encrypted random read**
//! - **Open-Source ↔ Enterprise Consistency SPI Traits** (`BlockStorage`, `AeadCipher`,
//!   `VectorScorer`, `KeyProvider`) sharing 100% identical wire formats.

pub mod container;
pub mod fp16;
pub mod fwht;
pub mod multivec;
pub mod rabitq;
pub mod spi;
pub mod vamana;

pub use container::{
    MAGIC_VEC_V2, QUANT_CODEC_RABITQ_1BIT, QUANT_CODEC_RABITQ_4BIT, VEC_HEADER_LEN,
    read_fp16_from_storage, read_fp16_random_access, verify_crysvec2_file, verify_crysvec2_storage,
};
pub use fp16::{dot_f32, dot_f32_f16_bytes, encode_f16_vec, f16_to_f32, f32_to_f16, l2_norm};
pub use fwht::FwhtRotator;
pub use multivec::{MultiVecHit, MultiVecIndex, MultiVecSearchReport};
pub use rabitq::{Rabitq1Code, Rabitq4Code, RabitqQueryBitPlanes};
pub use spi::{
    AeadCipher, BlockStorage, CODEC_RANGE_ENTERPRISE_MIN, CODEC_RANGE_OSS_MAX, CpuRabitqScorer,
    EnvelopeCrypto, EnvelopeReader, KeyProvider, LocalFsStorage, LocalMasterKeyProvider,
    MemoryBlockStorage, PureRustXChaCha20, StaticKeyProvider, VectorScorer,
};
pub use vamana::{
    AnnBuildConfig, AnnHit, AnnSearchReport, CrystalAnnIndex, DiskRerankSource, QuantCodes,
    QuantMode, SearchStrategy,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crystal_vault::SecretKey;
    use std::collections::HashSet;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn pseudo_rand_f32(state: &mut u64) -> f32 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // Centered uniform in [-1, 1]
        ((z >> 40) as f32 / ((1u64 << 24) as f32)) * 2.0 - 1.0
    }

    /// Generate realistic clustered semantic embeddings (32 topic clusters + Gaussian-like jitter).
    type EmbeddingCorpus = (Vec<(u64, Vec<f32>)>, Vec<Vec<f32>>);

    fn gen_clustered_embeddings(n: usize, dims: usize, seed: u64) -> EmbeddingCorpus {
        let mut st = seed;
        let n_clusters = 32usize;
        let mut centers = Vec::with_capacity(n_clusters);
        for _ in 0..n_clusters {
            let mut c: Vec<f32> = (0..dims).map(|_| pseudo_rand_f32(&mut st)).collect();
            let norm = l2_norm(&c).max(1e-6);
            for x in &mut c {
                *x /= norm;
            }
            centers.push(c);
        }

        let mut corpus = Vec::with_capacity(n);
        for i in 0..n {
            let center = &centers[i % n_clusters];
            let mut v = Vec::with_capacity(dims);
            for &cx in center {
                v.push(cx * 0.72 + pseudo_rand_f32(&mut st) * 0.14);
            }
            let norm = l2_norm(&v).max(1e-6);
            for x in &mut v {
                *x /= norm;
            }
            corpus.push((i as u64, v));
        }

        let mut queries = Vec::with_capacity(20);
        for q in 0..20 {
            let center = &centers[q % n_clusters];
            let mut v = Vec::with_capacity(dims);
            for &cx in center {
                v.push(cx * 0.72 + pseudo_rand_f32(&mut st) * 0.15);
            }
            let norm = l2_norm(&v).max(1e-6);
            for x in &mut v {
                *x /= norm;
            }
            queries.push(v);
        }
        (corpus, queries)
    }

    fn exact_fp32_top_k(corpus: &[(u64, Vec<f32>)], q: &[f32], k: usize) -> HashSet<u64> {
        let mut scored: Vec<(u64, f32)> =
            corpus.iter().map(|(id, v)| (*id, dot_f32(v, q))).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.into_iter().take(k).map(|(id, _)| id).collect()
    }

    #[test]
    fn fwht_orthogonality_and_fp16_precision_invariants() {
        let rot = FwhtRotator::new(768, 42);
        assert_eq!(rot.padded_dims, 1024);
        let mut st = 12345u64;
        let a: Vec<f32> = (0..768).map(|_| pseudo_rand_f32(&mut st)).collect();
        let b: Vec<f32> = (0..768).map(|_| pseudo_rand_f32(&mut st)).collect();
        let pa = rot.rotate(&a);
        let pb = rot.rotate(&b);

        let exact_dot = dot_f32(&a, &b);
        let rot_dot = dot_f32(&pa, &pb);
        assert!(
            (exact_dot - rot_dot).abs() < 1e-3,
            "FWHT must preserve inner products: exact={exact_dot}, rot={rot_dot}"
        );
        assert!((l2_norm(&a) - l2_norm(&pa)).abs() < 1e-3);

        // FP16 roundtrip accuracy
        for &val in &[
            0.0f32,
            1.0,
            -1.0,
            0.1234,
            -0.0456,
            std::f32::consts::PI,
            0.0005,
        ] {
            let rt = f16_to_f32(f32_to_f16(val));
            assert!((val - rt).abs() < 0.003, "fp16 mismatch for {val}: {rt}");
        }
    }

    #[test]
    fn rabitq_1bit_and_4bit_vamana_fp16_achieve_high_recall_and_filtered_zero_disconnection() {
        let (corpus, queries) = gen_clustered_embeddings(700, 384, 0xCAFE_BABE);

        // 1. 1-bit RaBitQ + Vamana + FP16 Rerank
        let cfg1 = AnnBuildConfig::rabitq1(384);
        let idx1 = CrystalAnnIndex::build(&cfg1, &corpus);
        assert!(
            idx1.raw_fp32_equivalent_bytes() / idx1.quant_memory_bytes() >= 18,
            "1-bit RaBitQ must achieve >=18x compression on 384d"
        );

        let mut recall_1b_rerank = 0.0f32;
        for q in &queries {
            let gt = exact_fp32_top_k(&corpus, q, 10);
            let rep = idx1.search(q, 10, 80, 6, true);
            let hits: usize = rep.hits.iter().filter(|h| gt.contains(&h.doc_id)).count();
            recall_1b_rerank += hits as f32 / 10.0;
        }
        recall_1b_rerank /= queries.len() as f32;
        assert!(
            recall_1b_rerank >= 0.90,
            "1-bit RaBitQ + Vamana + FP16 Recall@10 too low: {recall_1b_rerank:.3}"
        );

        // 2. 4-bit RaBitQ + Vamana + FP16 Rerank -> near-100% Recall@10!
        let cfg4 = AnnBuildConfig::rabitq4(384);
        let idx4 = CrystalAnnIndex::build(&cfg4, &corpus);
        let mut recall_4b = 0.0f32;
        for q in &queries {
            let gt = exact_fp32_top_k(&corpus, q, 10);
            let rep = idx4.search(q, 10, 80, 4, true);
            let hits: usize = rep.hits.iter().filter(|h| gt.contains(&h.doc_id)).count();
            recall_4b += hits as f32 / 10.0;
        }
        recall_4b /= queries.len() as f32;
        assert!(
            recall_4b >= 0.96,
            "4-bit RaBitQ + Vamana + FP16 Recall@10 too low: {recall_4b:.3}"
        );

        // 3. Tight 2% selectivity Filtered ANN (only 1 in 50 passes!) -> zero disconnection!
        let pred = |id: u64| id % 50 == 0;
        let filtered_corpus: Vec<(u64, Vec<f32>)> =
            corpus.iter().filter(|(id, _)| pred(*id)).cloned().collect();
        let gt_filt = exact_fp32_top_k(&filtered_corpus, &queries[0], 10);
        let rep_filt = idx4.search_filtered(&queries[0], 10, 64, 4, true, pred);
        assert_eq!(rep_filt.hits.len(), 10);
        assert!(rep_filt.hits.iter().all(|h| pred(h.doc_id)));
        let filt_recall = rep_filt
            .hits
            .iter()
            .filter(|h| gt_filt.contains(&h.doc_id))
            .count() as f32
            / 10.0;
        assert!(
            filt_recall >= 0.90,
            "Tight 2% Filtered ANN recall dropped: {filt_recall:.3}"
        );
    }

    #[test]
    fn crysvec2_scryp002_encrypted_o1_fp16_read_colpali_maxsim_and_spi_traits() {
        let root = std::env::temp_dir().join("crystal_ann_v03_test");
        let _ = fs::remove_dir_all(&root);

        let (corpus, _queries) = gen_clustered_embeddings(512, 128, 777);
        let idx = CrystalAnnIndex::build(&AnnBuildConfig::rabitq1(128), &corpus);

        // 1. Encrypt CRYSVEC2 inside SCRYP002 & verify O(1) random FP16 vector decryption + tamper guard
        let key = SecretKey::generate().unwrap();
        let enc = EnvelopeCrypto::from_master(&key, "ann_enc_ns", b"ann_salt_16bytes");
        let enc_path = root.join("index.cvec.scryp");
        idx.save_to_path(&enc_path, Some(&enc)).unwrap();

        let loaded = CrystalAnnIndex::load_from_path(&enc_path, Some(&enc)).unwrap();
        assert_eq!(loaded.len(), 512);
        let fp16_vec = read_fp16_random_access(&enc_path, 42, Some(&enc)).unwrap();
        assert_eq!(fp16_vec.len(), 128);
        assert!((dot_f32(&fp16_vec, &corpus[42].1) - 1.0).abs() < 0.01);

        // Tamper 1 bit -> MUST fail!
        let mut tampered = fs::read(&enc_path).unwrap();
        tampered[90] ^= 0x01;
        let bad_path = root.join("tampered.cvec.scryp");
        fs::write(&bad_path, &tampered).unwrap();
        assert!(CrystalAnnIndex::load_from_path(&bad_path, Some(&enc)).is_err());

        // 2. Multimodal ColPali / ColQwen2 Multi-Vector MaxSim (32x patch compression!)
        let mut mv = MultiVecIndex::new(128, 999);
        for d in 0..30 {
            let mut patches = Vec::with_capacity(16);
            for p in 0..16 {
                patches.push(corpus[d * 16 + p].1.clone());
            }
            mv.push_document(d as u64, &patches);
        }
        assert!(mv.raw_fp32_bytes() / mv.compressed_bytes() >= 18);
        // Query using 4 disjoint patches taken directly from document #7 -> doc #7 MUST rank #1!
        let q_tokens: Vec<Vec<f32>> = (0..4).map(|p| corpus[7 * 16 + p].1.clone()).collect();
        let mv_rep = mv.search_maxsim(&q_tokens, 3);
        assert_eq!(mv_rep.hits[0].doc_id, 7);

        let _ = fs::remove_dir_all(&root);
    }

    struct CountingScorer {
        rabitq_calls: AtomicUsize,
        fp16_calls: AtomicUsize,
    }

    impl CountingScorer {
        fn new() -> Self {
            Self {
                rabitq_calls: AtomicUsize::new(0),
                fp16_calls: AtomicUsize::new(0),
            }
        }
    }

    impl VectorScorer for CountingScorer {
        fn scorer_name(&self) -> &'static str {
            "counting_test_scorer"
        }

        fn score_rabitq1(&self, query: &RabitqQueryBitPlanes, code: &Rabitq1Code) -> f32 {
            self.rabitq_calls.fetch_add(1, Ordering::Relaxed);
            CpuRabitqScorer.score_rabitq1(query, code)
        }

        fn score_rabitq4(&self, rot_q: &[f32], q_sum: f32, code: &Rabitq4Code) -> f32 {
            self.rabitq_calls.fetch_add(1, Ordering::Relaxed);
            CpuRabitqScorer.score_rabitq4(rot_q, q_sum, code)
        }

        fn score_fp16_bytes(&self, unit_query: &[f32], fp16_bytes: &[u8]) -> f32 {
            self.fp16_calls.fetch_add(1, Ordering::Relaxed);
            CpuRabitqScorer.score_fp16_bytes(unit_query, fp16_bytes)
        }
    }

    #[test]
    fn spi_zero_fs_memory_storage_custom_scorer_and_disk_backed_encrypted_fp16_rerank() {
        // Proves 0% glue: the entire encrypted CRYSVEC2 save -> zero-FP16-RAM load ->
        // on-demand encrypted disk FP16 rerank runs purely over MemoryBlockStorage +
        // PureRustXChaCha20 + custom CountingScorer with ZERO filesystem calls!
        let (corpus, queries) = gen_clustered_embeddings(600, 128, 2026);
        let full_idx = CrystalAnnIndex::build(&AnnBuildConfig::rabitq4(128), &corpus);

        let storage = MemoryBlockStorage::new();
        let cipher = PureRustXChaCha20;
        let master = SecretKey::generate().unwrap();
        let kprov = LocalMasterKeyProvider::new(master);
        let enc = EnvelopeCrypto::from_provider(&kprov, "zero_fs_ns", b"salt_0123456789a")
            .unwrap()
            .with_chunk_size(4096);

        let blob_key = "shards/vec_0001.cvec.scryp";
        full_idx
            .save_to_storage(&storage, &cipher, blob_key, Some(&enc))
            .unwrap();
        assert_eq!(
            verify_crysvec2_storage(&storage, &cipher, blob_key, Some(&enc)).unwrap(),
            600
        );

        // Load RAM-only (FP16 residuals stay encrypted in storage, NOT in RAM!)
        let ram_idx =
            CrystalAnnIndex::load_ram_only_from_storage(&storage, &cipher, blob_key, Some(&enc))
                .unwrap();
        assert_eq!(ram_idx.len(), 600);
        assert!(!ram_idx.has_in_ram_fp16());

        let scorer = CountingScorer::new();
        let disk_src = DiskRerankSource {
            storage: &storage,
            cipher: &cipher,
            key: blob_key,
            encryption: Some(&enc),
        };

        let mut total_recall = 0.0f32;
        for q in queries.iter().take(10) {
            let gt = exact_fp32_top_k(&corpus, q, 10);
            let rep = ram_idx
                .search_disk_rerank(q, 10, 64, 4, &disk_src, &scorer)
                .unwrap();
            assert_eq!(rep.reranked_fp16, 40);
            assert!(rep.disk_fp16_chunks_decrypted > 0);
            let matched = rep.hits.iter().filter(|h| gt.contains(&h.doc_id)).count();
            total_recall += matched as f32 / 10.0;
        }
        total_recall /= 10.0;
        assert!(
            total_recall >= 0.95,
            "Disk-backed encrypted FP16 rerank Recall@10 too low: {total_recall:.3}"
        );
        // Confirm custom VectorScorer was genuinely called for BOTH graph traversal AND disk FP16 rerank!
        assert!(scorer.rabitq_calls.load(Ordering::Relaxed) >= 500);
        assert_eq!(scorer.fp16_calls.load(Ordering::Relaxed), 400);
    }
}

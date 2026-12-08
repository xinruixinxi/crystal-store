// SPDX-License-Identifier: MIT OR Apache-2.0
//! # `crystal-hdc` — Wave 3: Zero-Dependency, 0 MB VRAM 4096-Bit Binary HDC Semantic Engine
//!
//! Pure-Rust Hyperdimensional Computing (HDC) semantic projection & Hamming ANN layer
//! designed to complement Wave 1 (`crystal-vault`) and Wave 2 (`crystal-lsm`):
//!
//! - **`512 bytes/doc`** (`4096-bit` cache-line-aligned `[u64; 64]`, `12×` smaller than 1536d FP32)
//! - **`0 MB VRAM`** & **zero external neural model weights / zero external crates**
//! - **Multi-scale semantic projection**: whole tokens + cyclic-permuted phrase bigrams +
//!   character 3/4-gram & CJK subword superposition (bridges morphology, typos, and bilingual phrasing)
//! - **`CRYSHDC1` disk format** with CRC32C bit-rot footer, **`O(1)` random vector read**, and
//!   optional **`SCRYP002` seekable XChaCha20-Poly1305 encryption**
//! - **Hybrid BM25 + HDC RRF reranker** seamlessly fusing Wave 2 lexical recall with Wave 3 semantics.

pub mod encoder;
pub mod rerank;
pub mod store;
pub mod vector;

pub use encoder::HdcEncoder;
pub use rerank::{
    HDC_ENC_FILE, HDC_PLAIN_FILE, HdcBuildReport, SemanticHit, SemanticQueryReport,
    build_lsm_hdc_index, hybrid_semantic_search, resolve_hdc_index_path,
};
pub use store::{
    HDC_HEADER_LEN, HDC_META_ROW_LEN, HdcDocRef, HdcHit, HdcSearchReport, HdcVectorStore,
    MAGIC_HDC_V1, read_vector_from_storage, read_vector_random_access, verify_hdc_file,
};
pub use vector::{BundleAccumulator, HDC_BITS, HDC_BYTES, HDC_WORDS, HyperVector};

#[cfg(test)]
mod tests {
    use super::*;
    use crystal_lsm::{
        CrystalLsmReader, LsmDocInput, LsmShardWriter, ShardEncryption, build_global_bloom,
        build_global_term_router,
    };
    use crystal_vault::SecretKey;
    use std::fs;

    #[test]
    fn algebraic_hdc_orthogonality_binding_and_permutation_invariants() {
        let a = HyperVector::from_symbol(1, b"xchacha20");
        let b = HyperVector::from_symbol(1, b"poly1305");
        let c = HyperVector::from_symbol(1, b"hkdf_sha256");

        // 1. Balanced popcount near 2048/4096
        assert!((1900..=2196).contains(&a.popcount()));
        // 2. Quasi-orthogonality of independent symbols
        assert!(a.similarity(&b).abs() < 0.12);
        assert!(a.similarity(&c).abs() < 0.12);
        // 3. Exact self-inverse XOR binding: (a XOR b) XOR b == a
        let bound = a.bind(&b);
        assert_eq!(bound.bind(&b), a);
        assert!(bound.similarity(&a).abs() < 0.12);
        // 4. Cyclic bit permutation preserves Hamming distance & breaks symmetry
        let pa = a.permute(1);
        let pb = b.permute(1);
        assert_eq!(a.hamming_distance(&b), pa.hamming_distance(&pb));
        assert!(a.similarity(&pa).abs() < 0.12);

        // 5. Order sensitivity via permutation binding
        let order1 = a.bind(&b.permute(1));
        let order2 = b.bind(&a.permute(1));
        assert!(order1.similarity(&order2).abs() < 0.12);

        // 6. Serialization roundtrip
        let raw = a.to_le_bytes();
        assert_eq!(HyperVector::from_le_bytes(&raw), a);
    }

    #[test]
    fn subword_bilingual_hdc_bridges_morphology_and_fuzzy_cjk_without_exact_bm25_match() {
        let enc = HdcEncoder::new();

        // Notice: query words ("encrypting cryptography") do NOT literally match ("encrypted cryptographic")!
        let d_crypto = enc.encode_document(
            "code/rust/crypto",
            "Authenticated Encrypted Storage",
            "Uses cryptographic XChaCha20-Poly1305 chunks with tamper verification.",
        );
        let d_cooking = enc.encode_document(
            "life/recipes",
            "Homemade Pasta Carbonara",
            "Boil spaghetti, whisk egg yolks with pecorino cheese and black pepper.",
        );
        let d_cjk_sec = enc.encode_document(
            "docs/security",
            "二进制数据加密存储与瞬时销毁",
            "支持分块认证加密、防篡改校验与密钥盐值秒级销毁。",
        );

        let q_morph = enc.encode_query("encrypting cryptography");
        let sim_crypto = q_morph.similarity(&d_crypto);
        let sim_cooking = q_morph.similarity(&d_cooking);
        assert!(
            sim_crypto > 0.18 && sim_crypto > sim_cooking + 0.15,
            "morphological HDC match should strongly beat unrelated doc: crypto={sim_crypto:.3} vs cooking={sim_cooking:.3}"
        );

        let q_cjk = enc.encode_query("数据加密 密钥销毁");
        let sim_cjk = q_cjk.similarity(&d_cjk_sec);
        let sim_cjk_cook = q_cjk.similarity(&d_cooking);
        assert!(
            sim_cjk > 0.15 && sim_cjk > sim_cjk_cook + 0.12,
            "bilingual CJK HDC match failed: cjk={sim_cjk:.3} vs cooking={sim_cjk_cook:.3}"
        );
    }

    #[test]
    fn cryshdc1_plain_and_scryp002_encrypted_o1_random_read_and_hybrid_rerank() {
        let root = std::env::temp_dir().join("crystal_hdc_wave3_e2e_test");
        let _ = fs::remove_dir_all(&root);
        let lsm_dir = root.join("lsm");

        let key = SecretKey::generate().unwrap();
        let enc_cfg = ShardEncryption::from_master(&key, "hdc_test_ns", b"hdc_salt_16bytes");

        // 1. Build an encrypted Wave 2 LSM corpus
        let mut w =
            LsmShardWriter::open_with_options(&lsm_dir, "demo", 32, Some(enc_cfg.clone())).unwrap();
        w.push_doc(LsmDocInput::new(
            "code/rust/crypto",
            "Authenticated Encrypted Vault",
            "Cryptographic chunk container with seekable nonce derivation and zero plaintext.",
        ))
        .unwrap();
        w.push_doc(LsmDocInput::new(
            "code/rust/lsm",
            "Three-Tier Immutable Shards",
            "Grouped 64KB block compression with 788-byte RAM term routing.",
        ))
        .unwrap();
        w.push_doc(LsmDocInput::new(
            "life/garden",
            "Spring Tomato Planting",
            "Water seedlings evenly in warm sunlight and rich compost soil.",
        ))
        .unwrap();
        w.finish().unwrap();
        build_global_bloom(&lsm_dir).unwrap();
        build_global_term_router(&lsm_dir).unwrap();

        // 2. Build Wave 3 SCRYP002-encrypted GLOBAL_HDC.chdc.scryp
        let encoder = HdcEncoder::new();
        let build_rep =
            build_lsm_hdc_index(&lsm_dir, &encoder, Some(&enc_cfg), Some(&enc_cfg)).unwrap();
        assert_eq!(build_rep.vectors_indexed, 3);
        assert!(build_rep.encrypted);
        assert_eq!(
            verify_hdc_file(&build_rep.output_path, Some(&enc_cfg)).unwrap(),
            3
        );

        // 3. O(1) random single-vector read directly from SCRYP002 encrypted .chdc.scryp!
        let (hv1, ref1) =
            read_vector_random_access(&build_rep.output_path, 1, Some(&enc_cfg)).unwrap();
        assert_eq!(ref1.local_idx, 1);
        assert!(hv1.popcount() > 1500);

        // 4. Tamper defense on encrypted HDC container (1-bit flip MUST fail!)
        let mut raw_enc = fs::read(&build_rep.output_path).unwrap();
        raw_enc[80] ^= 0x01;
        let tampered_path = root.join("tampered.chdc.scryp");
        fs::write(&tampered_path, &raw_enc).unwrap();
        assert!(verify_hdc_file(&tampered_path, Some(&enc_cfg)).is_err());

        // 5. Hybrid BM25 + HDC semantic search: query uses morphological words NOT literally in doc 0!
        let reader =
            CrystalLsmReader::open_with_encryption(&lsm_dir, Some(enc_cfg.clone())).unwrap();
        let hdc_store =
            HdcVectorStore::load_from_path(&build_rep.output_path, Some(&enc_cfg)).unwrap();
        let rep = hybrid_semantic_search(
            &reader,
            &hdc_store,
            &encoder,
            "encrypting cryptography",
            None,
            None,
            3,
        )
        .unwrap();
        assert!(!rep.hits.is_empty());
        assert_eq!(
            rep.hits[0].title, "Authenticated Encrypted Vault",
            "Wave 3 HDC must rescue morphological query when BM25 has 0 exact hits!"
        );
        assert_eq!(rep.bm25_candidates, 0);
        assert!(rep.hits[0].hdc_similarity > 0.15);

        let _ = fs::remove_dir_all(&root);
    }
}

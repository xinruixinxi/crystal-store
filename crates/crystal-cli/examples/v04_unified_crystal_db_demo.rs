// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-End `v0.4.0` Unified `CrystalDb` + True SPI Dogfooding + Zero-FP16-RAM Disk Rerank Demo.
//!
//! Run with:
//!   cargo run --release --example v04_unified_crystal_db_demo

use crystal_ann::{
    AnnBuildConfig, CpuRabitqScorer, CrystalAnnIndex, DiskRerankSource, EnvelopeCrypto,
    MemoryBlockStorage, PureRustXChaCha20, QuantMode, Rabitq1Code, Rabitq4Code,
    RabitqQueryBitPlanes, VectorScorer, l2_norm,
};
use crystal_db::{CrystalDb, CrystalDbConfig, HitChannel, UnifiedQuery, write_jsonl_embeddings};
use crystal_lsm::LsmDocInput;
use crystal_vault::{NewRecord, SecretKey};
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

struct AuditedScorer {
    coarse_calls: AtomicUsize,
    fp16_calls: AtomicUsize,
}

impl VectorScorer for AuditedScorer {
    fn scorer_name(&self) -> &'static str {
        "audited_enterprise_spi_scorer"
    }

    fn score_rabitq1(&self, query: &RabitqQueryBitPlanes, code: &Rabitq1Code) -> f32 {
        self.coarse_calls.fetch_add(1, Ordering::Relaxed);
        CpuRabitqScorer.score_rabitq1(query, code)
    }

    fn score_rabitq4(&self, rot_q: &[f32], q_sum: f32, code: &Rabitq4Code) -> f32 {
        self.coarse_calls.fetch_add(1, Ordering::Relaxed);
        CpuRabitqScorer.score_rabitq4(rot_q, q_sum, code)
    }

    fn score_fp16_bytes(&self, unit_query: &[f32], fp16_bytes: &[u8]) -> f32 {
        self.fp16_calls.fetch_add(1, Ordering::Relaxed);
        CpuRabitqScorer.score_fp16_bytes(unit_query, fp16_bytes)
    }
}

fn make_unit_vec(dims: usize, seed: u64) -> Vec<f32> {
    let mut st = seed;
    let mut v = Vec::with_capacity(dims);
    for _ in 0..dims {
        st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        v.push(((z >> 40) as f32 / ((1u64 << 24) as f32)) * 2.0 - 1.0);
    }
    let n = l2_norm(&v).max(1e-6);
    for x in &mut v {
        *x /= n;
    }
    v
}

fn main() {
    println!("========================================================================");
    println!("  CrystalStore v0.4.0 — Unified CrystalDb & Real SPI Dogfooding Demo");
    println!("========================================================================");

    // ------------------------------------------------------------------------
    // Part 1: ZERO-Filesystem SPI Proof (MemoryBlockStorage + AuditedScorer + SCRYP002 Disk Rerank)
    // ------------------------------------------------------------------------
    let mem = MemoryBlockStorage::new();
    let cipher = PureRustXChaCha20;
    let key = SecretKey::generate().unwrap();
    let enc = EnvelopeCrypto::from_master(&key, "zero_fs_demo", b"salt_demo_16byte")
        .with_chunk_size(4096);

    let vecs: Vec<(u64, Vec<f32>)> = (1..=400u64)
        .map(|id| (id, make_unit_vec(256, 7000 + id * 19)))
        .collect();
    let idx = CrystalAnnIndex::build(&AnnBuildConfig::rabitq4(256), &vecs);
    idx.save_to_storage(&mem, &cipher, "tenant/vecs.cvec.scryp", Some(&enc))
        .unwrap();

    let ram_idx = CrystalAnnIndex::load_ram_only_from_storage(
        &mem,
        &cipher,
        "tenant/vecs.cvec.scryp",
        Some(&enc),
    )
    .unwrap();
    assert!(!ram_idx.has_in_ram_fp16());

    let scorer = AuditedScorer {
        coarse_calls: AtomicUsize::new(0),
        fp16_calls: AtomicUsize::new(0),
    };
    let src = DiskRerankSource {
        storage: &mem,
        cipher: &cipher,
        key: "tenant/vecs.cvec.scryp",
        encryption: Some(&enc),
    };
    let rep = ram_idx
        .search_disk_rerank(&vecs[123].1, 5, 64, 4, &src, &scorer)
        .unwrap();
    assert_eq!(rep.hits[0].doc_id, 124);
    println!(
        "[1] Zero-FS SPI Proof    : top1=doc#{} (cos={:.5}) | 0-FP16-RAM={} | coarse_calls={} | fp16_rerank_calls={} | AEAD chunks decrypted={}",
        rep.hits[0].doc_id,
        rep.hits[0].score,
        !ram_idx.has_in_ram_fp16(),
        scorer.coarse_calls.load(Ordering::Relaxed),
        scorer.fp16_calls.load(Ordering::Relaxed),
        rep.disk_fp16_chunks_decrypted
    );

    // ------------------------------------------------------------------------
    // Part 2: Unified CrystalDb (Vault + LSM + HDC + Disk-Backed Encrypted ANN)
    // ------------------------------------------------------------------------
    let root = std::env::temp_dir().join("crystal_v04_unified_demo");
    let _ = fs::remove_dir_all(&root);

    let cfg = CrystalDbConfig::new("acme_prod")
        .with_encryption(enc)
        .with_ram_only_ann(true);
    let mut db = CrystalDb::open(&root, cfg).unwrap();

    let docs = vec![
        LsmDocInput::new(
            "infra/rpc",
            "Legacy Gateway Timeout Policy",
            "Legacy gateway timeout defaults to 30 seconds across internal clusters.",
        ),
        LsmDocInput::new(
            "security/scryp",
            "Seekable XChaCha20-Poly1305 Envelope",
            "Chunked AEAD storage decrypts only target 64 KiB chunks in O(1) random I/O.",
        ),
        LsmDocInput::new(
            "ai/ann",
            "Disk-Backed RaBitQ and Filtered Vamana",
            "Zero-FP16-RAM RaBitQ codes paired with encrypted on-disk FP16 residual reranking.",
        ),
        LsmDocInput::new(
            "life/food",
            "Fresh Basil Pasta",
            "Simmer ripe tomatoes with garlic and olive oil.",
        ),
    ];
    let ing = db.ingest_lsm_docs("kb", &docs, 16).unwrap();
    let hdc = db.rebuild_hdc().unwrap();

    // Import real embeddings from standard JSONL (as produced by Ollama / OpenAI / BGE-M3)
    let jsonl = root.join("external_embeddings.jsonl");
    let doc_vecs: Vec<(u64, Vec<f32>)> = (1..=4u64)
        .map(|id| (id, make_unit_vec(128, 9000 + id * 53)))
        .collect();
    write_jsonl_embeddings(&jsonl, &doc_vecs).unwrap();
    let ann = db
        .attach_embeddings_from_file(&jsonl, QuantMode::Rabitq4)
        .unwrap();

    // Private Encrypted Vault Override masking stale public doc #1 across ALL 4 channels!
    db.upsert_private(
        NewRecord::new(
            "infra/rpc",
            "2026 Gateway Timeout Policy (Private Override)",
            "Production gateway timeout tightened to 5 seconds with circuit breaker.",
        )
        .with_override("doc:1"),
    )
    .unwrap();

    let q = UnifiedQuery::hybrid("RaBitQ encrypted FP16 reranking", doc_vecs[2].1.clone(), 5);
    let qrep = db.query(&q).unwrap();
    println!(
        "[2] Unified 4-Way RRF    : ingested={} | hdc={} | ann={} (zero_FP16_RAM={}) | query={:.2}ms | disk_fp16_chunks={}",
        ing.docs_ingested,
        hdc.vectors_indexed,
        ann.vector_count,
        ann.ram_only_fp16,
        qrep.query_ms,
        qrep.ann_disk_fp16_chunks_decrypted
    );
    for (i, h) in qrep.hits.iter().take(3).enumerate() {
        let ch: Vec<&str> = h
            .channels
            .iter()
            .map(|c| match c {
                HitChannel::PrivateVault => "VAULT",
                HitChannel::LsmBm25 => "BM25",
                HitChannel::HdcSemantic => "HDC",
                HitChannel::DenseAnn => "ANN",
            })
            .collect();
        println!(
            "      #{} [{}] doc={} rrf={:.4} — {}",
            i + 1,
            ch.join("+"),
            h.doc_id,
            h.rrf_score,
            h.title
        );
    }

    let q_ov = UnifiedQuery::hybrid("gateway timeout policy", doc_vecs[0].1.clone(), 3);
    let rep_ov = db.query(&q_ov).unwrap();
    assert!(rep_ov.hits[0].is_private);
    assert!(rep_ov.hits.iter().all(|h| h.is_private || h.doc_id != 1));
    println!(
        "[3] Tombstone Override   : top1=[VAULT] \"{}\" (stale public doc#1 suppressed across BM25+HDC+ANN!)",
        rep_ov.hits[0].title
    );

    let vrep = db.verify_all().unwrap();
    println!(
        "[4] Unified VerifyAll    : vault_chunks={} | lsm_shards={} | hdc_vecs={} | ann_vecs={} -> ALL PASS!",
        vrep.vault_chunks_verified,
        vrep.lsm_shards_verified,
        vrep.hdc_vectors_verified,
        vrep.ann_vectors_verified
    );
    println!("========================================================================");

    let _ = fs::remove_dir_all(&root);
}

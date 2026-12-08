// SPDX-License-Identifier: MIT OR Apache-2.0
//! # `crystal-db` — Unified Zero-Dependency CrystalStore Database Engine
//!
//! Single cohesive top-level facade uniting all four CrystalStore engines over ONE root
//! directory and ONE pluggable SPI stack (`BlockStorage` + `AeadCipher` + `VectorScorer`):
//!
//! 1. **Private Encrypted CRUD & Tombstone Layer (`crystal-vault`)**: `SCRYP002` XChaCha20-Poly1305
//!    tenant overrides & soft/hard deletes that transparently mask stale public docs across ALL channels.
//! 2. **Immutable 3-Tier LSM Shards (`crystal-lsm`)**: 64 KiB grouped-block compression + 788-byte
//!    Zero-RAM Global Term Router + optional `SCRYP002` cold encryption.
//! 3. **Zero-VRAM 4096-Bit Binary HDC (`crystal-hdc`)**: morphology & bilingual fuzzy semantic recall
//!    requiring `0 MB VRAM` and zero neural model weights.
//! 4. **Disk-Backed Encrypted RaBitQ + Filtered Vamana ANN (`crystal-ann`)**: RAM holds ONLY compact
//!    `1-bit` (`30.1×`) or `4-bit` (`7.8×`) quantized codes + graph; FP16 residuals remain encrypted on
//!    disk in `CRYSVEC2`/`SCRYP002` and are fetched `O(1)` on demand during Top-K reranking!
//!
//! ## Single-Directory Layout
//! ```text
//! <root>/
//! ├── vault/                    # Encrypted private overrides & tombstones (`SCRYP002`)
//! ├── lsm/                      # Immutable 3-tier LSM shards + 788B router + `GLOBAL_HDC.chdc[.scryp]`
//! └── ann/                      # `vectors.cvec` or `vectors.cvec.scryp` (`CRYSVEC2`)
//! ```

pub mod vectors;

use crystal_ann::{
    AnnBuildConfig, CpuRabitqScorer, CrystalAnnIndex, DiskRerankSource, QuantMode, SearchStrategy,
    VectorScorer, verify_crysvec2_storage,
};
use crystal_hdc::{
    HDC_ENC_FILE, HDC_PLAIN_FILE, HdcBuildReport, HdcEncoder, HdcVectorStore, build_lsm_hdc_index,
    verify_hdc_file,
};
use crystal_lsm::{
    CrystalLsmReader, LsmDocInput, LsmShardWriter, LsmStoreStats, build_global_bloom,
    build_global_term_router,
};
use crystal_vault::{
    AeadCipher, BlockStorage, CrystalVault, EnvelopeCrypto, LocalFsStorage, NewRecord,
    PureRustXChaCha20, QueryFilter, VaultError, VaultStats, category_matches_prefix,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub use vectors::{
    VectorBatch, load_vectors_auto, parse_query_vector, read_fvecs, read_jsonl_embeddings,
    write_fvecs, write_jsonl_embeddings,
};

pub const ANN_PLAIN_KEY: &str = "ann/vectors.cvec";
pub const ANN_ENC_KEY: &str = "ann/vectors.cvec.scryp";

/// Configuration for opening a unified [`CrystalDb`].
#[derive(Clone)]
pub struct CrystalDbConfig {
    pub namespace: String,
    /// Optional `SCRYP002` encryption shared across LSM cold shards, HDC vectors, and ANN `CRYSVEC2`.
    pub encryption: Option<EnvelopeCrypto>,
    /// Keep ANN FP16 residuals strictly on disk (plain or `SCRYP002`-encrypted) and fetch `O(1)` on demand.
    pub ram_only_ann: bool,
}

impl Default for CrystalDbConfig {
    fn default() -> Self {
        Self {
            namespace: "default".to_string(),
            encryption: None,
            ram_only_ann: true,
        }
    }
}

impl CrystalDbConfig {
    pub fn new(namespace: impl Into<String>) -> Self {
        Self {
            namespace: namespace.into(),
            ..Default::default()
        }
    }

    pub fn with_encryption(mut self, enc: EnvelopeCrypto) -> Self {
        self.encryption = Some(enc);
        self
    }

    pub fn with_ram_only_ann(mut self, ram_only: bool) -> Self {
        self.ram_only_ann = ram_only;
        self
    }
}

/// Which retrieval channel(s) surfaced a hit in [`UnifiedQueryReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HitChannel {
    PrivateVault,
    LsmBm25,
    HdcSemantic,
    DenseAnn,
}

/// Unified multi-modal / multi-channel query request.
#[derive(Debug, Clone)]
pub struct UnifiedQuery {
    pub text: Option<String>,
    pub embedding: Option<Vec<f32>>,
    pub category_prefix: Option<String>,
    pub top_k: usize,
    pub ef_search: usize,
    pub oversample: usize,
    pub rrf_k: f32,
}

impl UnifiedQuery {
    pub fn text(q: impl Into<String>, top_k: usize) -> Self {
        Self {
            text: Some(q.into()),
            embedding: None,
            category_prefix: None,
            top_k,
            ef_search: 64,
            oversample: 4,
            rrf_k: 60.0,
        }
    }

    pub fn hybrid(q: impl Into<String>, embedding: Vec<f32>, top_k: usize) -> Self {
        Self {
            text: Some(q.into()),
            embedding: Some(embedding),
            category_prefix: None,
            top_k,
            ef_search: 64,
            oversample: 4,
            rrf_k: 60.0,
        }
    }

    pub fn vector_only(embedding: Vec<f32>, top_k: usize) -> Self {
        Self {
            text: None,
            embedding: Some(embedding),
            category_prefix: None,
            top_k,
            ef_search: 64,
            oversample: 4,
            rrf_k: 60.0,
        }
    }

    pub fn with_category(mut self, prefix: impl Into<String>) -> Self {
        self.category_prefix = Some(prefix.into());
        self
    }
}

/// Single fused result from [`CrystalDb::query`].
#[derive(Debug, Clone)]
pub struct UnifiedHit {
    pub is_private: bool,
    pub doc_id: u64,
    pub shard_id: Option<u32>,
    pub local_idx: Option<u32>,
    pub rrf_score: f32,
    pub channels: Vec<HitChannel>,
    pub category: String,
    pub title: String,
    pub snippet: String,
    pub ann_cosine: Option<f32>,
}

/// Diagnostic + hit report from [`CrystalDb::query`].
#[derive(Debug, Clone)]
pub struct UnifiedQueryReport {
    pub query_ms: f64,
    pub private_hits: usize,
    pub bm25_hits: usize,
    pub hdc_hits: usize,
    pub ann_hits: usize,
    pub suppressed_by_tombstone: usize,
    pub ann_strategy: Option<SearchStrategy>,
    pub ann_disk_fp16_chunks_decrypted: u64,
    pub hits: Vec<UnifiedHit>,
}

/// Summary after bulk LSM ingest.
#[derive(Debug, Clone)]
pub struct LsmIngestReport {
    pub docs_ingested: usize,
    pub duplicates_skipped: usize,
    pub shards_flushed: usize,
    pub router_unique_terms: u64,
}

/// Summary after attaching dense embeddings into `CRYSVEC2`.
#[derive(Debug, Clone)]
pub struct AnnAttachReport {
    pub vector_count: usize,
    pub dims: usize,
    pub mode: QuantMode,
    pub disk_bytes: u64,
    pub quant_ram_bytes: usize,
    pub encrypted: bool,
    pub ram_only_fp16: bool,
}

/// Unified database statistics across all 4 engines.
#[derive(Debug, Clone)]
pub struct UnifiedDbStats {
    pub root_dir: PathBuf,
    pub namespace: String,
    pub encrypted_envelope: bool,
    pub vault: VaultStats,
    pub lsm: LsmStoreStats,
    pub hdc_vectors: usize,
    pub ann_vectors: usize,
    pub ann_dims: usize,
    pub ann_quant_ram_bytes: usize,
    pub ann_fp16_in_ram: bool,
}

/// Unified cryptographic + CRC32C verification report across all 4 engines.
#[derive(Debug, Clone)]
pub struct UnifiedVerifyReport {
    pub vault_chunks_verified: u64,
    pub lsm_shards_verified: usize,
    pub hdc_vectors_verified: usize,
    pub ann_vectors_verified: usize,
}

/// Unified CrystalStore Database Engine (`Vault` + `LSM` + `HDC` + `Disk-Backed Encrypted ANN`).
pub struct CrystalDb {
    root_dir: PathBuf,
    cfg: CrystalDbConfig,
    storage: Box<dyn BlockStorage>,
    cipher: Box<dyn AeadCipher>,
    scorer: Box<dyn VectorScorer>,
    vault: CrystalVault,
    lsm: Option<CrystalLsmReader>,
    hdc: Option<HdcVectorStore>,
    ann: Option<CrystalAnnIndex>,
    ann_key: Option<String>,
    /// Fast map `doc_id -> (shard_id, local_idx)` built from HDC / shard manifests for O(1) ANN snippet hydration.
    doc_coords: HashMap<u64, (u32, u32)>,
}

impl CrystalDb {
    /// Open or initialize a unified CrystalStore database under `root_dir` with pure-Rust default SPIs.
    pub fn open(root_dir: impl AsRef<Path>, cfg: CrystalDbConfig) -> Result<Self, VaultError> {
        let root = root_dir.as_ref().to_path_buf();
        fs::create_dir_all(root.join("vault"))?;
        fs::create_dir_all(root.join("lsm"))?;
        fs::create_dir_all(root.join("ann"))?;

        let storage: Box<dyn BlockStorage> = Box::new(LocalFsStorage::new(&root));
        let cipher: Box<dyn AeadCipher> = Box::new(PureRustXChaCha20);
        let scorer: Box<dyn VectorScorer> = Box::new(CpuRabitqScorer);

        Self::open_with_spi(root, cfg, storage, cipher, scorer)
    }

    /// Open a unified [`CrystalDb`] with custom pluggable SPI backends (`BlockStorage`, `AeadCipher`, `VectorScorer`).
    pub fn open_with_spi(
        root_dir: impl AsRef<Path>,
        cfg: CrystalDbConfig,
        storage: Box<dyn BlockStorage>,
        cipher: Box<dyn AeadCipher>,
        scorer: Box<dyn VectorScorer>,
    ) -> Result<Self, VaultError> {
        let root = root_dir.as_ref().to_path_buf();
        fs::create_dir_all(root.join("vault"))?;
        fs::create_dir_all(root.join("lsm"))?;
        fs::create_dir_all(root.join("ann"))?;

        let vault = CrystalVault::open(root.join("vault"), &cfg.namespace)?;
        let mut db = Self {
            root_dir: root,
            cfg,
            storage,
            cipher,
            scorer,
            vault,
            lsm: None,
            hdc: None,
            ann: None,
            ann_key: None,
            doc_coords: HashMap::new(),
        };
        db.reload_indexes()?;
        Ok(db)
    }

    /// Reload LSM reader, HDC store, and RAM-only/full ANN index from storage.
    pub fn reload_indexes(&mut self) -> io::Result<()> {
        let lsm_dir = self.lsm_dir();
        if lsm_dir.join("SHARD_MANIFEST.cman").exists() {
            self.lsm = Some(CrystalLsmReader::open_with_encryption(
                &lsm_dir,
                self.cfg.encryption.clone(),
            )?);
        } else {
            self.lsm = None;
        }

        // Load HDC if present
        self.hdc = None;
        self.doc_coords.clear();
        for fname in [HDC_ENC_FILE, HDC_PLAIN_FILE] {
            let p = lsm_dir.join(fname);
            if p.exists() {
                let store = HdcVectorStore::load_from_path(&p, self.cfg.encryption.as_ref())?;
                for r in store.doc_refs() {
                    self.doc_coords
                        .insert(r.doc_id as u64, (r.shard_id, r.local_idx));
                }
                self.hdc = Some(store);
                break;
            }
        }

        // Load ANN via pluggable BlockStorage + AeadCipher SPI (RAM-only by default -> zero FP16 in RAM!)
        self.ann = None;
        self.ann_key = None;
        for key in [ANN_ENC_KEY, ANN_PLAIN_KEY] {
            if self.storage.exists(key) {
                let idx = if self.cfg.ram_only_ann {
                    CrystalAnnIndex::load_ram_only_from_storage(
                        self.storage.as_ref(),
                        self.cipher.as_ref(),
                        key,
                        self.cfg.encryption.as_ref(),
                    )?
                } else {
                    CrystalAnnIndex::load_from_storage(
                        self.storage.as_ref(),
                        self.cipher.as_ref(),
                        key,
                        self.cfg.encryption.as_ref(),
                    )?
                };
                self.ann = Some(idx);
                self.ann_key = Some(key.to_string());
                break;
            }
        }

        Ok(())
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn lsm_dir(&self) -> PathBuf {
        self.root_dir.join("lsm")
    }

    pub fn vault(&self) -> &CrystalVault {
        &self.vault
    }

    pub fn vault_mut(&mut self) -> &mut CrystalVault {
        &mut self.vault
    }

    pub fn lsm(&self) -> Option<&CrystalLsmReader> {
        self.lsm.as_ref()
    }

    pub fn ann(&self) -> Option<&CrystalAnnIndex> {
        self.ann.as_ref()
    }

    /// Insert a private encrypted record (optionally overriding a public doc via `rec.with_override(...)`).
    pub fn upsert_private(&mut self, rec: NewRecord) -> Result<u64, VaultError> {
        let saved = self.vault.insert(rec)?;
        Ok(saved.doc_id)
    }

    /// Ingest a batch of public/shared documents into 3-tier LSM shards and rebuild the 788B Global Term Router.
    pub fn ingest_lsm_docs(
        &mut self,
        source_tag: &str,
        docs: &[LsmDocInput],
        flush_size: usize,
    ) -> io::Result<LsmIngestReport> {
        let lsm_dir = self.lsm_dir();
        let mut writer = LsmShardWriter::open_with_options(
            &lsm_dir,
            source_tag,
            flush_size.max(1),
            self.cfg.encryption.clone(),
        )?;
        for d in docs {
            writer.push_doc(d.clone())?;
        }
        writer.finish()?;
        let docs_ingested = writer.total_docs_written as usize;
        let duplicates_skipped = writer.duplicates_skipped as usize;
        let shards_flushed = writer.flushed_shards.len();

        let _ = build_global_bloom(&lsm_dir)?;
        let rtr = build_global_term_router(&lsm_dir)?;
        self.reload_indexes()?;

        Ok(LsmIngestReport {
            docs_ingested,
            duplicates_skipped,
            shards_flushed,
            router_unique_terms: rtr.unique_term_hashes,
        })
    }

    /// Build or refresh the Zero-VRAM 4096-bit HDC index (`CRYSHDC1` / `SCRYP002`) over all LSM shards.
    pub fn rebuild_hdc(&mut self) -> io::Result<HdcBuildReport> {
        let enc = HdcEncoder::new();
        let rep = build_lsm_hdc_index(
            self.lsm_dir(),
            &enc,
            self.cfg.encryption.as_ref(),
            self.cfg.encryption.as_ref(),
        )?;
        self.reload_indexes()?;
        Ok(rep)
    }

    /// Build and attach a `CRYSVEC2` RaBitQ + Vamana ANN index (plain or `SCRYP002`-encrypted via SPI).
    /// When `cfg.ram_only_ann == true`, reloads RAM-only so FP16 vectors stay strictly on disk!
    pub fn attach_embeddings(
        &mut self,
        vectors: &[(u64, Vec<f32>)],
        mode: QuantMode,
    ) -> io::Result<AnnAttachReport> {
        if vectors.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot attach empty embedding slice",
            ));
        }
        let dims = vectors[0].1.len();
        let cfg = match mode {
            QuantMode::Rabitq1 => AnnBuildConfig::rabitq1(dims),
            QuantMode::Rabitq4 => AnnBuildConfig::rabitq4(dims),
        };
        let index = CrystalAnnIndex::build(&cfg, vectors);
        let encrypted = self.cfg.encryption.is_some();
        let key = if encrypted {
            ANN_ENC_KEY
        } else {
            ANN_PLAIN_KEY
        };
        let disk_bytes = index.save_to_storage(
            self.storage.as_ref(),
            self.cipher.as_ref(),
            key,
            self.cfg.encryption.as_ref(),
        )?;
        let quant_ram_bytes = index.quant_memory_bytes();

        // Remove stale alternate file (plain vs encrypted) if switching modes
        let alt = if encrypted {
            ANN_PLAIN_KEY
        } else {
            ANN_ENC_KEY
        };
        if self.storage.exists(alt) {
            let _ = self.storage.delete(alt);
        }

        self.reload_indexes()?;
        Ok(AnnAttachReport {
            vector_count: vectors.len(),
            dims,
            mode,
            disk_bytes,
            quant_ram_bytes,
            encrypted,
            ram_only_fp16: self.cfg.ram_only_ann,
        })
    }

    /// Load real external embeddings from `.fvecs` or `.jsonl` and attach as `CRYSVEC2`.
    pub fn attach_embeddings_from_file(
        &mut self,
        path: impl AsRef<Path>,
        mode: QuantMode,
    ) -> io::Result<AnnAttachReport> {
        let (_, vecs) = load_vectors_auto(path)?;
        self.attach_embeddings(&vecs, mode)
    }

    /// **Unified 4-Way Hybrid Query** fusing:
    /// 1. Private Encrypted Vault (Priority 1 + Tombstone Override suppression across ALL channels)
    /// 2. LSM Exact BM25 (788B Zero-RAM Term Router)
    /// 3. Zero-VRAM 4096-Bit HDC Semantic POPCNT
    /// 4. Dense RaBitQ + Vamana ANN with **Disk-Backed Encrypted FP16 Rerank** via SPI!
    pub fn query(&self, req: &UnifiedQuery) -> io::Result<UnifiedQueryReport> {
        let t0 = Instant::now();
        if req.top_k == 0 {
            return Ok(UnifiedQueryReport {
                query_ms: 0.0,
                private_hits: 0,
                bm25_hits: 0,
                hdc_hits: 0,
                ann_hits: 0,
                suppressed_by_tombstone: 0,
                ann_strategy: None,
                ann_disk_fp16_chunks_decrypted: 0,
                hits: Vec::new(),
            });
        }

        let rrf_k = req.rrf_k.max(1.0);
        let cat_filter = req.category_prefix.as_deref();

        // 1. Collect active Tombstone / Override keys from private encrypted Vault
        let all_private = self.vault.query(&QueryFilter::default()).items;
        let tombstones: HashSet<String> = all_private
            .iter()
            .filter_map(|r| r.overrides_key.as_ref().map(|k| k.to_ascii_lowercase()))
            .collect();

        let is_doc_suppressed = |doc_id: u64, title: &str| -> bool {
            if tombstones.is_empty() {
                return false;
            }
            let id_key = format!("doc:{doc_id}");
            let raw_id = doc_id.to_string();
            let t_low = title.to_ascii_lowercase();
            tombstones.contains(&id_key)
                || tombstones.contains(&raw_id)
                || (!t_low.is_empty() && tombstones.contains(&t_low))
        };

        let mut suppressed = 0usize;
        let mut private_out: Vec<UnifiedHit> = Vec::new();

        // Channel 1: Private Encrypted Vault (always Priority 1 when text query is provided)
        if let Some(ref text_q) = req.text {
            let priv_raw = self.vault.search(text_q, cat_filter, req.top_k);
            for (rank, h) in priv_raw.into_iter().enumerate() {
                private_out.push(UnifiedHit {
                    is_private: true,
                    doc_id: h.doc_id,
                    shard_id: None,
                    local_idx: None,
                    rrf_score: 10.0 + 1.0 / (rrf_k + (rank + 1) as f32),
                    channels: vec![HitChannel::PrivateVault],
                    category: h.category,
                    title: h.title,
                    snippet: h.snippet,
                    ann_cosine: None,
                });
            }
        }
        let private_hits = private_out.len();

        // Public candidate accumulator keyed by `doc_id`
        struct Acc {
            shard_id: Option<u32>,
            local_idx: Option<u32>,
            rrf: f32,
            channels: Vec<HitChannel>,
            category: String,
            title: String,
            snippet: String,
            ann_cosine: Option<f32>,
        }
        let mut pub_map: HashMap<u64, Acc> = HashMap::new();
        let cand_pool = (req.top_k * 3).max(20);

        // Channel 2: LSM Exact BM25
        let mut bm25_hits = 0usize;
        if let (Some(text_q), Some(lsm)) = (&req.text, &self.lsm) {
            let rep = lsm.search(text_q, None, cat_filter, cand_pool + tombstones.len())?;
            for (rank, lh) in rep.hits.into_iter().enumerate() {
                let did = lh.doc_id as u64;
                if is_doc_suppressed(did, &lh.title) {
                    suppressed += 1;
                    continue;
                }
                bm25_hits += 1;
                let contrib = 1.0 / (rrf_k + (rank + 1) as f32);
                let entry = pub_map.entry(did).or_insert_with(|| Acc {
                    shard_id: Some(lh.shard_id),
                    local_idx: Some(lh.local_idx),
                    rrf: 0.0,
                    channels: Vec::new(),
                    category: lh.category.clone(),
                    title: lh.title.clone(),
                    snippet: lh.snippet.clone(),
                    ann_cosine: None,
                });
                entry.rrf += contrib;
                if !entry.channels.contains(&HitChannel::LsmBm25) {
                    entry.channels.push(HitChannel::LsmBm25);
                }
            }
        }

        // Channel 3: Zero-VRAM 4096-Bit HDC Semantic
        let mut hdc_hits = 0usize;
        if let (Some(text_q), Some(hdc)) = (&req.text, &self.hdc) {
            let encoder = HdcEncoder::new();
            let qv = encoder.encode_query(text_q);
            let hrep = hdc.search(&qv, cand_pool + tombstones.len());
            let mut rank = 0usize;
            for hh in hrep.hits {
                let did = hh.doc_ref.doc_id as u64;
                let (cat, title, snippet) = if let Some(acc) = pub_map.get(&did) {
                    (acc.category.clone(), acc.title.clone(), acc.snippet.clone())
                } else if let Some(ref lsm) = self.lsm {
                    match lsm.zoom_doc(hh.doc_ref.shard_id, hh.doc_ref.local_idx) {
                        Ok(cold) => (
                            cold.category,
                            cold.title,
                            cold.body.chars().take(180).collect(),
                        ),
                        Err(_) => (String::new(), format!("doc#{did}"), String::new()),
                    }
                } else {
                    (String::new(), format!("doc#{did}"), String::new())
                };
                if let Some(pref) = cat_filter {
                    if !category_matches_prefix(&cat, pref) {
                        continue;
                    }
                }
                if is_doc_suppressed(did, &title) {
                    suppressed += 1;
                    continue;
                }
                rank += 1;
                hdc_hits += 1;
                let contrib = 1.0 / (rrf_k + rank as f32);
                let entry = pub_map.entry(did).or_insert_with(|| Acc {
                    shard_id: Some(hh.doc_ref.shard_id),
                    local_idx: Some(hh.doc_ref.local_idx),
                    rrf: 0.0,
                    channels: Vec::new(),
                    category: cat,
                    title,
                    snippet,
                    ann_cosine: None,
                });
                entry.rrf += contrib;
                if !entry.channels.contains(&HitChannel::HdcSemantic) {
                    entry.channels.push(HitChannel::HdcSemantic);
                }
            }
        }

        // Channel 4: Dense RaBitQ + Vamana ANN with True Disk-Backed Encrypted FP16 Rerank!
        let mut ann_hits = 0usize;
        let mut ann_strategy = None;
        let mut ann_disk_chunks = 0u64;
        if let (Some(emb), Some(ann)) = (&req.embedding, &self.ann) {
            let ann_k = (req.top_k * 2).max(16);
            let predicate = |doc_id: u64| !is_doc_suppressed(doc_id, "");
            let rep = if !ann.has_in_ram_fp16() {
                if let Some(ref ann_key) = self.ann_key {
                    let src = DiskRerankSource {
                        storage: self.storage.as_ref(),
                        cipher: self.cipher.as_ref(),
                        key: ann_key,
                        encryption: self.cfg.encryption.as_ref(),
                    };
                    ann.search_filtered_disk_rerank(
                        emb,
                        ann_k,
                        req.ef_search,
                        req.oversample,
                        &src,
                        self.scorer.as_ref(),
                        predicate,
                    )?
                } else {
                    ann.search_filtered_with_scorer(
                        emb,
                        ann_k,
                        req.ef_search,
                        req.oversample,
                        false,
                        self.scorer.as_ref(),
                        predicate,
                    )
                }
            } else {
                ann.search_filtered_with_scorer(
                    emb,
                    ann_k,
                    req.ef_search,
                    req.oversample,
                    true,
                    self.scorer.as_ref(),
                    predicate,
                )
            };

            ann_strategy = Some(rep.strategy);
            ann_disk_chunks = rep.disk_fp16_chunks_decrypted;

            let mut rank = 0usize;
            for ah in rep.hits {
                let did = ah.doc_id;
                let (sid, lid, cat, title, snippet) = if let Some(acc) = pub_map.get(&did) {
                    (
                        acc.shard_id,
                        acc.local_idx,
                        acc.category.clone(),
                        acc.title.clone(),
                        acc.snippet.clone(),
                    )
                } else if let (Some(&(s, l)), Some(lsm)) = (self.doc_coords.get(&did), &self.lsm) {
                    match lsm.zoom_doc(s, l) {
                        Ok(cold) => (
                            Some(s),
                            Some(l),
                            cold.category,
                            cold.title,
                            cold.body.chars().take(180).collect(),
                        ),
                        Err(_) => (
                            Some(s),
                            Some(l),
                            String::new(),
                            format!("doc#{did}"),
                            String::new(),
                        ),
                    }
                } else {
                    (
                        None,
                        None,
                        String::new(),
                        format!("vec#{did}"),
                        String::new(),
                    )
                };

                if let Some(pref) = cat_filter {
                    if !cat.is_empty() && !category_matches_prefix(&cat, pref) {
                        continue;
                    }
                }
                if is_doc_suppressed(did, &title) {
                    suppressed += 1;
                    continue;
                }
                rank += 1;
                ann_hits += 1;
                let contrib = 1.0 / (rrf_k + rank as f32);
                let entry = pub_map.entry(did).or_insert_with(|| Acc {
                    shard_id: sid,
                    local_idx: lid,
                    rrf: 0.0,
                    channels: Vec::new(),
                    category: cat,
                    title,
                    snippet,
                    ann_cosine: Some(ah.score),
                });
                entry.rrf += contrib;
                entry.ann_cosine = Some(ah.score);
                if !entry.channels.contains(&HitChannel::DenseAnn) {
                    entry.channels.push(HitChannel::DenseAnn);
                }
            }
        }

        let mut public_out: Vec<UnifiedHit> = pub_map
            .into_iter()
            .map(|(doc_id, a)| UnifiedHit {
                is_private: false,
                doc_id,
                shard_id: a.shard_id,
                local_idx: a.local_idx,
                rrf_score: a.rrf,
                channels: a.channels,
                category: a.category,
                title: a.title,
                snippet: a.snippet,
                ann_cosine: a.ann_cosine,
            })
            .collect();

        public_out.sort_by(|a, b| {
            b.rrf_score
                .total_cmp(&a.rrf_score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });

        let mut hits = private_out;
        hits.extend(public_out);
        hits.truncate(req.top_k);

        Ok(UnifiedQueryReport {
            query_ms: t0.elapsed().as_secs_f64() * 1000.0,
            private_hits,
            bm25_hits,
            hdc_hits,
            ann_hits,
            suppressed_by_tombstone: suppressed,
            ann_strategy,
            ann_disk_fp16_chunks_decrypted: ann_disk_chunks,
            hits,
        })
    }

    /// Return unified statistics across Vault, LSM, HDC, and ANN.
    pub fn stats(&self) -> UnifiedDbStats {
        let lsm_stats = self
            .lsm
            .as_ref()
            .map(|r| r.stats())
            .unwrap_or(LsmStoreStats {
                total_shards: 0,
                encrypted_shards: 0,
                total_docs: 0,
                total_tokens: 0,
                raw_bytes: 0,
                hot_bytes: 0,
                warm_bytes: 0,
                cold_bytes: 0,
                cold_compression_ratio: 0.0,
                has_valid_router: false,
            });
        let (ann_vectors, ann_dims, ann_quant_ram_bytes, ann_fp16_in_ram) =
            if let Some(ref a) = self.ann {
                (
                    a.len(),
                    a.rotator.orig_dims,
                    a.quant_memory_bytes(),
                    a.has_in_ram_fp16(),
                )
            } else {
                (0, 0, 0, false)
            };

        UnifiedDbStats {
            root_dir: self.root_dir.clone(),
            namespace: self.cfg.namespace.clone(),
            encrypted_envelope: self.cfg.encryption.is_some(),
            vault: self.vault.stats(),
            lsm: lsm_stats,
            hdc_vectors: self.hdc.as_ref().map_or(0, HdcVectorStore::len),
            ann_vectors,
            ann_dims,
            ann_quant_ram_bytes,
            ann_fp16_in_ram,
        }
    }

    /// Single-call full cryptographic & CRC32C bit-rot verification across ALL four engines!
    pub fn verify_all(&self) -> Result<UnifiedVerifyReport, VaultError> {
        let vhdr = self.vault.verify_integrity()?;
        let lsm_shards_verified = if let Some(ref lsm) = self.lsm {
            lsm.verify_all()?
        } else {
            0
        };
        let hdc_vectors_verified = {
            let lsm_dir = self.lsm_dir();
            let mut count = 0usize;
            for fname in [HDC_ENC_FILE, HDC_PLAIN_FILE] {
                let p = lsm_dir.join(fname);
                if p.exists() {
                    count = verify_hdc_file(&p, self.cfg.encryption.as_ref())?;
                    break;
                }
            }
            count
        };
        let ann_vectors_verified = if let Some(ref key) = self.ann_key {
            verify_crysvec2_storage(
                self.storage.as_ref(),
                self.cipher.as_ref(),
                key,
                self.cfg.encryption.as_ref(),
            )?
        } else {
            0
        };

        Ok(UnifiedVerifyReport {
            vault_chunks_verified: vhdr.chunk_count,
            lsm_shards_verified,
            hdc_vectors_verified,
            ann_vectors_verified,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crystal_ann::l2_norm;
    use crystal_vault::SecretKey;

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

    #[test]
    fn unified_crystal_db_encrypted_4way_rrf_tombstone_and_disk_fp16_rerank() {
        let root = std::env::temp_dir().join("crystal_db_v04_e2e_test");
        let _ = fs::remove_dir_all(&root);

        let master = SecretKey::generate().unwrap();
        let enc = EnvelopeCrypto::from_master(&master, "unified_prod", b"salt_16bytes_ok!")
            .with_chunk_size(4096);
        let cfg = CrystalDbConfig::new("unified_prod")
            .with_encryption(enc)
            .with_ram_only_ann(true);

        let mut db = CrystalDb::open(&root, cfg).unwrap();

        // 1. Ingest public/shared docs into encrypted LSM shards
        let docs = vec![
            LsmDocInput::new(
                "infra/timeout",
                "Legacy RPC Gateway Timeout Policy",
                "Default gateway timeout is 30 seconds for legacy microservices.",
            ),
            LsmDocInput::new(
                "security/crypto",
                "Seekable XChaCha20-Poly1305 Storage",
                "Authenticated chunked encryption enables O(1) random decryption without decrypting the whole archive.",
            ),
            LsmDocInput::new(
                "ai/retrieval",
                "RaBitQ Orthogonal Quantization and Vamana Graph",
                "Combines 1-bit and 4-bit RaBitQ codes with disk-backed FP16 residual reranking.",
            ),
            LsmDocInput::new(
                "life/cooking",
                "Classic Tomato Pasta",
                "Simmer fresh basil and olive oil with garlic over low heat.",
            ),
        ];
        let ing = db.ingest_lsm_docs("kb", &docs, 10).unwrap();
        assert_eq!(ing.docs_ingested, 4);

        // 2. Build Zero-VRAM 4096-bit HDC index (encrypted inside SCRYP002)
        let hdc_rep = db.rebuild_hdc().unwrap();
        assert_eq!(hdc_rep.vectors_indexed, 4);

        // 3. Export & re-import real embeddings via BOTH .jsonl and .fvecs and attach as RAM-only encrypted CRYSVEC2
        // Note: LSM doc IDs are 1-based (`1..=4`), so attach vectors with matching doc_id `1..=4`.
        let mut vecs = Vec::new();
        for id in 1..=4u64 {
            vecs.push((id, make_unit_vec(128, 1000 + id * 77)));
        }
        let jsonl_path = root.join("vecs.jsonl");
        let fvecs_path = root.join("vecs.fvecs");
        write_jsonl_embeddings(&jsonl_path, &vecs).unwrap();
        write_fvecs(&fvecs_path, &vecs).unwrap();

        let (d1, loaded_jsonl) = load_vectors_auto(&jsonl_path).unwrap();
        let (d2, loaded_fvecs) = load_vectors_auto(&fvecs_path).unwrap();
        assert_eq!(d1, 128);
        assert_eq!(d2, 128);
        assert_eq!(loaded_jsonl.len(), 4);
        assert_eq!(loaded_fvecs.len(), 4);

        let ann_rep = db
            .attach_embeddings_from_file(&jsonl_path, QuantMode::Rabitq4)
            .unwrap();
        assert_eq!(ann_rep.vector_count, 4);
        assert!(ann_rep.encrypted);
        assert!(ann_rep.ram_only_fp16);
        assert!(!db.ann().unwrap().has_in_ram_fp16()); // Zero FP16 in RAM!

        // 4. Add a Private Vault Override suppressing stale public doc #1 ("Legacy RPC Gateway Timeout Policy")
        db.upsert_private(
            NewRecord::new(
                "infra/timeout",
                "Updated RPC Gateway Timeout Policy (2026)",
                "Gateway timeout upgraded from 30s to 5s with adaptive circuit breaking.",
            )
            .with_override("doc:1"),
        )
        .unwrap();

        // 5. Run 4-way RRF query targeting doc #3 ("RaBitQ Orthogonal Quantization") via BOTH text and dense embedding!
        let mut q_vec = vecs[2].1.clone();
        q_vec[0] += 0.05;
        let q = UnifiedQuery::hybrid("RaBitQ orthogonal quantization", q_vec, 5);
        let rep = db.query(&q).unwrap();
        assert!(rep.bm25_hits >= 1);
        assert!(rep.hdc_hits >= 1);
        assert!(rep.ann_hits >= 1);
        assert!(rep.ann_disk_fp16_chunks_decrypted > 0); // Proves encrypted disk FP16 rerank ran!
        assert_eq!(rep.hits[0].doc_id, 3);
        assert!(rep.hits[0].channels.contains(&HitChannel::LsmBm25));
        assert!(rep.hits[0].channels.contains(&HitChannel::DenseAnn));

        // 6. Verify Tombstone Override suppresses doc #1 across ALL channels (BM25 + HDC + ANN)!
        let q_ov = UnifiedQuery::hybrid("gateway timeout policy", vecs[0].1.clone(), 5);
        let rep_ov = db.query(&q_ov).unwrap();
        assert!(rep_ov.hits[0].is_private);
        assert!(rep_ov.hits[0].title.contains("Updated RPC Gateway"));
        assert!(rep_ov.hits.iter().all(|h| h.is_private || h.doc_id != 1));

        // 7. Single-call cryptographic verification across all 4 engines!
        let vrep = db.verify_all().unwrap();
        assert!(vrep.vault_chunks_verified >= 1);
        assert_eq!(vrep.lsm_shards_verified, 1);
        assert_eq!(vrep.hdc_vectors_verified, 4);
        assert_eq!(vrep.ann_vectors_verified, 4);

        let _ = fs::remove_dir_all(&root);
    }
}

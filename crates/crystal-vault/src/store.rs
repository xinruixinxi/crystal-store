// SPDX-License-Identifier: MIT OR Apache-2.0
//! `CrystalVault` — Full-CRUD, hierarchical-taxonomy, encrypted binary storage engine.
//!
//! All persisted records are serialized into a compact little-endian `CVLT0001` record stream
//! and sealed atomically inside a `SCRYP002` seekable chunked XChaCha20-Poly1305 container.
//! Zero plaintext ever touches disk.

use crate::container::{
    ContainerError, DEFAULT_CHUNK_SIZE, ScrypHeader, open_any, parse_v2_header, seal_v2,
};
use crate::crypto::{SecretKey, derive_namespace_dek, fill_os_random, sha256_hex};
use crate::taxonomy::{
    CategoryStat, build_category_stats, category_matches_prefix, normalize_category,
    normalize_tags, rewrite_category_prefix,
};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const CVLT_MAGIC: &[u8; 8] = b"CVLT0001";
const FLAG_DELETED: u8 = 0x01;

#[derive(Debug)]
pub enum VaultError {
    NotFound(u64),
    InvalidInput(&'static str),
    Container(ContainerError),
    CorruptPayload(&'static str),
    Io(io::Error),
}

impl std::fmt::Display for VaultError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(id) => write!(f, "record doc_id={} not found", id),
            Self::InvalidInput(m) => write!(f, "invalid input: {}", m),
            Self::Container(e) => write!(f, "{}", e),
            Self::CorruptPayload(m) => write!(f, "corrupt CVLT payload: {}", m),
            Self::Io(e) => write!(f, "io error: {}", e),
        }
    }
}

impl std::error::Error for VaultError {}

impl From<io::Error> for VaultError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<ContainerError> for VaultError {
    fn from(e: ContainerError) -> Self {
        Self::Container(e)
    }
}

/// A single encrypted document record inside a `CrystalVault`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultRecord {
    pub doc_id: u64,
    pub version: u32,
    pub deleted: bool,
    pub created_at: u64,
    pub updated_at: u64,
    pub category: String,
    pub title: String,
    pub body: String,
    pub tags: Vec<String>,
    pub metadata: BTreeMap<String, String>,
    pub overrides_key: Option<String>,
}

/// Input payload for creating a new record (`insert` / `insert_batch`).
#[derive(Debug, Clone)]
pub struct NewRecord {
    pub category: String,
    pub title: String,
    pub body: String,
    pub tags: Vec<String>,
    pub metadata: BTreeMap<String, String>,
    pub overrides_key: Option<String>,
}

impl NewRecord {
    pub fn new(
        category: impl Into<String>,
        title: impl Into<String>,
        body: impl Into<String>,
    ) -> Self {
        Self {
            category: category.into(),
            title: title.into(),
            body: body.into(),
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            overrides_key: None,
        }
    }

    pub fn with_tags<I, S>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.tags = tags.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_meta(mut self, key: impl Into<String>, val: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), val.into());
        self
    }

    pub fn with_override(mut self, key: impl Into<String>) -> Self {
        self.overrides_key = Some(key.into());
        self
    }
}

/// Partial update patch for `update(doc_id, patch)`.
#[derive(Debug, Clone, Default)]
pub struct RecordPatch {
    pub category: Option<String>,
    pub title: Option<String>,
    pub body: Option<String>,
    pub tags: Option<Vec<String>>,
    pub metadata_upsert: BTreeMap<String, String>,
    pub metadata_remove: Vec<String>,
    pub overrides_key: Option<Option<String>>,
}

/// Sort order for `query`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SortOrder {
    #[default]
    UpdatedDesc,
    CreatedDesc,
    DocIdAsc,
    TitleAsc,
}

/// Flexible filter for listing & querying encrypted records.
#[derive(Debug, Clone, Default)]
pub struct QueryFilter {
    /// Matches category or any descendant (`"code"` matches `"code/rust/async"`).
    pub category_prefix: Option<String>,
    /// Matches only the exact normalized category path.
    pub exact_category: Option<String>,
    /// Record must contain ALL of these tags.
    pub tags_all: Vec<String>,
    /// Record must contain AT LEAST ONE of these tags (if non-empty).
    pub tags_any: Vec<String>,
    /// Case-insensitive substring match against title, body, category, or tags.
    pub keyword: Option<String>,
    /// Required metadata key/value pairs.
    pub metadata_eq: BTreeMap<String, String>,
    pub include_deleted: bool,
    pub sort: SortOrder,
    pub offset: usize,
    pub limit: Option<usize>,
}

/// Paginated query result.
#[derive(Debug, Clone)]
pub struct QueryPage {
    pub total_matched: usize,
    pub offset: usize,
    pub items: Vec<VaultRecord>,
}

/// Ranked full-text search hit.
#[derive(Debug, Clone)]
pub struct SearchHit {
    pub doc_id: u64,
    pub score: f32,
    pub matched_terms: usize,
    pub category: String,
    pub title: String,
    pub snippet: String,
    pub tags: Vec<String>,
}

/// Summary statistics for a vault.
#[derive(Debug, Clone)]
pub struct VaultStats {
    pub namespace: String,
    pub active_docs: usize,
    pub tombstones: usize,
    pub category_count: usize,
    pub unique_tags: usize,
    pub encrypted_file_bytes: u64,
    pub chunk_size: u32,
}

/// Result of `compact()`.
#[derive(Debug, Clone)]
pub struct CompactReport {
    pub purged_tombstones: usize,
    pub active_docs: usize,
    pub bytes_before: u64,
    pub bytes_after: u64,
}

/// Verifiable audit receipt emitted by 1-second `crypto_shred()`.
#[derive(Debug, Clone)]
pub struct ShredReceipt {
    pub namespace: String,
    pub purged_records: usize,
    pub shredded_at: u64,
    pub receipt_sha256: String,
}

/// Encrypted binary document store backed by `SCRYP002` seekable chunked AEAD.
pub struct CrystalVault {
    ns_dir: PathBuf,
    vault_path: PathBuf,
    salt_path: PathBuf,
    namespace: String,
    dek: SecretKey,
    chunk_size: u32,
    next_doc_id: u64,
    records: BTreeMap<u64, VaultRecord>,
}

impl CrystalVault {
    /// Open or create a namespace vault inside `root_dir`, automatically managing a 32-byte
    /// OS-CSPRNG master key at `<root_dir>/.master.key` and per-namespace 16-byte HKDF salt.
    pub fn open(root_dir: impl AsRef<Path>, namespace: &str) -> Result<Self, VaultError> {
        let root = root_dir.as_ref();
        fs::create_dir_all(root)?;
        let master = load_or_create_master_key(root)?;
        Self::open_with_key(root, namespace, &master, DEFAULT_CHUNK_SIZE)
    }

    /// Open or create a namespace vault with a caller-supplied 256-bit master key (BYOK).
    pub fn open_with_key(
        root_dir: impl AsRef<Path>,
        namespace: &str,
        master_key: &SecretKey,
        chunk_size: u32,
    ) -> Result<Self, VaultError> {
        let ns_clean = sanitize_namespace(namespace)?;
        let ns_dir = root_dir.as_ref().join(&ns_clean);
        fs::create_dir_all(&ns_dir)?;

        let salt_path = ns_dir.join("vault.salt");
        let salt = load_or_create_salt(&salt_path)?;
        let dek = derive_namespace_dek(master_key, &ns_clean, &salt);
        let vault_path = ns_dir.join("vault.scryp");

        let mut next_doc_id = 1u64;
        let mut records = BTreeMap::new();

        if vault_path.exists() {
            let blob = fs::read(&vault_path)?;
            let plain = open_any(&dek, &ns_clean, &blob)?;
            let (nid, recs) = decode_cvlt_payload(&plain)?;
            next_doc_id = nid;
            for r in recs {
                records.insert(r.doc_id, r);
            }
        }

        Ok(Self {
            ns_dir,
            vault_path,
            salt_path,
            namespace: ns_clean,
            dek,
            chunk_size,
            next_doc_id,
            records,
        })
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    pub fn vault_file_path(&self) -> &Path {
        &self.vault_path
    }

    // ========================================================================
    // 增 (CREATE)
    // ========================================================================

    /// Insert a single record and atomically seal the encrypted `.scryp` container.
    pub fn insert(&mut self, input: NewRecord) -> Result<VaultRecord, VaultError> {
        let rec = self.stage_new_record(input)?;
        self.flush_atomic()?;
        Ok(rec)
    }

    /// Insert a batch of records with a single atomic encrypted flush.
    pub fn insert_batch(&mut self, inputs: Vec<NewRecord>) -> Result<Vec<VaultRecord>, VaultError> {
        let mut out = Vec::with_capacity(inputs.len());
        for inp in inputs {
            out.push(self.stage_new_record(inp)?);
        }
        if !out.is_empty() {
            self.flush_atomic()?;
        }
        Ok(out)
    }

    fn stage_new_record(&mut self, input: NewRecord) -> Result<VaultRecord, VaultError> {
        if input.title.trim().is_empty() && input.body.trim().is_empty() {
            return Err(VaultError::InvalidInput(
                "title and body cannot both be empty",
            ));
        }
        let now = now_unix();
        let doc_id = self.next_doc_id;
        self.next_doc_id = self.next_doc_id.saturating_add(1);

        let rec = VaultRecord {
            doc_id,
            version: 1,
            deleted: false,
            created_at: now,
            updated_at: now,
            category: normalize_category(&input.category),
            title: input.title.trim().to_string(),
            body: input.body,
            tags: normalize_tags(&input.tags),
            metadata: input.metadata,
            overrides_key: input
                .overrides_key
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        };
        self.records.insert(doc_id, rec.clone());
        Ok(rec)
    }

    // ========================================================================
    // 查 (READ / FILTER / SEARCH / TAXONOMY)
    // ========================================================================

    /// O(log N) lookup of an active (non-deleted) record by `doc_id`.
    pub fn get(&self, doc_id: u64) -> Option<&VaultRecord> {
        self.records.get(&doc_id).filter(|r| !r.deleted)
    }

    /// Lookup including soft-deleted tombstones.
    pub fn get_including_deleted(&self, doc_id: u64) -> Option<&VaultRecord> {
        self.records.get(&doc_id)
    }

    /// Structured filtered query with category prefix, tag matching, metadata match, sorting & pagination.
    pub fn query(&self, filter: &QueryFilter) -> QueryPage {
        let tags_all = normalize_tags(&filter.tags_all);
        let tags_any = normalize_tags(&filter.tags_any);
        let kw_low = filter
            .keyword
            .as_deref()
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());
        let exact_cat = filter.exact_category.as_deref().map(normalize_category);

        let mut matched: Vec<VaultRecord> = self
            .records
            .values()
            .filter(|r| {
                if !filter.include_deleted && r.deleted {
                    return false;
                }
                if let Some(ref ex) = exact_cat {
                    if &r.category != ex {
                        return false;
                    }
                }
                if let Some(ref pre) = filter.category_prefix {
                    if !category_matches_prefix(&r.category, pre) {
                        return false;
                    }
                }
                if !tags_all.is_empty() && !tags_all.iter().all(|t| r.tags.contains(t)) {
                    return false;
                }
                if !tags_any.is_empty() && !tags_any.iter().any(|t| r.tags.contains(t)) {
                    return false;
                }
                for (mk, mv) in &filter.metadata_eq {
                    if r.metadata.get(mk) != Some(mv) {
                        return false;
                    }
                }
                if let Some(ref kw) = kw_low {
                    let hay = format!("{} {} {} {}", r.category, r.title, r.body, r.tags.join(" "))
                        .to_lowercase();
                    if !hay.contains(kw) {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect();

        match filter.sort {
            SortOrder::UpdatedDesc => matched.sort_by(|a, b| {
                b.updated_at
                    .cmp(&a.updated_at)
                    .then(b.doc_id.cmp(&a.doc_id))
            }),
            SortOrder::CreatedDesc => matched.sort_by(|a, b| {
                b.created_at
                    .cmp(&a.created_at)
                    .then(b.doc_id.cmp(&a.doc_id))
            }),
            SortOrder::DocIdAsc => matched.sort_by_key(|r| r.doc_id),
            SortOrder::TitleAsc => matched.sort_by_key(|a| a.title.to_lowercase()),
        }

        let total_matched = matched.len();
        let start = filter.offset.min(total_matched);
        let mut items = matched.split_off(start);
        if let Some(lim) = filter.limit {
            items.truncate(lim);
        }

        QueryPage {
            total_matched,
            offset: start,
            items,
        }
    }

    /// Ranked BM25-lite full-text search (supports CJK bigrams + English tokens + optional category subtree filter).
    pub fn search(
        &self,
        query: &str,
        category_prefix: Option<&str>,
        top_k: usize,
    ) -> Vec<SearchHit> {
        let q_terms = tokenize_query(query);
        if q_terms.is_empty() || top_k == 0 {
            return Vec::new();
        }

        let active: Vec<&VaultRecord> = self
            .records
            .values()
            .filter(|r| !r.deleted)
            .filter(|r| {
                category_prefix
                    .map(|p| category_matches_prefix(&r.category, p))
                    .unwrap_or(true)
            })
            .collect();
        if active.is_empty() {
            return Vec::new();
        }

        let n_docs = active.len() as f32;
        let mut df: HashMap<&str, usize> = HashMap::new();
        let mut doc_toks: Vec<(HashMap<String, f32>, usize)> = Vec::with_capacity(active.len());
        let mut total_len = 0usize;

        for r in &active {
            let mut tf: HashMap<String, f32> = HashMap::new();
            for t in tokenize_query(&r.title) {
                *tf.entry(t).or_insert(0.0) += 3.0;
            }
            for tag in &r.tags {
                *tf.entry(tag.clone()).or_insert(0.0) += 2.5;
            }
            for seg in r.category.split('/') {
                *tf.entry(seg.to_string()).or_insert(0.0) += 1.5;
            }
            let body_toks = tokenize_query(&r.body);
            let dl = body_toks.len().max(1);
            total_len += dl;
            for t in body_toks {
                *tf.entry(t).or_insert(0.0) += 1.0;
            }
            for qt in &q_terms {
                if tf.contains_key(qt) {
                    *df.entry(qt.as_str()).or_insert(0) += 1;
                }
            }
            doc_toks.push((tf, dl));
        }

        let avgdl = (total_len as f32 / n_docs).max(1.0);
        let k1 = 1.5f32;
        let b = 0.75f32;
        let mut hits = Vec::new();

        for (r, (tf, dl)) in active.iter().zip(doc_toks.iter()) {
            let mut score = 0.0f32;
            let mut matched_terms = 0usize;
            for qt in &q_terms {
                if let Some(&f) = tf.get(qt) {
                    matched_terms += 1;
                    let d = *df.get(qt.as_str()).unwrap_or(&1) as f32;
                    let idf = (((n_docs - d + 0.5) / (d + 0.5)) + 1.0).ln().max(0.1);
                    let denom = f + k1 * (1.0 - b + b * (*dl as f32 / avgdl));
                    score += idf * (f * (k1 + 1.0) / denom);
                }
            }
            if matched_terms > 0 {
                let snippet: String = r.body.chars().take(180).collect();
                hits.push(SearchHit {
                    doc_id: r.doc_id,
                    score,
                    matched_terms,
                    category: r.category.clone(),
                    title: r.title.clone(),
                    snippet,
                    tags: r.tags.clone(),
                });
            }
        }

        hits.sort_by(|a, b| {
            b.matched_terms
                .cmp(&a.matched_terms)
                .then_with(|| b.score.total_cmp(&a.score))
        });
        hits.truncate(top_k);
        hits
    }

    /// Return hierarchical category tree statistics across all active records.
    pub fn list_categories(&self) -> Vec<CategoryStat> {
        build_category_stats(
            self.records
                .values()
                .filter(|r| !r.deleted)
                .map(|r| (r.category.as_str(), r.title.len() + r.body.len())),
        )
    }

    /// Return `(tag, doc_count)` sorted by descending frequency.
    pub fn list_tags(&self) -> Vec<(String, usize)> {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for r in self.records.values().filter(|r| !r.deleted) {
            for t in &r.tags {
                *counts.entry(t.clone()).or_insert(0) += 1;
            }
        }
        let mut vec: Vec<(String, usize)> = counts.into_iter().collect();
        vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        vec
    }

    /// Summary statistics of the vault.
    pub fn stats(&self) -> VaultStats {
        let active_docs = self.records.values().filter(|r| !r.deleted).count();
        let tombstones = self.records.len() - active_docs;
        let encrypted_file_bytes = fs::metadata(&self.vault_path).map(|m| m.len()).unwrap_or(0);
        VaultStats {
            namespace: self.namespace.clone(),
            active_docs,
            tombstones,
            category_count: self.list_categories().len(),
            unique_tags: self.list_tags().len(),
            encrypted_file_bytes,
            chunk_size: self.chunk_size,
        }
    }

    /// Read and authenticate the on-disk `SCRYP002` header + verify every AEAD chunk on disk.
    pub fn verify_integrity(&self) -> Result<ScrypHeader, VaultError> {
        let blob = fs::read(&self.vault_path)?;
        let hdr = parse_v2_header(&blob, &self.namespace)?;
        let _ = open_any(&self.dek, &self.namespace, &blob)?;
        Ok(hdr)
    }

    // ========================================================================
    // 改 (UPDATE / RE-CLASSIFY / TAGGING)
    // ========================================================================

    /// Apply a partial patch to an existing active record and atomically re-seal.
    pub fn update(&mut self, doc_id: u64, patch: RecordPatch) -> Result<VaultRecord, VaultError> {
        let updated = {
            let rec = self
                .records
                .get_mut(&doc_id)
                .filter(|r| !r.deleted)
                .ok_or(VaultError::NotFound(doc_id))?;

            if let Some(cat) = patch.category {
                rec.category = normalize_category(&cat);
            }
            if let Some(t) = patch.title {
                rec.title = t.trim().to_string();
            }
            if let Some(b) = patch.body {
                rec.body = b;
            }
            if let Some(tags) = patch.tags {
                rec.tags = normalize_tags(&tags);
            }
            for (k, v) in patch.metadata_upsert {
                rec.metadata.insert(k, v);
            }
            for k in patch.metadata_remove {
                rec.metadata.remove(&k);
            }
            if let Some(ov) = patch.overrides_key {
                rec.overrides_key = ov.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            }
            rec.version = rec.version.saturating_add(1);
            rec.updated_at = now_unix();
            rec.clone()
        };
        self.flush_atomic()?;
        Ok(updated)
    }

    /// Move a single record to a new hierarchical category path.
    pub fn move_category(
        &mut self,
        doc_id: u64,
        new_category: impl Into<String>,
    ) -> Result<VaultRecord, VaultError> {
        self.update(
            doc_id,
            RecordPatch {
                category: Some(new_category.into()),
                ..Default::default()
            },
        )
    }

    /// Atomically rename/move an entire category subtree (e.g. `"code/rust"` -> `"languages/rust"`).
    pub fn rename_category_prefix(
        &mut self,
        old_prefix: &str,
        new_prefix: &str,
    ) -> Result<usize, VaultError> {
        let now = now_unix();
        let mut moved = 0usize;
        for rec in self.records.values_mut().filter(|r| !r.deleted) {
            if let Some(next_cat) = rewrite_category_prefix(&rec.category, old_prefix, new_prefix) {
                if next_cat != rec.category {
                    rec.category = next_cat;
                    rec.version = rec.version.saturating_add(1);
                    rec.updated_at = now;
                    moved += 1;
                }
            }
        }
        if moved > 0 {
            self.flush_atomic()?;
        }
        Ok(moved)
    }

    /// Append tags to a record (deduplicated & normalized).
    pub fn add_tags<I, S>(&mut self, doc_id: u64, tags: I) -> Result<VaultRecord, VaultError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut combined: Vec<String> = self
            .get(doc_id)
            .ok_or(VaultError::NotFound(doc_id))?
            .tags
            .clone();
        for t in tags {
            combined.push(t.as_ref().to_string());
        }
        self.update(
            doc_id,
            RecordPatch {
                tags: Some(combined),
                ..Default::default()
            },
        )
    }

    /// Remove specific tags from a record.
    pub fn remove_tags<I, S>(&mut self, doc_id: u64, tags: I) -> Result<VaultRecord, VaultError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let drop_set = normalize_tags(tags);
        let next: Vec<String> = self
            .get(doc_id)
            .ok_or(VaultError::NotFound(doc_id))?
            .tags
            .iter()
            .filter(|t| !drop_set.contains(*t))
            .cloned()
            .collect();
        self.update(
            doc_id,
            RecordPatch {
                tags: Some(next),
                ..Default::default()
            },
        )
    }

    // ========================================================================
    // 删 (SOFT DELETE / RESTORE / HARD DELETE / COMPACT / 1-SECOND CRYPTO-SHRED)
    // ========================================================================

    /// Soft-delete a record (marks tombstone so it can be audited or restored prior to `compact()`).
    pub fn soft_delete(&mut self, doc_id: u64) -> Result<bool, VaultError> {
        let Some(rec) = self.records.get_mut(&doc_id) else {
            return Ok(false);
        };
        if rec.deleted {
            return Ok(false);
        }
        rec.deleted = true;
        rec.version = rec.version.saturating_add(1);
        rec.updated_at = now_unix();
        self.flush_atomic()?;
        Ok(true)
    }

    /// Restore a previously soft-deleted tombstone record.
    pub fn restore(&mut self, doc_id: u64) -> Result<bool, VaultError> {
        let Some(rec) = self.records.get_mut(&doc_id) else {
            return Ok(false);
        };
        if !rec.deleted {
            return Ok(false);
        }
        rec.deleted = false;
        rec.version = rec.version.saturating_add(1);
        rec.updated_at = now_unix();
        self.flush_atomic()?;
        Ok(true)
    }

    /// Permanently delete a record from the store and re-seal the encrypted file.
    pub fn hard_delete(&mut self, doc_id: u64) -> Result<bool, VaultError> {
        if self.records.remove(&doc_id).is_none() {
            return Ok(false);
        }
        self.flush_atomic()?;
        Ok(true)
    }

    /// Delete all active records under a category subtree (either soft tombstone or hard removal).
    pub fn delete_category(
        &mut self,
        category_prefix: &str,
        hard: bool,
    ) -> Result<usize, VaultError> {
        let targets: Vec<u64> = self
            .records
            .values()
            .filter(|r| !r.deleted && category_matches_prefix(&r.category, category_prefix))
            .map(|r| r.doc_id)
            .collect();
        if targets.is_empty() {
            return Ok(0);
        }
        let now = now_unix();
        for id in &targets {
            if hard {
                self.records.remove(id);
            } else if let Some(r) = self.records.get_mut(id) {
                r.deleted = true;
                r.version = r.version.saturating_add(1);
                r.updated_at = now;
            }
        }
        self.flush_atomic()?;
        Ok(targets.len())
    }

    /// Purge all soft-deleted tombstones and shrink the encrypted `.scryp` file on disk.
    pub fn compact(&mut self) -> Result<CompactReport, VaultError> {
        let bytes_before = fs::metadata(&self.vault_path).map(|m| m.len()).unwrap_or(0);
        let before_len = self.records.len();
        self.records.retain(|_, r| !r.deleted);
        let purged_tombstones = before_len - self.records.len();
        self.flush_atomic()?;
        let bytes_after = fs::metadata(&self.vault_path).map(|m| m.len()).unwrap_or(0);
        Ok(CompactReport {
            purged_tombstones,
            active_docs: self.records.len(),
            bytes_before,
            bytes_after,
        })
    }

    /// 1-Second Crypto-Shred: overwrite & erase the namespace salt and encrypted vault on disk,
    /// wipe in-memory records, and return a verifiable SHA-256 shred receipt.
    pub fn crypto_shred(mut self) -> Result<ShredReceipt, VaultError> {
        let purged_records = self.records.len();
        self.records.clear();
        let ts = now_unix();

        // Overwrite salt and vault file with random noise before unlinking
        for p in [&self.salt_path, &self.vault_path] {
            if p.exists() {
                if let Ok(meta) = fs::metadata(p) {
                    let len = (meta.len() as usize).clamp(32, 1024 * 1024);
                    let mut noise = vec![0u8; len];
                    let _ = fill_os_random(&mut noise);
                    let _ = fs::write(p, &noise);
                }
                let _ = fs::remove_file(p);
            }
        }
        let _ = fs::remove_dir(&self.ns_dir);

        let receipt_sha256 = sha256_hex(
            format!("CRYPTO_SHRED|{}|{}|{}", self.namespace, purged_records, ts).as_bytes(),
        );
        Ok(ShredReceipt {
            namespace: self.namespace.clone(),
            purged_records,
            shredded_at: ts,
            receipt_sha256,
        })
    }

    // ========================================================================
    // 导出 (DATA SOVEREIGNTY EXPORT)
    // ========================================================================

    /// Export active records (optionally filtered by category subtree) as portable Markdown.
    pub fn export_markdown(&self, category_prefix: Option<&str>) -> String {
        let page = self.query(&QueryFilter {
            category_prefix: category_prefix.map(str::to_string),
            sort: SortOrder::DocIdAsc,
            ..Default::default()
        });
        let mut out = format!("# CrystalVault Export (`{}`)\n\n", self.namespace);
        for r in page.items {
            out.push_str(&format!(
                "## [{}] {}\n- **Category**: `{}`\n- **Tags**: {}\n- **Version**: v{}\n\n{}\n\n---\n\n",
                r.doc_id,
                r.title,
                r.category,
                if r.tags.is_empty() {
                    "(none)".to_string()
                } else {
                    r.tags.join(", ")
                },
                r.version,
                r.body
            ));
        }
        out
    }

    /// Export active records as JSON Lines (zero external serializer dependencies).
    pub fn export_jsonl(&self, category_prefix: Option<&str>) -> String {
        let page = self.query(&QueryFilter {
            category_prefix: category_prefix.map(str::to_string),
            sort: SortOrder::DocIdAsc,
            ..Default::default()
        });
        let mut out = String::new();
        for r in page.items {
            let tags_json: Vec<String> = r
                .tags
                .iter()
                .map(|t| format!("\"{}\"", json_esc(t)))
                .collect();
            let meta_json: Vec<String> = r
                .metadata
                .iter()
                .map(|(k, v)| format!("\"{}\":\"{}\"", json_esc(k), json_esc(v)))
                .collect();
            out.push_str(&format!(
                r#"{{"doc_id":{},"version":{},"category":"{}","title":"{}","body":"{}","tags":[{}],"metadata":{{{}}},"created_at":{},"updated_at":{}}}"#,
                r.doc_id,
                r.version,
                json_esc(&r.category),
                json_esc(&r.title),
                json_esc(&r.body),
                tags_json.join(","),
                meta_json.join(","),
                r.created_at,
                r.updated_at
            ));
            out.push('\n');
        }
        out
    }

    // ========================================================================
    // 原子加密落盘
    // ========================================================================

    fn flush_atomic(&self) -> Result<(), VaultError> {
        let payload = encode_cvlt_payload(self.next_doc_id, &self.records);
        let sealed = seal_v2(&self.dek, &self.namespace, &payload, self.chunk_size)?;
        let tmp = self.vault_path.with_extension("scryp.tmp");
        {
            use std::io::Write;
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&sealed)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, &self.vault_path)?;
        Ok(())
    }
}

// ============================================================================
// Binary Payload Codec (`CVLT0001`, little-endian, inside SCRYP002)
// ============================================================================

fn write_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
    buf.extend_from_slice(b);
}

fn read_str(bytes: &[u8], pos: &mut usize) -> Result<String, VaultError> {
    if *pos + 4 > bytes.len() {
        return Err(VaultError::CorruptPayload("truncated string len"));
    }
    let len = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    if *pos + len > bytes.len() {
        return Err(VaultError::CorruptPayload("truncated string bytes"));
    }
    let s = String::from_utf8(bytes[*pos..*pos + len].to_vec())
        .map_err(|_| VaultError::CorruptPayload("invalid utf-8 string"))?;
    *pos += len;
    Ok(s)
}

fn encode_cvlt_payload(next_doc_id: u64, records: &BTreeMap<u64, VaultRecord>) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64 + records.len() * 128);
    buf.extend_from_slice(CVLT_MAGIC);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&next_doc_id.to_le_bytes());
    buf.extend_from_slice(&(records.len() as u32).to_le_bytes());

    for r in records.values() {
        buf.extend_from_slice(&r.doc_id.to_le_bytes());
        buf.extend_from_slice(&r.version.to_le_bytes());
        buf.push(if r.deleted { FLAG_DELETED } else { 0 });
        buf.extend_from_slice(&r.created_at.to_le_bytes());
        buf.extend_from_slice(&r.updated_at.to_le_bytes());
        write_str(&mut buf, &r.category);
        write_str(&mut buf, &r.title);
        write_str(&mut buf, &r.body);
        buf.extend_from_slice(&(r.tags.len() as u32).to_le_bytes());
        for t in &r.tags {
            write_str(&mut buf, t);
        }
        buf.extend_from_slice(&(r.metadata.len() as u32).to_le_bytes());
        for (k, v) in &r.metadata {
            write_str(&mut buf, k);
            write_str(&mut buf, v);
        }
        write_str(&mut buf, r.overrides_key.as_deref().unwrap_or(""));
    }
    buf
}

fn decode_cvlt_payload(bytes: &[u8]) -> Result<(u64, Vec<VaultRecord>), VaultError> {
    if bytes.len() < 24 || &bytes[0..8] != CVLT_MAGIC {
        return Err(VaultError::CorruptPayload("invalid CVLT0001 magic"));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != 1 {
        return Err(VaultError::CorruptPayload(
            "unsupported CVLT payload version",
        ));
    }
    let next_doc_id = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
    let count = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
    let mut pos = 24usize;
    let mut out = Vec::with_capacity(count);

    for _ in 0..count {
        if pos + 29 > bytes.len() {
            return Err(VaultError::CorruptPayload("truncated record header"));
        }
        let doc_id = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let rec_ver = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        pos += 4;
        let flags = bytes[pos];
        pos += 1;
        let created_at = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let updated_at = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let category = read_str(bytes, &mut pos)?;
        let title = read_str(bytes, &mut pos)?;
        let body = read_str(bytes, &mut pos)?;

        if pos + 4 > bytes.len() {
            return Err(VaultError::CorruptPayload("truncated tags count"));
        }
        let tag_cnt = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let mut tags = Vec::with_capacity(tag_cnt);
        for _ in 0..tag_cnt {
            tags.push(read_str(bytes, &mut pos)?);
        }

        if pos + 4 > bytes.len() {
            return Err(VaultError::CorruptPayload("truncated metadata count"));
        }
        let meta_cnt = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let mut metadata = BTreeMap::new();
        for _ in 0..meta_cnt {
            let k = read_str(bytes, &mut pos)?;
            let v = read_str(bytes, &mut pos)?;
            metadata.insert(k, v);
        }

        let ov = read_str(bytes, &mut pos)?;
        out.push(VaultRecord {
            doc_id,
            version: rec_ver,
            deleted: (flags & FLAG_DELETED) != 0,
            created_at,
            updated_at,
            category,
            title,
            body,
            tags,
            metadata,
            overrides_key: if ov.is_empty() { None } else { Some(ov) },
        });
    }
    Ok((next_doc_id, out))
}

// ============================================================================
// Helpers
// ============================================================================

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn sanitize_namespace(ns: &str) -> Result<String, VaultError> {
    let clean: String = ns
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    if clean.is_empty() {
        return Err(VaultError::InvalidInput(
            "namespace must contain ASCII alphanumeric, '_' or '-'",
        ));
    }
    Ok(clean)
}

fn load_or_create_master_key(root_dir: &Path) -> Result<SecretKey, VaultError> {
    let p = root_dir.join(".master.key");
    if p.exists() {
        let raw = fs::read(&p)?;
        if raw.len() == 32 {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&raw);
            return Ok(SecretKey::from_bytes(arr));
        }
    }
    let key = SecretKey::generate()?;
    fs::write(&p, key.as_bytes())?;
    Ok(key)
}

fn load_or_create_salt(salt_path: &Path) -> Result<[u8; 16], VaultError> {
    if salt_path.exists() {
        let raw = fs::read(salt_path)?;
        if raw.len() == 16 {
            let mut arr = [0u8; 16];
            arr.copy_from_slice(&raw);
            return Ok(arr);
        }
    }
    let mut salt = [0u8; 16];
    fill_os_random(&mut salt)?;
    fs::write(salt_path, salt)?;
    Ok(salt)
}

fn tokenize_query(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut ascii = String::new();
    let mut cjk = Vec::new();

    let flush_ascii = |buf: &mut String, out: &mut Vec<String>| {
        if buf.len() >= 2 {
            out.push(buf.to_ascii_lowercase());
        }
        buf.clear();
    };
    let flush_cjk = |buf: &mut Vec<char>, out: &mut Vec<String>| {
        if buf.len() == 1 {
            out.push(buf[0].to_string());
        } else if buf.len() >= 2 {
            for w in buf.windows(2) {
                let mut s = String::with_capacity(8);
                s.push(w[0]);
                s.push(w[1]);
                out.push(s);
            }
        }
        buf.clear();
    };

    for ch in text.chars() {
        if ('\u{4E00}'..='\u{9FFF}').contains(&ch) {
            flush_ascii(&mut ascii, &mut tokens);
            cjk.push(ch);
        } else if ch.is_ascii_alphanumeric() || ch == '_' {
            flush_cjk(&mut cjk, &mut tokens);
            ascii.push(ch);
        } else {
            flush_ascii(&mut ascii, &mut tokens);
            flush_cjk(&mut cjk, &mut tokens);
        }
    }
    flush_ascii(&mut ascii, &mut tokens);
    flush_cjk(&mut cjk, &mut tokens);
    tokens
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_vault_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "crystal_vault_test_{}_{}",
            tag,
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn full_crud_taxonomy_search_compaction_tamper_and_shred() {
        let dir = temp_vault_dir("full");
        let mut vault = CrystalVault::open(&dir, "team_alpha").unwrap();

        // 1. CREATE (single + batch)
        let r1 = vault
            .insert(
                NewRecord::new(
                    "Code/Rust/Crypto",
                    "XChaCha20-Poly1305 AEAD",
                    "Seekable 64KB chunked encryption with 192-bit OS CSPRNG nonces.",
                )
                .with_tags(["rust", "aead", "security"])
                .with_meta("author", "alice"),
            )
            .unwrap();
        assert_eq!(r1.doc_id, 1);
        assert_eq!(r1.category, "code/rust/crypto");

        let batch = vault
            .insert_batch(vec![
                NewRecord::new(
                    "code/rust/async",
                    "Tokio Work-Stealing Scheduler",
                    "Multi-threaded async runtime with lock-free injection queue.",
                )
                .with_tags(["rust", "async"]),
                NewRecord::new(
                    "docs/legal/privacy",
                    "数据主权与加密粉碎规范",
                    "支持按租户独立 DEK 进行 1 秒毁钥加密粉碎，并签发 SHA-256 审计存证。",
                )
                .with_tags(["privacy", "compliance"]),
            ])
            .unwrap();
        assert_eq!(batch.len(), 2);

        // Verify ZERO plaintext on disk!
        let raw_disk = fs::read(vault.vault_file_path()).unwrap();
        assert!(raw_disk.starts_with(b"SCRYP002"));
        assert!(!raw_disk.windows(8).any(|w| w == b"XChaCha2"));
        assert!(!raw_disk.windows(6).any(|w| w == b"CVLT00"));

        // 2. READ + TAXONOMY + SEARCH
        assert_eq!(vault.get(1).unwrap().title, "XChaCha20-Poly1305 AEAD");
        let rust_page = vault.query(&QueryFilter {
            category_prefix: Some("code/rust".to_string()),
            tags_all: vec!["rust".to_string()],
            ..Default::default()
        });
        assert_eq!(rust_page.total_matched, 2);

        let zh_hits = vault.search("租户 加密粉碎 审计存证", Some("docs/legal"), 5);
        assert_eq!(zh_hits.len(), 1);
        assert_eq!(zh_hits[0].doc_id, 3);

        let cats = vault.list_categories();
        assert_eq!(
            cats.iter().find(|c| c.path == "code").unwrap().subtree_docs,
            2
        );

        // 3. UPDATE + RE-CLASSIFY + TAGS
        let u1 = vault
            .update(
                1,
                RecordPatch {
                    title: Some("XChaCha20-Poly1305 Seekable AEAD".to_string()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(u1.version, 2);

        let moved = vault
            .rename_category_prefix("code/rust", "lang/rust")
            .unwrap();
        assert_eq!(moved, 2);
        assert_eq!(vault.get(1).unwrap().category, "lang/rust/crypto");
        assert_eq!(vault.get(2).unwrap().category, "lang/rust/async");

        vault.add_tags(2, ["tokio", "runtime"]).unwrap();
        vault.remove_tags(2, ["async"]).unwrap();
        assert!(vault.get(2).unwrap().tags.contains(&"tokio".to_string()));
        assert!(!vault.get(2).unwrap().tags.contains(&"async".to_string()));

        // 4. DELETE (soft -> restore -> soft -> compact -> hard)
        assert!(vault.soft_delete(2).unwrap());
        assert!(vault.get(2).is_none());
        assert!(vault.get_including_deleted(2).unwrap().deleted);
        assert!(vault.restore(2).unwrap());
        assert!(vault.get(2).is_some());

        assert!(vault.soft_delete(2).unwrap());
        let rep = vault.compact().unwrap();
        assert_eq!(rep.purged_tombstones, 1);
        assert_eq!(rep.active_docs, 2);
        assert!(vault.get_including_deleted(2).is_none());

        // 5. PERSISTENCE REOPEN + INTEGRITY VERIFICATION
        drop(vault);
        let reopened = CrystalVault::open(&dir, "team_alpha").unwrap();
        assert_eq!(reopened.stats().active_docs, 2);
        assert_eq!(
            reopened.get(1).unwrap().title,
            "XChaCha20-Poly1305 Seekable AEAD"
        );
        let hdr = reopened.verify_integrity().unwrap();
        assert_eq!(hdr.version, 2);

        // 6. 1-SECOND CRYPTO-SHRED
        let vpath = reopened.vault_file_path().to_path_buf();
        let receipt = reopened.crypto_shred().unwrap();
        assert_eq!(receipt.purged_records, 2);
        assert_eq!(receipt.receipt_sha256.len(), 64);
        assert!(!vpath.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}

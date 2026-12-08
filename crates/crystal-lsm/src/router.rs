// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-RAM 64-bucket `GLOBAL_TERM_ROUTER.cidx` (`CKGRTR01`), `GLOBAL_BLOOM.cidx` (`CKGBLM01`),
//! multi-shard BM25 search, and `O(1)` random-access cold retrieval (plaintext & SCRYP002 encrypted).

use crate::codec::{
    BLOOM_BYTES, bloom_contains, crc32c, fnv1a_64, read_varint_u32, tokenize_bilingual,
};
use crate::shard::{
    ColdDocument, MAGIC_HOT_V2, MAGIC_POST_V2, ShardEncryption, ShardMeta, load_shard_manifest,
    read_cold_doc_random_access, verify_shard_integrity,
};
use crystal_vault::category_matches_prefix;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const MAGIC_GLOBAL_BLOOM: &[u8; 8] = b"CKGBLM01";
pub const MAGIC_GLOBAL_TERM_ROUTER: &[u8; 8] = b"CKGRTR01";
pub const ROUTER_BUCKETS: usize = 64;

/// Deterministic manifest fingerprint; invalidates stale router/bloom automatically if shards changed.
pub fn manifest_fingerprint(shards: &[ShardMeta]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for s in shards {
        for b in s.shard_id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for b in s.doc_count.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for b in s.distinct_terms.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Build contiguous `GLOBAL_BLOOM.cidx` strip (8 KiB/shard) for fast shard pruning.
pub fn build_global_bloom(data_dir: &Path) -> io::Result<(usize, u64, f64)> {
    let t0 = Instant::now();
    let shards = load_shard_manifest(data_dir)?;
    let fp = manifest_fingerprint(&shards);
    let out_path = data_dir.join("GLOBAL_BLOOM.cidx");
    let tmp_path = data_dir.join("GLOBAL_BLOOM.cidx.tmp");

    {
        let mut bw = BufWriter::with_capacity(1024 * 1024, File::create(&tmp_path)?);
        bw.write_all(MAGIC_GLOBAL_BLOOM)?;
        bw.write_all(&(shards.len() as u32).to_le_bytes())?;
        bw.write_all(&fp.to_le_bytes())?;
        let mut hdr = [0u8; 24];
        let mut bloom = [0u8; BLOOM_BYTES];
        for meta in &shards {
            let hot_path = data_dir.join("segments").join(&meta.name).join("hot.cidx");
            if let Ok(mut f) = File::open(&hot_path) {
                if f.read_exact(&mut hdr).is_ok()
                    && &hdr[0..8] == MAGIC_HOT_V2
                    && f.read_exact(&mut bloom).is_ok()
                {
                    bw.write_all(&bloom)?;
                    continue;
                }
            }
            bw.write_all(&[0xFFu8; BLOOM_BYTES])?;
        }
        bw.flush()?;
    }
    fs::rename(&tmp_path, &out_path)?;
    let bytes = fs::metadata(&out_path)?.len();
    Ok((shards.len(), bytes, t0.elapsed().as_secs_f64() * 1000.0))
}

#[derive(Debug, Clone)]
pub struct TermRouterBuildReport {
    pub shards_indexed: usize,
    pub unique_term_hashes: u64,
    pub total_postings: u64,
    pub router_bytes: u64,
    pub elapsed_secs: f64,
}

/// Build zero-RAM 64-bucket sorted exact disk router `GLOBAL_TERM_ROUTER.cidx` (`CKGRTR01`).
/// At query time, only 788 bytes of bucket directory headers stay in RAM!
pub fn build_global_term_router(data_dir: &Path) -> io::Result<TermRouterBuildReport> {
    let t0 = Instant::now();
    let shards = load_shard_manifest(data_dir)?;
    let fp = manifest_fingerprint(&shards);

    // 64 independent sorted buckets: term_hash -> sorted Vec<shard_idx: u32>
    let mut buckets: Vec<BTreeMap<u64, Vec<u32>>> =
        (0..ROUTER_BUCKETS).map(|_| BTreeMap::new()).collect();

    for (s_idx, meta) in shards.iter().enumerate() {
        let post_path = data_dir
            .join("segments")
            .join(&meta.name)
            .join("warm.cpost");
        if let Ok(terms) = read_warm_dictionary_terms(&post_path) {
            let sid = s_idx as u32;
            for t in terms {
                let th = fnv1a_64(t.as_bytes());
                let b = (th as usize) & (ROUTER_BUCKETS - 1);
                let list = buckets[b].entry(th).or_default();
                if list.last().copied() != Some(sid) {
                    list.push(sid);
                }
            }
        }
    }

    let out_path = data_dir.join("GLOBAL_TERM_ROUTER.cidx");
    let tmp_path = data_dir.join("GLOBAL_TERM_ROUTER.cidx.tmp");
    let header_len = 20 + ROUTER_BUCKETS * 12; // 788 bytes exact
    let mut bucket_meta = [(0u64, 0u32); ROUTER_BUCKETS];
    let mut unique_terms = 0u64;
    let mut total_postings = 0u64;

    {
        let mut f = BufWriter::with_capacity(2 * 1024 * 1024, File::create(&tmp_path)?);
        f.write_all(&vec![0u8; header_len])?;
        let mut cur_off = header_len as u64;

        for (b_idx, map) in buckets.iter().enumerate() {
            let mut dir_entries: Vec<(u64, u64, u32)> = Vec::with_capacity(map.len());
            for (&th, sids) in map {
                unique_terms += 1;
                total_postings += sids.len() as u64;
                let list_off = cur_off;
                let mut enc = Vec::with_capacity(sids.len() * 2 + 4);
                let mut prev = 0u32;
                for &sid in sids {
                    crate::codec::write_varint_u32(&mut enc, sid - prev);
                    prev = sid;
                }
                f.write_all(&enc)?;
                cur_off += enc.len() as u64;
                dir_entries.push((th, list_off, enc.len() as u32));
            }
            let dir_off = cur_off;
            let count = dir_entries.len() as u32;
            for (th, list_off, list_len) in dir_entries {
                f.write_all(&th.to_le_bytes())?;
                f.write_all(&list_off.to_le_bytes())?;
                f.write_all(&list_len.to_le_bytes())?;
                cur_off += 20;
            }
            bucket_meta[b_idx] = (dir_off, count);
        }
        f.flush()?;

        // Backfill 788-byte header
        let mut inner = f.into_inner()?;
        inner.seek(SeekFrom::Start(0))?;
        inner.write_all(MAGIC_GLOBAL_TERM_ROUTER)?;
        inner.write_all(&1u32.to_le_bytes())?;
        inner.write_all(&fp.to_le_bytes())?;
        for (dir_off, cnt) in bucket_meta {
            inner.write_all(&dir_off.to_le_bytes())?;
            inner.write_all(&cnt.to_le_bytes())?;
        }
        inner.flush()?;
    }

    fs::rename(&tmp_path, &out_path)?;
    let router_bytes = fs::metadata(&out_path)?.len();
    Ok(TermRouterBuildReport {
        shards_indexed: shards.len(),
        unique_term_hashes: unique_terms,
        total_postings,
        router_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Read all dictionary terms sequentially from `warm.cpost`.
fn read_warm_dictionary_terms(post_path: &Path) -> io::Result<Vec<String>> {
    let mut f = BufReader::with_capacity(64 * 1024, File::open(post_path)?);
    let mut hdr = [0u8; 28];
    f.read_exact(&mut hdr)?;
    if &hdr[0..8] != MAGIC_POST_V2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid CRYSPOST magic",
        ));
    }
    let dict_off = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    let num_terms = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
    f.seek(SeekFrom::Start(dict_off))?;

    let mut out = Vec::with_capacity(num_terms);
    let mut b2 = [0u8; 2];
    let mut skip16 = [0u8; 16];
    let mut tbuf = Vec::with_capacity(64);
    for _ in 0..num_terms {
        f.read_exact(&mut b2)?;
        let tlen = u16::from_le_bytes(b2) as usize;
        tbuf.resize(tlen, 0);
        f.read_exact(&mut tbuf)?;
        f.read_exact(&mut skip16)?;
        if let Ok(s) = std::str::from_utf8(&tbuf) {
            out.push(s.to_string());
        }
    }
    Ok(out)
}

/// Zero-RAM handle to `GLOBAL_TERM_ROUTER.cidx` (788 bytes resident).
pub struct GlobalTermRouter {
    path: PathBuf,
    buckets: [(u64, u32); ROUTER_BUCKETS],
}

impl GlobalTermRouter {
    pub fn open_if_valid(data_dir: &Path, shards: &[ShardMeta]) -> Option<Self> {
        let path = data_dir.join("GLOBAL_TERM_ROUTER.cidx");
        let mut f = File::open(&path).ok()?;
        let mut hdr = [0u8; 20 + ROUTER_BUCKETS * 12];
        f.read_exact(&mut hdr).ok()?;
        if &hdr[0..8] != MAGIC_GLOBAL_TERM_ROUTER {
            return None;
        }
        let fp = u64::from_le_bytes(hdr[12..20].try_into().unwrap());
        if fp != manifest_fingerprint(shards) {
            return None;
        }
        let mut buckets = [(0u64, 0u32); ROUTER_BUCKETS];
        for (i, slot) in buckets.iter_mut().enumerate() {
            let off = 20 + i * 12;
            let dir_off = u64::from_le_bytes(hdr[off..off + 8].try_into().unwrap());
            let cnt = u32::from_le_bytes(hdr[off + 8..off + 12].try_into().unwrap());
            *slot = (dir_off, cnt);
        }
        Some(Self { path, buckets })
    }

    /// O(log(V/64)) disk binary search returning exact shard indices containing `term`.
    pub fn lookup_shards(&self, term: &str) -> io::Result<Vec<u32>> {
        let th = fnv1a_64(term.as_bytes());
        let (dir_off, count) = self.buckets[(th as usize) & (ROUTER_BUCKETS - 1)];
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut f = File::open(&self.path)?;
        let mut lo = 0u64;
        let mut hi = count as u64;
        let mut ent = [0u8; 20];

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            f.seek(SeekFrom::Start(dir_off + mid * 20))?;
            f.read_exact(&mut ent)?;
            let cur_h = u64::from_le_bytes(ent[0..8].try_into().unwrap());
            if cur_h == th {
                let list_off = u64::from_le_bytes(ent[8..16].try_into().unwrap());
                let list_len = u32::from_le_bytes(ent[16..20].try_into().unwrap()) as usize;
                f.seek(SeekFrom::Start(list_off))?;
                let mut raw = vec![0u8; list_len];
                f.read_exact(&mut raw)?;
                let mut out = Vec::new();
                let mut pos = 0usize;
                let mut prev = 0u32;
                while pos < raw.len() {
                    let Some(delta) = read_varint_u32(&raw, &mut pos) else {
                        break;
                    };
                    prev = prev.wrapping_add(delta);
                    out.push(prev);
                }
                return Ok(out);
            } else if cur_h < th {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(Vec::new())
    }
}

#[derive(Debug, Clone)]
pub struct LsmSearchHit {
    pub shard_id: u32,
    pub shard_name: String,
    pub source_tag: String,
    pub local_idx: u32,
    pub doc_id: u32,
    pub category: String,
    pub score: f32,
    pub matched_terms: usize,
    pub title: String,
    pub snippet: String,
}

#[derive(Debug, Clone)]
pub struct LsmQueryReport {
    pub query: String,
    pub total_shards: usize,
    pub skipped_shards: usize,
    pub probed_shards: usize,
    pub used_term_router: bool,
    pub query_ms: f64,
    pub hits: Vec<LsmSearchHit>,
}

#[derive(Debug, Clone)]
pub struct LsmStoreStats {
    pub total_shards: usize,
    pub encrypted_shards: usize,
    pub total_docs: u64,
    pub total_tokens: u64,
    pub raw_bytes: u64,
    pub hot_bytes: u64,
    pub warm_bytes: u64,
    pub cold_bytes: u64,
    pub cold_compression_ratio: f64,
    pub has_valid_router: bool,
}

/// Fast, constant-memory multi-shard LSM reader supporting both plaintext & `SCRYP002` encrypted shards.
pub struct CrystalLsmReader {
    data_dir: PathBuf,
    shards: Vec<ShardMeta>,
    blooms: Vec<[u8; BLOOM_BYTES]>,
    router: Option<GlobalTermRouter>,
    encryption: Option<ShardEncryption>,
}

impl CrystalLsmReader {
    pub fn open(data_dir: impl AsRef<Path>) -> io::Result<Self> {
        Self::open_with_encryption(data_dir, None)
    }

    pub fn open_with_encryption(
        data_dir: impl AsRef<Path>,
        encryption: Option<ShardEncryption>,
    ) -> io::Result<Self> {
        let dir = data_dir.as_ref().to_path_buf();
        let shards = load_shard_manifest(&dir)?;
        let router = GlobalTermRouter::open_if_valid(&dir, &shards);
        let blooms = load_or_fallback_blooms(&dir, &shards);
        Ok(Self {
            data_dir: dir,
            shards,
            blooms,
            router,
            encryption,
        })
    }

    pub fn shards(&self) -> &[ShardMeta] {
        &self.shards
    }

    pub fn stats(&self) -> LsmStoreStats {
        let mut docs = 0u64;
        let mut tokens = 0u64;
        let mut raw = 0u64;
        let mut hot = 0u64;
        let mut warm = 0u64;
        let mut cold = 0u64;
        let mut enc_cnt = 0usize;
        for s in &self.shards {
            docs += s.doc_count as u64;
            tokens += s.total_tokens;
            raw += s.raw_bytes;
            hot += s.hot_bytes;
            warm += s.warm_post_bytes;
            cold += s.cold_n0_bytes;
            if s.encrypted_cold {
                enc_cnt += 1;
            }
        }
        LsmStoreStats {
            total_shards: self.shards.len(),
            encrypted_shards: enc_cnt,
            total_docs: docs,
            total_tokens: tokens,
            raw_bytes: raw,
            hot_bytes: hot,
            warm_bytes: warm,
            cold_bytes: cold,
            cold_compression_ratio: raw as f64 / cold.max(1) as f64,
            has_valid_router: self.router.is_some(),
        }
    }

    /// O(1) random-access cold document read by `(shard_id, local_idx)`.
    pub fn zoom_doc(&self, shard_id: u32, local_idx: u32) -> io::Result<ColdDocument> {
        let meta = self
            .shards
            .iter()
            .find(|s| s.shard_id == shard_id)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("shard_id {} not found", shard_id),
                )
            })?;
        let seg_dir = self.data_dir.join("segments").join(&meta.name);
        read_cold_doc_random_access(&seg_dir, local_idx, self.encryption.as_ref())
    }

    /// Full integrity audit across every shard (`hot.cidx` + `warm.cpost` + `cold_n0.crys[.scryp]`).
    pub fn verify_all(&self) -> io::Result<usize> {
        for meta in &self.shards {
            let seg_dir = self.data_dir.join("segments").join(&meta.name);
            verify_shard_integrity(&seg_dir, self.encryption.as_ref())?;
        }
        Ok(self.shards.len())
    }

    /// Multi-shard BM25 search with optional `source_prefix` and hierarchical `category_prefix` filters.
    pub fn search(
        &self,
        query: &str,
        source_prefix: Option<&str>,
        category_prefix: Option<&str>,
        top_k: usize,
    ) -> io::Result<LsmQueryReport> {
        let t0 = Instant::now();
        let mut q_terms = tokenize_bilingual(query);
        q_terms.sort();
        q_terms.dedup();
        if q_terms.is_empty() || self.shards.is_empty() || top_k == 0 {
            return Ok(LsmQueryReport {
                query: query.to_string(),
                total_shards: self.shards.len(),
                skipped_shards: self.shards.len(),
                probed_shards: 0,
                used_term_router: self.router.is_some(),
                query_ms: t0.elapsed().as_secs_f64() * 1000.0,
                hits: Vec::new(),
            });
        }

        // Candidate shard pruning via zero-RAM exact Term Router or Bloom strip
        let mut cand_map: HashMap<usize, Vec<usize>> = HashMap::new();
        let used_router = if let Some(ref r) = self.router {
            for (ti, term) in q_terms.iter().enumerate() {
                if let Ok(sids) = r.lookup_shards(term) {
                    for sid in sids {
                        let s_idx = sid as usize;
                        if s_idx < self.shards.len() {
                            if let Some(sp) = source_prefix {
                                if !self.shards[s_idx].source_tag.starts_with(sp) {
                                    continue;
                                }
                            }
                            cand_map.entry(s_idx).or_default().push(ti);
                        }
                    }
                }
            }
            true
        } else {
            for (s_idx, meta) in self.shards.iter().enumerate() {
                if let Some(sp) = source_prefix {
                    if !meta.source_tag.starts_with(sp) {
                        continue;
                    }
                }
                let bloom = &self.blooms[s_idx];
                let mut matched_ti = Vec::new();
                for (ti, term) in q_terms.iter().enumerate() {
                    if bloom_contains(bloom, term.as_bytes()) {
                        matched_ti.push(ti);
                    }
                }
                if !matched_ti.is_empty() {
                    cand_map.insert(s_idx, matched_ti);
                }
            }
            false
        };

        // Prioritize shards matching more query terms first (AND-first pruning, OR-fallback)
        let mut cand_list: Vec<(usize, Vec<usize>)> = cand_map.into_iter().collect();
        cand_list.sort_by_key(|a| std::cmp::Reverse(a.1.len()));

        let fetch_limit = if category_prefix.is_some() {
            top_k * 4
        } else {
            top_k * 2
        };

        let max_matched = cand_list.first().map(|(_, v)| v.len()).unwrap_or(0);
        let mut scored: Vec<(f32, usize, usize, u32)> = Vec::new();
        let mut probed = 0usize;

        // Tier 1: probe shards matching the maximum number of query terms
        for (s_idx, term_idxs) in &cand_list {
            if max_matched >= 2 && term_idxs.len() < max_matched {
                break;
            }
            let meta = &self.shards[*s_idx];
            let post_path = self
                .data_dir
                .join("segments")
                .join(&meta.name)
                .join("warm.cpost");
            probe_shard_postings(
                &post_path,
                meta,
                *s_idx,
                &q_terms,
                term_idxs,
                fetch_limit,
                &mut scored,
            );
            probed += 1;
        }

        // Tier 2 (OR fallback): only probe partial-match shards if Tier 1 returned fewer than top_k docs
        if max_matched >= 2 && scored.len() < top_k {
            for (s_idx, term_idxs) in &cand_list {
                if term_idxs.len() >= max_matched {
                    continue;
                }
                let meta = &self.shards[*s_idx];
                let post_path = self
                    .data_dir
                    .join("segments")
                    .join(&meta.name)
                    .join("warm.cpost");
                probe_shard_postings(
                    &post_path,
                    meta,
                    *s_idx,
                    &q_terms,
                    term_idxs,
                    fetch_limit,
                    &mut scored,
                );
                probed += 1;
                if scored.len() >= fetch_limit && probed >= 32 {
                    break;
                }
            }
        }
        let skipped = self.shards.len().saturating_sub(probed);

        scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.total_cmp(&a.0)));

        let mut hits = Vec::with_capacity(top_k);
        for (sc, mt, s_idx, lid) in scored {
            if hits.len() >= top_k {
                break;
            }
            let meta = &self.shards[s_idx];
            let seg_dir = self.data_dir.join("segments").join(&meta.name);
            if let Ok(doc) = read_cold_doc_random_access(&seg_dir, lid, self.encryption.as_ref()) {
                if let Some(cat_pre) = category_prefix {
                    if !category_matches_prefix(&doc.category, cat_pre) {
                        continue;
                    }
                }
                let snippet: String = doc.body.chars().take(180).collect();
                hits.push(LsmSearchHit {
                    shard_id: meta.shard_id,
                    shard_name: meta.name.clone(),
                    source_tag: meta.source_tag.clone(),
                    local_idx: lid,
                    doc_id: doc.doc_id,
                    category: doc.category,
                    score: sc,
                    matched_terms: mt,
                    title: doc.title,
                    snippet,
                });
            }
        }

        Ok(LsmQueryReport {
            query: query.to_string(),
            total_shards: self.shards.len(),
            skipped_shards: skipped,
            probed_shards: probed,
            used_term_router: used_router,
            query_ms: t0.elapsed().as_secs_f64() * 1000.0,
            hits,
        })
    }
}

fn load_or_fallback_blooms(data_dir: &Path, shards: &[ShardMeta]) -> Vec<[u8; BLOOM_BYTES]> {
    let gb_path = data_dir.join("GLOBAL_BLOOM.cidx");
    if let Ok(mut f) = File::open(&gb_path) {
        let mut hdr = [0u8; 20];
        if f.read_exact(&mut hdr).is_ok() && &hdr[0..8] == MAGIC_GLOBAL_BLOOM {
            let cnt = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
            let fp = u64::from_le_bytes(hdr[12..20].try_into().unwrap());
            if cnt == shards.len() && fp == manifest_fingerprint(shards) {
                let mut out = Vec::with_capacity(cnt);
                let mut ok = true;
                for _ in 0..cnt {
                    let mut b = [0u8; BLOOM_BYTES];
                    if f.read_exact(&mut b).is_err() {
                        ok = false;
                        break;
                    }
                    out.push(b);
                }
                if ok {
                    return out;
                }
            }
        }
    }
    let mut out = Vec::with_capacity(shards.len());
    let mut hdr = [0u8; 24];
    for meta in shards {
        let mut b = [0xFFu8; BLOOM_BYTES];
        let p = data_dir.join("segments").join(&meta.name).join("hot.cidx");
        if let Ok(mut f) = File::open(&p) {
            if f.read_exact(&mut hdr).is_ok() && &hdr[0..8] == MAGIC_HOT_V2 {
                let _ = f.read_exact(&mut b);
            }
        }
        out.push(b);
    }
    out
}

fn probe_shard_postings(
    post_path: &Path,
    meta: &ShardMeta,
    s_idx: usize,
    q_terms: &[String],
    term_idxs: &[usize],
    limit: usize,
    out: &mut Vec<(f32, usize, usize, u32)>,
) {
    let Ok(mut pf) = File::open(post_path) else {
        return;
    };
    let n_docs = meta.doc_count.max(1) as f32;
    let k1 = 1.5f32;
    let mut doc_scores: HashMap<u32, (f32, usize)> = HashMap::new();

    for &ti in term_idxs {
        let term = &q_terms[ti];
        if let Ok(Some((df, posting))) = lookup_term_posting_disk(&mut pf, term) {
            let idf = (((n_docs - df as f32 + 0.5) / (df as f32 + 0.5)) + 1.0)
                .ln()
                .max(0.1);
            for (lid, tf) in posting {
                let tf_f = tf as f32;
                let sc = idf * (tf_f * (k1 + 1.0) / (tf_f + k1));
                let ent = doc_scores.entry(lid).or_insert((0.0, 0));
                ent.0 += sc;
                ent.1 += 1;
            }
        }
    }

    let mut local: Vec<(f32, usize, u32)> = doc_scores
        .into_iter()
        .map(|(lid, (sc, mt))| (sc, mt, lid))
        .collect();
    local.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.total_cmp(&a.0)));
    local.truncate(limit);
    for (sc, mt, lid) in local {
        out.push((sc, mt, s_idx, lid));
    }
}

type TermPostingResult = Option<(u32, Vec<(u32, u32)>)>;

/// O(log V) disk binary search on `warm.cpost` reading ONLY the requested term's Delta-Varint list.
fn lookup_term_posting_disk(pf: &mut File, target: &str) -> io::Result<TermPostingResult> {
    pf.seek(SeekFrom::Start(0))?;
    let mut hdr = [0u8; 28];
    pf.read_exact(&mut hdr)?;
    if &hdr[0..8] != MAGIC_POST_V2 {
        return Ok(None);
    }
    let num_terms = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as u64;
    let off_tbl = u64::from_le_bytes(hdr[20..28].try_into().unwrap());
    if num_terms == 0 {
        return Ok(None);
    }

    let mut lo = 0u64;
    let mut hi = num_terms;
    let mut b8 = [0u8; 8];
    let mut b2 = [0u8; 2];
    let mut tbuf = Vec::with_capacity(64);
    let mut meta16 = [0u8; 16];

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        pf.seek(SeekFrom::Start(off_tbl + mid * 8))?;
        pf.read_exact(&mut b8)?;
        let entry_off = u64::from_le_bytes(b8);
        pf.seek(SeekFrom::Start(entry_off))?;
        pf.read_exact(&mut b2)?;
        let tlen = u16::from_le_bytes(b2) as usize;
        tbuf.resize(tlen, 0);
        pf.read_exact(&mut tbuf)?;

        let cur = std::str::from_utf8(&tbuf).unwrap_or("");
        match cur.cmp(target) {
            std::cmp::Ordering::Equal => {
                pf.read_exact(&mut meta16)?;
                let blob_off = u64::from_le_bytes(meta16[0..8].try_into().unwrap());
                let blob_len = u32::from_le_bytes(meta16[8..12].try_into().unwrap()) as usize;
                let df = u32::from_le_bytes(meta16[12..16].try_into().unwrap());
                pf.seek(SeekFrom::Start(blob_off))?;
                let mut blob = vec![0u8; blob_len];
                pf.read_exact(&mut blob)?;
                let mut pos = 0usize;
                let mut prev = 0u32;
                let mut list = Vec::with_capacity(df as usize);
                while pos < blob.len() {
                    let Some(delta) = read_varint_u32(&blob, &mut pos) else {
                        break;
                    };
                    let Some(tf) = read_varint_u32(&blob, &mut pos) else {
                        break;
                    };
                    prev = prev.wrapping_add(delta);
                    list.push((prev, tf));
                }
                return Ok(Some((df, list)));
            }
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
        }
    }
    Ok(None)
}

/// Patch `shard_id` in place at bytes `8..12` of `hot.cidx` and refresh its trailing CRC32C.
pub(crate) fn patch_hot_shard_id_and_crc(hot_path: &Path, new_shard_id: u32) -> io::Result<()> {
    let mut raw = fs::read(hot_path)?;
    if raw.len() < 28 + BLOOM_BYTES || &raw[0..8] != MAGIC_HOT_V2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "hot.cidx invalid header during shard_id patch",
        ));
    }
    raw[8..12].copy_from_slice(&new_shard_id.to_le_bytes());
    let payload_len = raw.len() - 4;
    let new_crc = crc32c(&raw[..payload_len]);
    raw[payload_len..].copy_from_slice(&new_crc.to_le_bytes());
    fs::write(hot_path, &raw)
}

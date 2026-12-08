// SPDX-License-Identifier: MIT OR Apache-2.0
//! 3-Tier Immutable LSM Shards with 64 KiB Grouped-Block Cold Compression (`CRYSN0S3`),
//! Optional `SCRYP002` Seekable Encrypted Cold Layer, CRC32C Integrity Footers,
//! Atomic `SHARD_MANIFEST.cman`, and Cross-Shard 128-bit Deduplication (`DEDUP_INDEX.cidx`).

use crate::codec::{
    BLOOM_BYTES, bloom_insert, crc32c, fast_lz77_compress, fast_lz77_decompress, fnv1a_64,
    normalized_content_fp128, slice_utf8_prefix, tokenize_bilingual, write_varint_u32,
};
use crystal_vault::{
    AeadCipher, BlockStorage, EnvelopeCrypto, EnvelopeReader, LocalFsStorage, PureRustXChaCha20,
    normalize_category, read_envelope, write_envelope,
};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

pub const MAGIC_HOT_V2: &[u8; 8] = b"CRYSHS02";
pub const MAGIC_POST_V2: &[u8; 8] = b"CRYSPOST";
pub const MAGIC_COLD_V3: &[u8; 8] = b"CRYSN0S3";
pub const MAGIC_DEDUP: &[u8; 8] = b"CKDEDUP1";

pub const CODEC_RAW: u8 = 0;
pub const CODEC_FAST_LZ77: u8 = 1;
pub const COLD_FLAG_ENCRYPTED_SCRYP002: u8 = 0x01;
pub const TARGET_COLD_BLOCK_BYTES: usize = 65_536; // 64 KiB grouped block

/// Optional encryption settings for sealing `cold_n0.crys` inside `SCRYP002` seekable AEAD
/// (type alias of `crystal_vault::EnvelopeCrypto` for unified SPI across all CrystalStore crates).
pub type ShardEncryption = EnvelopeCrypto;

/// Input document fed into `LsmShardWriter`.
#[derive(Clone, Debug)]
pub struct LsmDocInput {
    pub category: String,
    pub title: String,
    pub body: String,
    pub tag: String,
}

impl LsmDocInput {
    pub fn new(
        category: impl Into<String>,
        title: impl Into<String>,
        body: impl Into<String>,
    ) -> Self {
        Self {
            category: category.into(),
            title: title.into(),
            body: body.into(),
            tag: String::new(),
        }
    }

    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.tag = tag.into();
        self
    }
}

/// Decoded cold document returned by `O(1)` random-access `read_cold_doc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdDocument {
    pub doc_id: u32,
    pub category: String,
    pub title: String,
    pub tag: String,
    pub body: String,
}

/// Lightweight manifest row persisted in `SHARD_MANIFEST.cman`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardMeta {
    pub shard_id: u32,
    pub name: String,
    pub source_tag: String,
    pub doc_count: u32,
    pub total_tokens: u64,
    pub raw_bytes: u64,
    pub hot_bytes: u64,
    pub warm_post_bytes: u64,
    pub cold_n0_bytes: u64,
    pub distinct_terms: u32,
    pub encrypted_cold: bool,
}

pub fn sanitize_tag(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out = "general".to_string();
    }
    out.truncate(40);
    out
}

/// Streaming constant-memory (<256 MB RAM) immutable LSM shard writer.
pub struct LsmShardWriter {
    data_dir: PathBuf,
    source_tag: String,
    flush_docs: usize,
    flush_raw_bytes: u64,
    next_shard_id: u32,
    next_doc_id: u32,
    encryption: Option<ShardEncryption>,
    mem_docs: Vec<(u32, LsmDocInput)>,
    mem_raw_bytes: u64,
    seen_fp128: HashSet<u128>,
    pending_new_fps: Vec<u128>,
    pub flushed_shards: Vec<ShardMeta>,
    pub total_docs_written: u64,
    pub total_raw_bytes_written: u64,
    pub duplicates_skipped: u64,
}

impl LsmShardWriter {
    /// Open or resume streaming writes into `data_dir` (loads existing manifest & 128-bit dedup index).
    pub fn open(
        data_dir: impl AsRef<Path>,
        source_tag: &str,
        flush_docs: usize,
    ) -> io::Result<Self> {
        Self::open_with_options(data_dir, source_tag, flush_docs, None)
    }

    /// Open with optional `SCRYP002` seekable cold-layer encryption.
    pub fn open_with_options(
        data_dir: impl AsRef<Path>,
        source_tag: &str,
        flush_docs: usize,
        encryption: Option<ShardEncryption>,
    ) -> io::Result<Self> {
        let dir = data_dir.as_ref();
        fs::create_dir_all(dir.join("segments"))?;
        let existing = load_shard_manifest(dir).unwrap_or_default();
        let next_shard_id = existing.iter().map(|m| m.shard_id).max().unwrap_or(0) + 1;
        let existing_docs: u64 = existing.iter().map(|m| m.doc_count as u64).sum();
        let next_doc_id = (existing_docs as u32).saturating_add(1);
        let seen_fp128 = load_dedup_index(dir).unwrap_or_default();

        Ok(Self {
            data_dir: dir.to_path_buf(),
            source_tag: sanitize_tag(source_tag),
            flush_docs: flush_docs.max(16),
            flush_raw_bytes: 32 * 1024 * 1024,
            next_shard_id,
            next_doc_id,
            encryption,
            mem_docs: Vec::with_capacity(flush_docs.min(16_384)),
            mem_raw_bytes: 0,
            seen_fp128,
            pending_new_fps: Vec::with_capacity(flush_docs.min(16_384)),
            flushed_shards: Vec::new(),
            total_docs_written: 0,
            total_raw_bytes_written: 0,
            duplicates_skipped: 0,
        })
    }

    /// Push a single document; skips duplicates automatically via 128-bit normalized fingerprint.
    pub fn push_doc(&mut self, mut doc: LsmDocInput) -> io::Result<Option<ShardMeta>> {
        let fp = normalized_content_fp128(&doc.title, &doc.body);
        if !self.seen_fp128.insert(fp) {
            self.duplicates_skipped += 1;
            return Ok(None);
        }
        doc.category = normalize_category(&doc.category);
        self.pending_new_fps.push(fp);

        let doc_id = self.next_doc_id;
        self.next_doc_id = self.next_doc_id.wrapping_add(1);
        let raw_len =
            (doc.category.len() + doc.title.len() + doc.tag.len() + doc.body.len()) as u64;
        self.mem_raw_bytes += raw_len;
        self.total_docs_written += 1;
        self.total_raw_bytes_written += raw_len;
        self.mem_docs.push((doc_id, doc));

        if self.mem_docs.len() >= self.flush_docs || self.mem_raw_bytes >= self.flush_raw_bytes {
            return self.flush_current_shard();
        }
        Ok(None)
    }

    /// Freeze current in-memory buffer into an immutable 3-tier shard and clear RAM.
    pub fn flush_current_shard(&mut self) -> io::Result<Option<ShardMeta>> {
        if self.mem_docs.is_empty() {
            return Ok(None);
        }

        let disk_max = load_shard_manifest(&self.data_dir)
            .unwrap_or_default()
            .iter()
            .map(|m| m.shard_id)
            .max()
            .unwrap_or(0);
        let shard_id = self.next_shard_id.max(disk_max + 1);
        self.next_shard_id = shard_id + 1;
        let shard_name = format!("seg_{:06}_{}", shard_id, self.source_tag);
        let seg_dir = self.data_dir.join("segments").join(&shard_name);
        fs::create_dir_all(&seg_dir)?;

        let doc_count = self.mem_docs.len() as u32;
        let raw_bytes = self.mem_raw_bytes;

        // 1. Build inverted postings + 8 KiB Bloom filter + doc lengths
        let mut bloom = [0u8; BLOOM_BYTES];
        let mut postings: HashMap<String, Vec<(u32, u16)>> = HashMap::new();
        let mut doc_lens: Vec<u16> = Vec::with_capacity(self.mem_docs.len());
        let mut total_tokens = 0u64;

        for (local_idx, (_doc_id, doc)) in self.mem_docs.iter().enumerate() {
            let lid = local_idx as u32;
            let mut tf_map: HashMap<String, u16> = HashMap::new();
            for t in tokenize_bilingual(&doc.title) {
                let e = tf_map.entry(t).or_insert(0);
                *e = e.saturating_add(3);
            }
            for seg in doc.category.split('/').filter(|s| s.len() >= 2) {
                let e = tf_map.entry(seg.to_string()).or_insert(0);
                *e = e.saturating_add(2);
            }
            let body_slice = slice_utf8_prefix(&doc.body, 16_384);
            let body_toks = tokenize_bilingual(body_slice);
            let dl = body_toks.len().min(u16::MAX as usize) as u16;
            doc_lens.push(dl.max(1));
            total_tokens += dl.max(1) as u64;

            for t in body_toks {
                let e = tf_map.entry(t).or_insert(0);
                *e = e.saturating_add(1);
            }
            for (term, tf) in tf_map {
                bloom_insert(&mut bloom, term.as_bytes());
                postings.entry(term).or_default().push((lid, tf));
            }
        }

        // 2. [HOT] Write `hot.cidx` (CRYSHS02 + trailing CRC32C)
        let hot_path = seg_dir.join("hot.cidx");
        let hot_bytes = {
            let mut buf = Vec::with_capacity(24 + BLOOM_BYTES + self.mem_docs.len() * 14 + 4);
            buf.extend_from_slice(MAGIC_HOT_V2);
            buf.extend_from_slice(&shard_id.to_le_bytes()); // offset 8..12 (in-place patchable!)
            buf.extend_from_slice(&doc_count.to_le_bytes());
            buf.extend_from_slice(&total_tokens.to_le_bytes());
            buf.extend_from_slice(&bloom);
            for (i, (doc_id, doc)) in self.mem_docs.iter().enumerate() {
                let cat_hash = fnv1a_64(doc.category.as_bytes());
                buf.extend_from_slice(&cat_hash.to_le_bytes());
                buf.extend_from_slice(&doc_id.to_le_bytes());
                buf.extend_from_slice(&doc_lens[i].to_le_bytes());
            }
            let csum = crc32c(&buf);
            buf.extend_from_slice(&csum.to_le_bytes());
            fs::write(&hot_path, &buf)?;
            buf.len() as u64
        };

        // 3. [WARM] Write `warm.cpost` (CRYSPOST + Delta-Varint + O(log V) binary search table + trailing CRC32C)
        let mut sorted_terms: Vec<String> = postings.keys().cloned().collect();
        sorted_terms.sort_unstable();
        let distinct_terms = sorted_terms.len() as u32;
        let post_path = seg_dir.join("warm.cpost");
        let warm_post_bytes = {
            let mut buf = Vec::with_capacity(64 + sorted_terms.len() * 32);
            buf.extend_from_slice(MAGIC_POST_V2);
            buf.extend_from_slice(&0u64.to_le_bytes()); // dict_offset placeholder (8..16)
            buf.extend_from_slice(&distinct_terms.to_le_bytes()); // num_terms (16..20)
            buf.extend_from_slice(&0u64.to_le_bytes()); // offsets_table_offset placeholder (20..28)

            let mut dict_entries: Vec<(String, u64, u32, u32)> =
                Vec::with_capacity(sorted_terms.len());
            let mut enc = Vec::with_capacity(256);

            for term in sorted_terms {
                let list = &postings[&term];
                let df = list.len() as u32;
                enc.clear();
                let mut prev = 0u32;
                for &(lid, tf) in list {
                    write_varint_u32(&mut enc, lid - prev);
                    write_varint_u32(&mut enc, tf as u32);
                    prev = lid;
                }
                let blob_off = buf.len() as u64;
                let blob_len = enc.len() as u32;
                buf.extend_from_slice(&enc);
                dict_entries.push((term, blob_off, blob_len, df));
            }

            let dict_offset = buf.len() as u64;
            let mut entry_offsets = Vec::with_capacity(dict_entries.len());
            for (term, blob_off, blob_len, df) in &dict_entries {
                entry_offsets.push(buf.len() as u64);
                let tb = term.as_bytes();
                let tlen = tb.len().min(u16::MAX as usize) as u16;
                buf.extend_from_slice(&tlen.to_le_bytes());
                buf.extend_from_slice(&tb[..tlen as usize]);
                buf.extend_from_slice(&blob_off.to_le_bytes());
                buf.extend_from_slice(&blob_len.to_le_bytes());
                buf.extend_from_slice(&df.to_le_bytes());
            }

            let offsets_table_offset = buf.len() as u64;
            for eo in entry_offsets {
                buf.extend_from_slice(&eo.to_le_bytes());
            }

            // Backfill header offsets before computing CRC32C
            buf[8..16].copy_from_slice(&dict_offset.to_le_bytes());
            buf[20..28].copy_from_slice(&offsets_table_offset.to_le_bytes());
            let csum = crc32c(&buf);
            buf.extend_from_slice(&csum.to_le_bytes());
            fs::write(&post_path, &buf)?;
            buf.len() as u64
        };

        // 4. [COLD] Build `CRYSN0S3` 64 KiB Grouped-Block Cold Archive via unified SPI Envelope
        let cold_plain_bytes = build_cold_v3_bytes(&self.mem_docs);
        let seg_storage = LocalFsStorage::new(&seg_dir);
        let encrypted_cold = self.encryption.is_some();
        let cold_key = if encrypted_cold {
            "cold_n0.crys.scryp"
        } else {
            "cold_n0.crys"
        };
        let cold_n0_bytes = write_envelope(
            &seg_storage,
            &PureRustXChaCha20,
            cold_key,
            &cold_plain_bytes,
            self.encryption.as_ref(),
        )?;

        let meta = ShardMeta {
            shard_id,
            name: shard_name,
            source_tag: self.source_tag.clone(),
            doc_count,
            total_tokens,
            raw_bytes,
            hot_bytes,
            warm_post_bytes,
            cold_n0_bytes,
            distinct_terms,
            encrypted_cold,
        };

        append_shard_manifest(&self.data_dir, &meta)?;
        append_dedup_fingerprints(&self.data_dir, &self.pending_new_fps)?;
        self.flushed_shards.push(meta.clone());

        self.mem_docs.clear();
        self.pending_new_fps.clear();
        self.mem_raw_bytes = 0;

        Ok(Some(meta))
    }

    pub fn finish(&mut self) -> io::Result<Option<ShardMeta>> {
        self.flush_current_shard()
    }
}

/// Build a `CRYSN0S3` 64 KiB grouped-block binary cold archive with trailing CRC32C.
fn build_cold_v3_bytes(docs: &[(u32, LsmDocInput)]) -> Vec<u8> {
    let mut blocks: Vec<(u32, Vec<u8>)> = Vec::new(); // (raw_len, compressed_bytes)
    let mut doc_map: Vec<(u32, u32, u32)> = Vec::with_capacity(docs.len()); // (block_idx, off_in_block, raw_doc_len)

    let mut cur_block: Vec<u8> = Vec::with_capacity(TARGET_COLD_BLOCK_BYTES + 4096);
    let mut doc_buf: Vec<u8> = Vec::with_capacity(2048);

    let flush_block = |cur: &mut Vec<u8>, blocks: &mut Vec<(u32, Vec<u8>)>| {
        if cur.is_empty() {
            return;
        }
        let raw_len = cur.len() as u32;
        let comp = fast_lz77_compress(cur);
        blocks.push((raw_len, comp));
        cur.clear();
    };

    for (doc_id, doc) in docs {
        doc_buf.clear();
        encode_cold_record(&mut doc_buf, *doc_id, doc);
        if !cur_block.is_empty() && cur_block.len() + doc_buf.len() > TARGET_COLD_BLOCK_BYTES {
            flush_block(&mut cur_block, &mut blocks);
        }
        let bidx = blocks.len() as u32;
        let off = cur_block.len() as u32;
        let rlen = doc_buf.len() as u32;
        cur_block.extend_from_slice(&doc_buf);
        doc_map.push((bidx, off, rlen));
    }
    flush_block(&mut cur_block, &mut blocks);

    let doc_count = docs.len() as u32;
    let block_count = blocks.len() as u32;

    let mut out = Vec::with_capacity(
        36 + blocks.iter().map(|(_, c)| 8 + c.len()).sum::<usize>()
            + (block_count as usize) * 8
            + (doc_count as usize) * 12
            + 4,
    );
    // 36-byte fixed header
    out.extend_from_slice(MAGIC_COLD_V3); // 0..8
    out.push(CODEC_FAST_LZ77); // 8
    out.push(0); // 9 flags
    out.extend_from_slice(&0u16.to_le_bytes()); // 10..12
    out.extend_from_slice(&doc_count.to_le_bytes()); // 12..16
    out.extend_from_slice(&block_count.to_le_bytes()); // 16..20
    out.extend_from_slice(&0u64.to_le_bytes()); // 20..28 block_table_off
    out.extend_from_slice(&0u64.to_le_bytes()); // 28..36 doc_map_off

    let mut block_offsets = Vec::with_capacity(blocks.len());
    for (raw_len, comp) in &blocks {
        block_offsets.push(out.len() as u64);
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(comp);
    }

    let block_table_off = out.len() as u64;
    for bo in block_offsets {
        out.extend_from_slice(&bo.to_le_bytes());
    }

    let doc_map_off = out.len() as u64;
    for (bidx, off, rlen) in doc_map {
        out.extend_from_slice(&bidx.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&rlen.to_le_bytes());
    }

    out[20..28].copy_from_slice(&block_table_off.to_le_bytes());
    out[28..36].copy_from_slice(&doc_map_off.to_le_bytes());

    let csum = crc32c(&out);
    out.extend_from_slice(&csum.to_le_bytes());
    out
}

fn encode_cold_record(buf: &mut Vec<u8>, doc_id: u32, doc: &LsmDocInput) {
    let cb = doc.category.as_bytes();
    let tb = doc.title.as_bytes();
    let tagb = doc.tag.as_bytes();
    let bb = doc.body.as_bytes();
    buf.extend_from_slice(&doc_id.to_le_bytes());
    buf.extend_from_slice(&(cb.len() as u16).to_le_bytes());
    buf.extend_from_slice(cb);
    buf.extend_from_slice(&(tb.len() as u32).to_le_bytes());
    buf.extend_from_slice(tb);
    buf.extend_from_slice(&(tagb.len() as u16).to_le_bytes());
    buf.extend_from_slice(tagb);
    buf.extend_from_slice(&(bb.len() as u32).to_le_bytes());
    buf.extend_from_slice(bb);
}

fn decode_cold_record(bytes: &[u8]) -> io::Result<ColdDocument> {
    let mut pos = 0usize;
    if bytes.len() < 12 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "cold record truncated",
        ));
    }
    let doc_id = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
    pos += 4;
    let clen = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap()) as usize;
    pos += 2;
    if pos + clen + 4 > bytes.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad category"));
    }
    let category = String::from_utf8_lossy(&bytes[pos..pos + clen]).into_owned();
    pos += clen;

    let tlen = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if pos + tlen + 2 > bytes.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad title"));
    }
    let title = String::from_utf8_lossy(&bytes[pos..pos + tlen]).into_owned();
    pos += tlen;

    let taglen = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap()) as usize;
    pos += 2;
    if pos + taglen + 4 > bytes.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad tag"));
    }
    let tag = String::from_utf8_lossy(&bytes[pos..pos + taglen]).into_owned();
    pos += taglen;

    let blen = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if pos + blen > bytes.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad body"));
    }
    let body = String::from_utf8_lossy(&bytes[pos..pos + blen]).into_owned();
    Ok(ColdDocument {
        doc_id,
        category,
        title,
        tag,
        body,
    })
}

/// O(1) random-access read of a single cold document through ANY [`BlockStorage`] + [`AeadCipher`]
/// via the unified [`EnvelopeReader`] (handles both plaintext `CRYSN0S3` and `SCRYP002` transparently).
pub fn read_cold_doc_from_storage(
    storage: &dyn BlockStorage,
    cipher: &dyn AeadCipher,
    key: &str,
    local_idx: u32,
    encryption: Option<&ShardEncryption>,
) -> io::Result<ColdDocument> {
    let mut reader = EnvelopeReader::open(storage, cipher, key, encryption)?;
    read_cold_doc_via_envelope(&mut reader, local_idx)
}

/// O(1) random-access read of a single document from either a plaintext `cold_n0.crys`
/// OR an encrypted `cold_n0.crys.scryp` (`SCRYP002` seekable AEAD — decrypts ONLY the target chunk(s)!).
pub fn read_cold_doc_random_access(
    seg_dir: &Path,
    local_idx: u32,
    encryption: Option<&ShardEncryption>,
) -> io::Result<ColdDocument> {
    let storage = LocalFsStorage::new(seg_dir);
    let key = if storage.exists("cold_n0.crys.scryp") {
        "cold_n0.crys.scryp"
    } else {
        "cold_n0.crys"
    };
    read_cold_doc_from_storage(&storage, &PureRustXChaCha20, key, local_idx, encryption)
}

fn read_cold_doc_via_envelope(
    reader: &mut EnvelopeReader<'_>,
    local_idx: u32,
) -> io::Result<ColdDocument> {
    let hdr = reader.read_range(0, 36)?;
    if &hdr[0..8] != MAGIC_COLD_V3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid CRYSN0S3 magic",
        ));
    }
    let codec = hdr[8];
    let doc_count = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let block_count = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
    let block_table_off = u64::from_le_bytes(hdr[20..28].try_into().unwrap());
    let doc_map_off = u64::from_le_bytes(hdr[28..36].try_into().unwrap());

    if local_idx >= doc_count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("local_idx {} >= doc_count {}", local_idx, doc_count),
        ));
    }

    let dm = reader.read_range(doc_map_off + (local_idx as u64) * 12, 12)?;
    let bidx = u32::from_le_bytes(dm[0..4].try_into().unwrap());
    let off_in_block = u32::from_le_bytes(dm[4..8].try_into().unwrap()) as usize;
    let doc_raw_len = u32::from_le_bytes(dm[8..12].try_into().unwrap()) as usize;
    if bidx >= block_count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "doc_map block_idx out of bounds",
        ));
    }

    let bo_bytes = reader.read_range(block_table_off + (bidx as u64) * 8, 8)?;
    let block_off = u64::from_le_bytes(bo_bytes[0..8].try_into().unwrap());
    let bhdr = reader.read_range(block_off, 8)?;
    let blk_raw_len = u32::from_le_bytes(bhdr[0..4].try_into().unwrap()) as usize;
    let blk_comp_len = u32::from_le_bytes(bhdr[4..8].try_into().unwrap()) as usize;
    let comp = reader.read_range(block_off + 8, blk_comp_len)?;

    let block_raw = match codec {
        CODEC_RAW => comp,
        CODEC_FAST_LZ77 => fast_lz77_decompress(&comp, blk_raw_len)?,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported CRYSN0S3 codec_id {}", other),
            ));
        }
    };

    if off_in_block + doc_raw_len > block_raw.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "doc slice out of block bounds",
        ));
    }
    decode_cold_record(&block_raw[off_in_block..off_in_block + doc_raw_len])
}

/// Sequentially read all cold documents from a shard (used by compaction & audit).
pub fn read_all_cold_docs(
    seg_dir: &Path,
    encryption: Option<&ShardEncryption>,
) -> io::Result<Vec<ColdDocument>> {
    let storage = LocalFsStorage::new(seg_dir);
    let key = if storage.exists("cold_n0.crys.scryp") {
        "cold_n0.crys.scryp"
    } else {
        "cold_n0.crys"
    };
    let raw_archive = read_envelope(&storage, &PureRustXChaCha20, key, encryption)?;

    if raw_archive.len() < 40 || &raw_archive[0..8] != MAGIC_COLD_V3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid CRYSN0S3 archive",
        ));
    }
    let stored_crc = u32::from_le_bytes(raw_archive[raw_archive.len() - 4..].try_into().unwrap());
    if crc32c(&raw_archive[..raw_archive.len() - 4]) != stored_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "CRYSN0S3 CRC32C bit-rot detected",
        ));
    }

    let codec = raw_archive[8];
    let doc_count = u32::from_le_bytes(raw_archive[12..16].try_into().unwrap()) as usize;
    let block_count = u32::from_le_bytes(raw_archive[16..20].try_into().unwrap()) as usize;
    let block_table_off = u64::from_le_bytes(raw_archive[20..28].try_into().unwrap()) as usize;
    let doc_map_off = u64::from_le_bytes(raw_archive[28..36].try_into().unwrap()) as usize;

    let mut decoded_blocks = Vec::with_capacity(block_count);
    for b in 0..block_count {
        let bo = u64::from_le_bytes(
            raw_archive[block_table_off + b * 8..block_table_off + (b + 1) * 8]
                .try_into()
                .unwrap(),
        ) as usize;
        let rlen = u32::from_le_bytes(raw_archive[bo..bo + 4].try_into().unwrap()) as usize;
        let clen = u32::from_le_bytes(raw_archive[bo + 4..bo + 8].try_into().unwrap()) as usize;
        let slice = &raw_archive[bo + 8..bo + 8 + clen];
        let raw = match codec {
            CODEC_RAW => slice.to_vec(),
            CODEC_FAST_LZ77 => fast_lz77_decompress(slice, rlen)?,
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "unknown codec")),
        };
        decoded_blocks.push(raw);
    }

    let mut out = Vec::with_capacity(doc_count);
    for i in 0..doc_count {
        let dm = &raw_archive[doc_map_off + i * 12..doc_map_off + (i + 1) * 12];
        let bidx = u32::from_le_bytes(dm[0..4].try_into().unwrap()) as usize;
        let off = u32::from_le_bytes(dm[4..8].try_into().unwrap()) as usize;
        let rlen = u32::from_le_bytes(dm[8..12].try_into().unwrap()) as usize;
        let rec = decode_cold_record(&decoded_blocks[bidx][off..off + rlen])?;
        out.push(rec);
    }
    Ok(out)
}

/// Full bit-rot & tamper integrity verification of all 3 shard files.
pub fn verify_shard_integrity(
    seg_dir: &Path,
    encryption: Option<&ShardEncryption>,
) -> io::Result<()> {
    // 1. hot.cidx CRC32C + magic
    let hot = fs::read(seg_dir.join("hot.cidx"))?;
    if hot.len() < 28 + BLOOM_BYTES || &hot[0..8] != MAGIC_HOT_V2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "hot.cidx invalid magic or truncated",
        ));
    }
    let hot_crc = u32::from_le_bytes(hot[hot.len() - 4..].try_into().unwrap());
    if crc32c(&hot[..hot.len() - 4]) != hot_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "hot.cidx CRC32C mismatch",
        ));
    }

    // 2. warm.cpost CRC32C + magic
    let post = fs::read(seg_dir.join("warm.cpost"))?;
    if post.len() < 32 || &post[0..8] != MAGIC_POST_V2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "warm.cpost invalid magic or truncated",
        ));
    }
    let post_crc = u32::from_le_bytes(post[post.len() - 4..].try_into().unwrap());
    if crc32c(&post[..post.len() - 4]) != post_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "warm.cpost CRC32C mismatch",
        ));
    }

    // 3. cold layer (either SCRYP002 full AEAD verify OR CRYSN0S3 CRC32C verify)
    let enc_path = seg_dir.join("cold_n0.crys.scryp");
    if enc_path.exists() {
        let blob = fs::read(&enc_path)?;
        if let Some(cfg) = encryption {
            let plain = crystal_vault::open_any(&cfg.dek, &cfg.namespace, &blob)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            if plain.len() < 40 || &plain[0..8] != MAGIC_COLD_V3 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "decrypted cold layer has invalid CRYSN0S3 magic",
                ));
            }
            let c_crc = u32::from_le_bytes(plain[plain.len() - 4..].try_into().unwrap());
            if crc32c(&plain[..plain.len() - 4]) != c_crc {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "decrypted cold layer CRC32C mismatch",
                ));
            }
        } else if blob.len() < 80 || &blob[0..8] != b"SCRYP002" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cold_n0.crys.scryp invalid SCRYP002 magic",
            ));
        }
    } else {
        let cold = fs::read(seg_dir.join("cold_n0.crys"))?;
        if cold.len() < 40 || &cold[0..8] != MAGIC_COLD_V3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cold_n0.crys invalid magic or truncated",
            ));
        }
        let c_crc = u32::from_le_bytes(cold[cold.len() - 4..].try_into().unwrap());
        if crc32c(&cold[..cold.len() - 4]) != c_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cold_n0.crys CRC32C mismatch",
            ));
        }
    }

    Ok(())
}

// ============================================================================
// SHARD_MANIFEST.cman & DEDUP_INDEX.cidx I/O
// ============================================================================

pub fn load_shard_manifest(data_dir: &Path) -> io::Result<Vec<ShardMeta>> {
    let p = data_dir.join("SHARD_MANIFEST.cman");
    if !p.exists() {
        return Ok(Vec::new());
    }
    let text = fs::read_to_string(p)?;
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = t.split('\t').collect();
        if parts.len() >= 10 {
            if let (
                Ok(shard_id),
                Ok(doc_count),
                Ok(total_tokens),
                Ok(raw_bytes),
                Ok(hot_bytes),
                Ok(warm_post_bytes),
                Ok(cold_n0_bytes),
                Ok(distinct_terms),
            ) = (
                parts[0].parse::<u32>(),
                parts[3].parse::<u32>(),
                parts[4].parse::<u64>(),
                parts[5].parse::<u64>(),
                parts[6].parse::<u64>(),
                parts[7].parse::<u64>(),
                parts[8].parse::<u64>(),
                parts[9].parse::<u32>(),
            ) {
                let encrypted_cold = parts.get(10).map(|&s| s == "1").unwrap_or(false);
                out.push(ShardMeta {
                    shard_id,
                    name: parts[1].to_string(),
                    source_tag: parts[2].to_string(),
                    doc_count,
                    total_tokens,
                    raw_bytes,
                    hot_bytes,
                    warm_post_bytes,
                    cold_n0_bytes,
                    distinct_terms,
                    encrypted_cold,
                });
            }
        }
    }
    Ok(out)
}

pub fn append_shard_manifest(data_dir: &Path, meta: &ShardMeta) -> io::Result<()> {
    let p = data_dir.join("SHARD_MANIFEST.cman");
    let exists = p.exists() && fs::metadata(&p).map(|m| m.len() > 0).unwrap_or(false);
    let mut f = OpenOptions::new().create(true).append(true).open(&p)?;
    if !exists {
        writeln!(
            f,
            "# CRYSTAL_LSM_SHARD_MANIFEST v3.0 (CRYSN0S3 + optional SCRYP002)"
        )?;
        writeln!(
            f,
            "# shard_id\tname\tsource\tdocs\ttokens\traw_bytes\thot_bytes\twarm_post_bytes\tcold_n0_bytes\tdistinct_terms\tencrypted_cold"
        )?;
    }
    writeln!(
        f,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        meta.shard_id,
        meta.name,
        meta.source_tag,
        meta.doc_count,
        meta.total_tokens,
        meta.raw_bytes,
        meta.hot_bytes,
        meta.warm_post_bytes,
        meta.cold_n0_bytes,
        meta.distinct_terms,
        if meta.encrypted_cold { 1 } else { 0 }
    )?;
    f.sync_data()?;
    Ok(())
}

pub fn rewrite_shard_manifest_atomic(data_dir: &Path, shards: &[ShardMeta]) -> io::Result<()> {
    let p = data_dir.join("SHARD_MANIFEST.cman");
    let tmp = data_dir.join("SHARD_MANIFEST.cman.tmp");
    {
        let mut f = BufWriter::new(File::create(&tmp)?);
        writeln!(
            f,
            "# CRYSTAL_LSM_SHARD_MANIFEST v3.0 (CRYSN0S3 + optional SCRYP002)"
        )?;
        writeln!(
            f,
            "# shard_id\tname\tsource\tdocs\ttokens\traw_bytes\thot_bytes\twarm_post_bytes\tcold_n0_bytes\tdistinct_terms\tencrypted_cold"
        )?;
        for meta in shards {
            writeln!(
                f,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                meta.shard_id,
                meta.name,
                meta.source_tag,
                meta.doc_count,
                meta.total_tokens,
                meta.raw_bytes,
                meta.hot_bytes,
                meta.warm_post_bytes,
                meta.cold_n0_bytes,
                meta.distinct_terms,
                if meta.encrypted_cold { 1 } else { 0 }
            )?;
        }
        f.flush()?;
    }
    fs::rename(&tmp, &p)?;
    Ok(())
}

pub fn load_dedup_index(data_dir: &Path) -> io::Result<HashSet<u128>> {
    let p = data_dir.join("DEDUP_INDEX.cidx");
    if !p.exists() {
        return Ok(HashSet::new());
    }
    let raw = fs::read(&p)?;
    if raw.len() < 8 || &raw[0..8] != MAGIC_DEDUP {
        return Ok(HashSet::new());
    }
    let count = (raw.len() - 8) / 16;
    let mut set = HashSet::with_capacity(count + 256);
    for i in 0..count {
        let off = 8 + i * 16;
        set.insert(u128::from_le_bytes(raw[off..off + 16].try_into().unwrap()));
    }
    Ok(set)
}

pub fn append_dedup_fingerprints(data_dir: &Path, fps: &[u128]) -> io::Result<()> {
    if fps.is_empty() {
        return Ok(());
    }
    let p = data_dir.join("DEDUP_INDEX.cidx");
    let exists = p.exists() && fs::metadata(&p).map(|m| m.len() >= 8).unwrap_or(false);
    let mut f = OpenOptions::new().create(true).append(true).open(&p)?;
    if !exists {
        f.write_all(MAGIC_DEDUP)?;
    }
    let mut buf = Vec::with_capacity(fps.len() * 16);
    for &fp in fps {
        buf.extend_from_slice(&fp.to_le_bytes());
    }
    f.write_all(&buf)?;
    f.sync_data()?;
    Ok(())
}

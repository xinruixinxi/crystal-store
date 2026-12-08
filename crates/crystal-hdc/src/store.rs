// SPDX-License-Identifier: MIT OR Apache-2.0
//! `CRYSHDC1` Aligned Binary Hypervector Store with Optional `SCRYP002` Seekable Encryption.
//!
//! ## Wire Layout (`CRYSHDC1`, Little-Endian)
//! ```text
//! Offset              Size            Field
//! ------------------  --------------  ------------------------------------------------------
//!  0..8                8              magic      = b"CRYSHDC1"
//!  8..12               4              version    = 1u32
//! 12..16               4              dims       = 4096u32
//! 16..20               4              doc_count  = u32
//! 20..24               4              flags      = 0u32
//! 24..32               8              reserved   = 0u64
//! 32..32+N*512         N * 512        packed 4096-bit HyperVectors (O(1) random stride!)
//! 32+N*512..+N*12      N * 12         metadata rows: [shard_id: u32, local_idx: u32, doc_id: u32]
//! EOF-4..EOF           4              Castagnoli CRC32C checksum over all preceding bytes
//! ```
//!
//! When `ShardEncryption` is provided, the entire `CRYSHDC1` payload is sealed inside
//! `SCRYP002` (`GLOBAL_HDC.chdc.scryp`), preserving **O(1) single-vector random access**
//! via `SeekableScrypReader::read_range(...)`!

use crate::vector::{HDC_BITS, HDC_BYTES, HyperVector};
use crystal_lsm::ShardEncryption;
use crystal_vault::{
    AeadCipher, BlockStorage, EnvelopeReader, PureRustXChaCha20, crc32c, read_envelope,
    split_local_path, write_envelope,
};
use std::io;
use std::path::Path;
use std::time::Instant;

pub const MAGIC_HDC_V1: &[u8; 8] = b"CRYSHDC1";
pub const HDC_HEADER_LEN: usize = 32;
pub const HDC_META_ROW_LEN: usize = 12;

/// Document coordinates stored alongside each 512-byte hypervector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HdcDocRef {
    pub shard_id: u32,
    pub local_idx: u32,
    pub doc_id: u32,
}

/// Ranked Hamming similarity match returned by `HdcVectorStore::search`.
#[derive(Debug, Clone, Copy)]
pub struct HdcHit {
    pub index: usize,
    pub doc_ref: HdcDocRef,
    pub hamming_distance: u32,
    pub similarity: f32,
}

/// Search metrics & ranked top-k results from a POPCNT scan.
#[derive(Debug, Clone)]
pub struct HdcSearchReport {
    pub scanned_vectors: usize,
    pub scan_ms: f64,
    pub million_vecs_per_sec: f64,
    pub hits: Vec<HdcHit>,
}

/// In-memory or disk-loaded aligned 4096-bit binary vector table (`512 B/doc`).
pub struct HdcVectorStore {
    vectors: Vec<HyperVector>,
    refs: Vec<HdcDocRef>,
}

impl HdcVectorStore {
    pub fn from_parts(vectors: Vec<HyperVector>, refs: Vec<HdcDocRef>) -> io::Result<Self> {
        if vectors.len() != refs.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "vectors and doc refs length mismatch",
            ));
        }
        Ok(Self { vectors, refs })
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    pub fn memory_bytes(&self) -> usize {
        self.vectors.len() * HDC_BYTES + self.refs.len() * HDC_META_ROW_LEN
    }

    pub fn get(&self, idx: usize) -> Option<(&HyperVector, HdcDocRef)> {
        self.vectors.get(idx).map(|v| (v, self.refs[idx]))
    }

    pub fn doc_refs(&self) -> &[HdcDocRef] {
        &self.refs
    }

    /// Encode the store into a `CRYSHDC1` byte buffer with trailing Castagnoli CRC32C.
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.vectors.len();
        let total = HDC_HEADER_LEN + n * HDC_BYTES + n * HDC_META_ROW_LEN + 4;
        let mut buf = Vec::with_capacity(total);

        buf.extend_from_slice(MAGIC_HDC_V1);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(HDC_BITS as u32).to_le_bytes());
        buf.extend_from_slice(&(n as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        for v in &self.vectors {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for r in &self.refs {
            buf.extend_from_slice(&r.shard_id.to_le_bytes());
            buf.extend_from_slice(&r.local_idx.to_le_bytes());
            buf.extend_from_slice(&r.doc_id.to_le_bytes());
        }

        let csum = crc32c(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    /// Decode and CRC32C-verify a `CRYSHDC1` byte buffer.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() < HDC_HEADER_LEN + 4 || &bytes[0..8] != MAGIC_HDC_V1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid CRYSHDC1 magic or truncated header",
            ));
        }
        let stored_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
        if crc32c(&bytes[..bytes.len() - 4]) != stored_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "CRYSHDC1 CRC32C bit-rot detected",
            ));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let dims = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let n = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        if version != 1 || dims as usize != HDC_BITS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported CRYSHDC1 version={} dims={}", version, dims),
            ));
        }
        let expected = HDC_HEADER_LEN + n * (HDC_BYTES + HDC_META_ROW_LEN) + 4;
        if bytes.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "CRYSHDC1 byte length mismatch",
            ));
        }

        let mut vectors = Vec::with_capacity(n);
        for i in 0..n {
            let off = HDC_HEADER_LEN + i * HDC_BYTES;
            let arr: &[u8; HDC_BYTES] = bytes[off..off + HDC_BYTES].try_into().unwrap();
            vectors.push(HyperVector::from_le_bytes(arr));
        }
        let meta_base = HDC_HEADER_LEN + n * HDC_BYTES;
        let mut refs = Vec::with_capacity(n);
        for i in 0..n {
            let off = meta_base + i * HDC_META_ROW_LEN;
            refs.push(HdcDocRef {
                shard_id: u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
                local_idx: u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
                doc_id: u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
            });
        }
        Ok(Self { vectors, refs })
    }

    /// Persist atomically to ANY [`BlockStorage`] via [`AeadCipher`] (`CRYSHDC1` or `SCRYP002`).
    pub fn save_to_storage(
        &self,
        storage: &dyn BlockStorage,
        cipher: &dyn AeadCipher,
        key: &str,
        encryption: Option<&ShardEncryption>,
    ) -> io::Result<u64> {
        let plain = self.to_bytes();
        write_envelope(storage, cipher, key, &plain, encryption)
    }

    /// Load and CRC32C/AEAD-verify a `CRYSHDC1` or `SCRYP002(CRYSHDC1)` from ANY [`BlockStorage`].
    pub fn load_from_storage(
        storage: &dyn BlockStorage,
        cipher: &dyn AeadCipher,
        key: &str,
        encryption: Option<&ShardEncryption>,
    ) -> io::Result<Self> {
        let plain = read_envelope(storage, cipher, key, encryption)?;
        Self::from_bytes(&plain)
    }

    /// Persist atomically as plaintext `CRYSHDC1` or `SCRYP002`-encrypted container.
    pub fn save_to_path(
        &self,
        path: impl AsRef<Path>,
        encryption: Option<&ShardEncryption>,
    ) -> io::Result<u64> {
        let (storage, key) = split_local_path(path.as_ref())?;
        self.save_to_storage(&storage, &PureRustXChaCha20, &key, encryption)
    }

    /// Load and integrity-verify a `CRYSHDC1` or `SCRYP002(CRYSHDC1)` file from disk.
    pub fn load_from_path(
        path: impl AsRef<Path>,
        encryption: Option<&ShardEncryption>,
    ) -> io::Result<Self> {
        let (storage, key) = split_local_path(path.as_ref())?;
        Self::load_from_storage(&storage, &PureRustXChaCha20, &key, encryption)
    }

    /// Exact hardware-POPCNT Hamming scan over all stored 4096-bit hypervectors.
    pub fn search(&self, query: &HyperVector, top_k: usize) -> HdcSearchReport {
        let t0 = Instant::now();
        if self.vectors.is_empty() || top_k == 0 {
            return HdcSearchReport {
                scanned_vectors: 0,
                scan_ms: 0.0,
                million_vecs_per_sec: 0.0,
                hits: Vec::new(),
            };
        }

        // Maintain small top-k buffer to avoid O(N log N) full sort on large collections
        let mut best: Vec<(u32, usize)> = Vec::with_capacity(top_k + 1);
        let mut worst_dist = u32::MAX;

        for (idx, hv) in self.vectors.iter().enumerate() {
            let d = query.hamming_distance(hv);
            if best.len() < top_k {
                best.push((d, idx));
                if best.len() == top_k {
                    best.sort_by_key(|&(dist, _)| dist);
                    worst_dist = best[top_k - 1].0;
                }
            } else if d < worst_dist {
                best[top_k - 1] = (d, idx);
                best.sort_by_key(|&(dist, _)| dist);
                worst_dist = best[top_k - 1].0;
            }
        }
        best.sort_by_key(|&(dist, _)| dist);

        let elapsed_s = t0.elapsed().as_secs_f64();
        let hits = best
            .into_iter()
            .map(|(d, idx)| HdcHit {
                index: idx,
                doc_ref: self.refs[idx],
                hamming_distance: d,
                similarity: 1.0 - (2.0 * d as f32) / (HDC_BITS as f32),
            })
            .collect();

        HdcSearchReport {
            scanned_vectors: self.vectors.len(),
            scan_ms: elapsed_s * 1000.0,
            million_vecs_per_sec: (self.vectors.len() as f64 / 1_000_000.0) / elapsed_s.max(1e-9),
            hits,
        }
    }
}

/// O(1) random-access read of a single 512-byte `HyperVector` and its `HdcDocRef`
/// through ANY [`BlockStorage`] + [`AeadCipher`] via the unified [`EnvelopeReader`].
pub fn read_vector_from_storage(
    storage: &dyn BlockStorage,
    cipher: &dyn AeadCipher,
    key: &str,
    idx: usize,
    encryption: Option<&ShardEncryption>,
) -> io::Result<(HyperVector, HdcDocRef)> {
    let mut reader = EnvelopeReader::open(storage, cipher, key, encryption)?;
    let hdr = reader.read_range(0, HDC_HEADER_LEN)?;
    let n = parse_header_count(&hdr)?;
    if idx >= n {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "vector index out of bounds",
        ));
    }
    let v_off = (HDC_HEADER_LEN + idx * HDC_BYTES) as u64;
    let v_bytes = reader.read_range(v_off, HDC_BYTES)?;
    let m_off = (HDC_HEADER_LEN + n * HDC_BYTES + idx * HDC_META_ROW_LEN) as u64;
    let m_bytes = reader.read_range(m_off, HDC_META_ROW_LEN)?;
    Ok((
        HyperVector::from_le_bytes(v_bytes.as_slice().try_into().unwrap()),
        parse_doc_ref(&m_bytes),
    ))
}

/// O(1) random-access read of a single 512-byte `HyperVector` and its `HdcDocRef`
/// directly from disk — works seamlessly on BOTH plaintext `CRYSHDC1` and `SCRYP002` encrypted files
/// (decrypting ONLY the target 64 KiB chunk(s)!).
pub fn read_vector_random_access(
    path: impl AsRef<Path>,
    idx: usize,
    encryption: Option<&ShardEncryption>,
) -> io::Result<(HyperVector, HdcDocRef)> {
    let (storage, key) = split_local_path(path.as_ref())?;
    read_vector_from_storage(&storage, &PureRustXChaCha20, &key, idx, encryption)
}

/// Full integrity check (CRC32C + optional SCRYP002 full AEAD verification) returning vector count.
pub fn verify_hdc_file(
    path: impl AsRef<Path>,
    encryption: Option<&ShardEncryption>,
) -> io::Result<usize> {
    let store = HdcVectorStore::load_from_path(path, encryption)?;
    Ok(store.len())
}

fn parse_header_count(hdr: &[u8]) -> io::Result<usize> {
    if hdr.len() < HDC_HEADER_LEN || &hdr[0..8] != MAGIC_HDC_V1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid CRYSHDC1 header",
        ));
    }
    Ok(u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize)
}

fn parse_doc_ref(m: &[u8]) -> HdcDocRef {
    HdcDocRef {
        shard_id: u32::from_le_bytes(m[0..4].try_into().unwrap()),
        local_idx: u32::from_le_bytes(m[4..8].try_into().unwrap()),
        doc_id: u32::from_le_bytes(m[8..12].try_into().unwrap()),
    }
}

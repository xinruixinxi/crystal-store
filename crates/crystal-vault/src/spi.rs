// SPDX-License-Identifier: MIT OR Apache-2.0
//! Foundational SPI Traits, Castagnoli CRC32C, and Unified `EnvelopeReader` (Zero Dependencies).
//!
//! This module is the **single bedrock** shared by every crate in CrystalStore
//! (`crystal-vault`, `crystal-lsm`, `crystal-hdc`, `crystal-ann`, and `crystal-db`).
//!
//! Instead of duplicating `File::open` vs `SeekableScrypReader` branches across engines,
//! every storage container reads and writes through [`BlockStorage`] + [`AeadCipher`] +
//! [`EnvelopeReader`]. Open-source ships pure-Rust local defaults; enterprise/cloud builds
//! plug in S3/OSS object stores, Multi-Raft replication, HSM/KMS key providers, or
//! hardware/national ciphers while sharing 100% identical binary wire formats.

use crate::container::{
    AEAD_TAG_LEN, CIPHER_XCHACHA20_POLY1305, ContainerError, DEFAULT_CHUNK_SIZE, SCRYP_V1_MAGIC,
    SCRYP_V2_HEADER_LEN, SCRYP_V2_MAGIC, ScrypHeader, decrypt_chunk_payload, open_any,
    parse_v2_header, seal_v2,
};
use crate::crypto::{SecretKey, derive_namespace_dek};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::RwLock;

/// Reserved wire-format codec/cipher ranges guaranteeing OSS ↔ Enterprise binary compatibility:
/// - `0x00..=0x7F`: Open-Source standard formats (100% interoperable everywhere)
/// - `0x80..=0xFF`: Enterprise extension formats (e.g. SM4-GCM, GPU-packed blocks, Zstd dict)
pub const CODEC_RANGE_OSS_MAX: u8 = 0x7F;
pub const CODEC_RANGE_ENTERPRISE_MIN: u8 = 0x80;

// ============================================================================
// 1. Castagnoli CRC32C (0x82F63B78) — Shared Bit-Rot Integrity Primitive
// ============================================================================

const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Compute Castagnoli CRC32C checksum over `data`.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

/// Incrementally update a Castagnoli CRC32C checksum.
#[inline]
pub fn crc32c_update(prev: u32, data: &[u8]) -> u32 {
    let mut crc = !prev;
    for &b in data {
        crc = CRC32C_TABLE[((crc as u8) ^ b) as usize] ^ (crc >> 8);
    }
    !crc
}

// ============================================================================
// 2. Unified Envelope Encryption Configuration
// ============================================================================

/// Domain-separated encryption parameters for sealing/opening `SCRYP002` containers
/// across LSM cold shards, HDC semantic stores, and ANN vector indexes.
#[derive(Clone)]
pub struct EnvelopeCrypto {
    pub dek: SecretKey,
    pub namespace: String,
    pub chunk_size: u32,
}

impl EnvelopeCrypto {
    /// Derive a domain-separated 256-bit DEK via RFC 5869 HKDF-SHA256 from a master key & salt.
    pub fn from_master(master_key: &SecretKey, namespace: &str, salt: &[u8]) -> Self {
        Self {
            dek: derive_namespace_dek(master_key, namespace, salt),
            namespace: namespace.to_string(),
            chunk_size: DEFAULT_CHUNK_SIZE,
        }
    }

    /// Derive a domain-separated DEK through any pluggable [`KeyProvider`] (Local/BYOK/KMS/HSM).
    pub fn from_provider(
        provider: &dyn KeyProvider,
        namespace: &str,
        salt: &[u8],
    ) -> io::Result<Self> {
        Ok(Self {
            dek: provider.derive_dek(namespace, salt)?,
            namespace: namespace.to_string(),
            chunk_size: DEFAULT_CHUNK_SIZE,
        })
    }

    pub fn with_chunk_size(mut self, chunk_size: u32) -> Self {
        self.chunk_size = chunk_size;
        self
    }
}

// ============================================================================
// 3. Core Open-Source ↔ Enterprise SPI Traits (Zero Dependencies)
// ============================================================================

/// 1. Pluggable byte-range storage backend (`LocalFsStorage` / `MemoryBlockStorage` in OSS;
///    S3/OSS/Multi-Raft/io_uring in Enterprise).
pub trait BlockStorage: Send + Sync {
    fn read_all(&self, key: &str) -> io::Result<Vec<u8>>;
    fn read_range(&self, key: &str, offset: u64, len: usize) -> io::Result<Vec<u8>>;
    /// Batched random-access range read (`1` OS file handle / `1` lock / `1` io_uring batch).
    fn read_ranges(&self, key: &str, ranges: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>> {
        let mut out = Vec::with_capacity(ranges.len());
        for &(off, len) in ranges {
            out.push(self.read_range(key, off, len)?);
        }
        Ok(out)
    }
    fn file_len(&self, key: &str) -> io::Result<u64>;
    fn write_atomic(&self, key: &str, data: &[u8]) -> io::Result<()>;
    fn delete(&self, key: &str) -> io::Result<()>;
    fn exists(&self, key: &str) -> bool;
}

/// 2. Pluggable chunked AEAD cipher (`PureRustXChaCha20` in OSS; CUDA batch / SM4-GCM HSM in Enterprise).
pub trait AeadCipher: Send + Sync {
    fn cipher_id(&self) -> u8;
    fn seal_container(
        &self,
        key: &SecretKey,
        namespace: &str,
        plaintext: &[u8],
        chunk_size: u32,
    ) -> Result<Vec<u8>, ContainerError>;
    fn open_container(
        &self,
        key: &SecretKey,
        namespace: &str,
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, ContainerError>;
    fn decrypt_chunk(
        &self,
        key: &SecretKey,
        header: &ScrypHeader,
        namespace: &str,
        chunk_idx: u64,
        raw_chunk: &[u8],
    ) -> Result<Vec<u8>, ContainerError> {
        decrypt_chunk_payload(key, header, namespace, chunk_idx, raw_chunk)
    }
}

/// 3. Pluggable key provider (`LocalMasterKeyProvider` in OSS; Cloud KMS / HSM rotation in Enterprise).
pub trait KeyProvider: Send + Sync {
    fn derive_dek(&self, namespace: &str, salt: &[u8]) -> io::Result<SecretKey>;
}

// ============================================================================
// 4. Built-in Pure-Rust SPI Implementations
// ============================================================================

/// Default local filesystem [`BlockStorage`] rooted at a directory.
#[derive(Debug, Clone)]
pub struct LocalFsStorage {
    root: PathBuf,
}

impl LocalFsStorage {
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn resolve(&self, key: &str) -> PathBuf {
        let p = Path::new(key);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        }
    }
}

impl BlockStorage for LocalFsStorage {
    fn read_all(&self, key: &str) -> io::Result<Vec<u8>> {
        fs::read(self.resolve(key))
    }

    fn read_range(&self, key: &str, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut f = File::open(self.resolve(key))?;
        f.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn read_ranges(&self, key: &str, ranges: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let mut f = File::open(self.resolve(key))?;
        let mut out = Vec::with_capacity(ranges.len());
        for &(offset, len) in ranges {
            if len == 0 {
                out.push(Vec::new());
                continue;
            }
            f.seek(SeekFrom::Start(offset))?;
            let mut buf = vec![0u8; len];
            f.read_exact(&mut buf)?;
            out.push(buf);
        }
        Ok(out)
    }

    fn file_len(&self, key: &str) -> io::Result<u64> {
        Ok(fs::metadata(self.resolve(key))?.len())
    }

    fn write_atomic(&self, key: &str, data: &[u8]) -> io::Result<()> {
        let dst = self.resolve(key);
        if let Some(p) = dst.parent() {
            fs::create_dir_all(p)?;
        }
        let tmp_name = format!(
            "{}.tmp.{}",
            dst.file_name().and_then(|s| s.to_str()).unwrap_or("blob"),
            std::process::id()
        );
        let tmp = dst.with_file_name(tmp_name);
        fs::write(&tmp, data)?;
        fs::rename(&tmp, &dst)?;
        Ok(())
    }

    fn delete(&self, key: &str) -> io::Result<()> {
        let p = self.resolve(key);
        if p.exists() {
            fs::remove_file(p)?;
        }
        Ok(())
    }

    fn exists(&self, key: &str) -> bool {
        self.resolve(key).exists()
    }
}

/// Built-in zero-dependency in-memory [`BlockStorage`] for unit tests, edge sandboxes,
/// and zero-filesystem verification of SPI isolation.
#[derive(Debug, Default)]
pub struct MemoryBlockStorage {
    blobs: RwLock<HashMap<String, Vec<u8>>>,
}

impl MemoryBlockStorage {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn keys(&self) -> Vec<String> {
        self.blobs
            .read()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default()
    }

    pub fn total_bytes(&self) -> usize {
        self.blobs
            .read()
            .map(|m| m.values().map(Vec::len).sum())
            .unwrap_or(0)
    }
}

impl BlockStorage for MemoryBlockStorage {
    fn read_all(&self, key: &str) -> io::Result<Vec<u8>> {
        let guard = self
            .blobs
            .read()
            .map_err(|_| io::Error::other("MemoryBlockStorage poisoned"))?;
        guard
            .get(key)
            .cloned()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing key: {key}")))
    }

    fn read_range(&self, key: &str, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let guard = self
            .blobs
            .read()
            .map_err(|_| io::Error::other("MemoryBlockStorage poisoned"))?;
        let blob = guard.get(key).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing key: {key}"))
        })?;
        let start = offset as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;
        if end > blob.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read_range past end of memory blob",
            ));
        }
        Ok(blob[start..end].to_vec())
    }

    fn read_ranges(&self, key: &str, ranges: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>> {
        let guard = self
            .blobs
            .read()
            .map_err(|_| io::Error::other("MemoryBlockStorage poisoned"))?;
        let blob = guard.get(key).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing key: {key}"))
        })?;
        let mut out = Vec::with_capacity(ranges.len());
        for &(offset, len) in ranges {
            let start = offset as usize;
            let end = start
                .checked_add(len)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;
            if end > blob.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "read_ranges past end of memory blob",
                ));
            }
            out.push(blob[start..end].to_vec());
        }
        Ok(out)
    }

    fn file_len(&self, key: &str) -> io::Result<u64> {
        let guard = self
            .blobs
            .read()
            .map_err(|_| io::Error::other("MemoryBlockStorage poisoned"))?;
        guard
            .get(key)
            .map(|b| b.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing key: {key}")))
    }

    fn write_atomic(&self, key: &str, data: &[u8]) -> io::Result<()> {
        let mut guard = self
            .blobs
            .write()
            .map_err(|_| io::Error::other("MemoryBlockStorage poisoned"))?;
        guard.insert(key.to_string(), data.to_vec());
        Ok(())
    }

    fn delete(&self, key: &str) -> io::Result<()> {
        let mut guard = self
            .blobs
            .write()
            .map_err(|_| io::Error::other("MemoryBlockStorage poisoned"))?;
        guard.remove(key);
        Ok(())
    }

    fn exists(&self, key: &str) -> bool {
        self.blobs
            .read()
            .map(|m| m.contains_key(key))
            .unwrap_or(false)
    }
}

/// Default pure-Rust `SCRYP002` XChaCha20-Poly1305 [`AeadCipher`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PureRustXChaCha20;

impl AeadCipher for PureRustXChaCha20 {
    fn cipher_id(&self) -> u8 {
        CIPHER_XCHACHA20_POLY1305
    }

    fn seal_container(
        &self,
        key: &SecretKey,
        namespace: &str,
        plaintext: &[u8],
        chunk_size: u32,
    ) -> Result<Vec<u8>, ContainerError> {
        seal_v2(key, namespace, plaintext, chunk_size)
    }

    fn open_container(
        &self,
        key: &SecretKey,
        namespace: &str,
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, ContainerError> {
        open_any(key, namespace, ciphertext)
    }
}

/// Default local HKDF-SHA256 [`KeyProvider`] backed by a master [`SecretKey`].
#[derive(Clone)]
pub struct LocalMasterKeyProvider {
    master_key: SecretKey,
}

impl LocalMasterKeyProvider {
    pub fn new(master_key: SecretKey) -> Self {
        Self { master_key }
    }
}

impl KeyProvider for LocalMasterKeyProvider {
    fn derive_dek(&self, namespace: &str, salt: &[u8]) -> io::Result<SecretKey> {
        Ok(derive_namespace_dek(&self.master_key, namespace, salt))
    }
}

// ============================================================================
// 5. Unified Transparent Envelope I/O (Plaintext OR `SCRYP002` over ANY BlockStorage)
// ============================================================================

/// Write a payload atomically to any [`BlockStorage`], sealing inside `SCRYP002`
/// via [`AeadCipher`] when `enc` is `Some(...)`.
pub fn write_envelope(
    storage: &dyn BlockStorage,
    cipher: &dyn AeadCipher,
    key: &str,
    plaintext: &[u8],
    enc: Option<&EnvelopeCrypto>,
) -> io::Result<u64> {
    if let Some(cfg) = enc {
        let sealed = cipher
            .seal_container(&cfg.dek, &cfg.namespace, plaintext, cfg.chunk_size)
            .map_err(|e| io::Error::other(e.to_string()))?;
        storage.write_atomic(key, &sealed)?;
        Ok(sealed.len() as u64)
    } else {
        storage.write_atomic(key, plaintext)?;
        Ok(plaintext.len() as u64)
    }
}

/// Read an entire payload from any [`BlockStorage`], transparently verifying & decrypting
/// `SCRYP002`/`SCRYP001` via [`AeadCipher`] when encrypted.
pub fn read_envelope(
    storage: &dyn BlockStorage,
    cipher: &dyn AeadCipher,
    key: &str,
    enc: Option<&EnvelopeCrypto>,
) -> io::Result<Vec<u8>> {
    let raw = storage.read_all(key)?;
    if raw.len() >= 8 && (&raw[0..8] == SCRYP_V2_MAGIC || &raw[0..8] == SCRYP_V1_MAGIC) {
        let cfg = enc.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "container is SCRYP-encrypted; EnvelopeCrypto key required",
            )
        })?;
        cipher
            .open_container(&cfg.dek, &cfg.namespace, &raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
    } else {
        Ok(raw)
    }
}

/// Split an arbitrary filesystem path into `(LocalFsStorage(parent), file_name)` so
/// path-based convenience APIs share the exact same [`BlockStorage`] code path.
pub fn split_local_path(path: &Path) -> io::Result<(LocalFsStorage, String)> {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid file path"))?
        .to_string();
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let root = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    Ok((LocalFsStorage::new(root), file_name))
}

enum EnvelopeState {
    Plain {
        total_len: u64,
    },
    ScrypV2 {
        header: ScrypHeader,
        dek: SecretKey,
        namespace: String,
        /// Tiny per-reader 4-slot chunk cache avoiding redundant Poly1305/XChaCha20
        /// decryption when multiple nearby `O(1)` reads hit the same 64 KiB chunk.
        chunk_cache: Vec<(u64, Vec<u8>)>,
    },
}

/// Unified `O(1)` random-access range reader over **any** [`BlockStorage`] + [`AeadCipher`],
/// seamlessly handling BOTH plaintext binary containers and `SCRYP002` seekable AEAD files.
///
/// Used by `crystal-lsm` (`CRYSN0S3`), `crystal-hdc` (`CRYSHDC1`), and `crystal-ann` (`CRYSVEC2`)
/// to guarantee identical security, zero duplicated seek logic, and full SPI portability.
pub struct EnvelopeReader<'a> {
    storage: &'a dyn BlockStorage,
    cipher: &'a dyn AeadCipher,
    key: String,
    state: EnvelopeState,
    chunks_decrypted: u64,
}

impl<'a> EnvelopeReader<'a> {
    pub fn open(
        storage: &'a dyn BlockStorage,
        cipher: &'a dyn AeadCipher,
        key: &str,
        enc: Option<&EnvelopeCrypto>,
    ) -> io::Result<Self> {
        let total_file_len = storage.file_len(key)?;
        if total_file_len < 8 {
            return Ok(Self {
                storage,
                cipher,
                key: key.to_string(),
                state: EnvelopeState::Plain {
                    total_len: total_file_len,
                },
                chunks_decrypted: 0,
            });
        }
        let probe = storage.read_range(key, 0, 8)?;
        if probe.as_slice() == SCRYP_V2_MAGIC {
            let cfg = enc.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "container is SCRYP002-encrypted; EnvelopeCrypto key required",
                )
            })?;
            if total_file_len < SCRYP_V2_HEADER_LEN as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated SCRYP002 header",
                ));
            }
            let hdr_bytes = storage.read_range(key, 0, SCRYP_V2_HEADER_LEN)?;
            let header = parse_v2_header(&hdr_bytes, &cfg.namespace)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            let expected_len = (SCRYP_V2_HEADER_LEN as u64)
                .checked_add(header.total_plaintext_len)
                .and_then(|v| v.checked_add(header.chunk_count * AEAD_TAG_LEN as u64))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "size overflow"))?;
            if total_file_len != expected_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "SCRYP_TAMPER_DETECTED: encrypted container length mismatch",
                ));
            }
            Ok(Self {
                storage,
                cipher,
                key: key.to_string(),
                state: EnvelopeState::ScrypV2 {
                    header,
                    dek: cfg.dek.clone(),
                    namespace: cfg.namespace.clone(),
                    chunk_cache: Vec::with_capacity(4),
                },
                chunks_decrypted: 0,
            })
        } else {
            Ok(Self {
                storage,
                cipher,
                key: key.to_string(),
                state: EnvelopeState::Plain {
                    total_len: total_file_len,
                },
                chunks_decrypted: 0,
            })
        }
    }

    pub fn is_encrypted(&self) -> bool {
        matches!(self.state, EnvelopeState::ScrypV2 { .. })
    }

    pub fn plaintext_len(&self) -> u64 {
        match &self.state {
            EnvelopeState::Plain { total_len } => *total_len,
            EnvelopeState::ScrypV2 { header, .. } => header.total_plaintext_len,
        }
    }

    /// Number of AEAD chunks actually authenticated & decrypted by this reader (useful for auditing O(1) I/O).
    pub fn chunks_decrypted(&self) -> u64 {
        self.chunks_decrypted
    }

    /// Read plaintext byte range `[offset .. offset + len)` in `O(1)` random I/O.
    pub fn read_range(&mut self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;

        match &mut self.state {
            EnvelopeState::Plain { total_len } => {
                if end > *total_len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "range out of bounds",
                    ));
                }
                self.storage.read_range(&self.key, offset, len)
            }
            EnvelopeState::ScrypV2 {
                header,
                dek,
                namespace,
                chunk_cache,
            } => {
                if end > header.total_plaintext_len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "SCRYP_RANGE_OUT_OF_BOUNDS",
                    ));
                }
                let csize = header.chunk_size as u64;
                let stride = csize + AEAD_TAG_LEN as u64;
                let first_chunk = offset / csize;
                let last_chunk = (end - 1) / csize;
                let mut out = Vec::with_capacity(len);

                for chunk_idx in first_chunk..=last_chunk {
                    let chunk_pt_len = if chunk_idx + 1 < header.chunk_count {
                        csize as usize
                    } else {
                        (header.total_plaintext_len - chunk_idx * csize) as usize
                    };

                    // Hit tiny chunk cache first
                    let cached_pos = chunk_cache.iter().position(|(idx, _)| *idx == chunk_idx);
                    let pt_slice: &[u8] = if let Some(pos) = cached_pos {
                        &chunk_cache[pos].1
                    } else {
                        let disk_off = SCRYP_V2_HEADER_LEN as u64 + chunk_idx * stride;
                        let raw = self.storage.read_range(
                            &self.key,
                            disk_off,
                            chunk_pt_len + AEAD_TAG_LEN,
                        )?;
                        let pt = self
                            .cipher
                            .decrypt_chunk(dek, header, namespace, chunk_idx, &raw)
                            .map_err(|e| {
                                io::Error::new(io::ErrorKind::InvalidData, e.to_string())
                            })?;
                        self.chunks_decrypted += 1;
                        if chunk_cache.len() >= 4 {
                            chunk_cache.remove(0);
                        }
                        chunk_cache.push((chunk_idx, pt));
                        &chunk_cache.last().unwrap().1
                    };

                    let chunk_start_pt = chunk_idx * csize;
                    let slice_start = offset.saturating_sub(chunk_start_pt) as usize;
                    let slice_end = (end - chunk_start_pt).min(chunk_pt_len as u64) as usize;
                    out.extend_from_slice(&pt_slice[slice_start..slice_end]);
                }

                Ok(out)
            }
        }
    }

    /// Batched `O(1)` random-access range reads over **1** OS file handle / lock, deduplicating
    /// overlapping `SCRYP002` AEAD chunks across the entire batch!
    pub fn read_ranges(&mut self, ranges: &[(u64, usize)]) -> io::Result<Vec<Vec<u8>>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        match &mut self.state {
            EnvelopeState::Plain { total_len } => {
                for &(offset, len) in ranges {
                    let end = offset.checked_add(len as u64).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "range overflow")
                    })?;
                    if end > *total_len {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "range out of bounds",
                        ));
                    }
                }
                self.storage.read_ranges(&self.key, ranges)
            }
            EnvelopeState::ScrypV2 {
                header,
                dek,
                namespace,
                chunk_cache,
            } => {
                let csize = header.chunk_size as u64;
                let stride = csize + AEAD_TAG_LEN as u64;

                // 1. Validate bounds and collect unique missing chunk indices in sorted order
                let mut needed_chunks: Vec<u64> = Vec::with_capacity(ranges.len() * 2);
                for &(offset, len) in ranges {
                    if len == 0 {
                        continue;
                    }
                    let end = offset.checked_add(len as u64).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "range overflow")
                    })?;
                    if end > header.total_plaintext_len {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "SCRYP_RANGE_OUT_OF_BOUNDS",
                        ));
                    }
                    let first = offset / csize;
                    let last = (end - 1) / csize;
                    for ci in first..=last {
                        needed_chunks.push(ci);
                    }
                }
                needed_chunks.sort_unstable();
                needed_chunks.dedup();

                // 2. Identify uncached chunks & fetch all of them in ONE batched storage read
                let mut missing_idx = Vec::new();
                let mut disk_reqs = Vec::new();
                for &ci in &needed_chunks {
                    if chunk_cache.iter().any(|(cached_i, _)| *cached_i == ci) {
                        continue;
                    }
                    let chunk_pt_len = if ci + 1 < header.chunk_count {
                        csize as usize
                    } else {
                        (header.total_plaintext_len - ci * csize) as usize
                    };
                    let disk_off = SCRYP_V2_HEADER_LEN as u64 + ci * stride;
                    missing_idx.push(ci);
                    disk_reqs.push((disk_off, chunk_pt_len + AEAD_TAG_LEN));
                }

                let mut batch_map: HashMap<u64, Vec<u8>> =
                    HashMap::with_capacity(needed_chunks.len());
                for (ci, pt) in chunk_cache.iter() {
                    if needed_chunks.binary_search(ci).is_ok() {
                        batch_map.insert(*ci, pt.clone());
                    }
                }

                if !disk_reqs.is_empty() {
                    let raw_chunks = self.storage.read_ranges(&self.key, &disk_reqs)?;
                    for (ci, raw) in missing_idx.into_iter().zip(raw_chunks) {
                        let pt = self
                            .cipher
                            .decrypt_chunk(dek, header, namespace, ci, &raw)
                            .map_err(|e| {
                                io::Error::new(io::ErrorKind::InvalidData, e.to_string())
                            })?;
                        self.chunks_decrypted += 1;
                        batch_map.insert(ci, pt);
                    }
                }

                // Refresh tiny 4-slot cache with most recent chunks from this batch
                for &ci in needed_chunks.iter().rev().take(4) {
                    if !chunk_cache.iter().any(|(k, _)| *k == ci) {
                        if let Some(pt) = batch_map.get(&ci) {
                            if chunk_cache.len() >= 4 {
                                chunk_cache.remove(0);
                            }
                            chunk_cache.push((ci, pt.clone()));
                        }
                    }
                }

                // 3. Slice exact requested plaintext ranges
                let mut out = Vec::with_capacity(ranges.len());
                for &(offset, len) in ranges {
                    if len == 0 {
                        out.push(Vec::new());
                        continue;
                    }
                    let end = offset + len as u64;
                    let first = offset / csize;
                    let last = (end - 1) / csize;
                    let mut buf = Vec::with_capacity(len);
                    for ci in first..=last {
                        let pt = &batch_map[&ci];
                        let chunk_start = ci * csize;
                        let s0 = offset.saturating_sub(chunk_start) as usize;
                        let s1 = (end - chunk_start).min(pt.len() as u64) as usize;
                        buf.extend_from_slice(&pt[s0..s1]);
                    }
                    out.push(buf);
                }
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spi_memory_storage_envelope_reader_and_crc32c_roundtrip() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);

        let storage = MemoryBlockStorage::new();
        let cipher = PureRustXChaCha20;
        let master = SecretKey::generate().unwrap();
        let provider = LocalMasterKeyProvider::new(master);
        let enc = EnvelopeCrypto::from_provider(&provider, "spi_test_ns", b"salt_1234567890a")
            .unwrap()
            .with_chunk_size(4096);

        let payload: Vec<u8> = (0..14_000u32)
            .map(|i| ((i * 29 + 13) & 0xFF) as u8)
            .collect();
        let written =
            write_envelope(&storage, &cipher, "demo/blob.scryp", &payload, Some(&enc)).unwrap();
        assert!(written > payload.len() as u64);
        assert!(storage.exists("demo/blob.scryp"));

        // Full read through SPI
        let opened = read_envelope(&storage, &cipher, "demo/blob.scryp", Some(&enc)).unwrap();
        assert_eq!(opened, payload);

        // O(1) cross-chunk random read + cache hit verification
        let mut reader =
            EnvelopeReader::open(&storage, &cipher, "demo/blob.scryp", Some(&enc)).unwrap();
        assert!(reader.is_encrypted());
        assert_eq!(reader.plaintext_len(), payload.len() as u64);
        let s1 = reader.read_range(4000, 200).unwrap();
        assert_eq!(&s1[..], &payload[4000..4200]);
        assert_eq!(reader.chunks_decrypted(), 2); // chunks 0 and 1
        // Second read inside chunk 1 hits cache -> zero extra decryptions!
        let s2 = reader.read_range(4300, 100).unwrap();
        assert_eq!(&s2[..], &payload[4300..4400]);
        assert_eq!(reader.chunks_decrypted(), 2);

        // Plaintext path through exact same EnvelopeReader
        write_envelope(&storage, &cipher, "demo/plain.bin", &payload, None).unwrap();
        let mut plain_reader =
            EnvelopeReader::open(&storage, &cipher, "demo/plain.bin", None).unwrap();
        assert!(!plain_reader.is_encrypted());
        assert_eq!(
            plain_reader.read_range(9000, 128).unwrap(),
            &payload[9000..9128]
        );
    }
}

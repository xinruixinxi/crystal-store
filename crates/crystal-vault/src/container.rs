// SPDX-License-Identifier: MIT OR Apache-2.0
//! `SCRYP002` Seekable Chunked AEAD Binary Container (with `SCRYP001` read compatibility).
//!
//! ## `SCRYP002` Fixed 64-Byte Header (Little-Endian)
//! ```text
//! Offset  Size  Field
//! ------  ----  -----------------------------------------------------------
//!  0..8     8   magic               = b"SCRYP002"
//!  8..9     1   version             = 2
//!  9..10    1   cipher_id           = 2 (XChaCha20-Poly1305) | 1 (ChaCha20-Poly1305)
//! 10..11    1   kdf_id              = 1 (HKDF-SHA256)
//! 11..12    1   flags               = bit 0: SEEKABLE_CHUNKS
//! 12..16    4   chunk_size          = u32 LE (default 65536 = 64 KiB)
//! 16..40   24   base_nonce          = 192-bit OS CSPRNG root nonce
//! 40..48    8   total_plaintext_len = u64 LE (TB-scale support)
//! 48..56    8   chunk_count         = u64 LE (>= 1, even for 0-byte payload)
//! 56..64    8   header_digest_8     = SHA256(header[0..56] || namespace)[0..8]
//! ```
//!
//! ## Chunk Layout (`chunk_idx = 0..chunk_count`)
//! - Fixed stride on disk for every non-final chunk: `chunk_size + 16` bytes.
//! - Byte offset of chunk `i`: `64 + i * (chunk_size + 16)` -> **O(1) random-access decryption**!
//! - Per-chunk nonce: `base_nonce` with bytes `16..24` XOR'd with `chunk_idx.to_le_bytes()`.
//! - Per-chunk AAD: `header[0..64] || namespace || LE64(chunk_idx) || u8(is_final)` —
//!   prevents header tampering, chunk reordering, chunk truncation, and cross-namespace replay.

use crate::crypto::{
    SecretKey, chacha20_poly1305_decrypt, fill_os_random, sha256, xchacha20_poly1305_decrypt,
    xchacha20_poly1305_encrypt,
};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

pub const SCRYP_V2_MAGIC: &[u8; 8] = b"SCRYP002";
pub const SCRYP_V1_MAGIC: &[u8; 8] = b"SCRYP001";
pub const SCRYP_V2_HEADER_LEN: usize = 64;
pub const SCRYP_V1_HEADER_LEN: usize = 28;
pub const AEAD_TAG_LEN: usize = 16;

pub const CIPHER_CHACHA20_POLY1305: u8 = 1;
pub const CIPHER_XCHACHA20_POLY1305: u8 = 2;
pub const KDF_HKDF_SHA256: u8 = 1;
pub const FLAG_SEEKABLE_CHUNKS: u8 = 0x01;
pub const DEFAULT_CHUNK_SIZE: u32 = 65_536;
pub const MIN_CHUNK_SIZE: u32 = 4_096;
pub const MAX_CHUNK_SIZE: u32 = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContainerError {
    InvalidFormat(&'static str),
    TamperDetected(&'static str),
    RangeOutOfBounds,
    Io(String),
}

impl std::fmt::Display for ContainerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidFormat(m) => write!(f, "SCRYP_INVALID: {}", m),
            Self::TamperDetected(m) => write!(f, "SCRYP_TAMPER_DETECTED: {}", m),
            Self::RangeOutOfBounds => write!(f, "SCRYP_RANGE_OUT_OF_BOUNDS"),
            Self::Io(e) => write!(f, "SCRYP_IO: {}", e),
        }
    }
}

impl std::error::Error for ContainerError {}

impl From<io::Error> for ContainerError {
    fn from(e: io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

/// Parsed `SCRYP002` binary header metadata (zero plaintext exposure).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrypHeader {
    pub version: u8,
    pub cipher_id: u8,
    pub kdf_id: u8,
    pub flags: u8,
    pub chunk_size: u32,
    pub base_nonce: [u8; 24],
    pub total_plaintext_len: u64,
    pub chunk_count: u64,
    pub raw_header: [u8; SCRYP_V2_HEADER_LEN],
}

fn header_digest_8(prefix56: &[u8], namespace: &str) -> [u8; 8] {
    let mut buf = Vec::with_capacity(56 + namespace.len());
    buf.extend_from_slice(prefix56);
    buf.extend_from_slice(namespace.as_bytes());
    let d = sha256(&buf);
    let mut out = [0u8; 8];
    out.copy_from_slice(&d[..8]);
    out
}

fn derive_chunk_nonce(base_nonce: &[u8; 24], chunk_idx: u64) -> [u8; 24] {
    let mut n = *base_nonce;
    let idx_bytes = chunk_idx.to_le_bytes();
    for i in 0..8 {
        n[16 + i] ^= idx_bytes[i];
    }
    n
}

fn build_chunk_aad(
    raw_header: &[u8; SCRYP_V2_HEADER_LEN],
    namespace: &str,
    chunk_idx: u64,
    is_final: bool,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(SCRYP_V2_HEADER_LEN + namespace.len() + 9);
    aad.extend_from_slice(raw_header);
    aad.extend_from_slice(namespace.as_bytes());
    aad.extend_from_slice(&chunk_idx.to_le_bytes());
    aad.push(if is_final { 1 } else { 0 });
    aad
}

/// Seal arbitrary plaintext into a seekable chunked `SCRYP002` AEAD binary container.
pub fn seal_v2(
    key: &SecretKey,
    namespace: &str,
    plaintext: &[u8],
    chunk_size: u32,
) -> Result<Vec<u8>, ContainerError> {
    let csize = chunk_size.clamp(MIN_CHUNK_SIZE, MAX_CHUNK_SIZE);
    let mut base_nonce = [0u8; 24];
    fill_os_random(&mut base_nonce)?;

    let total_len = plaintext.len() as u64;
    let chunk_count = if plaintext.is_empty() {
        1u64
    } else {
        (plaintext.len() as u64).div_ceil(csize as u64)
    };

    let mut header = [0u8; SCRYP_V2_HEADER_LEN];
    header[0..8].copy_from_slice(SCRYP_V2_MAGIC);
    header[8] = 2;
    header[9] = CIPHER_XCHACHA20_POLY1305;
    header[10] = KDF_HKDF_SHA256;
    header[11] = FLAG_SEEKABLE_CHUNKS;
    header[12..16].copy_from_slice(&csize.to_le_bytes());
    header[16..40].copy_from_slice(&base_nonce);
    header[40..48].copy_from_slice(&total_len.to_le_bytes());
    header[48..56].copy_from_slice(&chunk_count.to_le_bytes());
    let d8 = header_digest_8(&header[0..56], namespace);
    header[56..64].copy_from_slice(&d8);

    let out_cap = SCRYP_V2_HEADER_LEN + plaintext.len() + (chunk_count as usize) * AEAD_TAG_LEN;
    let mut out = Vec::with_capacity(out_cap);
    out.extend_from_slice(&header);

    if plaintext.is_empty() {
        let nonce = derive_chunk_nonce(&base_nonce, 0);
        let aad = build_chunk_aad(&header, namespace, 0, true);
        let (ct, tag) = xchacha20_poly1305_encrypt(key.as_bytes(), &nonce, &aad, &[]);
        out.extend_from_slice(&ct);
        out.extend_from_slice(&tag);
        return Ok(out);
    }

    for (idx, chunk) in plaintext.chunks(csize as usize).enumerate() {
        let chunk_idx = idx as u64;
        let is_final = chunk_idx + 1 == chunk_count;
        let nonce = derive_chunk_nonce(&base_nonce, chunk_idx);
        let aad = build_chunk_aad(&header, namespace, chunk_idx, is_final);
        let (ct, tag) = xchacha20_poly1305_encrypt(key.as_bytes(), &nonce, &aad, chunk);
        out.extend_from_slice(&ct);
        out.extend_from_slice(&tag);
    }

    Ok(out)
}

/// Parse and pre-validate a 64-byte `SCRYP002` header.
pub fn parse_v2_header(bytes: &[u8], namespace: &str) -> Result<ScrypHeader, ContainerError> {
    if bytes.len() < SCRYP_V2_HEADER_LEN {
        return Err(ContainerError::InvalidFormat(
            "header truncated (<64 bytes)",
        ));
    }
    if &bytes[0..8] != SCRYP_V2_MAGIC {
        return Err(ContainerError::InvalidFormat(
            "magic mismatch (expected SCRYP002)",
        ));
    }
    let version = bytes[8];
    if version != 2 {
        return Err(ContainerError::InvalidFormat("unsupported SCRYP version"));
    }
    let cipher_id = bytes[9];
    if cipher_id != CIPHER_XCHACHA20_POLY1305 && cipher_id != CIPHER_CHACHA20_POLY1305 {
        return Err(ContainerError::InvalidFormat("unsupported cipher_id"));
    }
    let kdf_id = bytes[10];
    let flags = bytes[11];
    let chunk_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    if !(MIN_CHUNK_SIZE..=MAX_CHUNK_SIZE).contains(&chunk_size) {
        return Err(ContainerError::InvalidFormat(
            "chunk_size out of valid range",
        ));
    }
    let mut base_nonce = [0u8; 24];
    base_nonce.copy_from_slice(&bytes[16..40]);
    let total_plaintext_len = u64::from_le_bytes(bytes[40..48].try_into().unwrap());
    let chunk_count = u64::from_le_bytes(bytes[48..56].try_into().unwrap());
    let expected_chunks = if total_plaintext_len == 0 {
        1u64
    } else {
        total_plaintext_len.div_ceil(chunk_size as u64)
    };
    if chunk_count != expected_chunks {
        return Err(ContainerError::TamperDetected(
            "chunk_count inconsistent with total_plaintext_len",
        ));
    }

    let expected_d8 = header_digest_8(&bytes[0..56], namespace);
    if bytes[56..64] != expected_d8 {
        return Err(ContainerError::TamperDetected(
            "header digest / namespace mismatch",
        ));
    }

    let mut raw_header = [0u8; SCRYP_V2_HEADER_LEN];
    raw_header.copy_from_slice(&bytes[0..SCRYP_V2_HEADER_LEN]);

    Ok(ScrypHeader {
        version,
        cipher_id,
        kdf_id,
        flags,
        chunk_size,
        base_nonce,
        total_plaintext_len,
        chunk_count,
        raw_header,
    })
}

/// Authenticate and decrypt a single `SCRYP002` chunk payload (ciphertext || 16-byte Poly1305 tag).
pub fn decrypt_chunk_payload(
    key: &SecretKey,
    hdr: &ScrypHeader,
    namespace: &str,
    chunk_idx: u64,
    ct_with_tag: &[u8],
) -> Result<Vec<u8>, ContainerError> {
    if ct_with_tag.len() < AEAD_TAG_LEN {
        return Err(ContainerError::InvalidFormat(
            "chunk truncated below 16B tag",
        ));
    }
    let ct_len = ct_with_tag.len() - AEAD_TAG_LEN;
    let ct = &ct_with_tag[..ct_len];
    let tag: [u8; 16] = ct_with_tag[ct_len..].try_into().unwrap();
    let is_final = chunk_idx + 1 == hdr.chunk_count;
    let nonce = derive_chunk_nonce(&hdr.base_nonce, chunk_idx);
    let aad = build_chunk_aad(&hdr.raw_header, namespace, chunk_idx, is_final);

    let pt = match hdr.cipher_id {
        CIPHER_XCHACHA20_POLY1305 => {
            xchacha20_poly1305_decrypt(key.as_bytes(), &nonce, &aad, ct, &tag)
        }
        CIPHER_CHACHA20_POLY1305 => {
            let n12: [u8; 12] = nonce[..12].try_into().unwrap();
            chacha20_poly1305_decrypt(key.as_bytes(), &n12, &aad, ct, &tag)
        }
        _ => return Err(ContainerError::InvalidFormat("unsupported cipher_id")),
    }
    .map_err(ContainerError::TamperDetected)?;

    Ok(pt)
}

/// Decrypt and verify an entire `SCRYP002` container in memory.
pub fn open_v2(key: &SecretKey, namespace: &str, blob: &[u8]) -> Result<Vec<u8>, ContainerError> {
    let hdr = parse_v2_header(blob, namespace)?;
    let expected_total_bytes = (SCRYP_V2_HEADER_LEN as u64)
        .checked_add(hdr.total_plaintext_len)
        .and_then(|v| v.checked_add(hdr.chunk_count * AEAD_TAG_LEN as u64))
        .ok_or(ContainerError::InvalidFormat("container size overflow"))?;
    if blob.len() as u64 != expected_total_bytes {
        return Err(ContainerError::TamperDetected(
            "container byte length mismatch (truncated or trailing data)",
        ));
    }

    let mut out = Vec::with_capacity(hdr.total_plaintext_len as usize);
    let csize = hdr.chunk_size as u64;
    let stride = csize + AEAD_TAG_LEN as u64;

    for chunk_idx in 0..hdr.chunk_count {
        let start = (SCRYP_V2_HEADER_LEN as u64 + chunk_idx * stride) as usize;
        let pt_len = if chunk_idx + 1 < hdr.chunk_count {
            csize as usize
        } else if hdr.total_plaintext_len == 0 {
            0usize
        } else {
            (hdr.total_plaintext_len - chunk_idx * csize) as usize
        };
        let end = start + pt_len + AEAD_TAG_LEN;
        let pt = decrypt_chunk_payload(key, &hdr, namespace, chunk_idx, &blob[start..end])?;
        out.extend_from_slice(&pt);
    }

    Ok(out)
}

/// Backward-compatible reader for legacy `SCRYP001` (28B header + ChaCha20-Poly1305) containers.
pub fn open_v1_compat(
    key: &SecretKey,
    namespace: &str,
    blob: &[u8],
) -> Result<Vec<u8>, ContainerError> {
    if blob.len() < SCRYP_V1_HEADER_LEN + AEAD_TAG_LEN {
        return Err(ContainerError::InvalidFormat("SCRYP001 truncated"));
    }
    if &blob[0..8] != SCRYP_V1_MAGIC || blob[8] != 1 {
        return Err(ContainerError::InvalidFormat(
            "invalid SCRYP001 magic/version",
        ));
    }
    let nonce: [u8; 12] = blob[12..24].try_into().unwrap();
    let pt_len = u32::from_le_bytes(blob[24..28].try_into().unwrap()) as usize;
    if blob.len() != SCRYP_V1_HEADER_LEN + pt_len + AEAD_TAG_LEN {
        return Err(ContainerError::TamperDetected("SCRYP001 length mismatch"));
    }
    let ct = &blob[SCRYP_V1_HEADER_LEN..SCRYP_V1_HEADER_LEN + pt_len];
    let tag: [u8; 16] = blob[SCRYP_V1_HEADER_LEN + pt_len..].try_into().unwrap();
    let mut aad = Vec::with_capacity(SCRYP_V1_HEADER_LEN + namespace.len());
    aad.extend_from_slice(&blob[0..SCRYP_V1_HEADER_LEN]);
    aad.extend_from_slice(namespace.as_bytes());
    chacha20_poly1305_decrypt(key.as_bytes(), &nonce, &aad, ct, &tag)
        .map_err(ContainerError::TamperDetected)
}

/// Open either a `SCRYP002` or legacy `SCRYP001` container seamlessly.
pub fn open_any(key: &SecretKey, namespace: &str, blob: &[u8]) -> Result<Vec<u8>, ContainerError> {
    if blob.len() >= 8 && &blob[0..8] == SCRYP_V1_MAGIC {
        open_v1_compat(key, namespace, blob)
    } else {
        open_v2(key, namespace, blob)
    }
}

/// O(1) random-access range reader directly over an encrypted `SCRYP002` file on disk.
/// Only seeks to and authenticates/decrypts the exact chunks covering `[offset .. offset + len)`.
pub struct SeekableScrypReader {
    file: File,
    header: ScrypHeader,
    key: SecretKey,
    namespace: String,
}

impl SeekableScrypReader {
    pub fn open(path: &Path, key: SecretKey, namespace: &str) -> Result<Self, ContainerError> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut hdr_buf = [0u8; SCRYP_V2_HEADER_LEN];
        file.read_exact(&mut hdr_buf)?;
        let header = parse_v2_header(&hdr_buf, namespace)?;
        let expected_len = (SCRYP_V2_HEADER_LEN as u64)
            .checked_add(header.total_plaintext_len)
            .and_then(|v| v.checked_add(header.chunk_count * AEAD_TAG_LEN as u64))
            .ok_or(ContainerError::InvalidFormat("size overflow"))?;
        if file_len != expected_len {
            return Err(ContainerError::TamperDetected(
                "encrypted file size mismatch",
            ));
        }
        Ok(Self {
            file,
            header,
            key,
            namespace: namespace.to_string(),
        })
    }

    pub fn header(&self) -> &ScrypHeader {
        &self.header
    }

    pub fn plaintext_len(&self) -> u64 {
        self.header.total_plaintext_len
    }

    /// Authenticate and decrypt only the chunk(s) spanning plaintext byte range `[offset .. offset + len)`.
    pub fn read_range(&mut self, offset: u64, len: usize) -> Result<Vec<u8>, ContainerError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let end = offset
            .checked_add(len as u64)
            .ok_or(ContainerError::RangeOutOfBounds)?;
        if end > self.header.total_plaintext_len {
            return Err(ContainerError::RangeOutOfBounds);
        }

        let csize = self.header.chunk_size as u64;
        let stride = csize + AEAD_TAG_LEN as u64;
        let first_chunk = offset / csize;
        let last_chunk = (end - 1) / csize;
        let mut out = Vec::with_capacity(len);

        for chunk_idx in first_chunk..=last_chunk {
            let chunk_pt_len = if chunk_idx + 1 < self.header.chunk_count {
                csize as usize
            } else {
                (self.header.total_plaintext_len - chunk_idx * csize) as usize
            };
            let disk_off = SCRYP_V2_HEADER_LEN as u64 + chunk_idx * stride;
            self.file.seek(SeekFrom::Start(disk_off))?;
            let mut raw = vec![0u8; chunk_pt_len + AEAD_TAG_LEN];
            self.file.read_exact(&mut raw)?;

            let pt =
                decrypt_chunk_payload(&self.key, &self.header, &self.namespace, chunk_idx, &raw)?;

            let chunk_start_pt = chunk_idx * csize;
            let slice_start = offset.saturating_sub(chunk_start_pt) as usize;
            let slice_end = (end - chunk_start_pt).min(chunk_pt_len as u64) as usize;
            out.extend_from_slice(&pt[slice_start..slice_end]);
        }

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scryp002_seal_open_random_seek_and_tamper_defenses() {
        let key = SecretKey::generate().unwrap();
        let ns = "tenant_alpha";
        // Multi-chunk payload (~140 KB across 4×36KB chunks? use 4096B chunks -> 4 chunks)
        let mut payload = Vec::with_capacity(15_000);
        for i in 0..15_000u32 {
            payload.push(((i * 31 + 7) & 0xFF) as u8);
        }

        let sealed = seal_v2(&key, ns, &payload, 4096).unwrap();
        let hdr = parse_v2_header(&sealed, ns).unwrap();
        assert_eq!(hdr.chunk_count, 4);
        assert_eq!(hdr.total_plaintext_len, 15_000);

        // 1. Full roundtrip
        let opened = open_v2(&key, ns, &sealed).unwrap();
        assert_eq!(opened, payload);

        // 2. O(1) seekable file range read spanning chunk boundary (chunk 1 -> chunk 2)
        let tmp_path =
            std::env::temp_dir().join(format!("scryp002_seek_test_{}.scryp", std::process::id()));
        std::fs::write(&tmp_path, &sealed).unwrap();
        {
            let mut reader = SeekableScrypReader::open(&tmp_path, key.clone(), ns).unwrap();
            let slice = reader.read_range(4000, 300).unwrap();
            assert_eq!(&slice[..], &payload[4000..4300]);
            let tail = reader.read_range(14_900, 100).unwrap();
            assert_eq!(&tail[..], &payload[14_900..15_000]);
        }
        let _ = std::fs::remove_file(&tmp_path);

        // 3. Wrong namespace rejected
        assert!(matches!(
            open_v2(&key, "tenant_beta", &sealed),
            Err(ContainerError::TamperDetected(_))
        ));

        // 4. 1-bit flip in ciphertext rejected
        let mut flipped = sealed.clone();
        flipped[SCRYP_V2_HEADER_LEN + 100] ^= 0x01;
        assert!(matches!(
            open_v2(&key, ns, &flipped),
            Err(ContainerError::TamperDetected(_))
        ));

        // 5. Chunk reordering attack (swap chunk 0 and chunk 1) rejected
        let stride = 4096 + AEAD_TAG_LEN;
        let mut swapped = sealed.clone();
        let c0 = sealed[SCRYP_V2_HEADER_LEN..SCRYP_V2_HEADER_LEN + stride].to_vec();
        let c1 = sealed[SCRYP_V2_HEADER_LEN + stride..SCRYP_V2_HEADER_LEN + 2 * stride].to_vec();
        swapped[SCRYP_V2_HEADER_LEN..SCRYP_V2_HEADER_LEN + stride].copy_from_slice(&c1);
        swapped[SCRYP_V2_HEADER_LEN + stride..SCRYP_V2_HEADER_LEN + 2 * stride]
            .copy_from_slice(&c0);
        assert!(matches!(
            open_v2(&key, ns, &swapped),
            Err(ContainerError::TamperDetected(_))
        ));

        // 6. Empty payload roundtrip
        let empty_sealed = seal_v2(&key, ns, &[], DEFAULT_CHUNK_SIZE).unwrap();
        assert!(open_v2(&key, ns, &empty_sealed).unwrap().is_empty());
    }
}

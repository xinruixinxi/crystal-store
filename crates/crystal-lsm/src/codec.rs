// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency binary codecs, checksums, Bloom filter, 128-bit dedup fingerprints,
//! and bilingual (CJK + ASCII/Code) tokenizer for `crystal-lsm`.

use std::io;

pub const BLOOM_BYTES: usize = 8192; // 65,536 bits = 8 KiB per shard
pub const BLOOM_BITS: usize = BLOOM_BYTES * 8;

// ============================================================================
// 1. CRC32C (Castagnoli, 0x82F63B78) — Re-exported from `crystal-vault` bedrock
// ============================================================================

pub use crystal_vault::{crc32c, crc32c_update};

// ============================================================================
// 2. FNV-1a 64-bit, SplitMix64, 128-bit Normalized Dedup Fingerprint & Bloom
// ============================================================================

#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// 128-bit normalized content fingerprint (ignores ASCII case and redundant whitespace)
/// for cross-shard streaming deduplication (`DEDUP_INDEX.cidx`, 16 bytes/doc).
pub fn normalized_content_fp128(title: &str, body: &str) -> u128 {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;

    let feed = |s: &str, h1: &mut u64, h2: &mut u64| {
        let mut prev_ws = true;
        for b in s.bytes() {
            if b.is_ascii_whitespace() {
                if !prev_ws {
                    *h1 ^= b' ' as u64;
                    *h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
                    *h2 = h2
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(b' ' as u64);
                    prev_ws = true;
                }
                continue;
            }
            prev_ws = false;
            let nb = b.to_ascii_lowercase();
            *h1 ^= nb as u64;
            *h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            *h2 = h2
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(nb as u64);
        }
    };

    feed(title, &mut h1, &mut h2);
    h1 ^= 0xFF;
    h2 ^= 0x5A5A;
    feed(body, &mut h1, &mut h2);

    ((splitmix64(h1) as u128) << 64) | (splitmix64(h2) as u128)
}

#[inline]
pub fn bloom_insert(bloom: &mut [u8; BLOOM_BYTES], term: &[u8]) {
    let h1 = fnv1a_64(term);
    let h2 = splitmix64(h1 ^ 0xA5A5_5A5A_1234_5678);
    for k in 0..3u64 {
        let bit = (h1.wrapping_add(k.wrapping_mul(h2)) as usize) % BLOOM_BITS;
        bloom[bit >> 3] |= 1u8 << (bit & 7);
    }
}

#[inline]
pub fn bloom_contains(bloom: &[u8], term: &[u8]) -> bool {
    if bloom.len() != BLOOM_BYTES {
        return true;
    }
    let h1 = fnv1a_64(term);
    let h2 = splitmix64(h1 ^ 0xA5A5_5A5A_1234_5678);
    for k in 0..3u64 {
        let bit = (h1.wrapping_add(k.wrapping_mul(h2)) as usize) % BLOOM_BITS;
        if (bloom[bit >> 3] & (1u8 << (bit & 7))) == 0 {
            return false;
        }
    }
    true
}

// ============================================================================
// 3. Delta-Varint (LEB128 u32) for Posting Lists
// ============================================================================

#[inline]
pub fn write_varint_u32(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
pub fn read_varint_u32(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let mut res = 0u32;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 35 {
        let b = buf[*pos];
        *pos += 1;
        res |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Some(res);
        }
        shift += 7;
    }
    None
}

// ============================================================================
// 4. Pure-Rust Fast 3-Byte Hash LZ77 (64 KiB Sliding Window, Zero Dependencies)
// ============================================================================
// Wire encoding:
//   - Token byte `t`:
//     - If `(t & 0x80) == 0`: literal run of `(t & 0x7F) + 1` bytes (1..=128) follow directly.
//     - If `(t & 0x80) != 0`: back-reference match:
//       - `len  = ((t & 0x7F) as usize) + 3`  (3..=130 bytes)
//       - followed by 2 bytes `dist_minus_1: u16 LE` (distance 1..=65536).

const LZ_HASH_BITS: usize = 14;
const LZ_HASH_SIZE: usize = 1 << LZ_HASH_BITS;
const LZ_MAX_DIST: usize = 65_536;
const LZ_MAX_MATCH: usize = 130;

#[inline]
fn lz_hash3(b0: u8, b1: u8, b2: u8) -> usize {
    let v = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16);
    ((v.wrapping_mul(0x1e35_a7bd)) >> (32 - LZ_HASH_BITS)) as usize
}

pub fn fast_lz77_compress(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(input.len() / 2 + 16);
    let mut head = vec![u32::MAX; LZ_HASH_SIZE];
    let n = input.len();
    let mut pos = 0usize;
    let mut lit_start = 0usize;

    let flush_literals = |out: &mut Vec<u8>, input: &[u8], start: usize, end: usize| {
        let mut p = start;
        while p < end {
            let chunk = (end - p).min(128);
            out.push((chunk - 1) as u8);
            out.extend_from_slice(&input[p..p + chunk]);
            p += chunk;
        }
    };

    while pos + 3 <= n {
        let h = lz_hash3(input[pos], input[pos + 1], input[pos + 2]);
        let cand = head[h];
        head[h] = pos as u32;

        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        if cand != u32::MAX {
            let cpos = cand as usize;
            let dist = pos - cpos;
            if dist > 0 && dist <= LZ_MAX_DIST && input[cpos] == input[pos] {
                let max_l = (n - pos).min(LZ_MAX_MATCH);
                let mut l = 0usize;
                while l < max_l && input[cpos + l] == input[pos + l] {
                    l += 1;
                }
                if l >= 4 {
                    best_len = l;
                    best_dist = dist;
                }
            }
        }

        if best_len >= 4 {
            if lit_start < pos {
                flush_literals(&mut out, input, lit_start, pos);
            }
            out.push(0x80 | ((best_len - 3) as u8));
            let d16 = (best_dist - 1) as u16;
            out.extend_from_slice(&d16.to_le_bytes());
            // Update hash for 1 skipped position to improve match density on repetitive blocks
            if pos + 1 + 3 <= n {
                let h1 = lz_hash3(input[pos + 1], input[pos + 2], input[pos + 3]);
                head[h1] = (pos + 1) as u32;
            }
            pos += best_len;
            lit_start = pos;
        } else {
            pos += 1;
        }
    }

    if lit_start < n {
        flush_literals(&mut out, input, lit_start, n);
    }
    out
}

pub fn fast_lz77_decompress(comp: &[u8], expected_raw_len: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(expected_raw_len);
    let mut pos = 0usize;
    let n = comp.len();

    while pos < n {
        let tok = comp[pos];
        pos += 1;
        if (tok & 0x80) == 0 {
            let len = (tok as usize) + 1;
            if pos + len > n {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "LZ77 truncated literal run",
                ));
            }
            out.extend_from_slice(&comp[pos..pos + len]);
            pos += len;
        } else {
            let len = ((tok & 0x7F) as usize) + 3;
            if pos + 2 > n {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "LZ77 truncated match distance",
                ));
            }
            let dist = u16::from_le_bytes([comp[pos], comp[pos + 1]]) as usize + 1;
            pos += 2;
            if dist == 0 || dist > out.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "LZ77 invalid match distance",
                ));
            }
            let start = out.len() - dist;
            for i in 0..len {
                let b = out[start + i];
                out.push(b);
            }
        }
    }

    if out.len() != expected_raw_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "LZ77 length mismatch: got {}, expected {}",
                out.len(),
                expected_raw_len
            ),
        ));
    }
    Ok(out)
}

// ============================================================================
// 5. Bilingual Tokenizer (English/Code identifiers + CJK bigrams)
// ============================================================================

/// Tokenize UTF-8 text into lowercase ASCII/code terms (`len >= 2`) and CJK character bigrams.
pub fn tokenize_bilingual(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut ascii = String::new();
    let mut cjk = Vec::new();

    let flush_ascii = |buf: &mut String, out: &mut Vec<String>| {
        if buf.len() >= 2 {
            let low = buf.to_ascii_lowercase();
            // Emit full identifier (e.g. `seekable_scryp_reader`) plus sub-parts if snake_case
            if low.contains('_') {
                for part in low.split('_').filter(|p| p.len() >= 2) {
                    out.push(part.to_string());
                }
            }
            out.push(low);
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
            flush_ascii(&mut ascii, &mut out);
            cjk.push(ch);
        } else if ch.is_ascii_alphanumeric() || ch == '_' {
            flush_cjk(&mut cjk, &mut out);
            ascii.push(ch);
        } else {
            flush_ascii(&mut ascii, &mut out);
            flush_cjk(&mut cjk, &mut out);
        }
    }
    flush_ascii(&mut ascii, &mut out);
    flush_cjk(&mut cjk, &mut out);
    out
}

pub fn slice_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz77_grouped_block_compresses_repetitive_short_docs_strongly() {
        let mut block = String::new();
        for i in 0..80 {
            block.push_str(&format!(
                "Wikidata: Q10000{i} | source=wikidata_truthy | instance_of=Q5; occupation=software_engineer; language=rust\n"
            ));
        }
        let raw = block.as_bytes();
        let comp = fast_lz77_compress(raw);
        let ratio = raw.len() as f64 / comp.len() as f64;
        assert!(
            ratio >= 3.0,
            "64KB grouped block LZ77 should achieve >=3x on repetitive records, got {:.2}x",
            ratio
        );
        let dec = fast_lz77_decompress(&comp, raw.len()).unwrap();
        assert_eq!(dec, raw);
    }

    #[test]
    fn crc32c_varint_bloom_and_fp128_roundtrip() {
        // RFC 3720 / standard CRC32C check value for "123456789" = 0xE3069283
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);

        let mut buf = Vec::new();
        for v in [0u32, 1, 127, 128, 16384, u32::MAX] {
            write_varint_u32(&mut buf, v);
        }
        let mut pos = 0;
        for expected in [0u32, 1, 127, 128, 16384, u32::MAX] {
            assert_eq!(read_varint_u32(&buf, &mut pos), Some(expected));
        }

        let mut bloom = [0u8; BLOOM_BYTES];
        bloom_insert(&mut bloom, b"xchacha20");
        assert!(bloom_contains(&bloom, b"xchacha20"));

        let f1 = normalized_content_fp128("Hello  World", "Rust\t  AEAD");
        let f2 = normalized_content_fp128("hello world", "rust aead");
        assert_eq!(f1, f2);
    }
}

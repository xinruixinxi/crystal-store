// SPDX-License-Identifier: MIT OR Apache-2.0
//! Core 4096-bit (`512 bytes`) cache-line-aligned binary hypervector primitives.
//!
//! - Zero float32 weights, zero GPU VRAM (`12×` smaller than 1536d FP32 embeddings).
//! - Deterministic SplitMix64 basis projection (quasi-orthogonal item memory).
//! - Exact algebraic XOR binding (`bind`), cyclic bit permutation (`permute`),
//!   majority-vote bipolar bundling (`BundleAccumulator`), and hardware-POPCNT Hamming similarity.

pub const HDC_BITS: usize = 4096;
pub const HDC_WORDS: usize = HDC_BITS / 64; // 64 x u64
pub const HDC_BYTES: usize = HDC_WORDS * 8; // 512 bytes/doc

/// 4096-bit binary hypervector aligned to a 64-byte CPU cache line for auto-vectorized POPCNT.
#[repr(C, align(64))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct HyperVector {
    pub words: [u64; HDC_WORDS],
}

impl std::fmt::Debug for HyperVector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "HyperVector(4096b, ones={}, w0={:#018x})",
            self.popcount(),
            self.words[0]
        )
    }
}

impl Default for HyperVector {
    fn default() -> Self {
        Self::zero()
    }
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn hash_symbol_128(domain: u8, bytes: &[u8]) -> (u64, u64) {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64 ^ (domain as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64 ^ ((domain as u64) << 32);
    for &b in bytes {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(b as u64);
    }
    (splitmix64(h1), splitmix64(h2))
}

impl HyperVector {
    /// All-zero hypervector (identity element for XOR `bind`).
    #[inline]
    pub const fn zero() -> Self {
        Self {
            words: [0u64; HDC_WORDS],
        }
    }

    /// Deterministically project any `(domain, symbol_bytes)` into a balanced 4096-bit
    /// quasi-orthogonal binary hypervector (expected popcount ≈ 2048).
    pub fn from_symbol(domain: u8, bytes: &[u8]) -> Self {
        let (mut s1, s2) = hash_symbol_128(domain, bytes);
        let mut words = [0u64; HDC_WORDS];
        for (i, slot) in words.iter_mut().enumerate() {
            s1 = s1.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mixed = s1 ^ s2.rotate_left(((i * 7) & 63) as u32);
            *slot = splitmix64(mixed);
        }
        Self { words }
    }

    /// Algebraic binding via bitwise XOR (`a.bind(&b).bind(&b) == a`).
    #[inline]
    pub fn bind(&self, other: &Self) -> Self {
        let mut words = [0u64; HDC_WORDS];
        for (dst, (&a, &b)) in words.iter_mut().zip(self.words.iter().zip(&other.words)) {
            *dst = a ^ b;
        }
        Self { words }
    }

    /// Cyclic bit-level permutation across all 4096 bits (encodes sequence / token order).
    /// Distance-preserving: `hamming(p(a), p(b)) == hamming(a, b)`.
    pub fn permute(&self, shift_bits: usize) -> Self {
        let s = shift_bits % HDC_BITS;
        if s == 0 {
            return *self;
        }
        let word_shift = s / 64;
        let bit_shift = s % 64;
        let mut words = [0u64; HDC_WORDS];
        if bit_shift == 0 {
            for (i, slot) in words.iter_mut().enumerate() {
                *slot = self.words[(i + HDC_WORDS - word_shift) % HDC_WORDS];
            }
        } else {
            let inv = 64 - bit_shift;
            for (i, slot) in words.iter_mut().enumerate() {
                let hi_idx = (i + HDC_WORDS - word_shift) % HDC_WORDS;
                let lo_idx = (hi_idx + HDC_WORDS - 1) % HDC_WORDS;
                *slot = (self.words[hi_idx] << bit_shift) | (self.words[lo_idx] >> inv);
            }
        }
        Self { words }
    }

    /// Count set bits (`1`s) across all 4096 dimensions.
    #[inline]
    pub fn popcount(&self) -> u32 {
        let mut sum = 0u32;
        for &w in &self.words {
            sum += w.count_ones();
        }
        sum
    }

    /// Exact Hamming distance in `[0, 4096]` using hardware-accelerated POPCNT.
    #[inline]
    pub fn hamming_distance(&self, other: &Self) -> u32 {
        let mut dist = 0u32;
        for i in 0..HDC_WORDS {
            dist += (self.words[i] ^ other.words[i]).count_ones();
        }
        dist
    }

    /// Normalized bipolar cosine similarity in `[-1.0, +1.0]`:
    /// `+1.0` = identical, `0.0` = orthogonal/unrelated, `-1.0` = exact bitwise inverse.
    #[inline]
    pub fn similarity(&self, other: &Self) -> f32 {
        1.0 - (2.0 * self.hamming_distance(other) as f32) / (HDC_BITS as f32)
    }

    /// 64-bit coarse locality-sensitive sketch for ultra-fast pre-filtering.
    #[inline]
    pub fn sketch64(&self) -> u64 {
        self.words[0]
    }

    /// Serialize to fixed 512-byte little-endian array.
    pub fn to_le_bytes(&self) -> [u8; HDC_BYTES] {
        let mut out = [0u8; HDC_BYTES];
        for (i, &w) in self.words.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Deserialize from fixed 512-byte little-endian slice.
    pub fn from_le_bytes(bytes: &[u8; HDC_BYTES]) -> Self {
        let mut words = [0u64; HDC_WORDS];
        for (i, slot) in words.iter_mut().enumerate() {
            *slot = u64::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        Self { words }
    }
}

/// Signed bipolar majority-vote accumulator for bundling multiple weighted hypervectors.
pub struct BundleAccumulator {
    acc: [i32; HDC_BITS],
    total_weight: u32,
}

impl Default for BundleAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl BundleAccumulator {
    pub fn new() -> Self {
        Self {
            acc: [0i32; HDC_BITS],
            total_weight: 0,
        }
    }

    /// Add `hv` with signed integer weight (`bit=1 -> +weight`, `bit=0 -> -weight`).
    pub fn add_weighted(&mut self, hv: &HyperVector, weight: i32) {
        if weight == 0 {
            return;
        }
        self.total_weight = self.total_weight.saturating_add(weight.unsigned_abs());
        for (wi, &word) in hv.words.iter().enumerate() {
            let base = wi * 64;
            let mut w = word;
            for bit in 0..64 {
                if (w & 1) != 0 {
                    self.acc[base + bit] += weight;
                } else {
                    self.acc[base + bit] -= weight;
                }
                w >>= 1;
            }
        }
    }

    /// Quantize accumulated bipolar sums into a crisp 4096-bit `HyperVector`.
    /// Deterministic balanced tie-breaking (`bit & 1 == 0`) prevents bias on even-weight sums.
    pub fn finalize(&self) -> HyperVector {
        if self.total_weight == 0 {
            return HyperVector::zero();
        }
        let mut words = [0u64; HDC_WORDS];
        for (wi, slot) in words.iter_mut().enumerate() {
            let base = wi * 64;
            let mut w = 0u64;
            for bit in 0..64 {
                let v = self.acc[base + bit];
                if v > 0 || (v == 0 && ((base + bit) & 1) == 0) {
                    w |= 1u64 << bit;
                }
            }
            *slot = w;
        }
        HyperVector { words }
    }
}

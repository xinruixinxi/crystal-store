// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic Fast Walsh-Hadamard Transform (FWHT) Randomized Orthogonal Rotation.
//!
//! Applies two rounds of `H_norm * D_k` (diagonal Rademacher sign flips followed by
//! normalized Walsh-Hadamard butterfly transform) in `O(D log D)` with zero external
//! dependencies. Strictly orthogonal (`<P x, P y> == <x, y>`, `||P x|| == ||x||`) while
//! spreading energy uniformly across coordinates so RaBitQ 1-bit / 4-bit quantization
//! has no outlier distortion.

/// Deterministic randomized orthogonal rotator for arbitrary vector dimensions.
#[derive(Debug, Clone)]
pub struct FwhtRotator {
    pub orig_dims: usize,
    pub padded_dims: usize,
    pub seed: u64,
    signs1: Vec<f32>,
    signs2: Vec<f32>,
    inv_sqrt_n: f32,
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl FwhtRotator {
    /// Create a rotator for `orig_dims` padded to the next power of two (at least 64).
    pub fn new(orig_dims: usize, seed: u64) -> Self {
        let padded_dims = orig_dims.max(64).next_power_of_two();
        let mut signs1 = Vec::with_capacity(padded_dims);
        let mut signs2 = Vec::with_capacity(padded_dims);
        let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
        for _ in 0..padded_dims {
            st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let r = splitmix64(st);
            signs1.push(if (r & 1) == 0 { 1.0 } else { -1.0 });
            signs2.push(if (r & 2) == 0 { 1.0 } else { -1.0 });
        }
        Self {
            orig_dims,
            padded_dims,
            seed,
            signs1,
            signs2,
            inv_sqrt_n: 1.0 / (padded_dims as f32).sqrt(),
        }
    }

    /// Rotate `input` (`len <= padded_dims`) into a new `padded_dims`-length orthogonal vector.
    /// Preserves inner products and Euclidean norms identically (`<P x, P y> == <x, y>`).
    pub fn rotate(&self, input: &[f32]) -> Vec<f32> {
        let mut buf = vec![0.0f32; self.padded_dims];
        let copy_len = input.len().min(self.padded_dims);
        buf[..copy_len].copy_from_slice(&input[..copy_len]);
        self.rotate_in_place(&mut buf);
        buf
    }

    /// In-place `O(D log D)` orthogonal rotation on a `padded_dims`-length slice.
    pub fn rotate_in_place(&self, buf: &mut [f32]) {
        debug_assert_eq!(buf.len(), self.padded_dims);
        for (x, &s) in buf.iter_mut().zip(&self.signs1) {
            *x *= s;
        }
        fwht_in_place(buf, self.inv_sqrt_n);
        for (x, &s) in buf.iter_mut().zip(&self.signs2) {
            *x *= s;
        }
        fwht_in_place(buf, self.inv_sqrt_n);
    }
}

#[inline]
fn fwht_in_place(buf: &mut [f32], inv_sqrt_n: f32) {
    let n = buf.len();
    let mut step = 1usize;
    while step < n {
        let stride = step << 1;
        let mut base = 0usize;
        while base < n {
            for i in 0..step {
                let u = buf[base + i];
                let v = buf[base + i + step];
                buf[base + i] = u + v;
                buf[base + i + step] = u - v;
            }
            base += stride;
        }
        step = stride;
    }
    for x in buf.iter_mut() {
        *x *= inv_sqrt_n;
    }
}

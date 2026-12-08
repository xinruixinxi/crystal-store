// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency IEEE-754 binary16 (`f16`) conversion for 2×-compressed FP16 residual reranking.

/// Convert an `f32` to IEEE-754 binary16 (`u16`) with round-to-nearest-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> Inf
        return sign | 0x7C00;
    }
    if unbiased < -14 {
        // Subnormal or underflow to zero
        if unbiased < -24 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let round_bit = 1u32 << (shift - 1);
        let mant = (m + round_bit) >> shift;
        return sign | (mant as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_frac = (frac + 0x0000_1000) >> 13;
    if h_frac >= 0x0400 {
        // Mantissa overflow increments exponent
        sign | (h_exp + 0x0400)
    } else {
        sign | h_exp | (h_frac as u16)
    }
}

/// Convert an IEEE-754 binary16 (`u16`) back to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Normalize subnormal
        let mut e = 127 - 14;
        let mut f = frac;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 31 {
        let f_bits = if frac == 0 {
            0
        } else {
            (frac << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_bits);
    }

    let f_exp = (exp + (127 - 15)) << 23;
    let f_frac = frac << 13;
    f32::from_bits(sign | f_exp | f_frac)
}

/// Encode a slice of `f32` values into little-endian packed `f16` bytes (`2 * dims` bytes).
pub fn encode_f16_vec(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
    }
    out
}

/// Compute exact inner product between an `f32` query and a packed little-endian `f16` vector.
#[inline]
pub fn dot_f32_f16_bytes(query: &[f32], f16_bytes: &[u8]) -> f32 {
    debug_assert_eq!(query.len() * 2, f16_bytes.len());
    let mut acc = 0.0f32;
    for (i, &q) in query.iter().enumerate() {
        let h = u16::from_le_bytes([f16_bytes[i * 2], f16_bytes[i * 2 + 1]]);
        acc += q * f16_to_f32(h);
    }
    acc
}

/// Exact `f32` dot product.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// L2 norm of an `f32` vector.
#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for &x in v {
        s += x * x;
    }
    s.sqrt()
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust, zero-dependency cryptographic primitives for `crystal-vault`:
//! - FIPS 180-4 SHA-256
//! - RFC 2104 HMAC-SHA256
//! - RFC 5869 HKDF-SHA256 (per-namespace DEK derivation)
//! - RFC 8439 ChaCha20-Poly1305 AEAD
//! - IETF XChaCha20-Poly1305 (HChaCha20 + 192-bit nonce AEAD)
//! - OS CSPRNG (`BCryptGenRandom` on Windows, `/dev/urandom` on Unix)
//! - Constant-time tag verification & zeroize-on-drop `SecretKey`

use std::fmt;
use std::io;
use std::sync::atomic::{Ordering, compiler_fence};

/// 256-bit secret key that wipes itself from memory on `Drop`.
#[derive(Clone)]
pub struct SecretKey([u8; 32]);

impl SecretKey {
    #[inline]
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Generate a fresh 256-bit key directly from the OS CSPRNG.
    pub fn generate() -> io::Result<Self> {
        let mut buf = [0u8; 32];
        fill_os_random(&mut buf)?;
        Ok(Self(buf))
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl Drop for SecretKey {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

impl fmt::Debug for SecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretKey([REDACTED])")
    }
}

/// Volatile memory wipe preventing compiler dead-store elimination.
#[inline(never)]
pub fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned mutable reference to a `u8`.
        unsafe {
            std::ptr::write_volatile(b, 0);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

/// Constant-time equality for 16-byte authentication tags.
#[inline(never)]
pub fn ct_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

// ============================================================================
// 1. OS CSPRNG (Zero External Dependencies)
// ============================================================================

#[cfg(windows)]
#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptGenRandom(
        h_algorithm: *mut core::ffi::c_void,
        pb_buffer: *mut u8,
        cb_buffer: u32,
        dw_flags: u32,
    ) -> i32;
}

/// Fill `dest` with cryptographically secure random bytes from the OS CSPRNG.
pub fn fill_os_random(dest: &mut [u8]) -> io::Result<()> {
    if dest.is_empty() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        for chunk in dest.chunks_mut(u32::MAX as usize) {
            let status = unsafe {
                BCryptGenRandom(
                    core::ptr::null_mut(),
                    chunk.as_mut_ptr(),
                    chunk.len() as u32,
                    BCRYPT_USE_SYSTEM_PREFERRED_RNG,
                )
            };
            if status != 0 {
                return Err(io::Error::other(format!(
                    "BCryptGenRandom failed with NTSTATUS 0x{:08x}",
                    status as u32
                )));
            }
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        use std::io::Read;
        let mut f = std::fs::File::open("/dev/urandom")?;
        f.read_exact(dest)?;
        Ok(())
    }
}

// ============================================================================
// 2. FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, RFC 5869 HKDF-SHA256
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// FIPS 180-4 SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[i * 4..(i + 1) * 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

/// Lowercase hex-encoded SHA-256 digest.
pub fn sha256_hex(data: &[u8]) -> String {
    let d = sha256(data);
    let mut s = String::with_capacity(64);
    for b in d {
        use std::fmt::Write;
        let _ = write!(&mut s, "{:02x}", b);
    }
    s
}

/// RFC 2104 HMAC-SHA256.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let digest = sha256(key);
        k_block[..32].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner_in = Vec::with_capacity(64 + msg.len());
    inner_in.extend_from_slice(&ipad);
    inner_in.extend_from_slice(msg);
    let inner_hash = sha256(&inner_in);

    let mut outer_in = [0u8; 96];
    outer_in[..64].copy_from_slice(&opad);
    outer_in[64..96].copy_from_slice(&inner_hash);
    let out = sha256(&outer_in);

    zeroize_bytes(&mut k_block);
    zeroize_bytes(&mut ipad);
    zeroize_bytes(&mut opad);
    out
}

/// RFC 5869 HKDF-Extract(salt, IKM) -> PRK (32 bytes).
pub fn hkdf_extract(salt: &[u8], ikm: &[u8]) -> [u8; 32] {
    if salt.is_empty() {
        let zeros = [0u8; 32];
        hmac_sha256(&zeros, ikm)
    } else {
        hmac_sha256(salt, ikm)
    }
}

/// RFC 5869 HKDF-Expand(PRK, info, okm_len).
pub fn hkdf_expand(prk: &[u8; 32], info: &[u8], okm_len: usize) -> Vec<u8> {
    assert!(okm_len <= 255 * 32, "HKDF-SHA256 max output is 8160 bytes");
    let n = okm_len.div_ceil(32);
    let mut okm = Vec::with_capacity(n * 32);
    let mut prev: &[u8] = &[];
    let mut prev_buf = [0u8; 32];
    for counter in 1..=(n as u8) {
        let mut msg = Vec::with_capacity(prev.len() + info.len() + 1);
        msg.extend_from_slice(prev);
        msg.extend_from_slice(info);
        msg.push(counter);
        prev_buf = hmac_sha256(prk, &msg);
        okm.extend_from_slice(&prev_buf);
        prev = &prev_buf;
    }
    zeroize_bytes(&mut prev_buf);
    okm.truncate(okm_len);
    okm
}

/// Standard RFC 5869 HKDF-SHA256 one-shot key derivation.
pub fn hkdf_sha256(salt: &[u8], ikm: &[u8], info: &[u8], okm_len: usize) -> Vec<u8> {
    let mut prk = hkdf_extract(salt, ikm);
    let out = hkdf_expand(&prk, info, okm_len);
    zeroize_bytes(&mut prk);
    out
}

/// Derive a domain-separated 256-bit DEK for a specific namespace/tenant using RFC 5869 HKDF-SHA256.
pub fn derive_namespace_dek(master_key: &SecretKey, namespace: &str, salt: &[u8]) -> SecretKey {
    let mut info = Vec::with_capacity(24 + namespace.len());
    info.extend_from_slice(b"CRYSTAL_VAULT_DEK_V2|");
    info.extend_from_slice(namespace.as_bytes());
    let derived = hkdf_sha256(salt, master_key.as_bytes(), &info, 32);
    let mut key = [0u8; 32];
    key.copy_from_slice(&derived);
    SecretKey::from_bytes(key)
}

// ============================================================================
// 3. RFC 8439 ChaCha20, HChaCha20, Poly1305, ChaCha20-Poly1305 & XChaCha20-Poly1305
// ============================================================================

#[inline]
fn quarter_round(st: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    st[a] = st[a].wrapping_add(st[b]);
    st[d] ^= st[a];
    st[d] = st[d].rotate_left(16);

    st[c] = st[c].wrapping_add(st[d]);
    st[b] ^= st[c];
    st[b] = st[b].rotate_left(12);

    st[a] = st[a].wrapping_add(st[b]);
    st[d] ^= st[a];
    st[d] = st[d].rotate_left(8);

    st[c] = st[c].wrapping_add(st[d]);
    st[b] ^= st[c];
    st[b] = st[b].rotate_left(7);
}

#[inline]
fn chacha20_rounds(work: &mut [u32; 16]) {
    for _ in 0..10 {
        quarter_round(work, 0, 4, 8, 12);
        quarter_round(work, 1, 5, 9, 13);
        quarter_round(work, 2, 6, 10, 14);
        quarter_round(work, 3, 7, 11, 15);
        quarter_round(work, 0, 5, 10, 15);
        quarter_round(work, 1, 6, 11, 12);
        quarter_round(work, 2, 7, 8, 13);
        quarter_round(work, 3, 4, 9, 14);
    }
}

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut state = [0u32; 16];
    state[0] = 0x61707865;
    state[1] = 0x3320646e;
    state[2] = 0x79622d32;
    state[3] = 0x6b206574;
    for i in 0..8 {
        state[4 + i] =
            u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
    }
    state[12] = counter;
    for i in 0..3 {
        state[13 + i] = u32::from_le_bytes([
            nonce[i * 4],
            nonce[i * 4 + 1],
            nonce[i * 4 + 2],
            nonce[i * 4 + 3],
        ]);
    }
    let mut work = state;
    chacha20_rounds(&mut work);
    let mut out = [0u8; 64];
    for i in 0..16 {
        let v = work[i].wrapping_add(state[i]);
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// draft-irtf-cfrg-xchacha §2.2 HChaCha20 subkey derivation.
pub fn hchacha20(key: &[u8; 32], nonce16: &[u8; 16]) -> [u8; 32] {
    let mut state = [0u32; 16];
    state[0] = 0x61707865;
    state[1] = 0x3320646e;
    state[2] = 0x79622d32;
    state[3] = 0x6b206574;
    for i in 0..8 {
        state[4 + i] =
            u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
    }
    for i in 0..4 {
        state[12 + i] = u32::from_le_bytes([
            nonce16[i * 4],
            nonce16[i * 4 + 1],
            nonce16[i * 4 + 2],
            nonce16[i * 4 + 3],
        ]);
    }
    chacha20_rounds(&mut state);
    let mut subkey = [0u8; 32];
    for i in 0..4 {
        subkey[i * 4..(i + 1) * 4].copy_from_slice(&state[i].to_le_bytes());
    }
    for i in 0..4 {
        subkey[16 + i * 4..16 + (i + 1) * 4].copy_from_slice(&state[12 + i].to_le_bytes());
    }
    subkey
}

fn chacha20_xor(key: &[u8; 32], counter: u32, nonce: &[u8; 12], input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; input.len()];
    let mut blk_idx = counter;
    for (in_chunk, out_chunk) in input.chunks(64).zip(out.chunks_mut(64)) {
        let ks = chacha20_block(key, blk_idx, nonce);
        for (i, &b) in in_chunk.iter().enumerate() {
            out_chunk[i] = b ^ ks[i];
        }
        blk_idx = blk_idx.wrapping_add(1);
    }
    out
}

/// RFC 8439 Poly1305 MAC (5×26-bit limbs mod 2^130 - 5).
fn poly1305_mac(otk: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    let t0 = u32::from_le_bytes([otk[0], otk[1], otk[2], otk[3]]) as u64;
    let t1 = u32::from_le_bytes([otk[4], otk[5], otk[6], otk[7]]) as u64;
    let t2 = u32::from_le_bytes([otk[8], otk[9], otk[10], otk[11]]) as u64;
    let t3 = u32::from_le_bytes([otk[12], otk[13], otk[14], otk[15]]) as u64;

    let r0 = (t0 & 0x03ff_ffff) as u128;
    let r1 = (((t0 >> 26) | (t1 << 6)) & 0x03ff_ff03) as u128;
    let r2 = (((t1 >> 20) | (t2 << 12)) & 0x03ff_c0ff) as u128;
    let r3 = (((t2 >> 14) | (t3 << 18)) & 0x03f0_3fff) as u128;
    let r4 = ((t3 >> 8) & 0x000f_ffff) as u128;

    let s1 = r1 * 5;
    let s2 = r2 * 5;
    let s3 = r3 * 5;
    let s4 = r4 * 5;

    let mut h0: u128 = 0;
    let mut h1: u128 = 0;
    let mut h2: u128 = 0;
    let mut h3: u128 = 0;
    let mut h4: u128 = 0;

    for chunk in msg.chunks(16) {
        let mut blk = [0u8; 17];
        blk[..chunk.len()].copy_from_slice(chunk);
        blk[chunk.len()] = 1;

        let b0 = u32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]) as u128;
        let b1 = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]) as u128;
        let b2 = u32::from_le_bytes([blk[8], blk[9], blk[10], blk[11]]) as u128;
        let b3 = u32::from_le_bytes([blk[12], blk[13], blk[14], blk[15]]) as u128;
        let b4 = blk[16] as u128;

        h0 += b0 & 0x03ff_ffff;
        h1 += ((b0 >> 26) | (b1 << 6)) & 0x03ff_ffff;
        h2 += ((b1 >> 20) | (b2 << 12)) & 0x03ff_ffff;
        h3 += ((b2 >> 14) | (b3 << 18)) & 0x03ff_ffff;
        h4 += (b3 >> 8) | (b4 << 24);

        let d0 = h0 * r0 + h1 * s4 + h2 * s3 + h3 * s2 + h4 * s1;
        let d1 = h0 * r1 + h1 * r0 + h2 * s4 + h3 * s3 + h4 * s2;
        let d2 = h0 * r2 + h1 * r1 + h2 * r0 + h3 * s4 + h4 * s3;
        let d3 = h0 * r3 + h1 * r2 + h2 * r1 + h3 * r0 + h4 * s4;
        let d4 = h0 * r4 + h1 * r3 + h2 * r2 + h3 * r1 + h4 * r0;

        let mut c = d0 >> 26;
        h0 = d0 & 0x03ff_ffff;
        let d1 = d1 + c;
        c = d1 >> 26;
        h1 = d1 & 0x03ff_ffff;
        let d2 = d2 + c;
        c = d2 >> 26;
        h2 = d2 & 0x03ff_ffff;
        let d3 = d3 + c;
        c = d3 >> 26;
        h3 = d3 & 0x03ff_ffff;
        let d4 = d4 + c;
        c = d4 >> 26;
        h4 = d4 & 0x03ff_ffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x03ff_ffff;
        h1 += c;
    }

    let mut c = h1 >> 26;
    h1 &= 0x03ff_ffff;
    h2 += c;
    c = h2 >> 26;
    h2 &= 0x03ff_ffff;
    h3 += c;
    c = h3 >> 26;
    h3 &= 0x03ff_ffff;
    h4 += c;
    c = h4 >> 26;
    h4 &= 0x03ff_ffff;
    h0 += c * 5;
    c = h0 >> 26;
    h0 &= 0x03ff_ffff;
    h1 += c;

    let mut g0 = h0 + 5;
    c = g0 >> 26;
    g0 &= 0x03ff_ffff;
    let mut g1 = h1 + c;
    c = g1 >> 26;
    g1 &= 0x03ff_ffff;
    let mut g2 = h2 + c;
    c = g2 >> 26;
    g2 &= 0x03ff_ffff;
    let mut g3 = h3 + c;
    c = g3 >> 26;
    g3 &= 0x03ff_ffff;
    let g4 = h4 + c;

    let mask = ((g4 >> 26) & 1).wrapping_neg();
    let g4_trimmed = g4 & 0x03ff_ffff;
    h0 = (h0 & !mask) | (g0 & mask);
    h1 = (h1 & !mask) | (g1 & mask);
    h2 = (h2 & !mask) | (g2 & mask);
    h3 = (h3 & !mask) | (g3 & mask);
    h4 = (h4 & !mask) | (g4_trimmed & mask);

    let h_lo = h0 | (h1 << 26) | (h2 << 52) | (h3 << 78) | (h4 << 104);
    let pad = u128::from_le_bytes([
        otk[16], otk[17], otk[18], otk[19], otk[20], otk[21], otk[22], otk[23], otk[24], otk[25],
        otk[26], otk[27], otk[28], otk[29], otk[30], otk[31],
    ]);
    h_lo.wrapping_add(pad).to_le_bytes()
}

fn poly1305_aead_input(aad: &[u8], ciphertext: &[u8]) -> Vec<u8> {
    let aad_pad = (16 - (aad.len() % 16)) % 16;
    let ct_pad = (16 - (ciphertext.len() % 16)) % 16;
    let mut mac_data = Vec::with_capacity(aad.len() + aad_pad + ciphertext.len() + ct_pad + 16);
    mac_data.extend_from_slice(aad);
    mac_data.resize(mac_data.len() + aad_pad, 0);
    mac_data.extend_from_slice(ciphertext);
    mac_data.resize(mac_data.len() + ct_pad, 0);
    mac_data.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac_data.extend_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    mac_data
}

/// RFC 8439 ChaCha20-Poly1305 AEAD encrypt (96-bit nonce).
pub fn chacha20_poly1305_encrypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> (Vec<u8>, [u8; 16]) {
    let block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);
    let ct = chacha20_xor(key, 1, nonce, plaintext);
    let mac_in = poly1305_aead_input(aad, &ct);
    let tag = poly1305_mac(&otk, &mac_in);
    zeroize_bytes(&mut otk);
    (ct, tag)
}

/// RFC 8439 ChaCha20-Poly1305 AEAD decrypt (96-bit nonce, constant-time tag verify).
pub fn chacha20_poly1305_decrypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    expected_tag: &[u8; 16],
) -> Result<Vec<u8>, &'static str> {
    let block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);
    let mac_in = poly1305_aead_input(aad, ciphertext);
    let actual_tag = poly1305_mac(&otk, &mac_in);
    zeroize_bytes(&mut otk);
    if !ct_eq_16(&actual_tag, expected_tag) {
        return Err("AEAD_TAMPER_DETECTED: authentication tag mismatch");
    }
    Ok(chacha20_xor(key, 1, nonce, ciphertext))
}

/// IETF XChaCha20-Poly1305 AEAD encrypt (192-bit nonce, safe for random nonces).
pub fn xchacha20_poly1305_encrypt(
    key: &[u8; 32],
    nonce24: &[u8; 24],
    aad: &[u8],
    plaintext: &[u8],
) -> (Vec<u8>, [u8; 16]) {
    let mut n16 = [0u8; 16];
    n16.copy_from_slice(&nonce24[..16]);
    let mut subkey = hchacha20(key, &n16);
    let mut chacha_nonce = [0u8; 12];
    chacha_nonce[4..12].copy_from_slice(&nonce24[16..24]);
    let res = chacha20_poly1305_encrypt(&subkey, &chacha_nonce, aad, plaintext);
    zeroize_bytes(&mut subkey);
    res
}

/// IETF XChaCha20-Poly1305 AEAD decrypt (192-bit nonce, constant-time tag verify).
pub fn xchacha20_poly1305_decrypt(
    key: &[u8; 32],
    nonce24: &[u8; 24],
    aad: &[u8],
    ciphertext: &[u8],
    expected_tag: &[u8; 16],
) -> Result<Vec<u8>, &'static str> {
    let mut n16 = [0u8; 16];
    n16.copy_from_slice(&nonce24[..16]);
    let mut subkey = hchacha20(key, &n16);
    let mut chacha_nonce = [0u8; 12];
    chacha_nonce[4..12].copy_from_slice(&nonce24[16..24]);
    let res = chacha20_poly1305_decrypt(&subkey, &chacha_nonce, aad, ciphertext, expected_tag);
    zeroize_bytes(&mut subkey);
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_bytes(hex: &str) -> Vec<u8> {
        let clean: String = hex.chars().filter(|c| !c.is_whitespace()).collect();
        (0..clean.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&clean[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn rfc5869_hkdf_sha256_test_case_1() {
        let ikm = hex_to_bytes("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b");
        let salt = hex_to_bytes("000102030405060708090a0b0c");
        let info = hex_to_bytes("f0f1f2f3f4f5f6f7f8f9");
        let expected_prk =
            hex_to_bytes("077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5");
        let expected_okm = hex_to_bytes(
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865",
        );

        let prk = hkdf_extract(&salt, &ikm);
        assert_eq!(&prk[..], &expected_prk[..]);
        let okm = hkdf_sha256(&salt, &ikm, &info, 42);
        assert_eq!(okm, expected_okm);
    }

    #[test]
    fn rfc8439_section_2_8_2_chacha20_poly1305_vector() {
        let key: [u8; 32] =
            hex_to_bytes("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
                .try_into()
                .unwrap();
        let nonce: [u8; 12] = hex_to_bytes("070000004041424344454647").try_into().unwrap();
        let aad = hex_to_bytes("50515253c0c1c2c3c4c5c6c7");
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_ct = hex_to_bytes(
            "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6\
             3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36\
             92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc\
             3ff4def08e4b7a9de576d26586cec64b6116",
        );
        let expected_tag: [u8; 16] = hex_to_bytes("1ae10b594f09e26a7e902ecbd0600691")
            .try_into()
            .unwrap();

        let (ct, tag) = chacha20_poly1305_encrypt(&key, &nonce, &aad, pt);
        assert_eq!(ct, expected_ct);
        assert_eq!(tag, expected_tag);
        let dec = chacha20_poly1305_decrypt(&key, &nonce, &aad, &ct, &tag).unwrap();
        assert_eq!(dec, pt);
    }

    #[test]
    fn draft_irtf_cfrg_xchacha20_poly1305_official_vector() {
        let key: [u8; 32] =
            hex_to_bytes("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
                .try_into()
                .unwrap();
        let nonce24: [u8; 24] = hex_to_bytes("404142434445464748494a4b4c4d4e4f5051525354555657")
            .try_into()
            .unwrap();
        let aad = hex_to_bytes("50515253c0c1c2c3c4c5c6c7");
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_ct = hex_to_bytes(
            "bd6d179d3e83d43b9576579493c0e939572a1700252bfaccbed2902c21396cbb\
             731c7f1b0b4aa6440bf3a82f4eda7e39ae64c6708c54c216cb96b72e1213b452\
             2f8c9ba40db5d945b11b69b982c1bb9e3f3fac2bc369488f76b2383565d3fff9\
             21f9664c97637da9768812f615c68b13b52e",
        );
        let expected_tag: [u8; 16] = hex_to_bytes("c0875924c1c7987947deafd8780acf49")
            .try_into()
            .unwrap();

        let (ct, tag) = xchacha20_poly1305_encrypt(&key, &nonce24, &aad, pt);
        assert_eq!(ct, expected_ct);
        assert_eq!(tag, expected_tag);
        let dec = xchacha20_poly1305_decrypt(&key, &nonce24, &aad, &ct, &tag).unwrap();
        assert_eq!(dec, pt);
    }

    #[test]
    fn os_csprng_produces_distinct_high_entropy_keys() {
        let k1 = SecretKey::generate().unwrap();
        let k2 = SecretKey::generate().unwrap();
        assert_ne!(k1.as_bytes(), k2.as_bytes());
        assert_ne!(k1.as_bytes(), &[0u8; 32]);
    }
}

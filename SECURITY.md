# Security Policy & Cryptographic Architecture (`v0.4.0`)

**CrystalStore** is designed for **zero-plaintext-on-disk** personal and enterprise knowledge storage, seekable chunked encryption across all four engines (`crystal-vault`, `crystal-lsm`, `crystal-hdc`, `crystal-ann`), unified verification (`CrystalDb::verify_all()`), and rapid cryptographic erasure.

---

## 1. Cryptographic Primitives (`crystal-vault`)

All cryptographic primitives are implemented in pure Rust (`std` only, **0 third-party external crates**) and verified against official standard test vectors in `cargo test`:

| Primitive | Standard / Specification | Verified Test Vector |
| :--- | :--- | :--- |
| **SHA-256** | FIPS 180-4 | Verified via HMAC / HKDF RFC vectors |
| **HMAC-SHA256** | RFC 2104 | Verified via RFC 5869 HKDF |
| **HKDF-SHA256** | RFC 5869 | RFC 5869 Appendix A.1 (Test Case 1) |
| **ChaCha20-Poly1305** | RFC 8439 | RFC 8439 Section 2.8.2 |
| **XChaCha20-Poly1305** | `draft-irtf-cfrg-xchacha` | Section A.3.1 official vector |
| **CRC32C** | Castagnoli (`0x82F63B78`) | Standard `"123456789"` -> `0xE3069283` |
| **CSPRNG** | OS Entropy | `BCryptGenRandom` (Windows) / `/dev/urandom` (Unix) |

---

## 2. Threat Model & Defenses

1. **At-Rest Confidentiality & Integrity (`SCRYP002` + Unified `EnvelopeReader`)**
   - Every chunk (default 64 KiB; configurable down to 4 KiB via `EnvelopeCrypto::with_chunk_size`) is encrypted with a 256-bit HKDF-derived per-namespace Data Encryption Key (DEK) and a unique 192-bit nonce (`base_nonce` with bytes `16..24` XOR'd with `LE64(chunk_idx)`).
   - Every chunk's Poly1305 AAD binds `raw_header[0..64] || namespace || LE64(chunk_idx) || u8(is_final)`.
   - Defends against:
     - **Single-bit ciphertext or header tampering**
     - **Chunk reordering or duplication**
     - **Silent file truncation** (enforced by `is_final` flag and exact expected total file length)
     - **Cross-namespace ciphertext replay**
   - All engines (`crystal-lsm`, `crystal-hdc`, `crystal-ann`, `crystal-db`) share the exact same `crystal_vault::spi::EnvelopeReader` implementation — zero duplicated cipher/seek logic.
2. **Memory Hygiene**
   - `SecretKey` implements `Drop` using `std::ptr::write_volatile` + `compiler_fence(Ordering::SeqCst)` to zeroize 256-bit key material on drop.
   - `Debug` formatting of `SecretKey` always prints `SecretKey([REDACTED])`.
   - Poly1305 tag verification uses constant-time byte comparison (`ct_eq_16`).
3. **Bit-Rot Detection & Unified Auditing (`CrystalDb::verify_all()`)**
   - Plaintext LSM tiers (`hot.cidx`, `warm.cpost`, `cold_n0.crys`), HDC stores (`GLOBAL_HDC.chdc`), and ANN containers (`CRYSVEC2` `.cvec`) append a shared Castagnoli CRC32C (`0x82F63B78`) trailer verified before merge and during integrity audits.
   - When `SCRYP002` encryption is enabled (`cold_n0.crys.scryp`, `GLOBAL_HDC.chdc.scryp`, `*.cvec.scryp`), every chunk is AEAD-authenticated on both `O(1)` random access (including Zero-FP16-RAM disk reranking) and full verification (`crystal db verify`).
4. **1-Second Cryptographic Erasure (Crypto-Shredding)**
   - `CrystalVault::crypto_shred()` overwrites both the per-namespace HKDF salt (`salt.bin`) and the encrypted container (`vault.cvlt.scryp`) with OS CSPRNG noise before unlinking, wipes in-memory records, and returns a SHA-256 shred receipt.
   - *Storage media caveat*: On SSDs/NVMe drives with wear leveling or copy-on-write filesystems (e.g., APFS, ZFS, Btrfs), overwriting a file in place does not guarantee physical sector erasure of prior snapshots. Destroying the master key or hardware-backed KMS key remains the strongest guarantee against forensic recovery of prior snapshots.
5. **Key Management & Bedrock SPI Pluggability**
   - Local master keys are generated from the OS CSPRNG (`0600` permissions on Unix).
   - For enterprise deployments, plug in external KMS/HSM or hardware ciphers via `crystal_vault::spi::{KeyProvider, AeadCipher, BlockStorage}` without changing binary wire formats (`0x00..=0x7F` OSS vs `0x80..=0xFF` Enterprise).

---

## 3. Audit Status (Honest Disclosure)

> **Pre-Audit Notice**: While all cryptographic algorithms in `crystal-vault` pass official RFC 5869, RFC 8439, and IRTF XChaCha20-Poly1305 test vectors and are covered by automated tamper/truncation/replay unit tests, this codebase has **not yet undergone an independent third-party cryptographic audit**. For high-assurance regulated environments, review the self-contained ~700-line `crates/crystal-vault/src/crypto.rs` directly or plug a certified AEAD provider into `crystal_vault::spi::AeadCipher`.

---

## 4. Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.
Instead, use GitHub **Private Vulnerability Reporting** ("Report a vulnerability" under the Security tab) or email **`xinrui@88.com`** with:
- Affected crate (`crystal-vault`, `crystal-lsm`, `crystal-hdc`, `crystal-ann`, `crystal-db`, or `crystal-cli`) and version
- Minimal reproduction or proof-of-concept
- Potential impact assessment

We aim to acknowledge reports within 48 hours and release coordinated fixes promptly.

---

Copyright © 2026 **Xinrui InfoTech Co., Ltd. (东营昕睿信息科技有限公司)**

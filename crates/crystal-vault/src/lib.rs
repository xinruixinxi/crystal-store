// SPDX-License-Identifier: MIT OR Apache-2.0
//! # `crystal-vault`
//!
//! Zero-dependency pure-Rust seekable AEAD binary encrypted storage engine (`SCRYP002`),
//! built as **Wave 1** of the open-source SparkKB storage stack.
//!
//! ## Highlights
//! - **Zero external dependencies**: Pure Rust `std` + OS CSPRNG (`BCryptGenRandom` / `/dev/urandom`).
//! - **Auditable Cryptography**: FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, RFC 5869 HKDF-SHA256,
//!   RFC 8439 ChaCha20-Poly1305, and IETF XChaCha20-Poly1305 (192-bit nonce).
//! - **Seekable Chunked AEAD (`SCRYP002`)**: Fixed 64 KiB chunks with per-chunk AAD binding,
//!   supporting `O(1)` random-access range decryption without decrypting the whole file.
//! - **Full Encrypted CRUD + Hierarchical Taxonomy**: Create, Read, Update, Patch, Soft/Hard Delete,
//!   Restore, Compaction, hierarchical `a/b/c` categories, normalized tags, ranked search,
//!   Markdown/JSONL export, and 1-second verifiable Crypto-Shredding.

pub mod container;
pub mod crypto;
pub mod spi;
pub mod store;
pub mod taxonomy;

pub use container::{
    ContainerError, DEFAULT_CHUNK_SIZE, SCRYP_V2_HEADER_LEN, SCRYP_V2_MAGIC, ScrypHeader,
    SeekableScrypReader, decrypt_chunk_payload, open_any, open_v1_compat, open_v2, parse_v2_header,
    seal_v2,
};
pub use crypto::{
    SecretKey, chacha20_poly1305_decrypt, chacha20_poly1305_encrypt, derive_namespace_dek,
    fill_os_random, hkdf_sha256, hmac_sha256, sha256, sha256_hex, xchacha20_poly1305_decrypt,
    xchacha20_poly1305_encrypt,
};
pub use spi::{
    AeadCipher, BlockStorage, CODEC_RANGE_ENTERPRISE_MIN, CODEC_RANGE_OSS_MAX, EnvelopeCrypto,
    EnvelopeReader, KeyProvider, LocalFsStorage, LocalMasterKeyProvider, MemoryBlockStorage,
    PureRustXChaCha20, crc32c, crc32c_update, read_envelope, split_local_path, write_envelope,
};
pub use store::{
    CompactReport, CrystalVault, NewRecord, QueryFilter, QueryPage, RecordPatch, SearchHit,
    ShredReceipt, SortOrder, VaultError, VaultRecord, VaultStats,
};
pub use taxonomy::{
    CategoryStat, DEFAULT_CATEGORY, build_category_stats, category_ancestors,
    category_matches_prefix, normalize_category, normalize_tags, rewrite_category_prefix,
};

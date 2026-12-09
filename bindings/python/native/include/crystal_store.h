/* SPDX-License-Identifier: MIT OR Apache-2.0
 *
 * CrystalStore Native C-ABI Header (v0.5.0)
 * Copyright (c) 2026 Xinrui InfoTech Co., Ltd.
 *
 * Build the shared library with zero external crates:
 *   cargo build --release --manifest-path bindings/python/native/Cargo.toml
 *
 * Artifacts:
 *   Windows : bindings/python/native/target/release/crystal_store_ffi.dll
 *   Linux   : bindings/python/native/target/release/libcrystal_store_ffi.so
 *   macOS   : bindings/python/native/target/release/libcrystal_store_ffi.dylib
 *
 * Memory & error conventions:
 *   - Every function catches Rust panics at the FFI boundary.
 *   - On failure, pointer-returning calls return NULL and integer-returning
 *     calls return -1; call crystal_last_error() on the same thread for details.
 *   - Every non-NULL `char *` returned by a JSON API MUST be freed with
 *     crystal_string_free(). Do NOT free strings returned by crystal_version()
 *     or crystal_last_error().
 */

#ifndef CRYSTAL_STORE_H
#define CRYSTAL_STORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CrystalDbHandle CrystalDbHandle;
typedef struct CrystalAnnHandle CrystalAnnHandle;
typedef struct MultiVecHandle MultiVecHandle;
typedef struct CrystalVaultHandle CrystalVaultHandle;

/* -------------------------------------------------------------------------
 * Common
 * ------------------------------------------------------------------------- */

/** Returns static NUL-terminated version string (e.g. "0.5.0"). Do not free. */
const char *crystal_version(void);

/** Returns thread-local last error message (borrowed). Do not free. */
const char *crystal_last_error(void);

/** Frees an owned UTF-8 JSON string returned by CrystalStore APIs. */
void crystal_string_free(char *ptr);

/* -------------------------------------------------------------------------
 * Unified CrystalDb (Vault + 3-Tier LSM + 4096-Bit HDC + Disk-Backed ANN)
 * ------------------------------------------------------------------------- */

/**
 * Open or initialize a unified CrystalDb directory.
 * - key_file: optional path to a 32-byte master key file (created if missing);
 *             pass NULL for plaintext LSM/HDC/ANN (Vault is always encrypted).
 * - ram_only_ann: 1 = zero FP16 vectors in RAM (recommended, disk rerank);
 *                 0 = keep FP16 residuals resident in RAM.
 */
CrystalDbHandle *crystal_db_open(
    const char *root_dir,
    const char *namespace_name,
    const char *key_file,
    uint8_t ram_only_ann
);

void crystal_db_close(CrystalDbHandle *handle);

/** Returns owned JSON IngestReport; free with crystal_string_free(). */
char *crystal_db_ingest_docs(
    CrystalDbHandle *handle,
    const char *source_tag,
    size_t flush_size,
    const char *const *categories,
    const char *const *titles,
    const char *const *bodies,
    const char *const *tags,
    size_t count
);

/**
 * Insert a private encrypted Vault record.
 * - tags_csv: optional comma-separated tags (or NULL).
 * - override_key: optional public doc key to mask across all channels, e.g. "doc:1".
 * Returns assigned doc_id (>= 0) or -1 on error.
 */
int64_t crystal_db_upsert_private(
    CrystalDbHandle *handle,
    const char *category,
    const char *title,
    const char *body,
    const char *tags_csv,
    const char *override_key
);

/** Rebuild 0-VRAM 4096-bit HDC index. Returns owned JSON HdcBuildReport. */
char *crystal_db_rebuild_hdc(CrystalDbHandle *handle);

/**
 * Attach dense float32 embeddings (count * dims row-major).
 * - bits: 1 (30.1x compression) or 4 (7.8x compression, 100% Recall@10).
 * Returns owned JSON AnnAttachReport.
 */
char *crystal_db_attach_embeddings(
    CrystalDbHandle *handle,
    const uint64_t *doc_ids,
    const float *data,
    size_t count,
    size_t dims,
    uint8_t bits
);

/** Attach embeddings directly from a .jsonl or .fvecs file. Returns owned JSON. */
char *crystal_db_attach_embeddings_file(
    CrystalDbHandle *handle,
    const char *file_path,
    uint8_t bits
);

/**
 * Execute unified 4-Way RRF hybrid retrieval.
 * - text: optional text query (or NULL).
 * - embedding / embedding_len: optional dense float32 query vector (or NULL / 0).
 * - category_prefix: optional prefix filter (or NULL).
 * Returns owned JSON UnifiedQueryReport.
 */
char *crystal_db_query(
    CrystalDbHandle *handle,
    const char *text,
    const float *embedding,
    size_t embedding_len,
    const char *category_prefix,
    size_t top_k,
    size_t ef_search,
    size_t oversample,
    float rrf_k
);

/** Returns owned JSON DbStats. */
char *crystal_db_stats(CrystalDbHandle *handle);

/** Cryptographically & CRC32C verify all 4 engines. Returns owned JSON VerifyReport. */
char *crystal_db_verify_all(CrystalDbHandle *handle);

/* -------------------------------------------------------------------------
 * Standalone CrystalAnn (RaBitQ 1b/4b + Filtered Vamana + Disk Rerank)
 * ------------------------------------------------------------------------- */

CrystalAnnHandle *crystal_ann_build(
    const uint64_t *doc_ids,
    const float *data,
    size_t count,
    size_t dims,
    uint8_t bits
);

/** Save to plaintext .cvec or SCRYP002-encrypted .cvec.scryp. Returns bytes written or -1. */
int64_t crystal_ann_save(
    CrystalAnnHandle *handle,
    const char *out_path,
    const char *key_file,
    const char *namespace_name
);

CrystalAnnHandle *crystal_ann_open(
    const char *path,
    const char *key_file,
    const char *namespace_name,
    uint8_t ram_only
);

void crystal_ann_close(CrystalAnnHandle *handle);

/** Returns owned JSON AnnSearchReport. */
char *crystal_ann_search(
    CrystalAnnHandle *handle,
    const float *query,
    size_t dims,
    size_t top_k,
    size_t ef_search,
    size_t oversample,
    uint8_t use_disk_rerank
);

/** Returns owned JSON AnnInfo. */
char *crystal_ann_info(CrystalAnnHandle *handle);

/** Full CRC32C / SCRYP002 integrity audit. Returns verified vector count or -1. */
int64_t crystal_ann_verify_file(
    const char *path,
    const char *key_file,
    const char *namespace_name
);

/* -------------------------------------------------------------------------
 * Multimodal ColPali / ColQwen2 MultiVecIndex (MaxSim)
 * ------------------------------------------------------------------------- */

MultiVecHandle *crystal_multivec_new(size_t dims, uint64_t seed);
void crystal_multivec_free(MultiVecHandle *handle);

/** Push num_patches * dims float32 visual patch embeddings. Returns 0 on success, -1 on error. */
int32_t crystal_multivec_push_doc(
    MultiVecHandle *handle,
    uint64_t doc_id,
    const float *data,
    size_t num_patches,
    size_t dims
);

/** Returns owned JSON MultiVecSearchReport. */
char *crystal_multivec_search(
    MultiVecHandle *handle,
    const float *query_data,
    size_t num_tokens,
    size_t dims,
    size_t top_k
);

/** Returns owned JSON MultiVecStats. */
char *crystal_multivec_stats(MultiVecHandle *handle);

/* -------------------------------------------------------------------------
 * Standalone CrystalVault (SCRYP002 XChaCha20-Poly1305 CRUD + 1s Shred)
 * ------------------------------------------------------------------------- */

CrystalVaultHandle *crystal_vault_open(const char *root_dir, const char *namespace_name);
void crystal_vault_close(CrystalVaultHandle *handle);

int64_t crystal_vault_insert(
    CrystalVaultHandle *handle,
    const char *category,
    const char *title,
    const char *body,
    const char *tags_csv,
    const char *override_key
);

/** Returns owned JSON VaultRecord (or JSON "null" if not found). */
char *crystal_vault_get(CrystalVaultHandle *handle, uint64_t doc_id);

/** Returns owned JSON array of VaultHit. */
char *crystal_vault_search(
    CrystalVaultHandle *handle,
    const char *query,
    const char *category_prefix,
    size_t top_k
);

/** Returns 1 if deleted, 0 if not found, -1 on error. */
int32_t crystal_vault_delete(CrystalVaultHandle *handle, uint64_t doc_id, uint8_t hard);

/** Returns owned JSON VaultVerifyReport. */
char *crystal_vault_verify(CrystalVaultHandle *handle);

/** Irreversibly shred vault salt + ciphertext; returns owned JSON ShredReceipt. */
char *crystal_vault_crypto_shred(CrystalVaultHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* CRYSTAL_STORE_H */

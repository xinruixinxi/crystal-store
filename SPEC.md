# CrystalStore Binary Format & Unified SPI Specification (`v4.0`)

This document specifies the complete on-disk wire formats, unified bedrock SPI traits, and unified database layout implemented by **CrystalStore**:
- **Part I (`crystal-vault` Bedrock)**: `SCRYP002` seekable chunked AEAD container, `SCRYP001` legacy read compatibility, HKDF-SHA256 namespace key derivation, shared Castagnoli `CRC32C`, foundational SPI (`BlockStorage` with batched `read_ranges`, `AeadCipher` with `decrypt_chunk`, `KeyProvider`, unified `EnvelopeReader`), and `CVLT0001` encrypted CRUD vault record format.
- **Part II (`crystal-lsm`)**: 3-tier immutable LSM shards (`CRYSHS02`, `CRYSPOST`, `CRYSN0S3` 64 KiB grouped-block cold archive powered by `EnvelopeReader`), `SHARD_MANIFEST.cman`, `DEDUP_INDEX.cidx` (`CKDEDUP1`), `GLOBAL_BLOOM.cidx` (`CKGBLM01`), and zero-RAM 64-bucket `GLOBAL_TERM_ROUTER.cidx` (`CKGRTR01`).
- **Part III (`crystal-hdc`)**: `CRYSHDC1` cache-line-aligned 4096-bit (`512 bytes/doc`) binary hypervector store with `O(1)` random access via `EnvelopeReader`, CRC32C footer, and optional `SCRYP002` seekable encryption (`GLOBAL_HDC.chdc.scryp`).
- **Part IV (`crystal-ann` & `crystal-db`)**: `CRYSVEC2` unified deep semantic & multimodal ANN container (RaBitQ 1-bit `32×` / 4-bit `8×` + Small-World Vamana graph + Zero-FP16-RAM disk-backed encrypted FP16 reranking via `BlockStorage::read_ranges` + `VectorScorer`), single-directory `CrystalDb` 4-way RRF facade (`.fvecs` / `.jsonl` real embedding ingestion), and the **Open-Source ↔ Enterprise Consistency SPI Contract** (`0x00..=0x7F` OSS vs `0x80..=0xFF` Enterprise reserved codec range).

All multi-byte integers are **little-endian (LE)** unless explicitly stated otherwise. All strings are **UTF-8**.

---

## Part I — Bedrock Cryptography, SPI & Encrypted Vault (`crystal-vault`)

### 1. Per-Namespace Key Derivation (`HKDF-SHA256`, RFC 5869)

Given a 256-bit `master_key`, a 16-byte OS CSPRNG `namespace_salt`, and a UTF-8 `namespace` identifier:

```text
info = b"CRYSTAL_VAULT_DEK_V2|" || UTF8(namespace)
DEK  = HKDF-SHA256(salt = namespace_salt, ikm = master_key, info = info, L = 32)
```

Destroying `namespace_salt` (and overwriting the vault container) cryptographically invalidates the derived `DEK` for that namespace without affecting any other tenant sharing the same `master_key`.

---

### 2. `SCRYP002` Seekable Chunked AEAD Container

`SCRYP002` wraps arbitrary byte streams (a `CVLT0001` encrypted vault OR a `CRYSN0S3` cold shard archive) in fixed-stride authenticated 64 KiB chunks, enabling **O(1) random-access byte-range decryption** without reading or decrypting unrelated portions of the file.

#### 2.1 Fixed 64-Byte Header

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | 8 | `[u8; 8]` | `magic` | ASCII `"SCRYP002"` |
| `8..9` | 1 | `u8` | `version` | `2` |
| `9..10` | 1 | `u8` | `cipher_id` | `2` = XChaCha20-Poly1305 (default); `1` = ChaCha20-Poly1305 |
| `10..11` | 1 | `u8` | `kdf_id` | `1` = HKDF-SHA256 |
| `11..12` | 1 | `u8` | `flags` | Bit 0 (`0x01`): `SEEKABLE_CHUNKS` |
| `12..16` | 4 | `u32` | `chunk_size` | Plaintext chunk size in bytes (default `65536`; valid range `4096..=16777216`) |
| `16..40` | 24 | `[u8; 24]` | `base_nonce` | 192-bit OS CSPRNG root nonce |
| `40..48` | 8 | `u64` | `total_plaintext_len` | Total unencrypted payload length in bytes |
| `48..56` | 8 | `u64` | `chunk_count` | `max(1, ceil(total_plaintext_len / chunk_size))` |
| `56..64` | 8 | `[u8; 8]` | `header_digest_8` | `SHA256(header[0..56] \|\| UTF8(namespace))[0..8]` |

#### 2.2 Per-Chunk Construction (`chunk_idx` in `0..chunk_count`)

- **On-disk byte offset of chunk `i`**:
  ```text
  chunk_offset(i) = 64 + i * (chunk_size + 16)
  ```
- **Per-chunk 192-bit nonce**:
  ```text
  nonce[0..16]  = base_nonce[0..16]
  nonce[16..24] = base_nonce[16..24] XOR LE64(chunk_idx)
  ```
  (For `cipher_id == 1`, the first 12 bytes `nonce[0..12]` are passed to RFC 8439 ChaCha20-Poly1305.)
- **Per-chunk Associated Data (AAD)**:
  ```text
  AAD(i) = raw_header[0..64] || UTF8(namespace) || LE64(chunk_idx) || u8(is_final)
  ```
  where `is_final = 1` if `chunk_idx + 1 == chunk_count`, else `0`.
- **On-disk chunk payload**: `ciphertext_i (len = pt_len_i)` followed immediately by `poly1305_tag_i (16 bytes)`.
- **Total exact container size**:
  ```text
  total_bytes = 64 + total_plaintext_len + chunk_count * 16
  ```
  Readers MUST reject containers whose byte length differs from `total_bytes`, whose `header_digest_8` mismatches, or where any Poly1305 tag verification fails.

#### 2.3 Legacy `SCRYP001` Read Compatibility

`open_any()` also decodes legacy single-shot `SCRYP001` blobs:
- `0..8`: `"SCRYP001"`
- `8..12`: `version` (`u8 == 1`, 3 reserved bytes)
- `12..24`: 12-byte ChaCha20-Poly1305 nonce
- `24..28`: `pt_len: u32 LE`
- `28..28+pt_len+16`: `ciphertext || tag_16` authenticated with AAD `UTF8(namespace)`.

---

### 3. `CVLT0001` Encrypted CRUD Vault Payload

Persisted inside `vault.cvlt.scryp` (wrapped by `SCRYP002` and written atomically via temp file + `fsync` + `rename`).

#### 3.1 Payload Header (24 Bytes)

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | 8 | `[u8; 8]` | `magic` | ASCII `"CVLT0001"` |
| `8..12` | 4 | `u32` | `version` | `1` |
| `12..20` | 8 | `u64` | `next_doc_id` | Monotonic document ID counter |
| `20..24` | 4 | `u32` | `record_count` | Number of serialized records following |

#### 3.2 Record Encoding (Repeated `record_count` Times)

Strings are encoded as `len: u32 LE` followed by `len` UTF-8 bytes (`LPString`).

| Field | Type | Description |
| :--- | :--- | :--- |
| `doc_id` | `u64` | Unique monotonic ID within namespace |
| `version` | `u32` | Increments on every `update`, `delete`, `restore`, or `rename_category_prefix` |
| `flags` | `u8` | Bit 0 (`0x01`): `FLAG_DELETED` (soft-delete tombstone) |
| `created_at` | `u64` | UNIX epoch seconds |
| `updated_at` | `u64` | UNIX epoch seconds |
| `category` | `LPString` | Normalized hierarchical path (e.g. `code/rust/crypto`) |
| `title` | `LPString` | Record title |
| `body` | `LPString` | Record body |
| `tags_count` | `u32` | Number of tags |
| `tags` | `LPString[tags_count]` | Sorted, deduplicated lowercase tags |
| `meta_count` | `u32` | Number of metadata entries |
| `metadata` | `(LPString, LPString)[meta_count]` | Sorted key-value pairs |
| `overrides_key` | `LPString` | Optional Domain A Tombstone Override phrase (empty string = `None`) |

---

## Part II — 3-Tier Immutable LSM Shards & Zero-RAM Term Router (`crystal-lsm`)

### 4. Directory Layout

```text
<lsm_root>/
├── SHARD_MANIFEST.cman          # Append-only / atomically rewritten shard registry
├── DEDUP_INDEX.cidx             # CKDEDUP1 cross-shard 128-bit content fingerprints
├── GLOBAL_BLOOM.cidx            # CKGBLM01 contiguous 8 KiB/shard Bloom strip
├── GLOBAL_TERM_ROUTER.cidx      # CKGRTR01 64-bucket disk router (788 bytes RAM!)
├── MERGE_HISTORY.log            # SHA-256 idempotency ledger of merged batches
└── segments/
    └── shard_000001_<source>/
        ├── hot.cidx             # Tier 1: CRYSHS02 metadata + 8 KiB Bloom + CRC32C
        ├── warm.cpost           # Tier 2: CRYSPOST sorted dictionary + Delta-Varint + CRC32C
        └── cold_n0.crys         # Tier 3: CRYSN0S3 64 KiB grouped-block archive + CRC32C
            (or cold_n0.crys.scryp when SCRYP002 cold encryption is enabled)
```

---

### 5. Tier 1 — `hot.cidx` (`CRYSHS02`)

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | 8 | `[u8; 8]` | `magic` | `"CRYSHS02"` |
| `8..12` | 4 | `u32` | `shard_id` | Assigned shard ID (in-place patchable during `merge_batch`!) |
| `12..16` | 4 | `u32` | `doc_count` | Number of documents in this shard |
| `16..24` | 8 | `u64` | `total_tokens` | Sum of tokenized body lengths (for BM25 `avgdl`) |
| `24..8216` | 8192 | `[u8; 8192]` | `bloom` | 65,536-bit 3-hash (`FNV-1a` + `SplitMix64`) shard Bloom filter |
| `8216..` | `14 * doc_count` | struct[] | `doc_meta` | Per-doc `[cat_hash: u64, doc_id: u32, doc_len: u16]` |
| `EOF-4..EOF` | 4 | `u32` | `crc32c` | Castagnoli CRC32C (`0x82F63B78`) over all preceding bytes |

---

### 6. Tier 2 — `warm.cpost` (`CRYSPOST`)

Supports **O(log V) disk binary search** reading ONLY the requested term's posting list without loading the dictionary or index into RAM.

#### 6.1 Header (28 Bytes)

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | 8 | `[u8; 8]` | `magic` | `"CRYSPOST"` |
| `8..16` | 8 | `u64` | `dict_offset` | Byte offset of sorted term dictionary |
| `16..20` | 4 | `u32` | `num_terms` | Distinct term count `V` |
| `20..28` | 8 | `u64` | `offsets_table_offset` | Byte offset of `u64[num_terms]` binary-search offset table |

#### 6.2 Sections

1. **Postings Blobs** (`28..dict_offset`): For each sorted term, a sequence of `(local_idx_delta, tf)` pairs encoded with unsigned LEB128 (`u32` Varint).
2. **Sorted Term Dictionary** (`dict_offset..offsets_table_offset`): Lexicographically sorted entries:
   `[term_len: u16, term_utf8: [u8; term_len], blob_off: u64, blob_len: u32, df: u32]`.
3. **Offsets Table** (`offsets_table_offset..EOF-4`): `num_terms` `u64` byte offsets pointing to the start of each dictionary entry.
4. **Integrity Footer** (`EOF-4..EOF`): Castagnoli `crc32c: u32`.

---

### 7. Tier 3 — `cold_n0.crys` (`CRYSN0S3`) & Optional `SCRYP002` Layer

Groups consecutive serialized documents into **~64 KiB blocks** (`TARGET_COLD_BLOCK_BYTES = 65536`) before compressing with zero-dependency 3-byte-hash LZ77 (64 KiB sliding window). This achieves **3×–6× compression** even on short repetitive records while preserving **O(1) single-document random access**.

#### 7.1 Header (36 Bytes)

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | 8 | `[u8; 8]` | `magic` | `"CRYSN0S3"` |
| `8..9` | 1 | `u8` | `codec` | `0` = `RAW`, `1` = `FAST_LZ77` |
| `9..10` | 1 | `u8` | `flags` | Reserved (`0`) |
| `10..12` | 2 | `u16` | `reserved` | `0` |
| `12..16` | 4 | `u32` | `doc_count` | Number of documents in shard |
| `16..20` | 4 | `u32` | `block_count` | Number of 64 KiB compressed blocks |
| `20..28` | 8 | `u64` | `block_table_off` | Byte offset of `u64[block_count]` block offset table |
| `28..36` | 8 | `u64` | `doc_map_off` | Byte offset of `12B * doc_count` direct random-access map |

#### 7.2 Sections & O(1) Random Access

1. **Compressed Blocks** (`36..block_table_off`): Each block is `[raw_len: u32, comp_len: u32, comp_bytes]`.
   - `FAST_LZ77` wire tokens:
     - `(t & 0x80) == 0`: literal run of `(t & 0x7F) + 1` bytes (`1..=128`).
     - `(t & 0x80) != 0`: back-reference of `len = (t & 0x7F) + 3` (`3..=130`) followed by `dist_minus_1: u16 LE` (distance `1..=65536`).
2. **Block Offset Table** (`block_table_off..doc_map_off`): `block_count` `u64` offsets.
3. **Document Map** (`doc_map_off..EOF-4`): `doc_count` 12-byte entries: `(block_idx: u32, off_in_block: u32, raw_doc_len: u32)`.
4. **Cold Record Encoding** (inside decompressed block):
   `[doc_id: u32, cat_len: u16, cat, title_len: u32, title, tag_len: u16, tag, body_len: u32, body]`.
5. **Integrity Footer** (`EOF-4..EOF`): Castagnoli `crc32c: u32`.
6. **Encrypted Cold Mode (`cold_n0.crys.scryp`)**: The entire `CRYSN0S3` byte buffer is sealed inside `SCRYP002`. Random access uses `crystal_vault::spi::EnvelopeReader::read_range` to authenticate & decrypt **only the specific encrypted chunk(s)** covering the header, `doc_map[local_idx]`, `block_table[bidx]`, and target compressed block!

---

### 8. Global Auxiliary Indexes

#### 8.1 `GLOBAL_TERM_ROUTER.cidx` (`CKGRTR01` — 788 Bytes RAM!)

Partitions all unique 64-bit FNV-1a term hashes into `64` independent sorted disk buckets (`bucket = term_hash & 63`).

- **Fixed 788-Byte Header** (the ONLY bytes kept in RAM!):
  - `0..8`: `"CKGRTR01"`
  - `8..12`: `version = 1u32`
  - `12..20`: `manifest_fingerprint: u64` (FNV-1a over shard IDs, doc counts, term counts — auto-invalidates stale routers!)
  - `20..788`: `64` entries of `(dir_offset: u64, term_count: u32)` = `64 * 12 = 768` bytes.
- **Per-Bucket Data**:
  - Delta-Varint encoded sorted shard index lists (`u32`).
  - Sorted 20-byte directory entries at `dir_offset`: `(term_hash: u64, list_off: u64, list_len: u32)` supporting `O(log(V/64))` binary search directly on disk.

#### 8.2 `GLOBAL_BLOOM.cidx` (`CKGBLM01`)

- `0..8`: `"CKGBLM01"`
- `8..12`: `shard_count: u32`
- `12..20`: `manifest_fingerprint: u64`
- `20..`: `shard_count` contiguous `8192`-byte shard Bloom filters.

#### 8.3 `DEDUP_INDEX.cidx` (`CKDEDUP1`)

- `0..8`: `"CKDEDUP1"`
- `8..`: Packed `16`-byte LE `u128` normalized content fingerprints (`FNV-1a + SplitMix64` over ASCII-lowercased, whitespace-collapsed `title || 0xFF || body`).

#### 8.4 `SHARD_MANIFEST.cman`

Tab-separated UTF-8 manifest lines:
```text
shard_id \t name \t source \t docs \t tokens \t raw_bytes \t hot_bytes \t warm_post_bytes \t cold_n0_bytes \t distinct_terms \t encrypted_cold
```

---

## Part III — Zero-VRAM 4096-Bit Binary Hypervector Store (`crystal-hdc`)

### 9. `CRYSHDC1` Aligned Binary Vector Container (`GLOBAL_HDC.chdc` / `GLOBAL_HDC.chdc.scryp`)

Stores packed 4096-bit (`64 × u64 = 512 bytes/doc`, `12×` smaller than 1536d FP32 embeddings) binary hypervectors for hardware-POPCNT Hamming similarity search with `0 MB VRAM`.

#### 9.1 Fixed 32-Byte Header

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | 8 | `[u8; 8]` | `magic` | ASCII `"CRYSHDC1"` |
| `8..12` | 4 | `u32` | `version` | `1` |
| `12..16` | 4 | `u32` | `dims` | `4096` (bits per hypervector) |
| `16..20` | 4 | `u32` | `doc_count` | Number of vectors `N` |
| `20..24` | 4 | `u32` | `flags` | Reserved (`0`) |
| `24..32` | 8 | `u64` | `reserved` | `0` |

#### 9.2 Sections & O(1) Random Vector Access

1. **Packed HyperVector Table** (`32 .. 32 + N * 512`): `N` consecutive 512-byte little-endian `[u64; 64]` vectors. Vector `i` starts at exact offset `32 + i * 512`.
2. **Document Reference Table** (`32 + N * 512 .. 32 + N * 524`): `N` 12-byte rows `[shard_id: u32, local_idx: u32, doc_id: u32]`.
3. **Integrity Footer** (`EOF-4 .. EOF`): Castagnoli `crc32c: u32` over all preceding bytes.
4. **Encrypted Mode (`GLOBAL_HDC.chdc.scryp`)**: The entire `CRYSHDC1` buffer is sealed inside `SCRYP002`. Single-vector random access (`read_vector_from_storage` / `read_vector_random_access`) uses `EnvelopeReader::read_range` to authenticate and decrypt **only the target encrypted chunk(s)** without decrypting the full index.

---

## Part IV — Dense & Multimodal ANN (`crystal-ann`), Bedrock SPI & Unified `CrystalDb` (`crystal-db`)

### 10. `CRYSVEC2` Unified Vector Index Container (`.cvec` / `.cvec.scryp`)

Stores FWHT-rotated **RaBitQ 1-bit (`32×` code compression)** or **RaBitQ 4-bit (`8×` code compression)** quantized dense embeddings, an optional Small-World Vamana directed adjacency graph, and an optional contiguous IEEE-754 FP16 residual table for `O(1)` random reranking — all protected by a trailing Castagnoli CRC32C and optionally wrapped inside `SCRYP002`.

#### 10.1 Fixed 48-Byte Header (Little-Endian)

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | 8 | `[u8; 8]` | `magic` | ASCII `"CRYSVEC2"` |
| `8..12` | 4 | `u32` | `version` | `2` |
| `12..13` | 1 | `u8` | `quant_codec` | `0x02` = RaBitQ-1bit, `0x03` = RaBitQ-4bit; **`0x00..=0x7F` = OSS standard**, **`0x80..=0xFF` = Enterprise extension space** |
| `13..14` | 1 | `u8` | `flags` | Bit 0 (`0x01`): `HAS_GRAPH`; Bit 1 (`0x02`): `HAS_FP16_RESIDUALS` |
| `14..16` | 2 | `u16` | `max_degree` | Maximum Vamana out-degree `R` (default `32`) |
| `16..20` | 4 | `u32` | `orig_dims` | Original embedding dimensionality `D` (e.g., `768`, `1024`, `1536`) |
| `20..24` | 4 | `u32` | `padded_dims` | Next power-of-two `>= max(64, D)` used by `O(D log D)` FWHT orthogonal rotation |
| `24..28` | 4 | `u32` | `doc_count` | Number of indexed vectors `N` |
| `28..32` | 4 | `u32` | `entry_point` | Primary Vamana graph entry node index |
| `32..40` | 8 | `u64` | `rotator_seed` | Deterministic SplitMix64 seed generating FWHT Rademacher `±1` diagonal signs |
| `40..48` | 8 | `u64` | `fp16_off` | Exact byte offset of FP16 residual table (`0` if `HAS_FP16_RESIDUALS` unset) |

#### 10.2 Sections & `O(1)` Random FP16 Rerank Access

1. **Document ID Table** (`48 .. 48 + N * 8`): `N` little-endian `u64` document IDs.
2. **Quantized RaBitQ Codes**:
   - **`0x02` (RaBitQ-1bit)**: `N` rows of `[bits: u64[padded_dims / 64], proj_factor: f32, orig_norm: f32]` (`136 B/vec` for `1024d` — **`30.1×` total / `32.0×` payload** smaller than `4,096 B` FP32).
   - **`0x03` (RaBitQ-4bit)**: `N` rows of `[nibbles: u8[padded_dims / 2], min_val: f32, scale: f32, orig_norm: f32]` (`524 B/vec` for `1024d` — **`7.8×` total / `8.0×` payload** smaller than FP32).
3. **Vamana Adjacency Graph** (when `flags & 0x01 != 0`): `N` variable-length lists `[deg: u16, neighbors: u32[deg]]`.
4. **FP16 Residual Table** (starting at `fp16_off` when `flags & 0x02 != 0`): Contiguous `N * orig_dims * 2` bytes of IEEE-754 binary16 unit-normalized vectors. Vector `i` lives at exact byte offset `fp16_off + i * orig_dims * 2`, enabling **Zero-FP16-RAM startup (`load_ram_only_from_storage`)** and batched `O(1)` disk/encrypted reranking via `EnvelopeReader::read_ranges`!
5. **Integrity Footer** (`EOF-4 .. EOF`): Castagnoli `crc32c: u32` over all preceding bytes.

---

### 11. Bedrock SPI Dogfooding & Unified `CrystalDb` Layout (`v0.4.0`)

All storage, encryption, and scoring traits are **actively dogfooded by CrystalStore's own core engines** (not decorative stubs):
- `BlockStorage` (including batched `read_ranges`), `AeadCipher` (including `decrypt_chunk`), `KeyProvider`, shared `crc32c`, and unified `EnvelopeReader` live in the foundational **`crystal-vault::spi`** module and drive `crystal-lsm`, `crystal-hdc`, `crystal-ann`, and `crystal-db` identically — verified with zero filesystem calls via `MemoryBlockStorage`.
- `VectorScorer` lives in **`crystal-ann::spi`** and executes directly inside `CrystalAnnIndex`'s Vamana traversal, exact RaBitQ fallback, and disk-backed FP16 reranking (`DiskRerankSource`).

| Extension Axis | Open-Source Core (`crystal-store`, `0x00..=0x7F`) | Enterprise Private Extensions (`0x80..=0xFF`, via SPI) |
| :--- | :--- | :--- |
| **`BlockStorage` Trait** (`crystal-vault`) | `LocalFsStorage` (single-handle batched `read_ranges` + atomic temp/rename), `MemoryBlockStorage` | S3 / OSS / GCS tiered block cache, NVMe `io_uring` Direct I/O, Multi-Raft WAL |
| **`AeadCipher` Trait** (`crystal-vault`) | `PureRustXChaCha20` (`cipher_id = 0x02`, RFC 8439 / IRTF + per-chunk `decrypt_chunk`) | SM4-GCM (`0x80`), AES-256-GCM-NI (`0x81`), FIPS 140-3 hardware offload |
| **`KeyProvider` Trait** (`crystal-vault`) | `LocalMasterKeyProvider` (HKDF-SHA256 from local 256-bit master key) | AWS KMS / Aliyun KMS / HashiCorp Vault / HSM envelope encryption |
| **`VectorScorer` Trait** (`crystal-ann`) | `CpuRabitqScorer` (4-bit-plane zero-float POPCNT + 4-bit nibble + FP16 dot) | AVX-512 VPOPCNTDQ, CUDA / cuVS / Metal GPU batch kernel |

#### 11.1 Unified `CrystalDb` Single-Directory Layout (`crates/crystal-db`)

```text
<db_root>/
├── vault/                    # Private encrypted CRUD + Tombstone overrides (`SCRYP002`)
├── lsm/                      # Immutable 3-tier LSM shards + 788B Router + `GLOBAL_HDC.chdc[.scryp]`
└── ann/                      # `vectors.cvec` or `vectors.cvec.scryp` (`CRYSVEC2`, loaded RAM-only!)
```

- **Zero-FP16-RAM Startup (`load_ram_only_from_storage`)**: Stops reading `CRYSVEC2` right at `fp16_off`; RAM holds ONLY compact RaBitQ codes + Vamana graph (`30.1×` smaller for 1-bit / `7.8×` for 4-bit). At query time, `search_disk_rerank` sorts candidate offsets and issues **1 batched `EnvelopeReader::read_ranges`** call to fetch and AEAD-verify only the exact Top-K FP16 vectors.
- **4-Way Deterministic RRF + Cross-Channel Tombstones**: `CrystalDb::query` fuses Private Vault (Priority 1) + LSM BM25 + 4096-bit HDC + Disk-Backed Encrypted ANN, suppressing overridden public `doc_id`s across all 3 public channels without mutating immutable shards.

Any `CRYSVEC2`, `CRYSHDC1`, `CRYSN0S3`, `CVLT0001`, or `SCRYP002` file written with OSS codec IDs (`0x00..=0x7F`) is **byte-for-byte identical and directly readable** by both OSS edge nodes and Enterprise cloud clusters.

---

Copyright © 2026 **Xinrui InfoTech Co., Ltd. (东营昕睿信息科技有限公司)**

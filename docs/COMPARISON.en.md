# CrystalStore (`v0.4.0`) Deep Benchmarks, Engine Comparison & Decision Guide

[← Back to English README](../README.en.md) · [简体中文版](COMPARISON.md) · [Binary Spec](../SPEC.md) · [Security](../SECURITY.md)

This document is the single source of truth for CrystalStore's measured performance across **unified `crystal-db` + all four core engines, Zero-FP16-RAM disk-backed encrypted FP16 reranking, 62.39M-document on-disk tier breakdown, mainstream comparisons, and explicit engineering trade-offs**.

---

## 1. Full-Stack Measured Summary (1 CPU Core · `1.31 MB` Binary · 0 External Crates · 0 MB VRAM)

| Module | Measured Throughput & Latency | Architectural Differentiator |
| :--- | :--- | :--- |
| **Unified (`crystal-db`)** | `1.31 MB` binary · **4-Way RRF (Vault + LSM + HDC + DiskANN)** · one-call `verify_all()` | One directory & unified API replacing Qdrant + ES + KMS stacks |
| **Bedrock (`crystal-vault`)** | XChaCha20 **`261.5 MB/s`** · Batched `BlockStorage::read_ranges` + `EnvelopeReader` · Shred **`2.80 ms`** | Single SPI & `SCRYP002` envelope shared across all 4 engines (zero glue duplication) |
| **Shards (`crystal-lsm`)** | Ingest **`79.5K/s` (Enc `72.1K/s`)** · Cold **`6.10×`** · **62.39M docs `228 ms` boot** · `O(1)` Zoom **`0.53 / 1.60 ms`** | 788B-RAM 64-bucket router + 0-byte-touch lossless merge |
| **Semantic (`crystal-hdc`)** | **`512 B/doc` (`12×` < FP32)** · Encode **`~4K/s`** · POPCNT **`20.62M vec/s`** (`24.25 ms` @ 500K) · Enc read **`1.62 ms`** | Zero neural weights & zero GPU VRAM; pairs with LSM router at 62M scale |
| **ANN (`crystal-ann`)** | **In-RAM 4-bit: `100.0%` @ `0.656 ms` (`1,525 QPS`)**<br>**True Zero-FP16-RAM Disk Rerank: `100.0%` @ `1.928 ms` (Plain `519 QPS`) / `13.69 ms` (`SCRYP002` Encrypted, `0 B` FP16 in RAM!)**<br>**1-bit Disk Rerank `2.616 ms` (`1.30 MB` RAM, `30.1×`)** · **2% Filter `100.0%` (`0.619 ms`)** · **ColPali `21.3×` (`1.99 ms`, `20/20`)** | Real `.jsonl`/`.fvecs` vector I/O; active `VectorScorer` + batched `BlockStorage::read_ranges` execution (zero-FS tested via `MemoryBlockStorage`) |

---

## 2. Dense & Multimodal ANN: In-RAM vs Zero-FP16-RAM Disk-Backed Encrypted Rerank

<p align="center">
  <img src="assets/ann_rabitq_recall_curve.svg" alt="RaBitQ 1-Bit/4-Bit + Vamana Recall@10 vs QPS and ColPali Compression" width="100%"/>
</p>

Reproducible locally via `crystal ann bench --vecs 10000 --dims 1024 --queries 50 [--encrypted]` (against exact FP32 ground truth, 1 CPU core):

| Mode (`10,000 × 1024d` Embeddings) | Recall@10 | Latency | Throughput | vs FP32 | RAM & Encryption Profile (vs `39.06 MB` FP32) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Exact FP32 Brute-Force Baseline | `100.0%` | `8.304 ms` | `120 QPS` | `1.0×` | `39.06 MB` raw FP32 |
| **1-bit RaBitQ + Vamana (`ef=48`, raw)** | `31.6%` | `0.119 ms` | **`8,377 QPS`** | `69.8×` | `1.30 MB` quant (**`30.1×` total / `32×` payload**) |
| **1-bit RaBitQ + Vamana (`ef=96`) + FP16×6** | `81.2%` | `0.304 ms` | `3,292 QPS` | `27.3×` | `1.30 MB` quant + in-RAM FP16 |
| **1-bit RaBitQ + Vamana (`ef=144`) + FP16×8** | **`91.0%`** | **`0.360 ms`** | **`2,775 QPS`** | **`23.1×`** | `1.30 MB` quant + in-RAM FP16 |
| **4-bit RaBitQ + Vamana (`ef=48`, raw)** | `73.6%` | `0.359 ms` | `2,784 QPS` | `23.1×` | `5.00 MB` quant (**`7.8×` less RAM**) |
| **4-bit RaBitQ + Vamana (`ef=64`) + FP16×4** | **`97.0%`** | **`0.483 ms`** | **`2,070 QPS`** | **`17.2×`** | `5.00 MB` quant + in-RAM FP16 |
| **4-bit RaBitQ + Vamana (`ef=128`) + FP16×4 (In-RAM)** | **`100.0%`** | **`0.656 ms`** | **`1,525 QPS`** | **`12.7×`** | `5.00 MB` quant + in-RAM FP16 (zero loss) |
| **1-bit DiskANN + Disk FP16×8 (0-FP16-RAM, Plain)** | **`90.0%`** | **`2.616 ms`** | **`382 QPS`** | **`3.2×`** | **`1.30 MB` quant (`0 B` FP16 in RAM, single-handle batch I/O)** |
| **4-bit DiskANN + Disk FP16×4 (0-FP16-RAM, Plain)** | **`100.0%`** | **`1.928 ms`** | **`519 QPS`** | **`4.3×`** | **`5.00 MB` quant (`0 B` FP16 in RAM, single-handle batch I/O)** |
| **4-bit DiskANN + `SCRYP002` Disk FP16×4 (0-FP16-RAM)** | **`100.0%`** | **`13.690 ms`** | **`73 QPS`** | End-to-End AEAD | **`5.00 MB` quant (`0 B` plaintext on disk, `43` chunks verified; `~2 ms` with 4 KiB chunks)** |
| **Tight 2%-Selectivity Filtered ANN** | **`100.0%`** | **`0.619 ms`** | **`1,615 QPS`** | 0 disconnection | Auto-switches to `AdaptiveExactRabitqScan` |
| **Multimodal ColPali MaxSim (`200p × 64p × 128d`)** | **Top-1 `20/20`** | **`1.99 ms`** | `503 QPS` | — | **`0.29 MB` vs `6.25 MB` (`21.3×` smaller)** |

---

## 3. Zero-VRAM 4096-Bit HDC Curve (1K → 500K POPCNT & `O(1)` Encrypted Read)

<p align="center">
  <img src="assets/wave3_hdc_comparison.svg" alt="4096-Bit Binary HDC Memory and 1K to 500K POPCNT Curves" width="100%"/>
</p>

| Vectors | `CRYSHDC1` Size | 1536d FP32 | Encode (`docs/s`) | POPCNT Plain | POPCNT Enc-Loaded | `O(1)` Vec Read Plain / `SCRYP002` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1K** | `0.50 MB` | `6.0 MB` | 3,995 | `0.05 ms` (`19.34M/s`) | `0.11 ms` (`8.74M/s`) | `0.68 ms` / `2.09 ms` |
| **10K** | `5.00 MB` | `60.0 MB` | 3,953 | `0.54 ms` (`18.61M/s`) | `0.60 ms` (`16.64M/s`) | `0.65 ms` / `1.69 ms` |
| **50K** | `24.99 MB` | `300.0 MB` | 3,860 | `4.11 ms` (`12.16M/s`) | `5.18 ms` (`9.65M/s`) | `0.84 ms` / `1.98 ms` |
| **100K** | `49.97 MB` | `600.0 MB` | 3,899 | `4.86 ms` (`20.58M/s`) | `4.97 ms` (`20.13M/s`) | `0.66 ms` / `1.82 ms` |
| **250K** | `124.93 MB` | `1.50 GB` | 3,744 | `13.32 ms` (`18.76M/s`) | `15.90 ms` (`15.72M/s`) | `0.71 ms` / `1.67 ms` |
| **500K** | **`249.86 MB`** | **`3.00 GB`** | **3,947** | **`24.25 ms` (`20.62M/s`)** | **`30.30 ms` (`16.50M/s`)** | **`0.83 ms` / `1.62 ms`** |

---

## 4. Memory Scaling Curve & 62.39M On-Disk Breakdown

<p align="center">
  <img src="assets/ram_scaling_curve.svg" alt="Memory Footprint Scaling Curve 100K to 62.39M Docs" width="100%"/>
</p>
<p align="center">
  <img src="assets/storage_tier_breakdown.svg" alt="62.39M On-Disk Breakdown and Honest Capability Radar" width="100%"/>
</p>

At **62,390,537 documents / 19,218 shards / 205.08M unique terms** (**`228 ms` cold boot**, **`< 200 MB RAM`**, **`0 MB VRAM`**):

| On-Disk Component (62.39M Docs) | Disk Size | Share | Role & Complexity |
| :--- | :---: | :---: | :--- |
| Raw Plaintext Corpus (Baseline) | `70.36 GB` | — | Uncompressed source text |
| **Tier 3 Cold (`cold_n0.crys`)** | **`47.01 GB`** | `51.3%` | Compressed archive (`CRYSN0S3` 64 KiB LZ77 up to `6.10×`, `O(1)` random read, optional `SCRYP002` AEAD) |
| **Tier 2 Warm (`warm.cpost`)** | **`36.21 GB`** | `39.5%` | Sorted dictionary + Delta-Varint postings (`O(log V)` disk binary search, zero RAM load) |
| **Global 64-Bucket Router** | **`6.48 GB`** | `7.1%` | Exact routing across 205.08M terms (**788 bytes RAM**) |
| **128-bit Dedup + Hot + Bloom** | **`1.94 GB`** | `2.1%` | Cross-shard dedup (`0.95 GB`) + Hot (`0.84 GB`) + Bloom (`0.15 GB`) |
| **CrystalStore Total On-Disk** | **`91.65 GB`** | `100%` | **+30% cheap NVMe space eliminates 120+ GB RAM & GPU VRAM** |

---

## 5. Core Strengths vs Explicit Limitations

### Strengths (Where CrystalStore Shines)
1. **0 MB VRAM & 228 ms Cold Boot at 62M+ Scale**: Mounts tens of millions of documents on a 16 GB laptop or CPU-only server.
2. **Unified Seekable AEAD Bedrock (`SCRYP002` + `EnvelopeReader`)**: Encrypts Vault, Cold LSM, HDC, and ANN FP16 residuals via one shared `BlockStorage::read_ranges` + `AeadCipher` SPI — zero duplicated crypto/seek code.
3. **~3 ms Cryptographic Erasure (Crypto-Shredding)**: Overwrites per-namespace HKDF salt + ciphertext and emits a SHA-256 audit receipt without disturbing other tenants or public LSM shards.
4. **True Zero-FP16-RAM DiskANN + 4-Way RRF**: Keeps only compact RaBitQ codes (`30.1×` / `7.8×` smaller) in RAM while fetching Top-K FP16 residuals in 1 batched disk/encrypted read.
5. **Zero External Dependencies**: `Cargo.lock` contains `0` third-party crates; single **`1.31 MB`** static CLI binary bundling all five crates (`crystal-db` + 4 core engines).

### Explicit Limitations (When NOT to Choose CrystalStore)
1. **Not for High-QPS Random Single-Row OLTP**: `crystal-lsm` and `CRYSVEC2` are batch/append-immutable; `crystal-vault` rewrites the encrypted namespace atomically (ideal up to ~10K private docs per namespace). Use PostgreSQL or SQLite for transactional OLTP.
2. **External Embedding Model & Scalar Build Time for Deep ANN**: CrystalStore does **not** bundle neural model weights (supply `.jsonl`/`.fvecs` embeddings from BGE-M3 / OpenAI / Ollama / SigLIP / ColPali; or use `crystal-hdc` for 0-model zero-VRAM fuzzy recall). Pure-Rust scalar single-core Vamana build takes ~`5.1s` (1-bit) / `35.8s` (4-bit) per `10K × 1024d` vectors (plug AVX-512 / CUDA via `VectorScorer` SPI for billion-scale re-indexing).
3. **+30% On-Disk Index Space Trade-off**: Warm postings + 788B global router use ~1.3× raw corpus size to achieve 670× lower RAM.
4. **Pure-Rust Scalar Ceiling & Pre-Audit Status**: Scalar XChaCha20 (~261 MB/s single-thread) is slower than AES-NI/AVX-512 assembly; crypto primitives pass RFC 5869/8439/IRTF vectors but have not yet undergone an independent external audit ([SECURITY.md](../SECURITY.md)). Enterprise extensions can swap in `AeadCipher` / `VectorScorer` via reserved codec IDs `0x80..=0xFF`.
5. **Local-First Open-Core, Not a Built-In Multi-Raft Cluster**: Enterprise clusters compose directly atop the same `CRYSVEC2` / `CRYSN0S3` / `SCRYP002` files via the 4 bedrock SPI traits (`BlockStorage`, `AeadCipher`, `KeyProvider`, `VectorScorer`).

---

Copyright © 2026 **Xinrui InfoTech Co., Ltd. (东营昕睿信息科技有限公司)**

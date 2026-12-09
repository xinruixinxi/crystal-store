<div align="center">

<a href="https://github.com/xinruixinxi/crystal-store">
  <img src="docs/assets/hero-banner.svg" alt="CrystalStore — Zero-Dependency, 0 MB VRAM Unified Encrypted AI Knowledge DB" width="100%"/>
</a>

<br/>

[简体中文](README.md) · **English** · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

<br/>

[![CI](https://github.com/xinruixinxi/crystal-store/actions/workflows/ci.yml/badge.svg)](https://github.com/xinruixinxi/crystal-store/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/crystal-store?color=3776ab&label=PyPI)](https://pypi.org/project/crystal-store/)
[![Release](https://img.shields.io/github/v/release/xinruixinxi/crystal-store?color=2688FF&label=Release)](https://github.com/xinruixinxi/crystal-store/releases/latest)
[![Zero Dependencies](https://img.shields.io/badge/External%20Crates-0-10b981?style=flat)](Cargo.lock)
[![VRAM](https://img.shields.io/badge/VRAM-0%20MB-f4622b?style=flat)](#measured-performance--curves)
[![Binary Size](https://img.shields.io/badge/Wheel%20%2F%20CLI-473%20KiB%20%2F%201.31%20MB-6366f1?style=flat)](#30-second-quick-start)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat)](LICENSE-MIT)

<p>
  <a href="#30-second-quick-start">🚀 30s Quick Start</a> •
  <a href="#measured-performance--curves">📈 Benchmarks</a> •
  <a href="#comparison-with-mainstream-engines">⚖️ Comparison</a> •
  <a href="#honest-pros--cons">🔍 Pros &amp; Cons</a> •
  <a href="#layered-architecture--open-core-spi">🧱 Architecture &amp; SPI</a> •
  <a href="#sponsor--contact">❤️ Sponsor &amp; Contact</a> •
  <a href="https://github.com/xinruixinxi/crystal-store/wiki/EN-Home">📚 Wiki</a> •
  <a href="docs/COMPARISON.en.md">📊 Full Benchmarks</a> •
  <a href="SPEC.md">📐 Binary Spec</a> •
  <a href="SECURITY.md">🔐 Security</a>
</p>

</div>

---

## What Is CrystalStore?

Local AI memory and enterprise knowledge search usually force an uncomfortable choice: HNSW vector clusters demand **128–256 GB of RAM/VRAM** at tens of millions of documents, while plaintext files/SQLite expose data on disk, lack tamper protection, cannot perform **1-second cryptographic erasure**, and break on multi-machine parallel indexing.

**CrystalStore (`v0.5.0`)**, open-sourced by **Xinrui InfoTech Co., Ltd. (东营昕睿信息科技有限公司)**, is a cohesive, **0-external-crate**, **`473 KiB` Python wheel / `1.31 MB` single-binary** pure-Rust unified AI knowledge database built over a single dogfooded SPI bedrock:

- 🏗️ **`crystal-db` (Unified Database Facade — Recommended Entry)**: One directory and one `CrystalDb` API uniting **Private Encrypted Vault + 3-Tier LSM + 0-VRAM HDC + Zero-FP16-RAM Disk-Backed Encrypted ANN** with deterministic **4-Way RRF fusion**, cross-channel Tombstone Overrides, real **`.jsonl` / `.fvecs` vector ingestion**, and one-call **`verify_all()`** cryptographic auditing.
- 🔐 **`crystal-vault` (Bedrock Crypto, Shared SPI & Encrypted CRUD)**: Pure-Rust RFC-verified **XChaCha20-Poly1305 + HKDF-SHA256 + `SCRYP002` + shared CRC32C**, plus the foundational **`BlockStorage` (with single-handle batched `read_ranges`), `AeadCipher`, `KeyProvider`, `EnvelopeReader`, and `MemoryBlockStorage`** actively used by every crate in the workspace — alongside full encrypted CRUD, `a/b/c` taxonomy, and **~3 ms Crypto-Shredding**.
- 🧊 **`crystal-lsm` (3-Tier Immutable LSM Shards)**: Scales to **62.39M+ documents at 0 MB VRAM** with `6.10×` 64 KiB grouped cold compression, `EnvelopeReader`-backed `SCRYP002` cold encryption, **788-byte-RAM 64-bucket `GLOBAL_TERM_ROUTER.cidx`**, and **0-byte-touch lossless multi-machine merge**.
- ⚡ **`crystal-hdc` (Zero-VRAM 4096-Bit Binary HDC)**: Zero neural weights, **`512 B/doc`** (`12×` smaller than 1536d FP32), **`20.62M vec/s`** single-core POPCNT, and `EnvelopeReader`-backed `O(1)` encrypted reads (`1.62 ms`).
- 🧠 **`crystal-ann` (Decoupled Deep Semantic & Multimodal ANN)**: Pure-Rust, 0-dependency **RaBitQ (`1-bit` `30.1×` / `4-bit` `7.8×`) + FWHT + Small-World Filtered Vamana + 2%-Filter Zero Disconnection + ColPali Multi-Vector `MaxSim` (`21.3×`)**. Defaults to **Zero-FP16-RAM** startup with batched `O(1)` disk/encrypted FP16 reranking executed directly through **`VectorScorer` + `EnvelopeReader::read_ranges`**.

> [!IMPORTANT]
> **Pure Engine Only**: This repository contains strictly the open-source engines, binary wire specifications, SPI traits, and CLI. It bundles **zero** third-party corpora, model weights, or private datasets.

---

## 30-Second Quick Start

### Option 1: Zero-Dependency Python SDK (`pip install crystal-store` · `~473 KiB` Wheel)

Supports **Python 3.8–3.14** (Windows x64, Linux `manylinux`, macOS Apple Silicon & Intel) with **0 Python runtime dependencies** and automatic zero-copy `numpy.ndarray(dtype=np.float32)` support:

```bash
pip install crystal-store
```

```python
from crystal_store import CrystalDb, CrystalAnn, MultiVecIndex, CrystalVault

with CrystalDb.open("./my_db", namespace="prod", key_file="./master.key") as db:
    db.ingest_docs([
        {"category": "infra/rpc", "title": "Legacy Timeout Policy", "body": "Default timeout is 30s."},
        {"category": "ai/ann", "title": "Encrypted Disk RaBitQ", "body": "Zero-FP16-RAM + SCRYP002 rerank."},
    ])
    db.rebuild_hdc()                                      # 0-VRAM 4096-bit HDC (512 B/doc)
    db.attach_embeddings([(1, emb1), (2, emb2)], bits=4)  # Zero-FP16-RAM + encrypted disk rerank
    db.upsert_private(
        category="infra/rpc", title="2026 Timeout Policy",
        body="Upgraded to 5s adaptive circuit breaker.", override_key="doc:1",
    )
    rep = db.query(text="RaBitQ encrypted rerank", embedding=q_vec, top_k=5)
    print(rep.hits, db.verify_all())
```

### Option 2: Prebuilt Single Binary (No Rust Required — Windows `1.31 MB`)

Download `crystal-v0.5.0-x86_64-pc-windows-msvc.exe` from [Releases](https://github.com/xinruixinxi/crystal-store/releases/latest) and reproduce the full-stack & Zero-FP16-RAM disk-rerank benchmarks locally (zero downloads required):

```bash
# 1) Vault Crypto + LSM + 4096-bit HDC benchmark
./crystal-v0.5.0-x86_64-pc-windows-msvc.exe bench --docs 20000 --encrypted

# 2) 10K x 1024d RaBitQ 1b/4b + Zero-FP16-RAM Disk Rerank + 2% Filter + ColPali MaxSim
./crystal-v0.5.0-x86_64-pc-windows-msvc.exe ann bench --vecs 10000 --dims 1024 --queries 50 --encrypted
```

### Option 3: Unified `crystal db` Rust CLI Workflow (Linux / macOS / Windows — 0 External Crates)

```bash
git clone https://github.com/xinruixinxi/crystal-store.git
cd crystal-store

# 1) Ingest any folder -> builds LSM shards + 788B Router + 4096-bit HDC (add --key-file for end-to-end SCRYP002!)
cargo run --release --bin crystal -- db ingest --dir ./my_db --src ./crates --key-file ./master.key

# 2) Add a private encrypted record (ranks #1 and suppresses stale public doc:1 across BM25 + HDC + ANN)
cargo run --release --bin crystal -- db add --dir ./my_db --cat "security/policy" \
  --title "Key Rotation Policy" --body "Rotate master keys every 90 days via HSM." --override "doc:1" --key-file ./master.key

# 3) Attach real external embeddings (.jsonl or .fvecs; Zero-FP16-RAM + encrypted disk rerank)
cargo run --release --bin crystal -- db attach-vecs --dir ./my_db --in ./embeddings.jsonl --bits 4 --key-file ./master.key

# 4) Unified 4-Way RRF search & single-call cryptographic verification across all 4 engines
cargo run --release --bin crystal -- db search --dir ./my_db --q "XChaCha20 rotation" --top 5 --key-file ./master.key
cargo run --release --bin crystal -- db verify --dir ./my_db --key-file ./master.key

# 5) Run the Zero-FS SPI proof & Unified CrystalDb 4-Way RRF Rust demo
cargo run --release --example v04_unified_crystal_db_demo
```

<details>
<summary><b>⚡ Standalone Engine Commands (<code>crystal ann</code> / <code>vault</code> / <code>lsm</code> / <code>hdc</code>)</b></summary>

```bash
# Standalone ANN on real .jsonl / .fvecs embeddings (Zero-FP16-RAM disk rerank by default)
crystal ann build  --in ./embeddings.jsonl --out ./vecs.cvec.scryp --bits 4 --key-file ./master.key
crystal ann search --index ./vecs.cvec.scryp --vec "[0.12,-0.34,...]" --top 10 --key-file ./master.key
crystal ann verify --index ./vecs.cvec.scryp --key-file ./master.key

# Standalone Vault (encrypted CRUD + taxonomy + 1-second Crypto-Shred)
crystal vault add    --dir ./vaults --ns team --cat "code/rust" --title "Timeout Policy" --body "3s circuit breaker"
crystal vault verify --dir ./vaults --ns team
crystal vault shred  --dir ./vaults --ns team --yes

# Standalone LSM & HDC
crystal lsm ingest-dir --src ./crates --out ./lsm_dir --flush 2000
crystal lsm merge      --master ./master_lsm --from ./worker_lsm --dry-run
crystal hdc index      --dir ./lsm_dir
crystal hdc hybrid     --dir ./lsm_dir --q "encrypting cryptography" --top 5
```

</details>

---

## Measured Performance & Curves

> Measured on 1 CPU core, Release build (**`1.31 MB`**, 0 external crates, **0 MB VRAM**). Full sweeps and on-disk telemetry: **[docs/COMPARISON.en.md](docs/COMPARISON.en.md)**.

| Module | Real Measured Throughput & Latency (1 CPU Core · 0 MB VRAM) | Reproduce Command |
| :--- | :--- | :--- |
| **Unified (`crystal-db`)** | `1.31 MB` single binary · **4-Way RRF (Vault + LSM + HDC + DiskANN)** · cross-channel tombstones · one-call `verify_all()` | `cargo run --release --example v04_unified_crystal_db_demo` |
| **Bedrock (`crystal-vault`)** | XChaCha20 **`261.5 MB/s`** · Batched `BlockStorage::read_ranges` + `EnvelopeReader` · Crypto-Shred **`2.80 ms`** | `crystal bench --docs 20000 --encrypted` |
| **Shards (`crystal-lsm`)** | Ingest **`79.5K/s` (Enc `72.1K/s`)** · Cold **`6.10×`** · **62.39M docs `228 ms` boot (`< 200 MB RAM`)** · `O(1)` Zoom `0.53 / 1.60 ms` | `crystal bench --docs 100000 --encrypted` |
| **Semantic (`crystal-hdc`)** | **`512 B/doc` (`12×` < FP32)** · POPCNT **`20.62M vec/s`** (`24.25 ms` @ 500K) · Encrypted `O(1)` read **`1.62 ms`** | `crystal bench --docs 20000 --hdc-vecs 500000` |
| **ANN (`crystal-ann`)** | **In-RAM 4-bit: `100.0% Recall@10` @ `0.656 ms` (`1,525 QPS`)**<br>**True Zero-FP16-RAM Disk Rerank: `100.0% Recall@10` @ `1.928 ms` (Plain `519 QPS`) / `13.69 ms` (`SCRYP002` Encrypted, `0 B` FP16 in RAM!)**<br>**1-bit Disk Rerank: `90.0%` @ `2.616 ms` (`1.30 MB` RAM, `30.1×` less)**<br>**2% Filter `100.0%` (`0.619 ms`)** · **ColPali MaxSim `21.3×` (`1.99 ms` · `20/20`)** | `crystal ann bench --vecs 10000 --dims 1024 --queries 50 --encrypted` |

<p align="center">
  <img src="docs/assets/ann_rabitq_recall_curve.svg" alt="RaBitQ 1-Bit/4-Bit + Vamana Recall@10 vs QPS & ColPali Compression" width="100%"/>
</p>
<p align="center">
  <img src="docs/assets/ram_scaling_curve.svg" alt="Memory Scaling Curve 100K to 62.39M Docs" width="100%"/>
</p>
<p align="center">
  <img src="docs/assets/bench_throughput_latency.svg" alt="Measured 1K to 100K Throughput and Latency Scaling" width="100%"/>
</p>
<p align="center">
  <img src="docs/assets/wave3_hdc_comparison.svg" alt="4096-Bit Binary HDC 1K to 500K POPCNT Scaling" width="100%"/>
</p>
<p align="center">
  <img src="docs/assets/storage_tier_breakdown.svg" alt="62.39M On-Disk Breakdown and Honest Capability Radar" width="100%"/>
</p>

---

## Comparison with Mainstream Engines

| Dimension | **CrystalStore (`v0.5.0`)** | Qdrant / Milvus | Elasticsearch | LanceDB | SQLite (`FTS5`+`vec`) | FAISS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **VRAM Required** | **0 MB** | High (GPU/HNSW) | 0 MB | Optional GPU | 0 MB | Often GPU |
| **RAM @ 62M Docs** | **< 200 MB** (`788 B` router) | ~128–256 GB | ~64–128 GB | ~15–20 GB | Single-file lock | 30–250 GB |
| **1024d Vector RAM (1M)** | **1b `130 MB` (`30.1×`) / 4b `500 MB` (`7.8×`) · 0 B FP16 in RAM** | ~6–8 GB | ~4–5 GB | ~1–2 GB | ~4 GB | 128 MB–4 GB |
| **Deep & ColPali ANN** | **4b `100.0%` @ `0.66 ms` (Disk `1.93 ms`) · 2% Filter `100%` · ColPali `21.3×`** | ⭐⭐⭐ Best | ⭐⭐ Good | ⭐⭐⭐ Best | ⭐⭐ Small | ⭐⭐⭐ Best |
| **Cold Boot @ 62M Docs** | **~228 ms** (100K: **1.3 ms**) | Minutes | 30–120 s | Seconds | Slow VACUUM | Index load |
| **Seekable AEAD + 1s Shred** | **Native `SCRYP002` (`261 MB/s`) + `2.8 ms` Shred (all 4 engines)** | External | Enterprise | External | SQLCipher | None |
| **External Crates / Binary** | **0 crates · `1.31 MB` binary** | Hundreds | JVM >500 MB | Hundreds | C + bindings | C++ / CUDA |
| **Distributed HA / OLTP** | ⚠️ **Local-first OSS core (Enterprise SPI extensible)** | ⭐⭐⭐ Cluster | ⭐⭐⭐ Cluster | ⭐⭐ Cloud-native | ⚠️ Single writer | Library only |

---

## Honest Pros & Cons

Full decision tree: [docs/COMPARISON.en.md](docs/COMPARISON.en.md).

| Module | ✅ Core Strengths | ⚠️ Explicit Limitations & Boundaries |
| :--- | :--- | :--- |
| **Overall (`crystal-db`)** | One **`1.31 MB`**, **0-crate**, **0-VRAM** binary uniting encrypted CRUD + 62M LSM + 4096-bit HDC + Zero-FP16-RAM encrypted DiskANN over a single dogfooded SPI bedrock | Local-first OSS core (no built-in Multi-Raft cluster or 10K-QPS row UPDATE OLTP); scalar pure-Rust crypto (~261 MB/s) & pre-external-audit status ([SECURITY.md](SECURITY.md)) |
| **`crystal-vault`** | Zero plaintext on disk; batched `SCRYP002` `O(1)` range decrypt; CRUD + taxonomy + `2.8 ms` Crypto-Shred receipt | Atomically re-encrypts namespace on write — ideal up to ~10K private docs per namespace (split namespaces by tenant/project) |
| **`crystal-lsm`** | 788-byte-RAM router (`228 ms` boot @ 62.39M docs); `6.10×` cold compression; `79.5K/s` ingest; 0-byte-touch merge | Immutable shards (update via Tombstone Overrides or `compact`); warm postings + router add ~+30% disk space |
| **`crystal-hdc`** | **0 MB VRAM & 0 neural weights**; `512 B/doc`; `20.62M vec/s` POPCNT; flat `1.62 ms` `O(1)` encrypted vector read | Brute-force POPCNT scales linearly (pair with LSM Router at 10M+ scale); use `crystal-ann` for zero-lexical-overlap abstract semantics |
| **`crystal-ann`** | **`100.0% Recall@10`** @ `0.656 ms` (in-RAM), **`1.928 ms`** (Zero-FP16-RAM plain disk), **`13.69 ms`** (Zero-FP16-RAM `SCRYP002` encrypted disk); `100%` 2% Filtered ANN; ColPali `21.3×` | Does not bundle neural weights (import `.jsonl`/`.fvecs` from BGE-M3 / OpenAI / Ollama / ColPali); single-core scalar 4-bit Vamana build takes `35.8s` per `10K×1024d` (plug AVX-512/CUDA via `VectorScorer` SPI) |

---

## Layered Architecture & Open-Core SPI

```mermaid
flowchart TB
    CLI["crystal-cli (1.31 MB Modular Binary · 0 External Crates)"] --> DB["crystal-db\nUnified CrystalDb · 4-Way RRF · .fvecs/.jsonl · verify_all()"]
    DB --> V["crystal-vault (Bedrock)\nSCRYP002 AEAD · CRC32C · EnvelopeReader\nBlockStorage (read_ranges) · AeadCipher · KeyProvider"]
    DB --> L["crystal-lsm\n788B Router · 6.1x Cold · 62M Scale"]
    DB --> H["crystal-hdc\n4096-Bit POPCNT (20.6M/s) · 0 Weights"]
    DB --> A["crystal-ann\nRaBitQ 1b/4b · Vamana · Zero-FP16-RAM Disk Rerank\nColPali MaxSim · VectorScorer SPI"]
    L --> V
    H --> L
    H --> V
    A --> V
```

- **Dogfooded SPI Bedrock**: `BlockStorage` (with single-handle batched `read_ranges`), `AeadCipher` (with `decrypt_chunk`), `KeyProvider`, and `EnvelopeReader` live in `crystal-vault::spi`; `VectorScorer` executes inside every `crystal-ann` traversal and disk-backed rerank — verified with zero filesystem calls via `MemoryBlockStorage`.
- **100% OSS ↔ Enterprise Binary Parity**: Standard codecs occupy `0x00..=0x7F`; Enterprise extensions (S3/OSS tiered cache, NVMe `io_uring`, Multi-Raft, CUDA/AVX-512 scorers, SM4-GCM/HSM/KMS) occupy `0x80..=0xFF`. Every `.cvec` / `.chdc` / `.crys` / `.scryp` file is byte-for-byte interoperable.

### Roadmap

- [x] **`v0.4.0`** *(Initial Public Release)*: Unified `crystal-db` (4-Way RRF + cross-channel tombstones + `.fvecs`/`.jsonl`) · Shared Bedrock SPI (`crystal-vault` `SCRYP002` + batched `read_ranges` + `VectorScorer`) · 3-Tier LSM (788B Zero-RAM Router) · 0-VRAM 4096-Bit HDC · Zero-FP16-RAM Disk-Backed Encrypted RaBitQ/Vamana/ColPali ANN · Modular `1.31 MB` Single-Binary CLI
- [x] **`v0.5.0`**: Zero-Dependency Pure-Rust Python SDK (`pip install crystal-store` · 0 external Rust crates · 0 Python runtime deps · `~473 KiB` universal wheels for Windows/Linux/macOS · `CrystalDb` / `CrystalAnn` / `MultiVecIndex` / `CrystalVault` + zero-copy NumPy · PyPI Trusted Publishing)
- [ ] **`v0.6.0`**: Parallel multi-core Vamana graph construction, TypeScript/WASM bindings, local MCP server adapter, and optional hardware-accelerated SPI plugins (AVX-512 / NEON / `io_uring`)

---

## Sponsor & Contact

> Thank you for supporting our hardware upgrades so we can keep researching cutting-edge 0-VRAM AI storage & computing technologies and open-sourcing them to the community!

<div align="center">

| WeChat Pay (微信支付) | Alipay (支付宝) |
| :---: | :---: |
| <img src="docs/assets/sponsor-wechat.jpg" alt="WeChat Pay QR" width="220"/> | <img src="docs/assets/sponsor-alipay.jpg" alt="Alipay QR" width="220"/> |

**📧 Technical Inquiries**: [xinrui@88.com](mailto:xinrui@88.com) &nbsp;&nbsp;|&nbsp;&nbsp; **💬 Technical & Business WeChat**: `xinruiwulian`

</div>

---

## License & Copyright

Dual-licensed under **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)**.

Copyright © 2026 **Xinrui InfoTech Co., Ltd. (东营昕睿信息科技有限公司)**. All rights reserved.

<div align="center">

<a href="https://github.com/xinruixinxi/crystal-store">
  <img src="docs/assets/hero-banner.svg" alt="CrystalStore — Zero-Dependency, 0 MB VRAM Unified Encrypted AI Knowledge DB" width="100%"/>
</a>

<br/>

**简体中文** · [English](README.en.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

<br/>

[![CI](https://github.com/xinruixinxi/crystal-store/actions/workflows/ci.yml/badge.svg)](https://github.com/xinruixinxi/crystal-store/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/crystal-store?color=3776ab&label=PyPI)](https://pypi.org/project/crystal-store/)
[![Release](https://img.shields.io/github/v/release/xinruixinxi/crystal-store?color=2688FF&label=Release)](https://github.com/xinruixinxi/crystal-store/releases/latest)
[![Zero Dependencies](https://img.shields.io/badge/External%20Crates-0-10b981?style=flat)](Cargo.lock)
[![VRAM](https://img.shields.io/badge/VRAM-0%20MB-f4622b?style=flat)](#实测性能总览与可视化曲线)
[![Binary Size](https://img.shields.io/badge/Wheel%20%2F%20CLI-473%20KiB%20%2F%201.31%20MB-6366f1?style=flat)](#30-秒极速上手)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat)](LICENSE-MIT)

<p>
  <a href="#30-秒极速上手">🚀 30 秒上手</a> •
  <a href="#实测性能总览与可视化曲线">📈 实测性能与曲线</a> •
  <a href="#与主流引擎全方位对比">⚖️ 全方位对比</a> •
  <a href="#坦诚的整体与分模块优劣势">🔍 优劣势边界</a> •
  <a href="#分层架构与开源企业级-spi">🧱 架构与 SPI</a> •
  <a href="#打赏赞助与技术合作">❤️ 赞助与合作</a> •
  <a href="https://github.com/xinruixinxi/crystal-store/wiki">📚 实战 Wiki</a> •
  <a href="docs/QUICKSTART.md">📘 实战手册</a> •
  <a href="docs/COMPARISON.md">📊 深度评测</a> •
  <a href="SPEC.md">📐 二进制规范</a>
</p>

</div>

---

## 什么是 CrystalStore？

构建本地 AI 记忆与企业私有知识检索时，开发者往往被迫在两个极端间妥协：传统 HNSW 向量集群在千万级规模下吃掉 **128–256 GB 内存与高额 GPU 显存**；而明文 JSON/SQLite 无法防篡改、做不到合规级 **1 秒密码学销毁**，也难以多机并行构建无损合并。

**CrystalStore（晶体存储引擎 `v0.5.0`）** 由 **东营昕睿信息科技有限公司（Xinrui InfoTech Co., Ltd.）** 开源，以 **0 第三方 crate、仅 `473 KiB` Python Wheel / `1.31 MB` 纯 Rust 单文件** 提供一套高度内聚、全栈共享 SPI 底座的一体化 AI 知识数据库：

- 🏗️ **`crystal-db`（统一数据库门面 — 推荐入口）**：单目录统一托管 **私有加密 Vault + 3 层 LSM + 0-VRAM HDC + 零 FP16 内存磁盘密文重排 ANN**；原生提供 **4 路确定性 RRF 融合**、跨全通道 **墓碑覆盖（Tombstone Override）**、真实 **`.jsonl`/`.fvecs` 外部向量直入** 与一键 **`verify_all()`** 全栈校验。
- 🔐 **`crystal-vault`（全栈统一基石 + 私有加密 CRUD）**：纯 Rust RFC 校验的 **XChaCha20-Poly1305 + HKDF-SHA256 + `SCRYP002` + 共享 CRC32C**；将 **`BlockStorage`（含单句柄批量 `read_ranges`）、`AeadCipher`、`KeyProvider`、`EnvelopeReader`、`MemoryBlockStorage`** 下沉为全栈唯一底座，并提供完整加密 CRUD、`a/b/c` 多级分类与 **~3 ms 密码学销毁（Crypto-Shredding）**。
- 🧊 **`crystal-lsm`（海量三层不可变 LSM 引擎）**：`CRYSHS02` + `CRYSPOST`（磁盘 `O(log V)` 二分）+ `CRYSN0S3`（**64 KiB 分组 LZ77 `6.10×` 冷压缩** + 透明 `SCRYP002` 加密冷层）+ **788 字节常驻内存 64 桶全局路由**，实现 **6,239 万文档、`228 ms` 冷启动、0 MB VRAM** 与 **老分片 0 字节触碰无损合并**。
- ⚡ **`crystal-hdc`（零显存 4096-bit 超维语义层）**：0 模型权重、0 VRAM、每文档 **`512 B`（12× 省内存）**，硬件 POPCNT 单核扫描峰值 **`20.62M vec/s`**，支持 `CRYSHDC1` + `SCRYP002` 单向量 `O(1)` 随机读（`1.62 ms`）。
- 🧠 **`crystal-ann`（独立解耦的深度语义 & 多模态 ANN）**：纯 Rust 0 依赖实现 **SIGMOD 2024 RaBitQ 1-bit（`30.1×`）/ 4-bit（`7.8×`）+ FWHT 正交旋转 + Small-World Filtered Vamana + 2% 严苛过滤零断图 + ColPali 多模态 MaxSim（`21.3×`）**；默认 **Zero-FP16-RAM** 模式启动，精排走 `EnvelopeReader::read_ranges` 批量磁盘/密文 `O(1)` 读取，并真实经 `VectorScorer` SPI 执行。

> [!IMPORTANT]
> **纯粹开源引擎**：本仓库仅包含存储引擎源码、二进制协议规范、SPI 契约与 CLI 工具，**不包含**任何第三方语料库、神经网络权重或私有数据。

---

## 30 秒极速上手

### 方式一：Python 一键安装（`pip install crystal-store` · `0` Python 依赖 · `~473 KiB` Wheel）

支持 **Python 3.8–3.14**（Windows / Linux `manylinux` / macOS Apple Silicon & Intel），兼容原生 `list[float]`、`array('f')` 与零拷贝 `numpy.ndarray(dtype=np.float32)`：

```bash
pip install crystal-store
```

```python
from crystal_store import CrystalDb, CrystalAnn, MultiVecIndex, CrystalVault

with CrystalDb.open("./my_db", namespace="prod", key_file="./master.key") as db:
    db.ingest_docs([
        {"category": "infra/rpc", "title": "旧版超时策略", "body": "默认网关超时 30 秒。"},
        {"category": "ai/ann", "title": "磁盘密文重排 RaBitQ", "body": "零 FP16 内存 + SCRYP002 密文精排。"},
    ])
    db.rebuild_hdc()                                      # 0-VRAM 4096-bit HDC（512 B/doc）
    db.attach_embeddings([(1, emb1), (2, emb2)], bits=4)  # 零 FP16 内存常驻 + 磁盘密文重排
    db.upsert_private(
        category="infra/rpc", title="2026 生产超时规范",
        body="升级为 5 秒自适应熔断。", override_key="doc:1",
    )
    rep = db.query(text="RaBitQ 密文精排", embedding=q_vec, top_k=5)
    print(rep.hits, db.verify_all())
```

### 方式二：免装 Rust，直接下载预编译单文件（Windows 五引擎合一仅 `1.31 MB`）

前往 [GitHub Releases](https://github.com/xinruixinxi/crystal-store/releases/latest) 下载 `crystal-v0.5.0-x86_64-pc-windows-msvc.exe`（无需准备任何语料，两条命令复现全栈与零 FP16 内存磁盘重排基准）：

```bash
# 1) 5 秒复现 Vault 加密 + LSM 分片 + 4096-bit HDC 全量压测
./crystal-v0.5.0-x86_64-pc-windows-msvc.exe bench --docs 20000 --encrypted

# 2) 复现 10K × 1024d RaBitQ 1b/4b + 零 FP16 内存磁盘密文重排 + 2% 过滤 + ColPali MaxSim
./crystal-v0.5.0-x86_64-pc-windows-msvc.exe ann bench --vecs 10000 --dims 1024 --queries 50 --encrypted
```

### 方式三：统一 `crystal db` Rust CLI 实战（Linux / macOS / Windows，0 外部依赖）

```bash
git clone https://github.com/xinruixinxi/crystal-store.git
cd crystal-store

# 1) 一键导入任意源码/文档目录 -> 自动建 LSM 分片 + 788B 路由 + 4096-bit HDC（加 --key-file 全程 SCRYP002 加密）
cargo run --release --bin crystal -- db ingest --dir ./my_db --src ./crates --key-file ./master.key

# 2) 写入私有加密记录（自动置顶，并跨 BM25 + HDC + ANN 屏蔽过时的公域 doc:1）
cargo run --release --bin crystal -- db add --dir ./my_db --cat "security/policy" \
  --title "生产密钥轮换规范" --body "每 90 天通过 KMS 轮换主密钥。" --override "doc:1" --key-file ./master.key

# 3) 挂载外部模型真实向量（支持 .jsonl / .fvecs；零 FP16 内存常驻 + 磁盘密文重排）
cargo run --release --bin crystal -- db attach-vecs --dir ./my_db --in ./embeddings.jsonl --bits 4 --key-file ./master.key

# 4) 统一 4 路 RRF 混合检索 & 一键全栈密码学校验
cargo run --release --bin crystal -- db search --dir ./my_db --q "XChaCha20 轮换" --top 5 --key-file ./master.key
cargo run --release --bin crystal -- db verify --dir ./my_db --key-file ./master.key

# 5) 运行零文件系统 SPI 验证 + 统一 CrystalDb 4 路 RRF 端到端示例
cargo run --release --example v04_unified_crystal_db_demo
```

<details>
<summary><b>⚡ 更多按需命令：独立 <code>crystal ann</code> / <code>vault</code> / <code>lsm</code> / <code>hdc</code> 速查（完整版见 docs/QUICKSTART.md）</b></summary>

```bash
# 独立 ANN：真实 .jsonl / .fvecs 构图 + 零 FP16 内存磁盘密文检索 + 完整性审计
crystal ann build  --in ./embeddings.jsonl --out ./vecs.cvec.scryp --bits 4 --key-file ./master.key
crystal ann search --index ./vecs.cvec.scryp --vec "[0.12,-0.34,...]" --top 10 --key-file ./master.key
crystal ann verify --index ./vecs.cvec.scryp --key-file ./master.key

# 独立 Vault（加密 CRUD + 树形分类 + 1 秒密码学销毁）
crystal vault add    --dir ./vaults --ns team --cat "code/rust" --title "超时规范" --body "3s 熔断"
crystal vault verify --dir ./vaults --ns team
crystal vault shred  --dir ./vaults --ns team --yes

# 独立 LSM & HDC（海量构建 / 788B 路由查询 / 无损合并 / 4096-bit POPCNT）
crystal lsm ingest-dir --src ./crates --out ./lsm_dir --flush 2000
crystal lsm merge      --master ./master_lsm --from ./worker_lsm --dry-run
crystal hdc index      --dir ./lsm_dir
crystal hdc hybrid     --dir ./lsm_dir --q "encrypting cryptography" --top 5
```

</details>

---

## 实测性能总览与可视化曲线

> 测试环境：单核 Release 二进制（`1.31 MB`，0 外部 crate，**0 MB VRAM**）。完整分段跑分、压测复现命令与 6,239 万文档落盘明细详见 **[docs/COMPARISON.md](docs/COMPARISON.md)**。

### 1. 整体与五大模块核心实测

| 模块 | 关键实测指标（单核 CPU · 0 MB VRAM） | 一键复现命令 |
| :--- | :--- | :--- |
| **统一门面 (`crystal-db`)** | `1.31 MB` 单文件 · **4 路 RRF（Vault + LSM + HDC + DiskANN）** · 跨通道墓碑屏蔽 · 单次 `verify_all()` | `cargo run --release --example v04_unified_crystal_db_demo` |
| **加密基石 (`crystal-vault`)** | XChaCha20 **`261.5 MB/s`** · 统一 `BlockStorage::read_ranges` + `EnvelopeReader` · 1 秒销毁 **`2.80 ms`** | `crystal bench --docs 20000 --encrypted` |
| **三层分片 (`crystal-lsm`)** | 写入 **`79.5K/s`（加密 `72.1K/s`）** · 冷压缩 **`6.10×`** · **6,239 万文档 `228 ms` 冷启动（`< 200 MB RAM`）** · `O(1)` 冷读 `0.53 / 1.60 ms` | `crystal bench --docs 100000 --encrypted` |
| **超维语义 (`crystal-hdc`)** | **`512 B/doc`（12× 省内存）** · POPCNT **`20.62M vec/s`**（50 万条 `24.25 ms`）· 加密单向量读 **`1.62 ms`** | `crystal bench --docs 20000 --hdc-vecs 500000` |
| **深度 & 多模态 (`crystal-ann`)** | **内存态 4-bit：`100.0% Recall@10` @ `0.656 ms` (`1,525 QPS`)**<br>**真·零 FP16 内存磁盘重排：`100.0% Recall@10` @ `1.928 ms`（明文 `519 QPS`）/ `13.69 ms`（`SCRYP002` 密文，0 B FP16 驻留！）**<br>**1-bit 磁盘重排：`90.0%` @ `2.616 ms`（仅 `1.30 MB` RAM，`30.1×` 压缩）**<br>**2% 严苛过滤 `100.0%` (`0.619 ms`)** · **ColPali MaxSim `21.3×` (`1.99 ms` · `20/20`)** | `crystal ann bench --vecs 10000 --dims 1024 --queries 50 --encrypted` |

### 2. 可视化实测曲线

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

## 与主流引擎全方位对比

| 维度 | **CrystalStore (`v0.5.0`)** | Qdrant / Milvus | Elasticsearch | LanceDB | SQLite (`FTS5`+`vec`) | FAISS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **显存需求 (VRAM)** | **0 MB** | 高（GPU/大规模 HNSW） | 0 MB | 可选 GPU | 0 MB | 常需 GPU |
| **6,200 万文档内存** | **< 200 MB**（788B 路由） | ~128–256 GB | ~64–128 GB | ~15–20 GB | 单文件写锁 | 30–250 GB |
| **1024d 向量内存（100 万）** | **1b `130 MB` (`30.1×`) / 4b `500 MB` (`7.8×`) · 0 B FP16 常驻** | ~6–8 GB | ~4–5 GB | ~1–2 GB | ~4 GB | 128 MB–4 GB |
| **深度语义 & ColPali 多模态** | **4b `100.0%` @ `0.66 ms`（磁盘重排 `1.93 ms`）· 2% 过滤 `100%` · ColPali `21.3×`** | ⭐⭐⭐ 顶级 | ⭐⭐ 良好 | ⭐⭐⭐ 顶级 | ⭐⭐ 中小规模 | ⭐⭐⭐ 顶级 |
| **6,200 万文档冷启动** | **~228 ms**（10 万文档 **1.3 ms**） | 数分钟 | 30–120 秒 | 秒级 | VACUUM 慢 | 需加载大文件 |
| **块级可寻址加密 + 1 秒销毁** | **原生 `SCRYP002` (`261 MB/s`) + `2.8 ms` 销毁（全 4 层覆盖）** | 外部加密 | 商业版 / 无销毁 | 外部加密 | SQLCipher | 无 |
| **外部依赖与单文件体积** | **0 外部 crate · `1.31 MB` 单文件** | 数百依赖 | JVM >500 MB | 数百依赖 | C + 扩展 | C++ / CUDA |
| **分布式 HA / 高并发 OLTP** | ⚠️ **开源单机嵌入（企业集群经 SPI 扩展）** | ⭐⭐⭐ 集群 | ⭐⭐⭐ 集群 | ⭐⭐ 云原生 | ⚠️ 单写者 | 仅库 |

---

## 坦诚的整体与分模块优劣势

工程世界没有银弹，详细选型决策树请见 [docs/COMPARISON.md](docs/COMPARISON.md)：

| 模块 | ✅ 核心优势 | ⚠️ 真实劣势与适用边界 |
| :--- | :--- | :--- |
| **整体 (`crystal-db`)** | `1.31 MB`、0 外部 crate、0 MB VRAM 统一打通“加密 CRUD + 海量 LSM + 4096-bit HDC + 零 FP16 内存磁盘密文 ANN”；全栈吃狗粮 SPI 保证无胶水、零分叉 | 开源核心定位为单机/边缘嵌入式数据库，**不内置 Raft 多副本共识与每秒万次单行 OLTP 更新**；密码学原语已通过全部官方 RFC 向量但尚未做第三方独立审计（见 [SECURITY.md](SECURITY.md)） |
| **`crystal-vault`** | 磁盘 0 字节明文；`SCRYP002` `O(1)` 批量寻址解密；完整 CRUD + 树形分类 + `2.8 ms` 密码学销毁回执 | 写操作原子重加密命名空间文件，建议**单命名空间万级以内**文档（更大规模按租户/项目拆命名空间） |
| **`crystal-lsm`** | 788B 内存 64 桶路由支撑 6,239 万文档 `228 ms` 启动；`6.10×` 冷压缩；`79.5K/s` 写入；多机无损合并 0 字节触碰老分片 | 分片落盘不可变（靠墓碑覆盖或 `compact` 演进）；温层倒排 + 路由器带来约 **+30% 磁盘占用** 换取 670× 低内存 |
| **`crystal-hdc`** | **0 MB VRAM、0 模型权重**；`512 B/doc`；`20.62M vec/s` POPCNT；救回 BM25 零命中的词形与中英模糊匹配 | 暴力 POPCNT 随规模线性增长（千万级需先经 LSM 路由剪枝）；零词根重合的跨语种深度抽象语义请配合 `crystal-ann` |
| **`crystal-ann`** | 4-bit 内存态 **`100.0%` @ `0.656 ms`**，真·零 FP16 内存磁盘重排 **`100.0%` @ `1.928 ms`（明文）/ `13.69 ms`（`SCRYP002` 密文）**；2% 过滤零断图；ColPali `21.3×` 压缩 | 不内置神经网络推理权重（通过 `.jsonl`/`.fvecs` 或 API 接入 BGE-M3 / OpenAI / Ollama / ColPali）；单核标量建 4-bit Vamana 图 `10K×1024d` 约 `35.8s`（超亿级请通过 `VectorScorer` SPI 挂载 AVX-512 / CUDA） |

---

## 分层架构与开源/企业级 SPI

```mermaid
flowchart TB
    CLI["crystal-cli (1.31 MB 模块化单文件 · 0 External Crates)"] --> DB["crystal-db\n统一 CrystalDb · 4 路 RRF · .fvecs/.jsonl · verify_all()"]
    DB --> V["crystal-vault (全栈统一基石)\nSCRYP002 AEAD · CRC32C · EnvelopeReader\nBlockStorage (read_ranges) · AeadCipher · KeyProvider"]
    DB --> L["crystal-lsm\n788B Router · 6.1x Cold · 62M Scale"]
    DB --> H["crystal-hdc\n4096-Bit POPCNT (20.6M/s) · 0 Weights"]
    DB --> A["crystal-ann\nRaBitQ 1b/4b · Vamana · Zero-FP16-RAM Disk Rerank\nColPali MaxSim · VectorScorer SPI"]
    L --> V
    H --> L
    H --> V
    A --> V
```

- **真实吃狗粮的 Open-Core SPI**：`BlockStorage`（含单句柄批量 `read_ranges`）、`AeadCipher`（含 `decrypt_chunk`）、`KeyProvider` 与 `EnvelopeReader` 下沉至基石 `crystal-vault::spi`；`VectorScorer` 驱动 `crystal-ann` 的每一次寻路与重排（已通过 `MemoryBlockStorage` 零文件系统单测验证）。
- **开源 ↔ 企业 100% 二进制互通**：标准编码占用 `0x00..=0x7F`，企业私有扩展（S3/OSS 分级缓存、NVMe `io_uring`、Multi-Raft、CUDA/AVX-512 批算、SM4-GCM/HSM/KMS）占用 `0x80..=0xFF`，企业仓单向依赖开源核心，**无需分叉、零格式漂移**。

### 工作区与文档索引

| 目录 / 文档 | 职责说明 |
| :--- | :--- |
| [`crates/crystal-vault`](crates/crystal-vault) | 统一基石：RFC 密码学、`SCRYP002`、共享 CRC32C、SPI 底座（`BlockStorage` / `AeadCipher` / `KeyProvider` / `EnvelopeReader` / `MemoryBlockStorage`）与私有加密 CRUD |
| [`crates/crystal-lsm`](crates/crystal-lsm) | 三层不可变 LSM 分片、64 KiB 分组压缩、788B 零内存路由器、多机无损合并与 `HybridStore` |
| [`crates/crystal-hdc`](crates/crystal-hdc) | 零显存 4096-bit 二值超维语义层（`CRYSHDC1` + `EnvelopeReader` + BM25/HDC RRF） |
| [`crates/crystal-ann`](crates/crystal-ann) | 独立解耦的 RaBitQ 1b/4b + FWHT + Filtered Vamana + Zero-FP16-RAM 磁盘密文重排 + ColPali MaxSim + `VectorScorer` SPI |
| [`crates/crystal-db`](crates/crystal-db) | 统一 `CrystalDb` 门面：单目录 4 引擎编排、4 路 RRF + 跨通道墓碑、`.fvecs`/`.jsonl` 真实向量导入与 `verify_all()` |
| [`crates/crystal-cli`](crates/crystal-cli) | 模块化单文件 CLI（`src/cmd/{db,ann,vault,lsm,hdc,bench}.rs`，`1.31 MB`）与 5 套端到端 Rust 示例 |
| [`bindings/python`](bindings/python) | 零依赖 Python SDK（`pip install crystal-store` · 纯 Rust C-ABI `cdylib` · `~473 KiB` Wheel · 支持 Python 3.8–3.14 & 零拷贝 NumPy） |
| [`docs/QUICKSTART.md`](docs/QUICKSTART.md) | 零门槛实战手册（Python SDK + `crystal db` / `ann` / `vault` / `lsm` / `hdc` 完整命令与示例） |
| [`docs/COMPARISON.md`](docs/COMPARISON.md) | 深度竞品评测、全套实测表、落盘代价量化与选型决策树（[English](docs/COMPARISON.en.md)） |
| [`SPEC.md`](SPEC.md) | 全部二进制容器 wire format、SPI 契约与 `CrystalDb` 布局规范（`v4.0`） |
| [`SECURITY.md`](SECURITY.md) | 密码学原语、RFC 向量、威胁模型、审计透明声明与漏洞披露 |

### 演进路线图

- [x] **`v0.4.0`** *(初始开源版本)*：统一 `crystal-db`（4 路 RRF + 跨通道墓碑 + `.fvecs`/`.jsonl`）· 全栈共享 SPI 底座（`crystal-vault` `SCRYP002` + 批量 `read_ranges` + `VectorScorer`）· 三层 LSM（788B 零内存路由）· 0-VRAM 4096-bit HDC · 真·零 FP16 内存磁盘密文重排 RaBitQ/Vamana/ColPali ANN · 模块化 `1.31 MB` 单文件 CLI
- [x] **`v0.5.0`**：零依赖纯 Rust Python SDK（`pip install crystal-store` · 0 第三方 crate · 0 Python 依赖 · `~473 KiB` 跨平台 Wheel · 支持 `CrystalDb` / `CrystalAnn` / `MultiVecIndex` / `CrystalVault` & 零拷贝 NumPy · PyPI Trusted Publishing 自动化发布）
- [ ] **`v0.6.0`**：多核并行 Vamana 构图、TypeScript/WASM 与本地 MCP Server 适配器、可选硬件加速插件（AVX-512 / NEON / `io_uring`）

---

## 打赏赞助与技术合作

> 如果 **CrystalStore** 对你的项目或研究有帮助，欢迎打赏支持我们升级研发硬件，持续探索更前沿的零显存 AI 存储与计算技术并回馈开源社区！

<div align="center">

| 微信支付赞赏 | 支付宝赞赏 |
| :---: | :---: |
| <img src="docs/assets/sponsor-wechat.jpg" alt="微信支付打赏二维码" width="220"/> | <img src="docs/assets/sponsor-alipay.jpg" alt="支付宝打赏二维码" width="220"/> |

**📧 技术交流与安全联系**：[xinrui@88.com](mailto:xinrui@88.com) &nbsp;&nbsp;|&nbsp;&nbsp; **💬 技术 / 商业合作微信**：`xinruiwulian`

</div>

---

## 开源协议与版权

本项目采用 **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** 双重开源协议，你可以自由选择其一用于个人、学术或商业项目。

Copyright © 2026 **东营昕睿信息科技有限公司（Xinrui InfoTech Co., Ltd.）**. All rights reserved.

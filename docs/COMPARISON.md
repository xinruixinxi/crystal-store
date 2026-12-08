# CrystalStore (`v0.4.0`) 深度性能评测、竞品对比与选型指南

[← 返回首页 README](../README.md) · [English Version](COMPARISON.en.md) · [实战手册](QUICKSTART.md) · [二进制规范](../SPEC.md)

本文为 CrystalStore 全套实测数据的单一真源，涵盖 **统一引擎 (`crystal-db`) + 四大核心模块实测指标、零 FP16 内存磁盘密文重排基准、6,239 万文档落盘拆解、主流引擎对比以及坦诚的选型边界**。

---

## 1. 全栈实测总览（单核 Release `1.31 MB` · 0 外部依赖 · 0 MB VRAM）

| 模块 | 实测关键吞吐与响应 | 核心差异化 |
| :--- | :--- | :--- |
| **统一门面 (`crystal-db`)** | `1.31 MB` 单文件 · **Vault + LSM + HDC + DiskANN 4 路 RRF 融合** · 单次 `verify_all()` 全栈校验 | 一个目录、一套 API 替代传统 Qdrant + ES + KMS 多服务重型栈 |
| **加密基石 (`crystal-vault`)** | XChaCha20 **`261.5 MB/s`** · 统一 `BlockStorage::read_ranges` + `EnvelopeReader` · 1 秒销毁 **`2.80 ms`** | 全栈共享同一套 SPI 与 `SCRYP002` 寻址信封，零重复胶水代码 |
| **三层分片 (`crystal-lsm`)** | 写入 **`79.5K docs/s`**（加密 **`72.1K docs/s`**）· 冷压缩 **`6.10×`** · **6,239 万文档 `228 ms` 冷启动** · `O(1)` 冷读 **`0.53 / 1.60 ms`** | 788B 内存 64 桶路由消除百 GB 常驻内存，老分片 0 字节触碰无损合并 |
| **超维语义 (`crystal-hdc`)** | **`512 B/doc`（12× 省内存）** · 编码 **`~4K docs/s`** · POPCNT **`20.62M vec/s`**（50 万仅 `24.25 ms`）· 加密单读 **`1.62 ms`** | 0 模型权重、0 GPU 显存，救回词形变化与中英模糊召回 |
| **深度/多模态 (`crystal-ann`)** | **内存态 4-bit：`100.0%` @ `0.656 ms` (`1,525 QPS`)**<br>**真·零 FP16 内存磁盘重排：`100.0%` @ `1.928 ms`（明文 `519 QPS`）/ `13.69 ms`（`SCRYP002` 密文，0 B FP16 驻留！）**<br>**1-bit 磁盘重排 `2.616 ms` (`1.30 MB` RAM, `30.1×`)** · **2% 过滤 `100.0%` (`0.619 ms`)** · **ColPali `21.3×` (`1.99 ms`, `20/20`)** | 真正经 `VectorScorer` + 批量 `BlockStorage::read_ranges` 执行查询，支持 `.jsonl`/`.fvecs` 真实向量直入 |

---

## 2. 深度语义 & 多模态 ANN 实测（内存态 vs 零 FP16 内存磁盘密文重排）

<p align="center">
  <img src="assets/ann_rabitq_recall_curve.svg" alt="RaBitQ 1-Bit/4-Bit + Vamana Recall@10 vs QPS and ColPali Compression" width="100%"/>
</p>

基于 `crystal ann bench --vecs 10000 --dims 1024 --queries 50 [--encrypted]` 对比 **精确 FP32 暴力检索 Ground Truth** 的单核实测：

| 检索模式（`10,000 × 1024d` 向量） | Recall@10 | 平均延迟 | 吞吐 (QPS) | 相对 FP32 | 内存与加密形态（vs `39.06 MB` FP32） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Exact FP32 暴力基线 | `100.0%` | `8.304 ms` | `120 QPS` | `1.0×` | `39.06 MB` 原始 FP32 |
| **1-bit RaBitQ + Vamana (`ef=48`, raw)** | `31.6%` | `0.119 ms` | **`8,377 QPS`** | `69.8×` | `1.30 MB` 量化（**`30.1×` 压缩 / `32×` 负载**） |
| **1-bit RaBitQ + Vamana (`ef=96`) + FP16×6** | `81.2%` | `0.304 ms` | `3,292 QPS` | `27.3×` | `1.30 MB` 量化 + 内存 FP16 |
| **1-bit RaBitQ + Vamana (`ef=144`) + FP16×8** | **`91.0%`** | **`0.360 ms`** | **`2,775 QPS`** | **`23.1×`** | `1.30 MB` 量化 + 内存 FP16 |
| **4-bit RaBitQ + Vamana (`ef=48`, raw)** | `73.6%` | `0.359 ms` | `2,784 QPS` | `23.1×` | `5.00 MB` 量化（**`7.8×` 压缩**） |
| **4-bit RaBitQ + Vamana (`ef=64`) + FP16×4** | **`97.0%`** | **`0.483 ms`** | **`2,070 QPS`** | **`17.2×`** | `5.00 MB` 量化 + 内存 FP16 |
| **4-bit RaBitQ + Vamana (`ef=128`) + FP16×4（内存态）** | **`100.0%`** | **`0.656 ms`** | **`1,525 QPS`** | **`12.7×`** | `5.00 MB` 量化 + 内存 FP16（零精度损失） |
| **1-bit DiskANN + 磁盘 FP16×8（0-FP16-RAM 明文）** | **`90.0%`** | **`2.616 ms`** | **`382 QPS`** | **`3.2×`** | **`1.30 MB` 量化（0 B FP16 驻留，单句柄批读）** |
| **4-bit DiskANN + 磁盘 FP16×4（0-FP16-RAM 明文）** | **`100.0%`** | **`1.928 ms`** | **`519 QPS`** | **`4.3×`** | **`5.00 MB` 量化（0 B FP16 驻留，单句柄批读）** |
| **4-bit DiskANN + `SCRYP002` 密文 FP16×4（0-FP16-RAM）** | **`100.0%`** | **`13.690 ms`** | **`73 QPS`** | 端到端加密 | **`5.00 MB` 量化（0 明文落盘，批验 `43` 块；4 KiB 块可降至 `~2 ms`）** |
| **2% 极严苛过滤 ANN (`doc_id % 50 == 0`)** | **`100.0%`** | **`0.619 ms`** | **`1,615 QPS`** | 零断图！ | 自动切换 `AdaptiveExactRabitqScan` |
| **多模态 ColPali MaxSim (`200页×64×128d`)** | **Top-1 `20/20`** | **`1.99 ms`** | `503 QPS` | — | **`0.29 MB` vs `6.25 MB`（`21.3×` 压缩）** |

> **零胶水 SPI 证明**：上述全部磁盘/密文重排路径直接运行在 `crystal-vault::spi` 的 `BlockStorage::read_ranges` + `AeadCipher::decrypt_chunk` + `EnvelopeReader` 与 `crystal-ann::spi` 的 `VectorScorer` 之上，已通过 `MemoryBlockStorage` + 自定义 `CountingScorer` 零文件系统单测验证；并与企业级 `0x80..=0xFF` 扩展 **100% 字节级互通**。

---

## 3. 零显存 4096-bit HDC 曲线（1K → 500K POPCNT & 加密随机读）

<p align="center">
  <img src="assets/wave3_hdc_comparison.svg" alt="4096-Bit Binary HDC Memory and 1K to 500K POPCNT Curves" width="100%"/>
</p>

| 向量数 (`--hdc-vecs`) | `CRYSHDC1` 占用 | 1536d FP32 占用 | 编码吞吐 | POPCNT（明文） | POPCNT（加密加载） | `O(1)` 单读（明文 / `SCRYP002`） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1K** | `0.50 MB` | `6.0 MB` | `3,995 docs/s` | `0.05 ms` (`19.34M/s`) | `0.11 ms` (`8.74M/s`) | `0.68 ms` / `2.09 ms` |
| **10K** | `5.00 MB` | `60.0 MB` | `3,953 docs/s` | `0.54 ms` (`18.61M/s`) | `0.60 ms` (`16.64M/s`) | `0.65 ms` / `1.69 ms` |
| **50K** | `24.99 MB` | `300.0 MB` | `3,860 docs/s` | `4.11 ms` (`12.16M/s`) | `5.18 ms` (`9.65M/s`) | `0.84 ms` / `1.98 ms` |
| **100K** | `49.97 MB` | `600.0 MB` | `3,899 docs/s` | `4.86 ms` (`20.58M/s`) | `4.97 ms` (`20.13M/s`) | `0.66 ms` / `1.82 ms` |
| **250K** | `124.93 MB` | `1.50 GB` | `3,744 docs/s` | `13.32 ms` (`18.76M/s`) | `15.90 ms` (`15.72M/s`) | `0.71 ms` / `1.67 ms` |
| **500K** | **`249.86 MB`** | **`3.00 GB`** | **`3,947 docs/s`** | **`24.25 ms` (`20.62M/s`)** | **`30.30 ms` (`16.50M/s`)** | **`0.83 ms` / `1.62 ms`** |

> **千万级工程建议**：50 万以内可直接全量 POPCNT（`24 ms`）；面向千万级语料时，使用两阶段策略——先由 `crystal-lsm` 788B 路由器剪枝 99%+ 分片，再对候选集执行 HDC 或 ANN 精排。

---

## 4. 内存扩张曲线与 6,239 万文档落盘拆解

<p align="center">
  <img src="assets/ram_scaling_curve.svg" alt="Memory Footprint Scaling Curve 100K to 62.39M Docs" width="100%"/>
</p>
<p align="center">
  <img src="assets/storage_tier_breakdown.svg" alt="62.39M Disk Breakdown and Honest Capability Radar" width="100%"/>
</p>

基于真实生产语料 **62,390,537 篇文档 / 19,218 不可变分片 / 2.05 亿唯一词项** 的逐层落盘遥测（冷启动 **`228 ms`**，常驻内存 **`< 200 MB`**，显存 **`0 MB`**）：

| 落盘层级 / 文件 | 实际磁盘体积 | 占比 | 物理作用与时间复杂度 |
| :--- | :---: | :---: | :--- |
| 原始明文语料（对照基准） | `70.36 GB` | — | 未压缩文本 / JSON 原文 |
| **Tier 3 冷层 (`cold_n0.crys`)** | **`47.01 GB`** | `51.3%` | 压缩原文归档（`CRYSN0S3` 64 KiB 分组块最高 `6.10×`，`O(1)` 随机读 + `SCRYP002` 加密） |
| **Tier 2 温层 (`warm.cpost`)** | **`36.21 GB`** | `39.5%` | 有序词典 + Delta-Varint 倒排；磁盘 `O(log V)` 免加载精准查词 |
| **全局 64 桶词路由 (`GLOBAL_TERM_ROUTER.cidx`)** | **`6.48 GB`** | `7.1%` | 2.05 亿词项精确分片路由；**仅 788 字节常驻 RAM** |
| **128-bit 去重索引 (`DEDUP_INDEX.cidx`)** | **`0.95 GB`** | `1.0%` | 跨分片归一化内容指纹（16 字节/文档） |
| **Tier 1 热层 (`hot.cidx`) + 全局布隆** | **`0.99 GB`** | `1.1%` | 8 KiB/分片布隆过滤与 BM25 文档长度表 |
| **CrystalStore 落盘总计** | **`91.65 GB`** | `100%` | **相比原始文本约 +30% 磁盘，换取 0 MB VRAM 与 670× 低内存** |

---

## 5. 优势、局限与引擎选型决策

### 核心优势（Pros）
1. **硬件门槛降维打击**：消费级笔记本或无 GPU 低配 CPU 即可挂载数千万级文档并毫秒响应。
2. **全栈原生块级可寻址加密（`SCRYP002` + `EnvelopeReader`）**：Vault、LSM 冷分片、HDC 向量与 ANN FP16 残差共享同一套分块 AEAD 协议，支持单句柄批量 `O(1)` 随机解密。
3. **合规级 ~3 ms 密码学销毁（Crypto-Shredding）**：每租户独立 HKDF 盐值派生 DEK，销毁覆写盐值与密文并输出 SHA-256 回执，零影响其他租户或公域只读分片。
4. **真·零 FP16 内存 DiskANN + 统一 4 路 RRF**：内存只留紧凑 RaBitQ 量化码（`30.1×` / `7.8×` 压缩），精排按需从磁盘/密文批量拉取 FP16，并与 Vault / LSM / HDC 统一融合。
5. **0 外部依赖供应链安全**：`Cargo.lock` 中 0 条外部 `source`，单可执行文件仅 `1.31 MB`，长期冷归档 10 年后仅凭 `SPEC.md` 即可无损还原。

### 坦诚的局限与边界（Cons & Trade-offs）

| 局限维度 | 具体表现与技术根因 | 缓解策略 / 替代选型 |
| :--- | :--- | :--- |
| **1. 高频随机单行 OLTP 写** | `crystal-lsm` 与 `CRYSVEC2` 偏向批量不可变构建；`crystal-vault` 写入会原子重加密整个命名空间文件 | 私有高频点改按租户拆命名空间，或直接选用 PostgreSQL / SQLite |
| **2. 外部模型依赖与纯标量构图耗时** | 不捆绑神经网络权重（需外部模型产出 `.jsonl`/`.fvecs` 向量）；单核纯 Rust 标量构建 `10K × 1024d` 4-bit Vamana 图耗时约 `35.8s`（1-bit 约 `5.1s`） | 需 0 模型/0 显存开箱即用请使用 `crystal-lsm` + `crystal-hdc`；超亿级实时构图通过 `VectorScorer` SPI 挂载 AVX-512 / CUDA |
| **3. 磁盘空间冗余 (+30%)** | 温层倒排与 788B 全局路由器约占总落盘的 48%，以廉价 NVMe 换取 670× 低内存 | 若极度缺磁盘且不需全文索引，仅用 `SCRYP002` + `CRYSN0S3` 冷归档 |
| **4. 纯 Rust 标量密码学天花板与审计状态** | 单核纯标量 XChaCha20 约 `261 MB/s`；虽已通过全部官方 RFC 5869/8439/IRTF 向量但尚未做第三方独立安全审计 | 强监管场景请审阅 700 行 `crypto.rs` 或通过 `AeadCipher` / `KeyProvider` SPI 接入硬件加速与外部 KMS |
| **5. 非内置 Multi-Raft 分布式集群** | 开源核心定位为单机/边缘嵌入式数据库，不内置 Multi-Raft 共识与分布式 SQL JOIN | 企业多机集群可单向依赖开源核心并通过 4 个 SPI Trait 扩展，或选用 Elasticsearch / Milvus / CockroachDB |

### 一张决策表
- **选 CrystalStore (`v0.4.0`)**：本地 AI Agent 长期记忆 / 离线代码与文档知识库 / 笔记本或无 GPU 服务器挂载千万级语料 / 30× 压缩零 FP16 内存深度语义 & ColPali 多模态检索 / 政企私有加密知识库与合规秒销毁 / 零依赖可审计嵌入式存储。
- **选 Qdrant / Milvus / LanceDB**：多机分布式在线向量写入集群、托管云服务或大规模 GPU 实时重索引。
- **选 Elasticsearch / OpenSearch**：分布式实时日志分析、复杂聚合管道与多副本在线容灾。
- **选 SQLite / PostgreSQL**：标准 ACID 事务、复杂多表 JOIN 关系模型与高频随机单行更新。

---

Copyright © 2026 **东营昕睿信息科技有限公司（Xinrui InfoTech Co., Ltd.）**

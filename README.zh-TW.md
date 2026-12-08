<div align="center">

<a href="https://github.com/xinruixinxi/crystal-store">
  <img src="docs/assets/hero-banner.svg" alt="CrystalStore — 零依賴、0 MB VRAM 統一加密 AI 知識資料庫" width="100%"/>
</a>

<br/>

[简体中文](README.md) · [English](README.en.md) · **繁體中文** · [日本語](README.ja.md) · [한국어](README.ko.md)

<br/>

[![CI](https://github.com/xinruixinxi/crystal-store/actions/workflows/ci.yml/badge.svg)](https://github.com/xinruixinxi/crystal-store/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/crystal-store?color=3776ab&label=PyPI)](https://pypi.org/project/crystal-store/)
[![Release](https://img.shields.io/github/v/release/xinruixinxi/crystal-store?color=2688FF&label=Release)](https://github.com/xinruixinxi/crystal-store/releases/latest)
[![Zero Dependencies](https://img.shields.io/badge/External%20Crates-0-10b981?style=flat)](Cargo.lock)
[![VRAM](https://img.shields.io/badge/VRAM-0%20MB-f4622b?style=flat)](#實測性能與視覺化曲線)
[![Binary Size](https://img.shields.io/badge/Wheel%20%2F%20CLI-473%20KiB%20%2F%201.31%20MB-6366f1?style=flat)](#30-秒極速上手)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat)](LICENSE-MIT)

</div>

---

## 什麼是 CrystalStore？

**CrystalStore（晶體儲存引擎 `v0.5.0`）** 由 **東營昕睿資訊科技有限公司（Xinrui InfoTech Co., Ltd.）** 開源，以 **0 第三方依賴、僅 `473 KiB` Python Wheel / `1.31 MB` 純 Rust 單檔引擎** 提供高度內聚的一體化加密 AI 知識資料庫：

- 🏗️ **`crystal-db`（統一資料庫門面 — 推薦入口）**：單一目錄統一託管 **私有加密 Vault + 3 層 LSM + 0-VRAM HDC + 零 FP16 記憶體磁碟密文重排 ANN**，原生支援 **4 路確定性 RRF 融合**、跨通道墓碑覆蓋、真實 `.jsonl`/`.fvecs` 外部向量直入與一鍵 `verify_all()` 全棧校驗。
- 🔐 **`crystal-vault`（全棧統一基石 + 私有加密 CRUD）**：純 Rust RFC 驗證的 **XChaCha20-Poly1305 + HKDF-SHA256 + `SCRYP002` + 共享 CRC32C**，並將 **`BlockStorage`（含單句柄批次 `read_ranges`）、`AeadCipher`、`KeyProvider`、`EnvelopeReader`、`MemoryBlockStorage`** 下沉為全棧唯一底座，同時提供完整 CRUD、`a/b/c` 分類樹與 **~3 ms 密碼學銷毀**。
- 🧊 **`crystal-lsm`（海量三層不可變 LSM）**：`6.10×` 64 KiB 冷壓縮 + 透明 `SCRYP002` 加密冷層 + **788 位元組記憶體 64 桶全域路由**，達成 **6,239 萬文件、`228 ms` 冷啟動、0 MB VRAM** 與 **老分片 0 位元組觸碰無損合併**。
- ⚡ **`crystal-hdc`（零顯存 4096-bit 超維語意層）**：0 模型權重、0 VRAM，每文件 **`512 B`（12× 省記憶體）**，單核硬體 POPCNT 掃描峰值 **`20.62M vec/s`**，支援加密向量 `O(1)` 隨機讀（`1.62 ms`）。
- 🧠 **`crystal-ann`（獨立解耦深度 & 多模態 ANN）**：純 Rust 0 依賴 **RaBitQ 1-bit（`30.1×`）/ 4-bit（`7.8×`）+ FWHT + Small-World Filtered Vamana + 2% 過濾零斷圖 + ColPali MaxSim（`21.3×`）**；預設 **Zero-FP16-RAM** 模式啟動，透過 `VectorScorer` 與 `EnvelopeReader::read_ranges` 執行批次磁碟/密文重排。

> [!IMPORTANT]
> 本倉庫**僅開源**引擎原始碼、二進位規範、SPI 契約與 CLI 工具，**不包含**任何第三方語料、神經模型權重或私有資料。

---

## 30 秒極速上手

```bash
# Python 零依賴一鍵安裝（~473 KiB Wheel，支援 Python 3.8–3.14 & 零拷貝 NumPy）
pip install crystal-store
```

```bash
git clone https://github.com/xinruixinxi/crystal-store.git
cd crystal-store

# 1) 一站式體驗統一 CrystalDb（LSM + HDC + 密文重排 ANN + 一鍵全棧驗證）
cargo run --release --bin crystal -- db ingest --dir ./my_db --src ./crates --key-file ./master.key
cargo run --release --bin crystal -- db search --dir ./my_db --q "XChaCha20 RaBitQ" --key-file ./master.key
cargo run --release --bin crystal -- db verify --dir ./my_db --key-file ./master.key

# 2) 10K × 1024d RaBitQ + 零 FP16 記憶體磁碟重排 + ColPali MaxSim 實測
cargo run --release --bin crystal -- ann bench --vecs 10000 --dims 1024 --queries 50 --encrypted

# 3) 執行零檔案系統 SPI 與統一 4 路 RRF 範例
cargo run --release --example v04_unified_crystal_db_demo
```

> Windows 使用者亦可自 [Releases](https://github.com/xinruixinxi/crystal-store/releases/latest) 直接下載 **`1.31 MB`** 預編譯單檔 `crystal-v0.5.0-x86_64-pc-windows-msvc.exe` 免裝 Rust 體驗。完整指令與深度評測請見 [docs/QUICKSTART.md](docs/QUICKSTART.md)、[docs/COMPARISON.md](docs/COMPARISON.md) 與 [SPEC.md](SPEC.md)。

---

## 實測性能與視覺化曲線

| 模組 | 實測關鍵吞吐與響應（單核 CPU · 0 MB VRAM） |
| :--- | :--- |
| **統一門面 (`crystal-db`)** | **`1.31 MB` 單檔 · 0 外部依賴 · 4 路 RRF（Vault + LSM + HDC + DiskANN）· 一鍵 `verify_all()`** |
| **加密基石 (`crystal-vault`)** | XChaCha20 **`261.5 MB/s`** · 批次 `read_ranges` + `EnvelopeReader` · 銷毀 **`2.80 ms`** |
| **三層分片 (`crystal-lsm`)** | 寫入 **`79.5K/s`（加密 `72.1K/s`）** · 冷壓縮 **`6.10×`** · **6,239 萬文件 `228 ms` 冷啟動（`< 200 MB RAM`）** |
| **超維語意 (`crystal-hdc`)** | **`512 B/doc`（省 12×）** · POPCNT 掃 50 萬條 **`24.25 ms`（`20.62M vec/s`）** · 加密單讀 **`1.62 ms`** |
| **深度 & 多模態 (`crystal-ann`)** | **記憶體態 4-bit：`100.0%` @ `0.656 ms`（`1,525 QPS`）** · **零 FP16 記憶體磁碟重排：`100.0%` @ `1.928 ms`（明文）/ `13.69 ms`（`SCRYP002` 密文）** · **1-bit 磁碟重排 `2.616 ms`（`1.30 MB` RAM，`30.1×`）** · **2% 過濾 `100.0%`（`0.619 ms`）** · **ColPali `21.3×`（`1.99 ms` · `20/20`）** |

<p align="center">
  <img src="docs/assets/ann_rabitq_recall_curve.svg" alt="RaBitQ 1-Bit/4-Bit + Vamana Recall@10 vs QPS and ColPali Compression" width="100%"/>
</p>
<p align="center">
  <img src="docs/assets/ram_scaling_curve.svg" alt="Memory Scaling Curve" width="100%"/>
</p>
<p align="center">
  <img src="docs/assets/storage_tier_breakdown.svg" alt="On-Disk Breakdown and Honest Capability Radar" width="100%"/>
</p>

---

## 與主流方案對比及演進路線

| 維度 | **CrystalStore (`v0.5.0`)** | Qdrant / Milvus | Elasticsearch | LanceDB | SQLite (`FTS5`+`vec`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VRAM / 6,200 萬文件 RAM** | **0 MB / `< 200 MB`** | 高 / ~128–256 GB | 0 MB / ~64–128 GB | 可選 / ~15–20 GB | 0 MB / 單寫鎖 |
| **1024d 向量記憶體（100 萬）** | **1b `130 MB` (`30.1×`) / 4b `500 MB` (`7.8×`) · 0 B FP16** | ~6–8 GB | ~4–5 GB | ~1–2 GB | ~4 GB |
| **深度語意 & ColPali 多模態** | **4b `100.0%`（磁碟重排 `1.93 ms`）· 2% 過濾 `100%` · ColPali `21.3×`** | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| **塊級加密 + 1 秒銷毀** | **原生 `SCRYP002` (`261 MB/s`) + `2.8 ms` 銷毀** | 外部 | 商業版 | 外部 | SQLCipher |
| **外部依賴 / 單檔體積** | **0 crate · `473 KiB` Wheel / `1.31 MB` CLI** | 數百依賴 | JVM >500 MB | 數百依賴 | C + 擴充 |

- **坦誠邊界**：開源核心聚焦單機/邊緣嵌入式儲存，不內建 Raft 多副本共識與高頻隨機單行 OLTP；不捆綁神經模型權重（透過 `.jsonl`/`.fvecs` 接入外部嵌入）；密碼學原語尚未經第三方獨立稽核（見 [SECURITY.md](SECURITY.md)）。
- **路線圖**：`v0.4.0`（初始開源版本：統一 `crystal-db` + 底座 SPI + 3 層 LSM + 0-VRAM HDC + 零 FP16 記憶體磁碟密文重排 ANN）✅ → **`v0.5.0`（零依賴 Python SDK：`pip install crystal-store` · `~473 KiB` 跨平台 Wheel）✅** → `v0.6.0`（多核並行 Vamana 構圖 / TypeScript WASM / 本地 MCP）。

---

## 打賞贊助與技術合作

> 如果 **CrystalStore** 對你的專案或研究有幫助，歡迎打賞支持我們升級研發硬體，持續探索更前沿的零顯存 AI 儲存與計算技術並回饋開源社群！

<div align="center">

| 微信支付贊賞 | 支付寶贊賞 |
| :---: | :---: |
| <img src="docs/assets/sponsor-wechat.jpg" alt="微信支付打賞二維碼" width="220"/> | <img src="docs/assets/sponsor-alipay.jpg" alt="支付寶打賞二維碼" width="220"/> |

**📧 技術交流與安全聯繫**：[xinrui@88.com](mailto:xinrui@88.com) &nbsp;&nbsp;|&nbsp;&nbsp; **💬 技術 / 商業合作微信**：`xinruiwulian`

</div>

---

## 開源協議與版權

採用 **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** 雙重開源協議。

Copyright © 2026 **東營昕睿資訊科技有限公司（Xinrui InfoTech Co., Ltd.）**. All rights reserved.

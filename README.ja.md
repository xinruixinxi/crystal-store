<div align="center">

<a href="https://github.com/xinruixinxi/crystal-store">
  <img src="docs/assets/hero-banner.svg" alt="CrystalStore — 外部依存ゼロ・0 MB VRAM 統合暗号化 AI ナレッジ DB" width="100%"/>
</a>

<br/>

[简体中文](README.md) · [English](README.en.md) · [繁體中文](README.zh-TW.md) · **日本語** · [한국어](README.ko.md)

<br/>

[![CI](https://github.com/xinruixinxi/crystal-store/actions/workflows/ci.yml/badge.svg)](https://github.com/xinruixinxi/crystal-store/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/crystal-store?color=3776ab&label=PyPI)](https://pypi.org/project/crystal-store/)
[![Release](https://img.shields.io/github/v/release/xinruixinxi/crystal-store?color=2688FF&label=Release)](https://github.com/xinruixinxi/crystal-store/releases/latest)
[![Zero Dependencies](https://img.shields.io/badge/External%20Crates-0-10b981?style=flat)](Cargo.lock)
[![VRAM](https://img.shields.io/badge/VRAM-0%20MB-f4622b?style=flat)](#実測ベンチマークとカーブ)
[![Binary Size](https://img.shields.io/badge/Wheel%20%2F%20CLI-473%20KiB%20%2F%201.31%20MB-6366f1?style=flat)](#30秒クイックスタート)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat)](LICENSE-MIT)

</div>

---

## CrystalStore とは？

**CrystalStore (`v0.5.0`)**（**Xinrui InfoTech Co., Ltd. / 东营昕睿信息科技有限公司** によるオープンソース）は、**外部クレート依存ゼロ・わずか `473 KiB` Python Wheel / `1.31 MB` 純 Rust 単一バイナリ** に統合された次世代暗号化 AI ナレッジ DB です：

- 🏗️ **`crystal-db`（統合 DB ファサード — 推奨エントリ）**：単一ディレクトリで **プライベート暗号化 Vault + 3 層 LSM + 0-VRAM HDC + Zero-FP16-RAM ディスク暗号化再ランキング ANN** を統合管理。**4 系統 RRF 融合**、全チャネル横断 Tombstone 上書き、実データ `.jsonl`/`.fvecs` 読込、一括 `verify_all()` を提供。
- 🔐 **`crystal-vault`（共通暗号基盤・SPI・暗号化 CRUD）**：RFC 検証済み **XChaCha20-Poly1305 + HKDF-SHA256 + `SCRYP002` + 共通 CRC32C** に加え、全クレートが直接利用する **`BlockStorage`（バッチ `read_ranges` 対応）・`AeadCipher`・`KeyProvider`・`EnvelopeReader`・`MemoryBlockStorage`** を基盤化（~3 ms 暗号学的消去対応）。
- 🧊 **`crystal-lsm`（3 層不変 LSM シャード）**：`6.10×` 64 KiB 冷圧縮 + `EnvelopeReader` 経由の `SCRYP002` 暗号化 + **788 バイト RAM 64 バケット・ルーター** により **6,239 万件・`228 ms` コールド起動・0 MB VRAM** と無損失マージを実現。
- ⚡ **`crystal-hdc`（0-VRAM 4096-Bit バイナリ HDC）**：モデル重みゼロ・`512 B/件`（FP32 比 1/12）、単一コア POPCNT 最大 **`20.62M vec/s`**、`O(1)` 暗号読込 **`1.62 ms`**。
- 🧠 **`crystal-ann`（独立デカップル深層＆マルチモーダル ANN）**：純 Rust 0 依存 **RaBitQ 1-bit（`30.1×`）/ 4-bit（`7.8×`）+ FWHT + Small-World Filtered Vamana + 2% 厳格フィルタ（分断ゼロ）+ ColPali MaxSim（`21.3×`）**。標準で **Zero-FP16-RAM** 起動し、`VectorScorer` と `EnvelopeReader::read_ranges` でオンデマンド暗号化ディスク再ランキングを実行。

---

## 30秒クイックスタート

```bash
# Python ゼロ依存インストール（~473 KiB Wheel・Python 3.8–3.14 & ゼロコピー NumPy 対応）
pip install crystal-store
```

```bash
git clone https://github.com/xinruixinxi/crystal-store.git
cd crystal-store

# 1) 統合 CrystalDb（インジェスト -> LSM+HDC -> 4 系統検索 -> 全 4 エンジン一括検証）
cargo run --release --bin crystal -- db ingest --dir ./my_db --src ./crates --key-file ./master.key
cargo run --release --bin crystal -- db search --dir ./my_db --q "XChaCha20 RaBitQ" --key-file ./master.key
cargo run --release --bin crystal -- db verify --dir ./my_db --key-file ./master.key

# 2) 10K × 1024d RaBitQ + Zero-FP16-RAM ディスク再ランキング + ColPali MaxSim 実測
cargo run --release --bin crystal -- ann bench --vecs 10000 --dims 1024 --queries 50 --encrypted

# 3) ゼロ FS SPI & 統合 4 系統 RRF デモ
cargo run --release --example v04_unified_crystal_db_demo
```

> Windows 環境では [Releases](https://github.com/xinruixinxi/crystal-store/releases/latest) から **`1.31 MB`** 単一バイナリ `crystal-v0.5.0-x86_64-pc-windows-msvc.exe` を直接ダウンロードして実行できます。詳細は [SPEC.md](SPEC.md) および [docs/COMPARISON.en.md](docs/COMPARISON.en.md) をご覧ください。

---

## 実測ベンチマークとカーブ

| モジュール | 実測スループット＆レイテンシ（単一コア · 0 MB VRAM） |
| :--- | :--- |
| **統合 (`crystal-db`)** | **外部依存 0 · `1.31 MB` 単一バイナリ · 4 系統 RRF · 一括 `verify_all()`** |
| **基盤 (`crystal-vault`)** | XChaCha20 **`261.5 MB/s`** · バッチ `read_ranges` + `EnvelopeReader` · 暗号消去 **`2.80 ms`** |
| **LSM (`crystal-lsm`)** | 書込 **`79.5K/s`（暗号 `72.1K/s`）** · 冷圧縮 **`6.10×`** · **6,239 万件 `228 ms` 起動（`< 200 MB RAM`）** |
| **HDC (`crystal-hdc`)** | **`512 B/件`（1/12）** · 50 万件 POPCNT **`24.25 ms`（`20.62M vec/s`）** · 暗号読込 **`1.62 ms`** |
| **ANN (`crystal-ann`)** | **メモリ 4-bit：`100.0%` @ `0.656 ms`（`1,525 QPS`）** · **Zero-FP16-RAM ディスク再ランキング：`100.0%` @ `1.928 ms`（平文）/ `13.69 ms`（`SCRYP002` 暗号化）** · **1-bit ディスク `2.616 ms`（`1.30 MB` RAM、`30.1×`）** · **2% フィルタ `100.0%`（`0.619 ms`）** · **ColPali `21.3×`（`1.99 ms` · `20/20`）** |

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

## 主流エンジンとの比較・制約とロードマップ

| 項目 | **CrystalStore (`v0.5.0`)** | Qdrant / Milvus | Elasticsearch | LanceDB | SQLite (`FTS5`+`vec`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VRAM / 6,200 万件 RAM** | **0 MB / `< 200 MB`** | 高 / ~128–256 GB | 0 MB / ~64–128 GB | 任意 / ~15–20 GB | 0 MB / 単一ロック |
| **1024d ベクトル RAM（100 万）** | **1b `130 MB` (`30.1×`) / 4b `500 MB` (`7.8×`) · FP16 0 B** | ~6–8 GB | ~4–5 GB | ~1–2 GB | ~4 GB |
| **深層＆ColPali ANN** | **4b `100.0%`（ディスク `1.93 ms`）· 2% フィルタ `100%` · ColPali `21.3×`** | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| **ランダム暗号化 + 1 秒消去** | **ネイティブ `SCRYP002` (`261 MB/s`) + `2.8 ms` 消去** | 外部 | 商用版 | 外部 | SQLCipher |
| **外部クレート / バイナリ** | **0 クレート · `473 KiB` Wheel / `1.31 MB` CLI** | 数百依存 | JVM >500 MB | 数百依存 | C + 拡張 |

- **明示的な制約**：ローカル／エッジ組み込みエンジンとして設計されており、Multi-Raft 分散合意や高 QPS 単一行 OLTP は内蔵しません。ニューラルモデル重みは非同梱（`.jsonl`/`.fvecs` 経由で外部埋め込みを投入）。暗号プリミティブの第三者独立監査は未実施です（[SECURITY.md](SECURITY.md)）。
- **ロードマップ**：`v0.4.0`（初期公開リリース：統合 `crystal-db` + 共通基盤 SPI + 3 層 LSM + 0-VRAM HDC + Zero-FP16-RAM ディスク暗号化再ランキング ANN）✅ → **`v0.5.0`（ゼロ依存 Python SDK：`pip install crystal-store` · `~473 KiB` Wheel）✅** → `v0.6.0`（並列 Vamana グラフ構築・TypeScript WASM・ローカル MCP）。

---

## スポンサー・お問い合わせ

> 開発ハードウェアのアップグレードと、0-VRAM AI ストレージおよび最先端技術のオープンソース研究開発へのご支援に心より感謝いたします！

<div align="center">

| WeChat Pay（微信支付） | Alipay（支付宝） |
| :---: | :---: |
| <img src="docs/assets/sponsor-wechat.jpg" alt="WeChat Pay QR" width="220"/> | <img src="docs/assets/sponsor-alipay.jpg" alt="Alipay QR" width="220"/> |

**📧 技術に関するお問い合わせ**：[xinrui@88.com](mailto:xinrui@88.com) &nbsp;&nbsp;|&nbsp;&nbsp; **💬 技術・ビジネス提携 WeChat**：`xinruiwulian`

</div>

---

## ライセンス・著作権

**[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** デュアルライセンス。

Copyright © 2026 **Xinrui InfoTech Co., Ltd. (东营昕睿信息科技有限公司)**. All rights reserved.

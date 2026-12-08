<div align="center">

<a href="https://github.com/xinruixinxi/crystal-store">
  <img src="docs/assets/hero-banner.svg" alt="CrystalStore — 무의존성 · 0 MB VRAM 통합 암호화 AI 지식 DB" width="100%"/>
</a>

<br/>

[简体中文](README.md) · [English](README.en.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md) · **한국어**

<br/>

[![CI](https://github.com/xinruixinxi/crystal-store/actions/workflows/ci.yml/badge.svg)](https://github.com/xinruixinxi/crystal-store/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/crystal-store?color=3776ab&label=PyPI)](https://pypi.org/project/crystal-store/)
[![Release](https://img.shields.io/github/v/release/xinruixinxi/crystal-store?color=2688FF&label=Release)](https://github.com/xinruixinxi/crystal-store/releases/latest)
[![Zero Dependencies](https://img.shields.io/badge/External%20Crates-0-10b981?style=flat)](Cargo.lock)
[![VRAM](https://img.shields.io/badge/VRAM-0%20MB-f4622b?style=flat)](#실측-벤치마크-및-커브)
[![Binary Size](https://img.shields.io/badge/Wheel%20%2F%20CLI-473%20KiB%20%2F%201.31%20MB-6366f1?style=flat)](#30초-빠른-시작)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat)](LICENSE-MIT)

</div>

---

## CrystalStore 란?

**CrystalStore (`v0.5.0`)**(**Xinrui InfoTech Co., Ltd. / 东营昕睿信息科技有限公司** 오픈소스)는 **외부 크레이트 의존성 0개 · 단 `473 KiB` Python Wheel / `1.31 MB` 순수 Rust 단일 바이너리**에 통합된 차세대 암호화 AI 지식 DB입니다:

- 🏗️ **`crystal-db` (통합 DB 파사드 — 권장 진입점)**: 단일 디렉터리에서 **프라이빗 암호화 Vault + 3계층 LSM + 0-VRAM HDC + Zero-FP16-RAM 디스크 암호화 재순위화 ANN**을 통합 관리하며 **4중 RRF 융합**, 전 채널 Tombstone 덮어쓰기, 실데이터 `.jsonl`/`.fvecs` 임베딩 적재 및 일괄 `verify_all()`을 제공합니다.
- 🔐 **`crystal-vault` (공통 암호 기반 · SPI · 암호화 CRUD)**: RFC 검증 **XChaCha20-Poly1305 + HKDF-SHA256 + `SCRYP002` + 공유 CRC32C**와 함께 모든 크레이트가 직접 사용하는 **`BlockStorage` (배치 `read_ranges`), `AeadCipher`, `KeyProvider`, `EnvelopeReader`, `MemoryBlockStorage`**를 하부 기반으로 통합 (~3 ms 암호학적 파기 지원).
- 🧊 **`crystal-lsm` (3계층 불변 LSM 샤드)**: `6.10×` 64 KiB 콜드 압축 + `EnvelopeReader` 기반 `SCRYP002` 암호화 + **788 바이트 RAM 64버킷 전역 라우터**로 **6,239만 문서 · `228 ms` 부팅 · 0 MB VRAM** 및 무손실 병합 달성.
- ⚡ **`crystal-hdc` (0-VRAM 4096-Bit 바이너리 HDC)**: 모델 가중치 0 · `512 B/문서` (FP32 대비 1/12), 단일 코어 POPCNT 최대 **`20.62M vec/s`**, 암호화 `O(1)` 읽기 **`1.62 ms`**.
- 🧠 **`crystal-ann` (독립 분리 심층 & 멀티모달 ANN)**: 순수 Rust 무의존성 **RaBitQ 1-bit (`30.1×`) / 4-bit (`7.8×`) + FWHT + Small-World Filtered Vamana + 2% 엄격 필터(단절 0%) + ColPali MaxSim (`21.3×`)**. 기본 **Zero-FP16-RAM** 모드로 기동하며 `VectorScorer`와 `EnvelopeReader::read_ranges`를 통해 온디맨드 암호화 디스크 재순위화를 수행합니다.

---

## 30초 빠른 시작

```bash
# Python 무의존성 원클릭 설치 (~473 KiB Wheel · Python 3.8–3.14 & 제로카피 NumPy 지원)
pip install crystal-store
```

```bash
git clone https://github.com/xinruixinxi/crystal-store.git
cd crystal-store

# 1) 통합 CrystalDb (적재 -> LSM+HDC -> 4중 검색 -> 4개 엔진 일괄 검증)
cargo run --release --bin crystal -- db ingest --dir ./my_db --src ./crates --key-file ./master.key
cargo run --release --bin crystal -- db search --dir ./my_db --q "XChaCha20 RaBitQ" --key-file ./master.key
cargo run --release --bin crystal -- db verify --dir ./my_db --key-file ./master.key

# 2) 10K × 1024d RaBitQ + Zero-FP16-RAM 디스크 재순위화 + ColPali MaxSim 실측
cargo run --release --bin crystal -- ann bench --vecs 10000 --dims 1024 --queries 50 --encrypted

# 3) 제로 FS SPI 및 통합 4중 RRF 데모
cargo run --release --example v04_unified_crystal_db_demo
```

> Windows 사용자는 [Releases](https://github.com/xinruixinxi/crystal-store/releases/latest)에서 **`1.31 MB`** 단일 실행 파일 `crystal-v0.5.0-x86_64-pc-windows-msvc.exe`를 내려받아 바로 실행할 수 있습니다. 상세 내용은 [SPEC.md](SPEC.md) 및 [docs/COMPARISON.en.md](docs/COMPARISON.en.md) 참고.

---

## 실측 벤치마크 및 커브

| 모듈 | 실측 처리량 및 응답 지연 (단일 코어 · 0 MB VRAM) |
| :--- | :--- |
| **통합 (`crystal-db`)** | **외부 의존성 0 · `1.31 MB` 단일 바이너리 · 4중 RRF · 일괄 `verify_all()`** |
| **기반 (`crystal-vault`)** | XChaCha20 **`261.5 MB/s`** · 배치 `read_ranges` + `EnvelopeReader` · 파기 **`2.80 ms`** |
| **LSM (`crystal-lsm`)** | 적재 **`79.5K/s` (암호화 `72.1K/s`)** · 냉압축 **`6.10×`** · **6,239만 문서 `228 ms` 부팅 (`< 200 MB RAM`)** |
| **HDC (`crystal-hdc`)** | **`512 B/문서` (1/12)** · 50만 건 POPCNT **`24.25 ms` (`20.62M vec/s`)** · 암호화 읽기 **`1.62 ms`** |
| **ANN (`crystal-ann`)** | **인메모리 4-bit: `100.0%` @ `0.656 ms` (`1,525 QPS`)** · **Zero-FP16-RAM 디스크 재순위화: `100.0%` @ `1.928 ms` (평문) / `13.69 ms` (`SCRYP002` 암호화)** · **1-bit 디스크 `2.616 ms` (`1.30 MB` RAM, `30.1×`)** · **2% 필터 `100.0%` (`0.619 ms`)** · **ColPali `21.3×` (`1.99 ms` · `20/20`)** |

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

## 주류 엔진 비교 · 제약 및 로드맵

| 비교 항목 | **CrystalStore (`v0.5.0`)** | Qdrant / Milvus | Elasticsearch | LanceDB | SQLite (`FTS5`+`vec`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VRAM / 6,200만 문서 RAM** | **0 MB / `< 200 MB`** | 높음 / ~128–256 GB | 0 MB / ~64–128 GB | 선택 / ~15–20 GB | 0 MB / 단일 잠금 |
| **1024d 벡터 RAM (100만)** | **1b `130 MB` (`30.1×`) / 4b `500 MB` (`7.8×`) · FP16 0 B** | ~6–8 GB | ~4–5 GB | ~1–2 GB | ~4 GB |
| **심층 & ColPali ANN** | **4b `100.0%` (디스크 `1.93 ms`) · 2% 필터 `100%` · ColPali `21.3×`** | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| **랜덤 암호화 + 1초 파기** | **네이티브 `SCRYP002` (`261 MB/s`) + `2.8 ms` 파기** | 외부 | 상용판 | 외부 | SQLCipher |
| **외부 크레이트 / 바이너리** | **0개 · `473 KiB` Wheel / `1.31 MB` CLI** | 수백 개 | JVM >500 MB | 수백 개 | C + 확장 |

- **명시적 제약**: 로컬/엣지 임베디드 엔진으로 설계되어 Multi-Raft 분산 합의나 초당 만 건 단행 OLTP는 내장하지 않습니다. 신경망 가중치는 미포함(`.jsonl`/`.fvecs` 외부 임베딩 연동). 암호 프리미티브의 제3자 독립 보안 감사는 미완료입니다([SECURITY.md](SECURITY.md)).
- **로드맵**: `v0.4.0` (최초 공개 릴리스: 통합 `crystal-db` + 공통 기반 SPI + 3계층 LSM + 0-VRAM HDC + Zero-FP16-RAM 디스크 암호화 재순위화 ANN) ✅ → **`v0.5.0` (무의존성 Python SDK: `pip install crystal-store` · `~473 KiB` Wheel) ✅** → `v0.6.0` (병렬 Vamana 그래프 구축 · TypeScript WASM · 로컬 MCP).

---

## 후원 및 기술 제휴

> 연구 하드웨어 업그레이드와 최첨단 0-VRAM AI 스토리지 기술의 오픈소스 연구개발에 후원해 주셔서 진심으로 감사합니다!

<div align="center">

| WeChat Pay (위챗페이) | Alipay (알리페이) |
| :---: | :---: |
| <img src="docs/assets/sponsor-wechat.jpg" alt="WeChat Pay QR" width="220"/> | <img src="docs/assets/sponsor-alipay.jpg" alt="Alipay QR" width="220"/> |

**📧 기술 문의 및 보안 제보**: [xinrui@88.com](mailto:xinrui@88.com) &nbsp;&nbsp;|&nbsp;&nbsp; **💬 기술 / 비즈니스 제휴 WeChat**: `xinruiwulian`

</div>

---

## 라이선스 및 저작권

**[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** 듀얼 라이선스.

Copyright © 2026 **Xinrui InfoTech Co., Ltd. (东营昕睿信息科技有限公司)**. All rights reserved.

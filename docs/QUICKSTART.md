# CrystalStore 实战手册（Quickstart & Cookbook · `v0.5.0`）

[← 返回首页 README](../README.md) · [Python SDK 说明](../bindings/python/README.md) · [深度性能对比](COMPARISON.md) · [二进制规范](../SPEC.md) · [安全架构](../SECURITY.md)

本手册按“Python 一键安装 → 统一 CLI 一站式入口 → 底层独立模块”的顺序提供可直接复制执行的命令与接入示例。

---

## 1. 安装方式（Python SDK / 预编译单文件 / 源码构建）

### 方式 A：Python 一键安装（推荐，`0` Python 依赖 · `~473 KiB` Wheel）

```bash
pip install crystal-store
```

```python
from crystal_store import CrystalDb, CrystalAnn, MultiVecIndex, CrystalVault

# 1. 统一 CrystalDb（4 路 RRF + SCRYP002 加密 + 墓碑屏蔽）
with CrystalDb.open("./my_db", namespace="prod", key_file="./master.key") as db:
    db.ingest_docs([
        {"category": "infra/rpc", "title": "旧版超时", "body": "网关默认 30 秒超时。"},
        {"category": "ai/ann", "title": "零 FP16 内存 ANN", "body": "RaBitQ + 磁盘密文精排。"},
    ])
    db.rebuild_hdc()
    db.attach_embeddings_file("./embeddings.jsonl", bits=4)  # 也支持 db.attach_embeddings([(id, vec), ...])
    db.upsert_private(category="infra/rpc", title="2026 超时规范", body="5 秒熔断。", override_key="doc:1")
    print(db.query(text="RaBitQ 密文精排", top_k=5))
    print(db.verify_all())

# 2. 独立 Zero-FP16-RAM 加密 CrystalAnn & 多模态 ColPali MaxSim
with CrystalAnn.open("./vecs.cvec.scryp", key_file="./master.key", ram_only=True) as ann:
    print(ann.search(query_vec, top_k=10))
```

### 方式 B：直接下载预编译单文件（Windows · `1.31 MB`）
前往 [GitHub Releases](https://github.com/xinruixinxi/crystal-store/releases/latest) 下载 `crystal-v0.5.0-x86_64-pc-windows-msvc.exe`（可重命名为 `crystal.exe` 放入任意目录直接运行）。

### 方式 C：从源码构建（Linux / macOS / Windows，离线可编）
```bash
git clone https://github.com/xinruixinxi/crystal-store.git
cd crystal-store
cargo build --release --bin crystal
# 产物位置：./target/release/crystal（Windows 为 .\target\release\crystal.exe）
```

---

## 2. 推荐入口：统一数据库工作流（`crystal db`）

`crystal-db` 用**单个目录**统一管理 **私有加密 Vault + 3 层 LSM + 0-VRAM 4096-bit HDC + 零 FP16 内存磁盘密文重排 ANN**，支持 4 路确定性 RRF 融合、跨通道墓碑屏蔽与一键全栈校验：

```bash
# 1. 导入任意本地源码/文档目录，自动生成 LSM 分片 + 788B 全局路由 + 4096-bit HDC
#    （传入 --key-file 自动创建 32 字节主密钥，并全程启用 SCRYP002 加密！）
crystal db ingest --dir ./my_db --src ./crates --tag rust_src --key-file ./master.key

# 2. 写入私有加密记录（自动置顶；--override "doc:1" 可跨 BM25 + HDC + ANN 三路屏蔽过时的 doc #1）
crystal db add --dir ./my_db \
  --cat "security/policy" \
  --title "生产密钥轮换规范" \
  --body "每 90 天通过外部 KMS/HSM 轮换主密钥并留存审计回执。" \
  --tags "security,kms,policy" \
  --override "doc:1" \
  --key-file ./master.key

# 3. 挂载外部模型（BGE-M3 / OpenAI / Ollama / SigLIP / ColPali）生成的真实向量
#    支持标准 .jsonl（{"id":1,"vector":[...]}）或 .fvecs；默认 Zero-FP16-RAM 模式！
crystal db attach-vecs --dir ./my_db --in ./embeddings.jsonl --bits 4 --key-file ./master.key

# 4. 统一 4 路 RRF 混合检索（文本 + 可选向量 + 可选分类前缀过滤）
crystal db search --dir ./my_db --q "XChaCha20 轮换" --vec "[0.12,-0.34,...]" --top 5 --key-file ./master.key

# 5. 查看四引擎全景统计 & 一键校验全部 4 层容器的 CRC32C / SCRYP002 完整性
crystal db stats  --dir ./my_db --key-file ./master.key
crystal db verify --dir ./my_db --key-file ./master.key
```

---

## 3. 独立向量引擎：真实 `.jsonl` / `.fvecs` 与零 FP16 内存密文重排（`crystal ann`）

当你只需要独立的高压缩向量索引时，可直接操作 `CRYSVEC2`（明文 `.cvec` 或 `SCRYP002` 加密 `.cvec.scryp`）：

```bash
# 1. 构建 4-bit（7.8× 压缩，100% Recall@10）或 1-bit（30.1× 压缩）RaBitQ + Vamana 索引
crystal ann build  --in ./embeddings.jsonl --out ./vecs.cvec.scryp --bits 4 --key-file ./master.key

# 2. 零 FP16 内存检索（默认按需走单句柄批量 EnvelopeReader::read_ranges 磁盘密文重排）
crystal ann search --index ./vecs.cvec.scryp --vec "[0.12,-0.34,...]" --top 10 --ef 64 --key-file ./master.key

#    如需内存态极速重排（0.656 ms），可显式附加 --in-ram-fp16
crystal ann search --index ./vecs.cvec.scryp --vec ./query.jsonl --top 10 --in-ram-fp16 --key-file ./master.key

# 3. 完整校验 CRYSVEC2 CRC32C 与 SCRYP002 Poly1305 认证标签
crystal ann verify --index ./vecs.cvec.scryp --key-file ./master.key
```

---

## 4. 5 秒本地复现全部官方基准测试

无需任何外部数据集，两条命令即可在你的机器上复现全部吞吐、延迟、压缩率、Recall@10 与 1-bit 篡改拦截：

```bash
# 1) Vault 加密 + LSM 分片 + 788B 路由 + 4096-bit HDC 全链路压测
crystal bench --docs 20000 --encrypted
crystal bench --docs 20000 --hdc-vecs 500000 --encrypted

# 2) 10K × 1024d RaBitQ 1b/4b（内存态 + 零 FP16 内存磁盘密文重排）+ 2% 严苛过滤 + ColPali MaxSim
crystal ann bench --vecs 10000 --dims 1024 --queries 50 --encrypted
```

---

## 5. 底层独立模块命令速查

### 5.1 私有加密 CRUD 库（`crystal vault`）
```bash
crystal vault add        --dir ./vaults --ns acme --cat "code/rust/crypto" --title "SCRYP002 规范" --body "64 KiB 分块 AEAD" --tags "rust,crypto"
crystal vault list       --dir ./vaults --ns acme --cat "code/rust"
crystal vault categories --dir ./vaults --ns acme
crystal vault tags       --dir ./vaults --ns acme
crystal vault search     --dir ./vaults --ns acme --q "分块 AEAD" --top 5
crystal vault update     --dir ./vaults --ns acme --id 1 --tags "rust,crypto,audited"
crystal vault mv-cat     --dir ./vaults --ns acme --from "code/rust" --to "eng/rust"
crystal vault delete     --dir ./vaults --ns acme --id 1
crystal vault restore    --dir ./vaults --ns acme --id 1
crystal vault compact    --dir ./vaults --ns acme
crystal vault verify     --dir ./vaults --ns acme
crystal vault export     --dir ./vaults --ns acme --format md
crystal vault shred      --dir ./vaults --ns acme --yes
```

### 5.2 三层不可变 LSM 与双域混合叠层（`crystal lsm` / `crystal hybrid`）
```bash
crystal lsm ingest-dir --src ./crates --out ./master_lsm --tag code_rust --flush 2000
crystal lsm stats      --dir ./master_lsm
crystal lsm search     --dir ./master_lsm --q "xchacha20 poly1305" --top 5
crystal lsm zoom       --dir ./master_lsm --shard 1 --idx 0
crystal lsm merge      --master ./master_lsm --from ./worker_batch --dry-run
crystal lsm merge      --master ./master_lsm --from ./worker_batch
crystal lsm compact    --dir ./master_lsm --max-small 500 --target 8000
crystal lsm verify     --dir ./master_lsm

crystal hybrid search  --lsm ./master_lsm --vault ./vaults --ns acme --q "timeout" --top 5
```

### 5.3 零显存 4096-bit 超维语义层（`crystal hdc`）
```bash
crystal hdc index  --dir ./master_lsm
crystal hdc verify --dir ./master_lsm
crystal hdc search --dir ./master_lsm --q "encrypting cryptography" --top 5
crystal hdc hybrid --dir ./master_lsm --q "encrypting cryptography" --top 5
```

---

## 6. Rust 工程嵌入与 5 套可运行示例

在 Rust 项目中直接依赖统一的 `crystal-db`（或按需单独依赖无耦合的 `crystal-vault` / `crystal-ann`），运行仓库自带的 5 套完整示例：

```bash
cargo run -p crystal-vault --example crud_and_taxonomy
cargo run --example full_wave1_wave2_demo
cargo run --example wave3_hdc_semantic_demo
cargo run --release --example v03_ann_rabitq_multimodal_demo
cargo run --release --example v04_unified_crystal_db_demo
```

---

📧 技术交流与安全联系：[xinrui@88.com](mailto:xinrui@88.com) · 💬 技术 / 商业合作微信：`xinruiwulian`

Copyright © 2026 **东营昕睿信息科技有限公司（Xinrui InfoTech Co., Ltd.）**

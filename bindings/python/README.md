# CrystalStore (`crystal-store`)

> **Zero External Dependencies · `0 MB VRAM` · Pure-Rust Native Engine (`~1 MB` Wheel) · MIT OR Apache-2.0**
> Open-sourced by **Xinrui InfoTech Co., Ltd. (东营昕睿信息科技有限公司)**

**CrystalStore** is a unified, local-first, encrypted AI knowledge database powered by a zero-dependency pure-Rust native core (`0` external Rust crates, `0` Python runtime dependencies):

- **`CrystalDb`**: One directory uniting **Private Encrypted Vault (`SCRYP002`) + 3-Tier Immutable LSM (788-byte Zero-RAM Term Router) + 0-VRAM 4096-Bit Binary HDC + Zero-FP16-RAM Disk-Backed Encrypted RaBitQ/Vamana ANN** with deterministic **4-Way RRF fusion**, cross-channel Tombstone Overrides, `.jsonl`/`.fvecs` vector loading, and single-call `verify_all()`.
- **`CrystalAnn`**: Pure-Rust **SIGMOD 2024 RaBitQ (`1-bit` `30.1×` / `4-bit` `7.8×` smaller) + FWHT + Small-World Filtered Vamana + Zero-FP16-RAM disk-backed encrypted FP16 reranking** (`100.0% Recall@10` at `0.656 ms` in-RAM / `1.928 ms` plain disk / `13.69 ms` `SCRYP002` encrypted disk on `10K × 1024d`, 1 CPU core).
- **`MultiVecIndex`**: Multimodal **ColPali / ColQwen2 Late-Interaction `MaxSim`** with **`21.3×` patch compression** (`1.99 ms`, `20/20` Top-1).
- **`CrystalVault`**: RFC-verified **XChaCha20-Poly1305 + HKDF-SHA256** seekable encrypted CRUD store with hierarchical taxonomy and **~3 ms Crypto-Shredding** (`SHA-256` audit receipt).

---

## Install

```bash
pip install crystal-store
```

Works on **Python 3.8–3.14** (Windows x64, Linux `manylinux`, macOS Apple Silicon & Intel) with **zero Python runtime dependencies**. Accepts standard `list[float]`, `array('f')`, or zero-copy contiguous `numpy.ndarray(dtype=np.float32)` automatically!

---

## 30-Second Python Quick Start

### 1. Unified `CrystalDb` (4-Way RRF + `SCRYP002` Encryption + Tombstone Override)

```python
from crystal_store import CrystalDb

with CrystalDb.open("./my_db", namespace="prod", key_file="./master.key") as db:
    # 1. Ingest documents into 3-tier encrypted LSM shards + 788B Zero-RAM Router
    db.ingest_docs([
        {
            "category": "infra/rpc",
            "title": "Legacy RPC Gateway Timeout Policy",
            "body": "Default gateway timeout is 30 seconds for legacy microservices.",
        },
        {
            "category": "ai/ann",
            "title": "Disk-Backed RaBitQ and Filtered Vamana",
            "body": "Zero-FP16-RAM RaBitQ codes paired with encrypted on-disk FP16 reranking.",
        },
    ])

    # 2. Build Zero-VRAM 4096-bit HDC index (512 B/doc, 0 neural weights)
    db.rebuild_hdc()

    # 3. Attach external dense embeddings (from OpenAI / Ollama / BGE-M3 / Qwen3)
    #    RAM holds ONLY compact RaBitQ codes; FP16 stays encrypted on disk!
    db.attach_embeddings([(1, emb_doc1), (2, emb_doc2)], bits=4)
    # Or directly from standard .jsonl / .fvecs:
    # db.attach_embeddings_file("./embeddings.jsonl", bits=4)

    # 4. Add a Private Encrypted Vault override masking stale public doc:1 across ALL channels!
    db.upsert_private(
        category="infra/rpc",
        title="2026 RPC Gateway Timeout Policy",
        body="Gateway timeout upgraded to 5 seconds with adaptive circuit breaker.",
        override_key="doc:1",
    )

    # 5. Unified 4-Way RRF query (Vault + BM25 + HDC + Disk-Backed Encrypted ANN)
    rep = db.query(text="RaBitQ encrypted FP16 reranking", embedding=query_vec, top_k=5)
    for hit in rep.hits:
        print(hit.channels, hit.doc_id, f"rrf={hit.rrf_score:.4f}", hit.title)

    # 6. Single-call cryptographic & CRC32C verification across all 4 engines
    print(db.verify_all())
```

### 2. Standalone Zero-FP16-RAM Encrypted `CrystalAnn`

```python
from crystal_store import CrystalAnn

with CrystalAnn.build(vectors, bits=4) as idx:
    idx.save("./vecs.cvec.scryp", key_file="./master.key")

# Zero-FP16-RAM open -> fetches ONLY top-K FP16 residuals O(1) from encrypted disk!
with CrystalAnn.open("./vecs.cvec.scryp", key_file="./master.key", ram_only=True) as idx:
    report = idx.search(query_vec, top_k=10, ef_search=64, oversample=4)
    print(report.hits[:3], "chunks decrypted:", report.disk_fp16_chunks_decrypted)
```

### 3. Multimodal ColPali / ColQwen2 `MultiVecIndex` (`MaxSim`)

```python
from crystal_store import MultiVecIndex

with MultiVecIndex(dims=128) as mv:
    mv.push_document(doc_id=101, patches=page_101_patch_vectors)
    mv.push_document(doc_id=102, patches=page_102_patch_vectors)
    res = mv.search_maxsim(query_token_vectors, top_k=5)
    print(res.hits, mv.stats())
```

### 4. Standalone `CrystalVault` (Encrypted CRUD + 1-Second Crypto-Shred)

```python
from crystal_store import CrystalVault

with CrystalVault.open("./vaults", namespace="acme") as vault:
    doc_id = vault.insert("security/policy", "Key Policy", "Rotate every 90 days.", tags=["kms"])
    print(vault.search("Rotate", top_k=5))
    print(vault.verify())
    receipt = vault.crypto_shred()  # Overwrites salt + ciphertext, emits SHA-256 receipt
    print("Shredded:", receipt.receipt_sha256)
```

---

## Links & Contact

- **GitHub Repository**: https://github.com/xinruixinxi/crystal-store
- **Binary Wire Format & SPI Spec**: https://github.com/xinruixinxi/crystal-store/blob/main/SPEC.md
- **Full Benchmarks & Trade-offs**: https://github.com/xinruixinxi/crystal-store/blob/main/docs/COMPARISON.en.md
- **Email**: `xinrui@88.com` | **WeChat**: `xinruiwulian`

Copyright © 2026 **Xinrui InfoTech Co., Ltd. (东营昕睿信息科技有限公司)**. Dual-licensed under **MIT OR Apache-2.0**.

# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unified `CrystalDb` Python facade (Vault + LSM + HDC + Disk-Backed Encrypted ANN)."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

from ._ffi import (
    CrystalStoreError,
    get_lib,
    last_error,
    opt_cstr,
    pack_f32_1d,
    pack_id_vectors,
    take_json,
)


@dataclass(frozen=True)
class IngestReport:
    docs_ingested: int
    duplicates_skipped: int
    shards_flushed: int
    router_unique_terms: int


@dataclass(frozen=True)
class HdcBuildReport:
    vectors_indexed: int
    disk_bytes: int
    encrypted: bool
    elapsed_secs: float
    docs_per_sec: float


@dataclass(frozen=True)
class AnnAttachReport:
    vector_count: int
    dims: int
    bits: int
    disk_bytes: int
    quant_ram_bytes: int
    encrypted: bool
    ram_only_fp16: bool


@dataclass(frozen=True)
class UnifiedHit:
    is_private: bool
    doc_id: int
    rrf_score: float
    channels: List[str]
    category: str
    title: str
    snippet: str
    ann_cosine: Optional[float]


@dataclass(frozen=True)
class UnifiedQueryReport:
    query_ms: float
    private_hits: int
    bm25_hits: int
    hdc_hits: int
    ann_hits: int
    suppressed_by_tombstone: int
    ann_disk_fp16_chunks_decrypted: int
    hits: List[UnifiedHit]


@dataclass(frozen=True)
class DbStats:
    namespace: str
    encrypted_envelope: bool
    vault_active_docs: int
    vault_tombstones: int
    vault_disk_bytes: int
    lsm_shards: int
    lsm_docs: int
    lsm_cold_bytes: int
    lsm_compression_ratio: float
    hdc_vectors: int
    ann_vectors: int
    ann_dims: int
    ann_quant_ram_bytes: int
    ann_fp16_in_ram: bool


@dataclass(frozen=True)
class VerifyReport:
    vault_chunks_verified: int
    lsm_shards_verified: int
    hdc_vectors_verified: int
    ann_vectors_verified: int


class CrystalDb:
    """Unified CrystalStore database fusing Private Encrypted Vault, 3-Tier LSM,
    Zero-VRAM 4096-Bit HDC, and Zero-FP16-RAM Disk-Backed Encrypted ANN via 4-Way RRF.
    """

    def __init__(self, handle: int) -> None:
        self._lib = get_lib()
        self._handle: Optional[int] = handle

    @classmethod
    def open(
        cls,
        root_dir: str | os.PathLike[str],
        *,
        namespace: str = "default",
        key_file: str | os.PathLike[str] | None = None,
        ram_only_ann: bool = True,
    ) -> "CrystalDb":
        """Open or initialize a unified CrystalStore database directory."""
        lib = get_lib()
        h = lib.crystal_db_open(
            opt_cstr(root_dir),
            opt_cstr(namespace),
            opt_cstr(key_file),
            1 if ram_only_ann else 0,
        )
        if not h:
            raise CrystalStoreError(last_error(lib))
        return cls(h)

    def _ptr(self) -> int:
        if not self._handle:
            raise CrystalStoreError("CrystalDb handle is closed")
        return self._handle

    def close(self) -> None:
        if self._handle:
            self._lib.crystal_db_close(self._handle)
            self._handle = None

    def __enter__(self) -> "CrystalDb":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def ingest_docs(
        self,
        docs: Sequence[Mapping[str, str]],
        *,
        source_tag: str = "docs",
        flush_size: int = 2000,
    ) -> IngestReport:
        """Ingest documents (`{"category", "title", "body", "tag"?}`) into LSM shards + 788B Router."""
        n = len(docs)
        if n == 0:
            return IngestReport(0, 0, 0, 0)
        c_cats = (ctypes.c_char_p * n)()
        c_titles = (ctypes.c_char_p * n)()
        c_bodies = (ctypes.c_char_p * n)()
        c_tags = (ctypes.c_char_p * n)()
        for i, d in enumerate(docs):
            c_cats[i] = d.get("category", "uncategorized").encode("utf-8")
            c_titles[i] = d.get("title", "").encode("utf-8")
            c_bodies[i] = d.get("body", "").encode("utf-8")
            c_tags[i] = d.get("tag", "").encode("utf-8")
        ptr = self._lib.crystal_db_ingest_docs(
            self._ptr(),
            opt_cstr(source_tag),
            flush_size,
            c_cats,
            c_titles,
            c_bodies,
            c_tags,
            n,
        )
        data = take_json(self._lib, ptr)
        return IngestReport(**data)

    def upsert_private(
        self,
        *,
        category: str,
        title: str,
        body: str,
        tags: Sequence[str] = (),
        override_key: Optional[str] = None,
    ) -> int:
        """Insert a private encrypted Vault record (optionally masking a public doc via `override_key`)."""
        tags_csv = ",".join(tags) if tags else None
        doc_id = self._lib.crystal_db_upsert_private(
            self._ptr(),
            opt_cstr(category),
            opt_cstr(title),
            opt_cstr(body),
            opt_cstr(tags_csv),
            opt_cstr(override_key),
        )
        if doc_id < 0:
            raise CrystalStoreError(last_error(self._lib))
        return int(doc_id)

    def rebuild_hdc(self) -> HdcBuildReport:
        """Build or refresh the Zero-VRAM 4096-Bit Binary HDC semantic index."""
        ptr = self._lib.crystal_db_rebuild_hdc(self._ptr())
        return HdcBuildReport(**take_json(self._lib, ptr))

    def attach_embeddings(
        self,
        vectors: Iterable[Tuple[int, Any]],
        *,
        bits: int = 4,
    ) -> AnnAttachReport:
        """Attach dense embeddings `(doc_id, vector)` as `CRYSVEC2` (1-bit or 4-bit RaBitQ)."""
        _id_owner, id_ptr, _vec_owner, vec_ptr, count, dims = pack_id_vectors(vectors)
        ptr = self._lib.crystal_db_attach_embeddings(
            self._ptr(),
            id_ptr,
            vec_ptr,
            count,
            dims,
            1 if bits == 1 else 4,
        )
        return AnnAttachReport(**take_json(self._lib, ptr))

    def attach_embeddings_file(
        self,
        path: str | os.PathLike[str],
        *,
        bits: int = 4,
    ) -> AnnAttachReport:
        """Attach external embeddings directly from a `.jsonl` or `.fvecs` file."""
        ptr = self._lib.crystal_db_attach_embeddings_file(
            self._ptr(),
            opt_cstr(path),
            1 if bits == 1 else 4,
        )
        return AnnAttachReport(**take_json(self._lib, ptr))

    def query(
        self,
        *,
        text: Optional[str] = None,
        embedding: Any = None,
        category_prefix: Optional[str] = None,
        top_k: int = 10,
        ef_search: int = 64,
        oversample: int = 4,
        rrf_k: float = 60.0,
    ) -> UnifiedQueryReport:
        """Execute unified 4-Way RRF hybrid retrieval (Vault + BM25 + HDC + Disk-Backed ANN)."""
        if text is None and embedding is None:
            raise ValueError("Pass `text` and/or `embedding` to CrystalDb.query()")
        emb_owner = None
        emb_ptr = None
        emb_len = 0
        if embedding is not None:
            emb_owner, emb_ptr, emb_len = pack_f32_1d(embedding)
        _ = emb_owner
        ptr = self._lib.crystal_db_query(
            self._ptr(),
            opt_cstr(text),
            emb_ptr,
            emb_len,
            opt_cstr(category_prefix),
            top_k,
            ef_search,
            oversample,
            float(rrf_k),
        )
        data = take_json(self._lib, ptr)
        hits = [UnifiedHit(**h) for h in data.pop("hits")]
        return UnifiedQueryReport(hits=hits, **data)

    def stats(self) -> DbStats:
        """Return unified statistics across Vault, LSM, HDC, and ANN."""
        ptr = self._lib.crystal_db_stats(self._ptr())
        return DbStats(**take_json(self._lib, ptr))

    def verify_all(self) -> VerifyReport:
        """Cryptographically & CRC32C verify Vault, all LSM shards, HDC, and ANN containers."""
        ptr = self._lib.crystal_db_verify_all(self._ptr())
        return VerifyReport(**take_json(self._lib, ptr))

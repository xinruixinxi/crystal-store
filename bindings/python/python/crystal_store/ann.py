# SPDX-License-Identifier: MIT OR Apache-2.0
"""Standalone `CrystalAnn` (RaBitQ 1b/4b + Filtered Vamana + Disk-Backed Encrypted FP16 Rerank)
and multimodal ColPali / ColQwen2 `MultiVecIndex` (`MaxSim`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Tuple

from ._ffi import (
    CrystalStoreError,
    get_lib,
    last_error,
    opt_cstr,
    pack_f32_1d,
    pack_f32_2d,
    pack_id_vectors,
    take_json,
)


@dataclass(frozen=True)
class AnnHit:
    doc_id: int
    score: float
    coarse_score: float
    index: int


@dataclass(frozen=True)
class AnnSearchReport:
    strategy: str
    visited_nodes: int
    reranked_fp16: int
    disk_fp16_chunks_decrypted: int
    latency_ms: float
    hits: List[AnnHit]


@dataclass(frozen=True)
class AnnInfo:
    count: int
    dims: int
    bits: int
    quant_ram_bytes: int
    raw_fp32_bytes: int
    has_in_ram_fp16: bool


@dataclass(frozen=True)
class MultiVecHit:
    doc_id: int
    score: float
    patch_count: int


@dataclass(frozen=True)
class MultiVecSearchReport:
    latency_ms: float
    patches_scanned: int
    hits: List[MultiVecHit]


@dataclass(frozen=True)
class MultiVecStats:
    docs: int
    raw_fp32_bytes: int
    compressed_bytes: int
    compression_ratio: float


class CrystalAnn:
    """Pure-Rust RaBitQ (1-bit / 4-bit) + Small-World Vamana + Zero-FP16-RAM Disk-Backed ANN."""

    def __init__(self, handle: int) -> None:
        self._lib = get_lib()
        self._handle: Optional[int] = handle

    @classmethod
    def build(
        cls,
        vectors: Iterable[Tuple[int, Any]],
        *,
        bits: int = 4,
    ) -> "CrystalAnn":
        """Build an ANN index from `(doc_id, vector)` pairs (`bits=1` for 30.1× or `bits=4` for 7.8×)."""
        lib = get_lib()
        _id_owner, id_ptr, _vec_owner, vec_ptr, count, dims = pack_id_vectors(vectors)
        h = lib.crystal_ann_build(id_ptr, vec_ptr, count, dims, 1 if bits == 1 else 4)
        if not h:
            raise CrystalStoreError(last_error(lib))
        return cls(h)

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        key_file: str | os.PathLike[str] | None = None,
        namespace: str = "ann_default",
        ram_only: bool = True,
    ) -> "CrystalAnn":
        """Open a persisted `.cvec` or `SCRYP002`-encrypted `.cvec.scryp` container.

        With `ram_only=True` (default), FP16 residuals are NEVER loaded into RAM;
        `search()` fetches ONLY Top-K FP16 vectors `O(1)` directly from disk/encrypted chunks!
        """
        lib = get_lib()
        h = lib.crystal_ann_open(
            opt_cstr(path),
            opt_cstr(key_file),
            opt_cstr(namespace),
            1 if ram_only else 0,
        )
        if not h:
            raise CrystalStoreError(last_error(lib))
        return cls(h)

    @staticmethod
    def verify_file(
        path: str | os.PathLike[str],
        *,
        key_file: str | os.PathLike[str] | None = None,
        namespace: str = "ann_default",
    ) -> int:
        """Full CRC32C / `SCRYP002` AEAD integrity audit; returns verified vector count."""
        lib = get_lib()
        cnt = lib.crystal_ann_verify_file(opt_cstr(path), opt_cstr(key_file), opt_cstr(namespace))
        if cnt < 0:
            raise CrystalStoreError(last_error(lib))
        return int(cnt)

    def _ptr(self) -> int:
        if not self._handle:
            raise CrystalStoreError("CrystalAnn handle is closed")
        return self._handle

    def close(self) -> None:
        if self._handle:
            self._lib.crystal_ann_close(self._handle)
            self._handle = None

    def __enter__(self) -> "CrystalAnn":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def save(
        self,
        out_path: str | os.PathLike[str],
        *,
        key_file: str | os.PathLike[str] | None = None,
        namespace: str = "ann_default",
    ) -> int:
        """Save atomically as plaintext `CRYSVEC2` or `SCRYP002`-encrypted `.cvec.scryp`."""
        n = self._lib.crystal_ann_save(
            self._ptr(),
            opt_cstr(out_path),
            opt_cstr(key_file),
            opt_cstr(namespace),
        )
        if n < 0:
            raise CrystalStoreError(last_error(self._lib))
        return int(n)

    def search(
        self,
        query: Any,
        *,
        top_k: int = 10,
        ef_search: int = 64,
        oversample: int = 4,
        disk_rerank: bool = False,
    ) -> AnnSearchReport:
        """Search nearest neighbors (automatically uses disk-backed FP16 rerank when opened `ram_only=True`)."""
        _owner, q_ptr, dims = pack_f32_1d(query)
        ptr = self._lib.crystal_ann_search(
            self._ptr(),
            q_ptr,
            dims,
            top_k,
            ef_search,
            oversample,
            1 if disk_rerank else 0,
        )
        data = take_json(self._lib, ptr)
        hits = [AnnHit(**h) for h in data.pop("hits")]
        return AnnSearchReport(hits=hits, **data)

    def info(self) -> AnnInfo:
        """Return vector count, dims, quantization bits, RAM usage, and `has_in_ram_fp16`."""
        ptr = self._lib.crystal_ann_info(self._ptr())
        return AnnInfo(**take_json(self._lib, ptr))


class MultiVecIndex:
    """Multimodal ColPali / ColQwen2 Multi-Vector Late-Interaction (`MaxSim`) index
    with 1-bit RaBitQ patch compression (`21×–32×` smaller than FP32).
    """

    def __init__(self, dims: int, *, seed: int = 0xC01FA110) -> None:
        self._lib = get_lib()
        h = self._lib.crystal_multivec_new(dims, seed)
        if not h:
            raise CrystalStoreError(last_error(self._lib))
        self._handle: Optional[int] = h

    def _ptr(self) -> int:
        if not self._handle:
            raise CrystalStoreError("MultiVecIndex handle is closed")
        return self._handle

    def close(self) -> None:
        if self._handle:
            self._lib.crystal_multivec_free(self._handle)
            self._handle = None

    def __enter__(self) -> "MultiVecIndex":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def push_document(self, doc_id: int, patches: Sequence[Any]) -> None:
        """Compress and index all visual/token patch vectors for a document page."""
        _owner, ptr, num_patches, dims = pack_f32_2d(patches)
        rc = self._lib.crystal_multivec_push_doc(self._ptr(), int(doc_id), ptr, num_patches, dims)
        if rc != 0:
            raise CrystalStoreError(last_error(self._lib))

    def search_maxsim(self, query_tokens: Sequence[Any], *, top_k: int = 10) -> MultiVecSearchReport:
        """Run late-interaction ColPali MaxSim scoring across all compressed document pages."""
        _owner, ptr, num_tokens, dims = pack_f32_2d(query_tokens)
        res_ptr = self._lib.crystal_multivec_search(self._ptr(), ptr, num_tokens, dims, top_k)
        data = take_json(self._lib, res_ptr)
        hits = [MultiVecHit(**h) for h in data.pop("hits")]
        return MultiVecSearchReport(hits=hits, **data)

    def stats(self) -> MultiVecStats:
        """Return indexed document count and FP32 vs compressed RaBitQ memory savings."""
        ptr = self._lib.crystal_multivec_stats(self._ptr())
        return MultiVecStats(**take_json(self._lib, ptr))

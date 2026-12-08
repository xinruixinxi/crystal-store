# SPDX-License-Identifier: MIT OR Apache-2.0
"""Low-level zero-dependency ctypes loader for `crystal_store_ffi`."""

from __future__ import annotations

import array
import ctypes
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence, Tuple


class CrystalStoreError(RuntimeError):
    """Raised when the native CrystalStore Rust engine returns an error."""


def _lib_filename() -> str:
    if sys.platform.startswith("win"):
        return "crystal_store_ffi.dll"
    if sys.platform == "darwin":
        return "libcrystal_store_ffi.dylib"
    return "libcrystal_store_ffi.so"


def _find_native_library() -> Path:
    env_override = os.environ.get("CRYSTAL_STORE_LIB")
    if env_override:
        p = Path(env_override)
        if p.is_file():
            return p

    fname = _lib_filename()
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "_native" / fname,
        pkg_dir / fname,
        # Editable / local dev checkout fallback
        pkg_dir.parent.parent / "native" / "target" / "release" / fname,
        pkg_dir.parent.parent / "native" / "target" / "debug" / fname,
    ]
    for c in candidates:
        if c.is_file():
            return c

    raise CrystalStoreError(
        f"Could not locate CrystalStore native library '{fname}' for "
        f"{sys.platform}/{platform.machine()}. Searched: {[str(c) for c in candidates]}"
    )


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_p = ctypes.c_void_p
    c_s = ctypes.c_char_p
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_sz = ctypes.c_size_t
    c_u8 = ctypes.c_uint8
    c_u64 = ctypes.c_uint64
    c_i64 = ctypes.c_int64
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float

    # Common
    lib.crystal_version.argtypes = []
    lib.crystal_version.restype = c_s
    lib.crystal_last_error.argtypes = []
    lib.crystal_last_error.restype = c_s
    lib.crystal_string_free.argtypes = [c_p]
    lib.crystal_string_free.restype = None

    # CrystalDb
    lib.crystal_db_open.argtypes = [c_s, c_s, c_s, c_u8]
    lib.crystal_db_open.restype = c_p
    lib.crystal_db_close.argtypes = [c_p]
    lib.crystal_db_close.restype = None
    lib.crystal_db_ingest_docs.argtypes = [
        c_p,
        c_s,
        c_sz,
        ctypes.POINTER(c_s),
        ctypes.POINTER(c_s),
        ctypes.POINTER(c_s),
        ctypes.POINTER(c_s),
        c_sz,
    ]
    lib.crystal_db_ingest_docs.restype = c_p
    lib.crystal_db_upsert_private.argtypes = [c_p, c_s, c_s, c_s, c_s, c_s]
    lib.crystal_db_upsert_private.restype = c_i64
    lib.crystal_db_rebuild_hdc.argtypes = [c_p]
    lib.crystal_db_rebuild_hdc.restype = c_p
    lib.crystal_db_attach_embeddings.argtypes = [c_p, c_u64_p, c_f32_p, c_sz, c_sz, c_u8]
    lib.crystal_db_attach_embeddings.restype = c_p
    lib.crystal_db_attach_embeddings_file.argtypes = [c_p, c_s, c_u8]
    lib.crystal_db_attach_embeddings_file.restype = c_p
    lib.crystal_db_query.argtypes = [
        c_p,
        c_s,
        c_f32_p,
        c_sz,
        c_s,
        c_sz,
        c_sz,
        c_sz,
        c_f32,
    ]
    lib.crystal_db_query.restype = c_p
    lib.crystal_db_stats.argtypes = [c_p]
    lib.crystal_db_stats.restype = c_p
    lib.crystal_db_verify_all.argtypes = [c_p]
    lib.crystal_db_verify_all.restype = c_p

    # CrystalAnn
    lib.crystal_ann_build.argtypes = [c_u64_p, c_f32_p, c_sz, c_sz, c_u8]
    lib.crystal_ann_build.restype = c_p
    lib.crystal_ann_save.argtypes = [c_p, c_s, c_s, c_s]
    lib.crystal_ann_save.restype = c_i64
    lib.crystal_ann_open.argtypes = [c_s, c_s, c_s, c_u8]
    lib.crystal_ann_open.restype = c_p
    lib.crystal_ann_close.argtypes = [c_p]
    lib.crystal_ann_close.restype = None
    lib.crystal_ann_search.argtypes = [c_p, c_f32_p, c_sz, c_sz, c_sz, c_sz, c_u8]
    lib.crystal_ann_search.restype = c_p
    lib.crystal_ann_info.argtypes = [c_p]
    lib.crystal_ann_info.restype = c_p
    lib.crystal_ann_verify_file.argtypes = [c_s, c_s, c_s]
    lib.crystal_ann_verify_file.restype = c_i64

    # MultiVecIndex
    lib.crystal_multivec_new.argtypes = [c_sz, c_u64]
    lib.crystal_multivec_new.restype = c_p
    lib.crystal_multivec_free.argtypes = [c_p]
    lib.crystal_multivec_free.restype = None
    lib.crystal_multivec_push_doc.argtypes = [c_p, c_u64, c_f32_p, c_sz, c_sz]
    lib.crystal_multivec_push_doc.restype = c_i32
    lib.crystal_multivec_search.argtypes = [c_p, c_f32_p, c_sz, c_sz, c_sz]
    lib.crystal_multivec_search.restype = c_p
    lib.crystal_multivec_stats.argtypes = [c_p]
    lib.crystal_multivec_stats.restype = c_p

    # CrystalVault
    lib.crystal_vault_open.argtypes = [c_s, c_s]
    lib.crystal_vault_open.restype = c_p
    lib.crystal_vault_close.argtypes = [c_p]
    lib.crystal_vault_close.restype = None
    lib.crystal_vault_insert.argtypes = [c_p, c_s, c_s, c_s, c_s, c_s]
    lib.crystal_vault_insert.restype = c_i64
    lib.crystal_vault_get.argtypes = [c_p, c_u64]
    lib.crystal_vault_get.restype = c_p
    lib.crystal_vault_search.argtypes = [c_p, c_s, c_s, c_sz]
    lib.crystal_vault_search.restype = c_p
    lib.crystal_vault_delete.argtypes = [c_p, c_u64, c_u8]
    lib.crystal_vault_delete.restype = c_i32
    lib.crystal_vault_verify.argtypes = [c_p]
    lib.crystal_vault_verify.restype = c_p
    lib.crystal_vault_crypto_shred.argtypes = [c_p]
    lib.crystal_vault_crypto_shred.restype = c_p


_LIB_CACHE: ctypes.CDLL | None = None


def get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is None:
        lib_path = _find_native_library()
        lib = ctypes.CDLL(str(lib_path))
        _configure_signatures(lib)
        _LIB_CACHE = lib
    return _LIB_CACHE


def last_error(lib: ctypes.CDLL) -> str:
    raw = lib.crystal_last_error()
    if not raw:
        return "unknown CrystalStore native error"
    return raw.decode("utf-8", errors="replace")


def take_json(lib: ctypes.CDLL, ptr: int | None) -> Any:
    if not ptr:
        raise CrystalStoreError(last_error(lib))
    try:
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        if raw is None:
            raise CrystalStoreError("null UTF-8 payload returned from native engine")
        return json.loads(raw.decode("utf-8"))
    finally:
        lib.crystal_string_free(ptr)


def opt_cstr(val: str | os.PathLike[str] | None) -> bytes | None:
    if val is None:
        return None
    return os.fspath(val).encode("utf-8")


def pack_f32_1d(vec: Any) -> Tuple[Any, ctypes.POINTER(ctypes.c_float), int]:
    """Convert a 1D float sequence, array('f'), or NumPy ndarray into a contiguous float32 pointer.

    Returns `(keepalive_owner, c_float_ptr, length)`.
    """
    # Zero-copy fast path for NumPy ndarray (without importing numpy unless already used!)
    if hasattr(vec, "__array_interface__") and hasattr(vec, "ctypes"):
        ai = vec.__array_interface__
        if ai.get("typestr") in ("<f4", "=f4") and ai.get("strides") is None:
            shape = ai["shape"]
            n = 1
            for d in shape:
                n *= d
            return vec, vec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n
        # Coerce non-f32 / non-contiguous NumPy array cleanly
        arr_np = vec.astype("<f4", copy=False)
        if arr_np.__array_interface__.get("strides") is not None:
            arr_np = arr_np.copy(order="C")
        n = int(arr_np.size)
        return arr_np, arr_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n

    if isinstance(vec, array.array) and vec.typecode == "f":
        addr, n = vec.buffer_info()
        return vec, ctypes.cast(addr, ctypes.POINTER(ctypes.c_float)), n

    buf = array.array("f", vec)
    addr, n = buf.buffer_info()
    return buf, ctypes.cast(addr, ctypes.POINTER(ctypes.c_float)), n


def pack_f32_2d(rows: Sequence[Any]) -> Tuple[Any, ctypes.POINTER(ctypes.c_float), int, int]:
    """Pack a 2D batch of vectors (list of lists or 2D NumPy array) into a flat contiguous float32 pointer.

    Returns `(keepalive_owner, c_float_ptr, count, dims)`.
    """
    if hasattr(rows, "__array_interface__") and hasattr(rows, "ctypes"):
        ai = rows.__array_interface__
        shape = ai["shape"]
        if len(shape) != 2:
            raise ValueError(f"Expected 2D vector matrix, got shape {shape}")
        count, dims = int(shape[0]), int(shape[1])
        owner, ptr, _ = pack_f32_1d(rows)
        return owner, ptr, count, dims

    count = len(rows)
    if count == 0:
        raise ValueError("Vector batch must not be empty")
    dims = len(rows[0])
    if dims == 0:
        raise ValueError("Vector dimension must be > 0")
    flat = array.array("f")
    for r in rows:
        if len(r) != dims:
            raise ValueError(f"Inconsistent vector dimension: expected {dims}, got {len(r)}")
        flat.extend(r)
    addr, _ = flat.buffer_info()
    return flat, ctypes.cast(addr, ctypes.POINTER(ctypes.c_float)), count, dims


def pack_id_vectors(
    items: Iterable[Tuple[int, Any]],
) -> Tuple[Any, ctypes.POINTER(ctypes.c_uint64), Any, ctypes.POINTER(ctypes.c_float), int, int]:
    """Pack `(doc_id, vector)` pairs into contiguous `uint64` and `float32` pointers."""
    ids = array.array("Q")
    vecs: list[Any] = []
    for doc_id, v in items:
        ids.append(int(doc_id))
        vecs.append(v)
    if not ids:
        raise ValueError("Embedding sequence must not be empty")
    vec_owner, vec_ptr, count, dims = pack_f32_2d(vecs)
    id_addr, _ = ids.buffer_info()
    id_ptr = ctypes.cast(id_addr, ctypes.POINTER(ctypes.c_uint64))
    return ids, id_ptr, vec_owner, vec_ptr, count, dims

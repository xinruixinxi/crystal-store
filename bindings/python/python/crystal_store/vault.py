# SPDX-License-Identifier: MIT OR Apache-2.0
"""Standalone `CrystalVault` (`SCRYP002` seekable XChaCha20-Poly1305 encrypted CRUD & 1s Shred)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from ._ffi import CrystalStoreError, get_lib, last_error, opt_cstr, take_json


@dataclass(frozen=True)
class VaultRecord:
    doc_id: int
    version: int
    category: str
    title: str
    body: str
    tags: List[str]


@dataclass(frozen=True)
class VaultHit:
    doc_id: int
    score: float
    category: str
    title: str
    snippet: str


@dataclass(frozen=True)
class VaultVerifyReport:
    namespace: str
    chunk_count: int
    plaintext_bytes: int
    disk_bytes: int
    active_docs: int


@dataclass(frozen=True)
class ShredReceipt:
    namespace: str
    purged_records: int
    shredded_at: int
    receipt_sha256: str


class CrystalVault:
    """Zero-plaintext-on-disk encrypted CRUD vault backed by `SCRYP002` XChaCha20-Poly1305."""

    def __init__(self, handle: int) -> None:
        self._lib = get_lib()
        self._handle: Optional[int] = handle

    @classmethod
    def open(cls, root_dir: str | os.PathLike[str], *, namespace: str = "default") -> "CrystalVault":
        lib = get_lib()
        h = lib.crystal_vault_open(opt_cstr(root_dir), opt_cstr(namespace))
        if not h:
            raise CrystalStoreError(last_error(lib))
        return cls(h)

    def _ptr(self) -> int:
        if not self._handle:
            raise CrystalStoreError("CrystalVault handle is closed")
        return self._handle

    def close(self) -> None:
        if self._handle:
            self._lib.crystal_vault_close(self._handle)
            self._handle = None

    def __enter__(self) -> "CrystalVault":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def insert(
        self,
        category: str,
        title: str,
        body: str,
        *,
        tags: Sequence[str] = (),
        override_key: Optional[str] = None,
    ) -> int:
        tags_csv = ",".join(tags) if tags else None
        doc_id = self._lib.crystal_vault_insert(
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

    def get(self, doc_id: int) -> Optional[VaultRecord]:
        ptr = self._lib.crystal_vault_get(self._ptr(), int(doc_id))
        data = take_json(self._lib, ptr)
        if data is None:
            return None
        return VaultRecord(**data)

    def search(
        self,
        query: str,
        *,
        category_prefix: Optional[str] = None,
        top_k: int = 10,
    ) -> List[VaultHit]:
        ptr = self._lib.crystal_vault_search(
            self._ptr(),
            opt_cstr(query),
            opt_cstr(category_prefix),
            top_k,
        )
        rows = take_json(self._lib, ptr)
        return [VaultHit(**r) for r in rows]

    def delete(self, doc_id: int, *, hard: bool = False) -> bool:
        rc = self._lib.crystal_vault_delete(self._ptr(), int(doc_id), 1 if hard else 0)
        if rc < 0:
            raise CrystalStoreError(last_error(self._lib))
        return rc != 0

    def verify(self) -> VaultVerifyReport:
        ptr = self._lib.crystal_vault_verify(self._ptr())
        return VaultVerifyReport(**take_json(self._lib, ptr))

    def crypto_shred(self) -> ShredReceipt:
        """Irreversibly overwrite HKDF salt + ciphertext and return a SHA-256 shred receipt."""
        ptr = self._lib.crystal_vault_crypto_shred(self._ptr())
        return ShredReceipt(**take_json(self._lib, ptr))

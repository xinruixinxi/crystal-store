# SPDX-License-Identifier: MIT OR Apache-2.0
"""End-to-end integration tests for the `crystal-store` Python SDK.

Uses only the Python standard library (`unittest`) so it verifies true
zero-dependency execution across Python 3.8–3.14, with an optional zero-copy
NumPy fast-path test if NumPy happens to be installed.
"""

from __future__ import annotations

import array
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import List

import crystal_store
from crystal_store import (
    CrystalAnn,
    CrystalDb,
    CrystalStoreError,
    CrystalVault,
    MultiVecIndex,
    native_version,
)


def make_unit_vec(seed: int, dims: int = 128) -> List[float]:
    """Deterministic unit-normalized float vector (pure Python, 0 dependencies)."""
    vals: List[float] = []
    state = (seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    for _ in range(dims):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        x = ((state >> 33) / float(1 << 31)) * 2.0 - 1.0
        vals.append(x)
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    return [v / norm for v in vals]


class TestCrystalStoreSdk(unittest.TestCase):
    def test_version(self) -> None:
        self.assertEqual(crystal_store.__version__, "0.5.0")
        self.assertEqual(native_version(), "0.5.0")

    def test_crystal_db_end_to_end_encrypted_4way_rrf_and_tombstone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            key_file = Path(tmp) / "master.key"
            key_file.write_bytes(os.urandom(32))

            with CrystalDb.open(
                root,
                namespace="py_e2e",
                key_file=key_file,
                ram_only_ann=True,
            ) as db:
                docs = [
                    {
                        "category": "rust/async",
                        "title": "Tokio runtime work-stealing scheduler",
                        "body": "Work-stealing multi-threaded executor with zero-allocation tasks.",
                    },
                    {
                        "category": "ml/ann",
                        "title": "RaBitQ 4-bit quantization with Vamana graph",
                        "body": "Orthogonal rotation plus FP16 disk-backed rerank at 0 B FP16 RAM.",
                    },
                    {
                        "category": "security/crypto",
                        "title": "XChaCha20-Poly1305 seekable SCRYP002 vault",
                        "body": "HKDF-SHA256 namespace key derivation and 1-second crypto shredding.",
                    },
                ]
                ing = db.ingest_docs(docs, source_tag="py_test", flush_size=16)
                self.assertEqual(ing.docs_ingested, 3)
                self.assertGreaterEqual(ing.shards_flushed, 1)

                hdc = db.rebuild_hdc()
                self.assertEqual(hdc.vectors_indexed, 3)
                self.assertTrue(hdc.encrypted)

                dims = 128
                vecs = [(i + 1, make_unit_vec(100 + i, dims)) for i in range(3)]
                ann_rep = db.attach_embeddings(vecs, bits=4)
                self.assertEqual(ann_rep.vector_count, 3)
                self.assertEqual(ann_rep.dims, dims)
                self.assertEqual(ann_rep.bits, 4)
                self.assertTrue(ann_rep.encrypted)
                self.assertTrue(ann_rep.ram_only_fp16)

                st = db.stats()
                self.assertTrue(st.encrypted_envelope)
                self.assertEqual(st.lsm_docs, 3)
                self.assertEqual(st.hdc_vectors, 3)
                self.assertEqual(st.ann_vectors, 3)
                self.assertFalse(st.ann_fp16_in_ram)

                # Query before tombstone: doc 2 matches both text and embedding
                q_vec = make_unit_vec(101, dims)
                rep = db.query(
                    text="RaBitQ Vamana disk-backed rerank",
                    embedding=array.array("f", q_vec),
                    top_k=5,
                )
                self.assertGreater(rep.ann_disk_fp16_chunks_decrypted, 0)
                self.assertGreaterEqual(len(rep.hits), 1)
                self.assertEqual(rep.hits[0].doc_id, 2)
                self.assertIn("ANN", rep.hits[0].channels)
                self.assertIn("BM25", rep.hits[0].channels)

                # Private Vault override suppresses public doc 2 across ALL channels!
                priv_id = db.upsert_private(
                    category="ml/ann",
                    title="Private RaBitQ v2 confidential architecture",
                    body="Internal encrypted override superseding public doc:2.",
                    tags=["confidential", "override"],
                    override_key="doc:2",
                )
                self.assertGreater(priv_id, 0)

                rep2 = db.query(
                    text="RaBitQ Vamana confidential",
                    embedding=q_vec,
                    top_k=5,
                )
                self.assertGreaterEqual(rep2.suppressed_by_tombstone, 1)
                public_doc2_hits = [h for h in rep2.hits if (not h.is_private and h.doc_id == 2)]
                self.assertEqual(public_doc2_hits, [])
                self.assertTrue(any(h.is_private and h.doc_id == priv_id for h in rep2.hits))

                ver = db.verify_all()
                self.assertEqual(ver.ann_vectors_verified, 3)
                self.assertEqual(ver.hdc_vectors_verified, 3)
                self.assertGreaterEqual(ver.lsm_shards_verified, 1)
                self.assertGreaterEqual(ver.vault_chunks_verified, 1)

    def test_crystal_ann_disk_backed_encrypted_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ann_path = Path(tmp) / "vectors.cvec.scryp"
            key_file = Path(tmp) / "ann.key"
            key_file.write_bytes(os.urandom(32))

            dims = 128
            n = 64
            vecs = [(1000 + i, make_unit_vec(500 + i, dims)) for i in range(n)]

            with CrystalAnn.build(vecs, bits=4) as idx:
                info = idx.info()
                self.assertEqual(info.count, n)
                self.assertEqual(info.dims, dims)
                self.assertEqual(info.bits, 4)
                self.assertTrue(info.has_in_ram_fp16)

                written = idx.save(ann_path, key_file=key_file, namespace="ann_ns")
                self.assertGreater(written, 0)

            self.assertEqual(
                CrystalAnn.verify_file(ann_path, key_file=key_file, namespace="ann_ns"),
                n,
            )

            # Reopen in true Zero-FP16-RAM mode and query directly against encrypted disk file
            with CrystalAnn.open(
                ann_path,
                key_file=key_file,
                namespace="ann_ns",
                ram_only=True,
            ) as disk_idx:
                d_info = disk_idx.info()
                self.assertFalse(d_info.has_in_ram_fp16)

                target_i = 17
                q = make_unit_vec(500 + target_i, dims)
                res = disk_idx.search(q, top_k=5, ef_search=32, oversample=4, disk_rerank=True)
                self.assertGreater(res.disk_fp16_chunks_decrypted, 0)
                self.assertEqual(res.hits[0].doc_id, 1000 + target_i)
                self.assertGreater(res.hits[0].score, 0.99)

            # Flip 1 bit in ciphertext -> AEAD integrity audit MUST reject!
            raw = bytearray(ann_path.read_bytes())
            raw[len(raw) // 2] ^= 0x01
            ann_path.write_bytes(bytes(raw))
            with self.assertRaises(CrystalStoreError):
                CrystalAnn.verify_file(ann_path, key_file=key_file, namespace="ann_ns")

    def test_multivec_colpali_maxsim(self) -> None:
        dims = 128
        with MultiVecIndex(dims) as mv:
            # 3 pages, 16 visual patches each
            page1 = [make_unit_vec(1000 + p, dims) for p in range(16)]
            page2 = [make_unit_vec(2000 + p, dims) for p in range(16)]
            page3 = [make_unit_vec(3000 + p, dims) for p in range(16)]
            mv.push_document(101, page1)
            mv.push_document(202, page2)
            mv.push_document(303, page3)

            st = mv.stats()
            self.assertEqual(st.docs, 3)
            self.assertGreaterEqual(st.compression_ratio, 18.0)

            # Query tokens matching page2 patches
            q_tokens = [page2[2], page2[7], page2[11]]
            rep = mv.search_maxsim(q_tokens, top_k=3)
            self.assertEqual(len(rep.hits), 3)
            self.assertEqual(rep.hits[0].doc_id, 202)
            self.assertEqual(rep.patches_scanned, 48)

    def test_crystal_vault_crud_and_crypto_shred(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with CrystalVault.open(tmp, namespace="secret_ns") as vault:
                doc_id = vault.insert(
                    "finance/q4",
                    "Q4 Confidential Margin Report",
                    "Gross margin improved by 14.2% under zero-GPU local inference.",
                    tags=["q4", "finance"],
                )
                rec = vault.get(doc_id)
                self.assertIsNotNone(rec)
                assert rec is not None
                self.assertEqual(rec.title, "Q4 Confidential Margin Report")
                self.assertEqual(rec.tags, ["finance", "q4"])

                hits = vault.search("Gross margin zero-GPU", top_k=5)
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0].doc_id, doc_id)

                ver = vault.verify()
                self.assertEqual(ver.active_docs, 1)
                self.assertGreaterEqual(ver.chunk_count, 1)

                self.assertTrue(vault.delete(doc_id, hard=False))
                self.assertIsNone(vault.get(doc_id))

                receipt = vault.crypto_shred()
                self.assertEqual(receipt.namespace, "secret_ns")
                self.assertEqual(len(receipt.receipt_sha256), 64)

    def test_optional_numpy_zero_copy(self) -> None:
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("NumPy not installed (expected in zero-dependency mode)")

        rng = np.random.default_rng(42)
        mat = rng.standard_normal((32, 128)).astype(np.float32)
        mat /= np.linalg.norm(mat, axis=1, keepdims=True)
        with CrystalAnn.build([(i, mat[i]) for i in range(32)], bits=1) as idx:
            rep = idx.search(mat[9], top_k=3, ef_search=32)
            self.assertEqual(rep.hits[0].doc_id, 9)


if __name__ == "__main__":
    unittest.main()

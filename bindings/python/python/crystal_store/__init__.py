# SPDX-License-Identifier: MIT OR Apache-2.0
"""CrystalStore Python SDK (`crystal-store`).

Zero-dependency pure-Rust unified encrypted AI knowledge database:
- `CrystalDb`: 4-Way RRF (Private Encrypted Vault + 3-Tier LSM + 0-VRAM HDC + Disk-Backed Encrypted ANN)
- `CrystalAnn`: RaBitQ (1-bit / 4-bit) + Small-World Filtered Vamana + Zero-FP16-RAM Disk Rerank
- `MultiVecIndex`: Multimodal ColPali / ColQwen2 Late-Interaction `MaxSim`
- `CrystalVault`: Seekable `SCRYP002` XChaCha20-Poly1305 Encrypted CRUD + 1-Second Crypto-Shredding
"""

from ._ffi import CrystalStoreError, get_lib
from .ann import (
    AnnHit,
    AnnInfo,
    AnnSearchReport,
    CrystalAnn,
    MultiVecHit,
    MultiVecIndex,
    MultiVecSearchReport,
    MultiVecStats,
)
from .db import (
    AnnAttachReport,
    CrystalDb,
    DbStats,
    HdcBuildReport,
    IngestReport,
    UnifiedHit,
    UnifiedQueryReport,
    VerifyReport,
)
from .vault import CrystalVault, ShredReceipt, VaultHit, VaultRecord, VaultVerifyReport

__version__ = "0.5.0"


def native_version() -> str:
    """Return the version string compiled into the bundled Rust native library."""
    raw = get_lib().crystal_version()
    return raw.decode("utf-8") if raw else __version__


__all__ = [
    "__version__",
    "native_version",
    "CrystalStoreError",
    "CrystalDb",
    "CrystalAnn",
    "MultiVecIndex",
    "CrystalVault",
    "IngestReport",
    "HdcBuildReport",
    "AnnAttachReport",
    "UnifiedHit",
    "UnifiedQueryReport",
    "DbStats",
    "VerifyReport",
    "AnnHit",
    "AnnSearchReport",
    "AnnInfo",
    "MultiVecHit",
    "MultiVecSearchReport",
    "MultiVecStats",
    "VaultRecord",
    "VaultHit",
    "VaultVerifyReport",
    "ShredReceipt",
]

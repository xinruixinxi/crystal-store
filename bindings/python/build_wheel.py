#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Zero-dependency PEP 427 wheel builder for `crystal-store`.

Builds the pure-Rust `crystal_store_ffi` cdylib (0 external Rust crates) and
packages a universal Python 3 (`py3-none-<platform>`) wheel with zero Python
runtime dependencies.

Examples:
    python bindings/python/build_wheel.py
    python bindings/python/build_wheel.py --plat-tag manylinux_2_28_x86_64
    python bindings/python/build_wheel.py --target x86_64-apple-darwin --plat-tag macosx_10_12_x86_64
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import List, Tuple

DIST_NAME = "crystal_store"
PYPI_NAME = "crystal-store"
VERSION = "0.5.0"

CLASSIFIERS = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Developers",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: MIT License",
    "License :: OSI Approved :: Apache Software License",
    "Operating System :: Microsoft :: Windows",
    "Operating System :: POSIX :: Linux",
    "Operating System :: MacOS",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.8",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Programming Language :: Rust",
    "Topic :: Database :: Database Engines/Servers",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Security :: Cryptography",
]

KEYWORDS = (
    "vector-database,ann,rabitq,diskann,colpali,multimodal-search,"
    "encrypted-storage,xchacha20-poly1305,lsm-tree,hyperdimensional-computing,"
    "rag,ai-memory,zero-vram"
)

SUMMARY = (
    "Zero-dependency, 0 MB VRAM, pure-Rust unified encrypted AI knowledge database "
    "(CrystalDb 4-Way RRF + SCRYP002 Vault + 3-Tier LSM + 4096-Bit HDC + "
    "Disk-Backed RaBitQ/Vamana/ColPali ANN)"
)


def detect_platform_tag(target: str | None) -> str:
    if target:
        t = target.lower()
        if "x86_64-pc-windows" in t:
            return "win_amd64"
        if "aarch64-pc-windows" in t:
            return "win_arm64"
        if "aarch64-apple-darwin" in t:
            return "macosx_11_0_arm64"
        if "x86_64-apple-darwin" in t:
            return "macosx_10_12_x86_64"
        if "x86_64-unknown-linux" in t:
            return "manylinux_2_28_x86_64"
        if "aarch64-unknown-linux" in t:
            return "manylinux_2_28_aarch64"
        raise ValueError(f"Cannot infer PEP 427 platform tag for target '{target}'; pass --plat-tag")

    machine = platform.machine().lower()
    if sys.platform.startswith("win"):
        if machine in ("arm64", "aarch64"):
            return "win_arm64"
        return "win_amd64"
    if sys.platform == "darwin":
        if machine in ("arm64", "aarch64"):
            return "macosx_11_0_arm64"
        return "macosx_10_12_x86_64"
    if machine in ("arm64", "aarch64"):
        return "manylinux_2_28_aarch64"
    return "manylinux_2_28_x86_64"


def native_lib_filename(target: str | None) -> str:
    if target:
        t = target.lower()
        if "windows" in t:
            return "crystal_store_ffi.dll"
        if "apple-darwin" in t:
            return "libcrystal_store_ffi.dylib"
        return "libcrystal_store_ffi.so"
    if sys.platform.startswith("win"):
        return "crystal_store_ffi.dll"
    if sys.platform == "darwin":
        return "libcrystal_store_ffi.dylib"
    return "libcrystal_store_ffi.so"


def build_native(native_dir: Path, target: str | None, skip_cargo: bool) -> Path:
    manifest = native_dir / "Cargo.toml"
    lib_name = native_lib_filename(target)
    if target:
        artifact = native_dir / "target" / target / "release" / lib_name
    else:
        artifact = native_dir / "target" / "release" / lib_name

    if not skip_cargo:
        cmd = [
            "cargo",
            "build",
            "--release",
            "--manifest-path",
            str(manifest),
        ]
        if target:
            cmd.extend(["--target", target])
        print(f"[build_wheel] Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    if not artifact.is_file():
        raise FileNotFoundError(f"Expected compiled native library not found: {artifact}")
    return artifact


def render_metadata(readme_text: str) -> bytes:
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {PYPI_NAME}",
        f"Version: {VERSION}",
        f"Summary: {SUMMARY}",
        "Author: Xinrui InfoTech Co., Ltd.",
        "Author-email: xinrui@88.com",
        "License: MIT OR Apache-2.0",
        "Project-URL: Homepage, https://github.com/xinruixinxi/crystal-store",
        "Project-URL: Repository, https://github.com/xinruixinxi/crystal-store",
        "Project-URL: Documentation, https://github.com/xinruixinxi/crystal-store/blob/main/docs/QUICKSTART.md",
        "Project-URL: Issues, https://github.com/xinruixinxi/crystal-store/issues",
        f"Keywords: {KEYWORDS}",
    ]
    for c in CLASSIFIERS:
        lines.append(f"Classifier: {c}")
    lines.extend(
        [
            "Requires-Python: >=3.8",
            "Description-Content-Type: text/markdown",
            "",
            readme_text.replace("\r\n", "\n"),
        ]
    )
    return ("\n".join(lines)).encode("utf-8")


def render_wheel_file(tag: str) -> bytes:
    lines = [
        "Wheel-Version: 1.0",
        "Generator: crystal-store-build-wheel",
        "Root-Is-Purelib: false",
        f"Tag: {tag}",
        "",
    ]
    return ("\n".join(lines)).encode("utf-8")


def record_digest(data: bytes) -> Tuple[str, int]:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={b64}", len(data)


def write_zip_entry(zf: zipfile.ZipFile, arcname: str, data: bytes, mode: int = 0o644) -> Tuple[str, str, int]:
    zi = zipfile.ZipInfo(filename=arcname, date_time=(2026, 1, 1, 0, 0, 0))
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.create_system = 3  # Unix attributes respected by pip/unzip
    zi.external_attr = (0o100000 | mode) << 16
    zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED)
    sha, size = record_digest(data)
    return arcname, sha, size


def build_wheel(plat_tag: str | None, target: str | None, out_dir: Path, skip_cargo: bool) -> Path:
    py_root = Path(__file__).resolve().parent
    repo_root = py_root.parent.parent
    native_dir = py_root / "native"
    pkg_src = py_root / "python" / "crystal_store"
    readme_path = py_root / "README.md"

    resolved_plat = plat_tag or detect_platform_tag(target)
    wheel_tag = f"py3-none-{resolved_plat}"
    lib_path = build_native(native_dir, target, skip_cargo)

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_name = f"{DIST_NAME}-{VERSION}-{wheel_tag}.whl"
    wheel_path = out_dir / wheel_name
    dist_info = f"{DIST_NAME}-{VERSION}.dist-info"

    readme_text = readme_path.read_text(encoding="utf-8")
    records: List[Tuple[str, str, str]] = []

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Pure-Python package files
        for path in sorted(pkg_src.rglob("*")):
            if path.is_dir() or "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                continue
            rel = path.relative_to(pkg_src).as_posix()
            arcname = f"{DIST_NAME}/{rel}"
            a, sha, sz = write_zip_entry(zf, arcname, path.read_bytes(), mode=0o644)
            records.append((a, sha, str(sz)))

        # 2. Bundled native shared library
        lib_arcname = f"{DIST_NAME}/_native/{lib_path.name}"
        a, sha, sz = write_zip_entry(zf, lib_arcname, lib_path.read_bytes(), mode=0o755)
        records.append((a, sha, str(sz)))

        # 3. dist-info metadata & licenses
        meta_bytes = render_metadata(readme_text)
        a, sha, sz = write_zip_entry(zf, f"{dist_info}/METADATA", meta_bytes, mode=0o644)
        records.append((a, sha, str(sz)))

        wheel_bytes = render_wheel_file(wheel_tag)
        a, sha, sz = write_zip_entry(zf, f"{dist_info}/WHEEL", wheel_bytes, mode=0o644)
        records.append((a, sha, str(sz)))

        for lic in ("LICENSE-MIT", "LICENSE-APACHE"):
            lic_path = repo_root / lic
            if lic_path.is_file():
                a, sha, sz = write_zip_entry(
                    zf, f"{dist_info}/licenses/{lic}", lic_path.read_bytes(), mode=0o644
                )
                records.append((a, sha, str(sz)))

        # 4. RECORD (self-entry has empty hash & size per PEP 427)
        record_arcname = f"{dist_info}/RECORD"
        records.append((record_arcname, "", ""))
        record_text = "\n".join(f"{p},{h},{s}" for p, h, s in records) + "\n"
        write_zip_entry(zf, record_arcname, record_text.encode("utf-8"), mode=0o644)

    size_kb = wheel_path.stat().st_size / 1024.0
    print(f"[build_wheel] Built {wheel_path} ({size_kb:.1f} KiB, tag={wheel_tag})", flush=True)
    return wheel_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a zero-dependency PEP 427 wheel for crystal-store.")
    parser.add_argument("--plat-tag", default=None, help="Override PEP 427 platform tag (e.g. manylinux_2_28_x86_64)")
    parser.add_argument("--target", default=None, help="Optional Rust target triple (e.g. x86_64-apple-darwin)")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "dist"),
        help="Output directory for the built .whl file",
    )
    parser.add_argument("--skip-cargo", action="store_true", help="Skip cargo build and package existing binary")
    args = parser.parse_args()

    build_wheel(args.plat_tag, args.target, Path(args.out_dir), args.skip_cargo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

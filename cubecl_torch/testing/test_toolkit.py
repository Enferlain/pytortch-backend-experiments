"""Unit tests for reproducible CUDA 13.0 header discovery and validation."""

from pathlib import Path

import pytest
import torch

from cubecl_torch.runtime import toolkit


def _write_fake_headers(
    root: Path,
    *,
    cuda_version: int | None = 13000,
    with_cccl: bool = True,
    with_crt: bool = True,
) -> Path:
    inc = root / "include"
    inc.mkdir(parents=True, exist_ok=True)
    if cuda_version is not None:
        (inc / "cuda.h").write_text(f"#define CUDA_VERSION {cuda_version}\n")
    if with_cccl:
        (inc / "cccl" / "cuda").mkdir(parents=True, exist_ok=True)
        (inc / "cccl" / "cuda" / "barrier").write_text("// barrier\n")
        (inc / "cccl" / "nv").mkdir(parents=True, exist_ok=True)
        (inc / "cccl" / "nv" / "target").write_text("// target\n")
    if with_crt:
        (inc / "crt").mkdir(parents=True, exist_ok=True)
        (inc / "crt" / "mma.h").write_text("// mma\n")
    return root


def test_toolkit_discovers_valid_cuda_13_headers():
    toolkit.root.cache_clear()
    header_root = toolkit.root()
    dirs = toolkit.include_dirs()
    assert dirs == [header_root / "include", header_root / "include" / "cccl"]
    assert (header_root / "include" / "cuda.h").is_file()
    assert (header_root / "include" / "cccl" / "cuda" / "barrier").is_file()
    assert (header_root / "include" / "cccl" / "nv" / "target").is_file()
    assert (header_root / "include" / "crt" / "mma.h").is_file()
    raw, major, minor = toolkit._read_cuda_header_version(
        header_root / "include" / "cuda.h"
    )
    assert f"{major}.{minor}" == torch.version.cuda
    assert raw == major * 1000 + minor * 10


def test_validate_header_root_rejects_missing_cccl(tmp_path):
    root = _write_fake_headers(tmp_path, with_cccl=False, with_crt=True)
    with pytest.raises(RuntimeError, match="cccl"):
        toolkit.validate_header_root(root, expected_cuda="13.0")


def test_validate_header_root_rejects_missing_crt_mma(tmp_path):
    root = _write_fake_headers(tmp_path, with_cccl=True, with_crt=False)
    with pytest.raises(RuntimeError, match=r"crt/mma\.h"):
        toolkit.validate_header_root(root, expected_cuda="13.0")


def test_validate_header_root_rejects_version_mismatch(tmp_path):
    root = _write_fake_headers(tmp_path, cuda_version=13010)
    with pytest.raises(RuntimeError, match=r"13\.1.*13\.0"):
        toolkit.validate_header_root(root, expected_cuda="13.0")


def test_assemble_merged_root_combines_split_namespace_roots(tmp_path):
    base = _write_fake_headers(
        tmp_path / "base", cuda_version=13000, with_cccl=False, with_crt=False
    )
    extra = _write_fake_headers(
        tmp_path / "extra", cuda_version=None, with_cccl=True, with_crt=True
    )
    # Also test overlapping subdirectory merge (both roots contribute to crt/).
    (base / "include" / "crt").mkdir(parents=True, exist_ok=True)
    (base / "include" / "crt" / "host_defines.h").write_text("// base crt\n")
    merged = toolkit._assemble_merged_root(tmp_path / "merged", [base, extra])
    assert toolkit.validate_header_root(merged, expected_cuda="13.0") == merged
    assert (merged / "include" / "crt" / "host_defines.h").is_file()
    assert (merged / "include" / "crt" / "mma.h").is_file()


def test_override_env_is_validated(tmp_path, monkeypatch):
    bad_root = _write_fake_headers(tmp_path / "bad", with_crt=False)
    monkeypatch.setenv("CUBECL_TORCH_CUDA_HEADERS", str(bad_root))
    toolkit.root.cache_clear()
    try:
        with pytest.raises(RuntimeError, match=r"crt/mma\.h"):
            toolkit.root()
    finally:
        monkeypatch.delenv("CUBECL_TORCH_CUDA_HEADERS", raising=False)
        toolkit.root.cache_clear()

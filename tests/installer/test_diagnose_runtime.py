"""Tests for the standalone Windows runtime diagnostic helper."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
WINDOWS_DIR = ROOT / "installer" / "windows"


def _load_module(name: str, path: Path) -> ModuleType:
    """Load an installer helper directly from its source path."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DIAG = _load_module("diagnose_runtime", WINDOWS_DIR / "diagnose_runtime.py")


def _minimal_pe(imports: list[str]) -> bytes:
    """Build a minimal PE32+ image containing an import descriptor table."""
    data = bytearray(0x800)
    data[0:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, 0x40)
    data[0x40:0x44] = b"PE\0\0"
    coff = 0x44
    struct.pack_into("<HHIIIHH", data, coff, 0x8664, 1, 0, 0, 0, 240, 0x22)
    optional = coff + 20
    struct.pack_into("<H", data, optional, 0x20B)
    descriptor_rva = 0x2000
    struct.pack_into(
        "<II",
        data,
        optional + 112 + 8,
        descriptor_rva,
        20 * (len(imports) + 1),
    )
    section = optional + 240
    data[section : section + 8] = b".rdata\0\0"
    struct.pack_into("<IIII", data, section + 8, 0x400, 0x2000, 0x400, 0x400)
    string_rva = 0x2200
    for index, name in enumerate(imports):
        struct.pack_into("<IIIII", data, 0x400 + index * 20, 0, 0, 0, string_rva, 0)
        encoded = name.encode("ascii") + b"\0"
        string_offset = 0x400 + (string_rva - 0x2000)
        data[string_offset : string_offset + len(encoded)] = encoded
        string_rva += len(encoded)
    return bytes(data)


def test_parse_pe_imports_reads_import_names() -> None:
    """PE import and descriptor parsing returns the imported DLL names."""
    image = _minimal_pe(["KERNEL32.dll", "msvcp140_atomic_wait.dll"])
    assert DIAG.parse_pe_imports(image) == [
        "KERNEL32.dll",
        "msvcp140_atomic_wait.dll",
    ]


def test_parse_pe_imports_rejects_non_pe() -> None:
    """Non-PE data raises a clear ValueError."""
    with pytest.raises(ValueError, match="MZ"):
        DIAG.parse_pe_imports(b"not a PE image")


def test_is_system_api_set() -> None:
    """Windows API-set DLL names are ignored as synthetic system imports."""
    assert DIAG._is_system_api_set("api-ms-win-crt-runtime-l1-1-0.dll")
    assert DIAG._is_system_api_set("ext-ms-win-foo.dll")
    assert not DIAG._is_system_api_set("msvcp140_atomic_wait.dll")


def test_find_dll_prefers_declared_search_order(tmp_path: Path) -> None:
    """The first directory in search order provides the DLL."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (second / "cudnn64_9.dll").write_bytes(b"second")
    assert DIAG._find_dll("cudnn64_9.dll", [first, second]) == (
        second / "cudnn64_9.dll"
    )
    (first / "cudnn64_9.dll").write_bytes(b"first")
    assert DIAG._find_dll("cudnn64_9.dll", [first, second]) == (first / "cudnn64_9.dll")
    assert DIAG._find_dll("missing.dll", [first, second]) is None


def test_allowed_environment_filters_secret_values() -> None:
    """The report keeps DLL-related variables and omits unrelated secrets."""
    environment = DIAG._allowed_environment(
        {
            "PATH": r"C:\Windows\System32",
            "SystemRoot": r"C:\Windows",
            "CUDA_PATH": r"C:\CUDA",
            "UV_HTTP_TIMEOUT": "900",
            "OPENAI_API_KEY": "secret",
            "GITHUB_TOKEN": "secret",
        }
    )
    assert environment["SystemRoot"] == r"C:\Windows"
    assert environment["CUDA_PATH"] == r"C:\CUDA"
    assert environment["UV_HTTP_TIMEOUT"] == "900"
    assert "OPENAI_API_KEY" not in environment
    assert "GITHUB_TOKEN" not in environment


def test_collect_site_package_versions_reads_relevant_metadata(tmp_path: Path) -> None:
    """Only runtime-relevant installed distribution versions are summarized."""
    site = tmp_path / "Lib" / "site-packages"
    for dist_name, metadata_name, version in [
        ("torch-2.16.0.dist-info", "torch", "2.16.0+cu132"),
        ("msvc_runtime-14.51.36231.dist-info", "msvc_runtime", "14.51.36231"),
        ("unrelated-1.0.dist-info", "unrelated", "1.0"),
    ]:
        dist = site / dist_name
        dist.mkdir(parents=True)
        (dist / "METADATA").write_text(
            f"Metadata-Version: 2.4\nName: {metadata_name}\nVersion: {version}\n",
            encoding="utf-8",
        )
    versions = DIAG._collect_site_package_versions(tmp_path)
    assert versions == {
        "torch": "2.16.0+cu132",
        "msvc_runtime": "14.51.36231",
    }


def test_analyze_pe_dependencies_reports_missing_and_unsearched(
    tmp_path: Path,
) -> None:
    """Imports absent or outside the observed search dirs are reported separately."""
    env_dir = tmp_path / "env"
    app_dir = tmp_path / "GALLOP"
    torch_lib = env_dir / "Lib" / "site-packages" / "torch" / "lib"
    cudnn_bin = env_dir / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin"
    torch_lib.mkdir(parents=True)
    cudnn_bin.mkdir(parents=True)
    (torch_lib / "torch_python.dll").write_bytes(
        _minimal_pe(["cudnn64_9.dll", "missing_dependency.dll"])
    )
    (cudnn_bin / "cudnn64_9.dll").write_bytes(_minimal_pe([]))
    (env_dir / "Scripts").mkdir(parents=True)
    app_dir.mkdir()
    probe_data: dict[str, Any] = {
        "process_executable": str(env_dir / "Scripts" / "python.exe"),
        "add_dll_directory_calls": [],
        "system_dirs": [],
        "path_dirs": [],
        "cwd": str(app_dir),
    }
    report = DIAG.analyze_pe_dependencies(env_dir, app_dir, probe_data)
    assert any(item["import"] == "missing_dependency.dll" for item in report["missing"])
    assert any(
        item["import"] == "cudnn64_9.dll" for item in report["not_on_search_path"]
    )
    key_rows = report["key_modules"][str(torch_lib / "torch_python.dll")]
    statuses = {row["import"]: row["status"] for row in key_rows}
    assert statuses["cudnn64_9.dll"] == "not_on_search_path"
    assert statuses["missing_dependency.dll"] == "missing"


def test_loader_probe_reports_platform_guard(tmp_path: Path) -> None:
    """Loader probe returns JSON even when run outside Windows."""
    output = tmp_path / "loader.json"
    assert DIAG._loader_probe_main(output) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    if sys.platform == "win32":
        assert payload["ok"] is True
    else:
        assert payload["ok"] is False
        assert "only runs on Windows" in payload["error"]


def test_probe_records_import_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probe mode writes JSON even when importing the targets fails."""

    def fail_import(name: str) -> Any:
        """Simulate a failing runtime import."""
        raise ImportError(f"simulated failure importing {name}")

    monkeypatch.setattr(DIAG.importlib, "import_module", fail_import)
    output = tmp_path / "probe.json"
    assert DIAG._probe_main(output) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["imports"][0]["module"] == "torch"
    assert payload["imports"][0]["ok"] is False
    assert "simulated failure importing torch" in payload["imports"][0]["error"]
    assert payload["executable"] == sys.executable

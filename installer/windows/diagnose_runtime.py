"""Collect a standalone diagnostic report for a GALLOP Windows runtime.

This script does not change GALLOP or the installer. It creates or reuses a
separate diagnostic environment (``env.diag`` by default), runs the same pinned
package install command as the installer, probes ``import torch`` and
``gallop-ui.exe --help`` from inside that environment, and walks the PE import
tables of Torch/NVIDIA DLLs against the actual DLL search directories observed
during the probe.

It is standard-library-only so it can run with the bundled Python runtime even
when GALLOP's own environment is broken.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

SYSTEM_API_PREFIXES = ("api-ms-win-", "ext-ms-")
KEY_VC_DLLS = (
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "vcruntime140_threads.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
    "concrt140.dll",
)
KEY_CUDA_DLLS = (
    "cudnn64_9.dll",
    "cudart64_13.dll",
    "cublas64_13.dll",
    "cublasLt64_13.dll",
    "nvJitLink_130_0.dll",
    "nvrtc64_130_0.dll",
    "cufft64_12.dll",
    "curand64_10.dll",
    "cusolver64_12.dll",
    "cusparse64_12.dll",
    "cupti64_2026.1.2.dll",
    "nvToolsExt64_1.dll",
)
ALLOWED_ENV_PREFIXES = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "CUDA",
    "CUDNN",
    "NVIDIA",
    "NVTOOLSEXT",
    "VIRTUAL_ENV",
    "PYTHON",
    "UV_",
    "VC",
)
MAX_COMMAND_OUTPUT_CHARS = 400_000


def parse_pe_imports(data: bytes) -> list[str]:
    """Return DLL names imported by a PE32/PE32+ image, including delay imports."""
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError("not a PE image (missing MZ header)")
    pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_offset + 24 > len(data) or data[pe_offset : pe_offset + 4] != b"PE\0\0":
        raise ValueError("invalid PE signature")
    coff = pe_offset + 4
    _machine, section_count, _ts, _sym, _nsym, opt_size, _chars = struct.unpack_from(
        "<HHIIIHH", data, coff
    )
    opt = coff + 20
    if opt + 2 > len(data):
        raise ValueError("truncated optional header")
    magic = struct.unpack_from("<H", data, opt)[0]
    if magic == 0x20B:  # PE32+
        data_dir_offset = opt + 112
        import_dir_index = 1
        delay_dir_index = 13
    elif magic == 0x10B:  # PE32
        data_dir_offset = opt + 96
        import_dir_index = 1
        delay_dir_index = 13
    else:
        raise ValueError(f"unsupported PE optional-header magic 0x{magic:04x}")

    sections_offset = opt + opt_size
    sections: list[tuple[int, int, int, int]] = []
    for index in range(section_count):
        entry = sections_offset + index * 40
        if entry + 40 > len(data):
            break
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, entry + 8)
        sections.append((vaddr, vsize, raw_ptr, raw_size))

    def rva_to_offset(rva: int) -> int | None:
        for vaddr, vsize, raw_ptr, raw_size in sections:
            span = max(vsize, raw_size)
            if vaddr <= rva < vaddr + span:
                offset = raw_ptr + (rva - vaddr)
                if 0 <= offset < len(data):
                    return offset
        if 0 <= rva < len(data):
            return rva
        return None

    def read_c_string(offset: int) -> str:
        end = data.find(b"\0", offset, min(len(data), offset + 512))
        if end < 0:
            end = min(len(data), offset + 512)
        return data[offset:end].decode("ascii", errors="replace")

    def directory(index: int) -> tuple[int, int]:
        entry = data_dir_offset + index * 8
        if entry + 8 > len(data):
            return 0, 0
        rva, size = struct.unpack_from("<II", data, entry)
        return rva, size

    names: list[str] = []

    def add_name(name: str) -> None:
        if name and name not in names:
            names.append(name)

    import_rva, _import_size = directory(import_dir_index)
    if import_rva:
        offset = rva_to_offset(import_rva)
        if offset is not None:
            for index in range(512):
                desc = offset + index * 20
                if desc + 20 > len(data):
                    break
                fields = struct.unpack_from("<IIIII", data, desc)
                if not any(fields):
                    break
                name_rva = fields[3]
                if name_rva:
                    name_offset = rva_to_offset(name_rva)
                    if name_offset is not None:
                        add_name(read_c_string(name_offset))

    delay_rva, _delay_size = directory(delay_dir_index)
    if delay_rva:
        offset = rva_to_offset(delay_rva)
        if offset is not None:
            for index in range(512):
                desc = offset + index * 32
                if desc + 32 > len(data):
                    break
                fields = struct.unpack_from("<IIIIIIII", data, desc)
                if not any(fields):
                    break
                name_rva = fields[1]
                if name_rva:
                    name_offset = rva_to_offset(name_rva)
                    if name_offset is not None:
                        add_name(read_c_string(name_offset))
    return names


def _normalise_dirs(paths: Sequence[str | Path]) -> list[Path]:
    """Return unique directories in order, preserving their original spelling."""
    result: list[Path] = []
    seen: set[str] = set()
    for raw in paths:
        if not raw:
            continue
        path = Path(raw)
        key = os.path.normcase(str(path))
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def _find_dll(name: str, directories: Sequence[Path]) -> Path | None:
    """Find a DLL by basename in the supplied directories, first match wins."""
    for directory in directories:
        try:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _is_system_api_set(name: str) -> bool:
    """Return True for Windows API-set pseudo-DLLs resolved by the OS."""
    return name.lower().startswith(SYSTEM_API_PREFIXES)


def _format_command_output(result: Mapping[str, Any]) -> str:
    """Format captured command output for the plain-text report."""
    lines = [
        "$ " + " ".join(str(part) for part in result.get("command", [])),
        f"exit_code={result.get('exit_code')} timed_out={result.get('timed_out')} "
        f"duration_seconds={result.get('duration_seconds', 0):.2f}",
    ]
    output = str(result.get("output", ""))
    if len(output) > MAX_COMMAND_OUTPUT_CHARS:
        output = output[:MAX_COMMAND_OUTPUT_CHARS] + "\n...[output truncated]...\n"
    if output:
        lines.append(output.rstrip())
    return "\n".join(lines)


def _run_capture(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    timeout: float,
) -> dict[str, Any]:
    """Run a command and capture combined output and timing."""
    started = time.monotonic()
    try:
        completed = subprocess.run(
            list(command),
            cwd=str(cwd),
            env=dict(env) if env is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            check=False,
            timeout=timeout,
        )
        return {
            "command": [str(part) for part in command],
            "exit_code": completed.returncode,
            "timed_out": False,
            "duration_seconds": time.monotonic() - started,
            "output": completed.stdout or "",
        }
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        return {
            "command": [str(part) for part in command],
            "exit_code": None,
            "timed_out": True,
            "duration_seconds": time.monotonic() - started,
            "output": output + f"\n[timed out after {timeout:.0f} seconds]",
        }


def _allowed_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """Return non-secret environment variables relevant to DLL discovery."""
    result: dict[str, str] = {}
    for key, value in sorted(environ.items()):
        upper = key.upper()
        if any(upper.startswith(prefix) for prefix in ALLOWED_ENV_PREFIXES):
            result[key] = value
    return result


def _process_executable_path() -> str:
    """Return the current process image path on Windows, else sys.executable."""
    if os.name == "nt":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            get_name = kernel32.GetModuleFileNameW
            get_name.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
            get_name.restype = ctypes.c_uint32
            buffer = ctypes.create_unicode_buffer(32768)
            length = get_name(None, buffer, len(buffer))
            if length:
                return buffer.value
        except Exception:
            pass
    return sys.executable


def _read_pyvenv_cfg(env_dir: Path) -> str:
    """Read a venv's pyvenv.cfg text, returning empty text when absent."""
    path = env_dir / "pyvenv.cfg"
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _collect_site_package_versions(env_dir: Path) -> dict[str, str]:
    """Collect versions of runtime-relevant installed distributions."""
    site = env_dir / "Lib" / "site-packages"
    wanted_prefixes = (
        "torch",
        "msvc",
        "cuda",
        "triton",
        "gallop",
        "nvidia-",
    )
    versions: dict[str, str] = {}
    if not site.is_dir():
        return versions
    for dist_info in sorted(site.glob("*.dist-info")):
        metadata = dist_info / "METADATA"
        name = ""
        version = ""
        try:
            for line in metadata.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if line.startswith("Name: "):
                    name = line[6:].strip()
                elif line.startswith("Version: "):
                    version = line[9:].strip()
                if name and version:
                    break
        except OSError:
            continue
        lowered = name.lower()
        if name and any(lowered.startswith(prefix) for prefix in wanted_prefixes):
            versions[name] = version
    return versions


def _probe_main(output_path: Path | None) -> int:
    """Run inside the diagnostic environment and record import/DLL behaviour."""
    import_records: list[dict[str, Any]] = []
    add_dll_calls: list[dict[str, Any]] = []
    handles: list[Any] = []

    original_add_dll_directory = getattr(os, "add_dll_directory", None)
    if original_add_dll_directory is not None:

        def wrapped_add_dll_directory(path: str) -> Any:
            record: dict[str, Any] = {"path": str(path), "ok": False, "error": ""}
            try:
                handle = original_add_dll_directory(path)
                record["ok"] = True
                handles.append(handle)
                return handle
            except Exception as exc:  # noqa: BLE001 - diagnostic capture
                record["error"] = repr(exc)
                raise
            finally:
                add_dll_calls.append(record)

        os.add_dll_directory = wrapped_add_dll_directory  # type: ignore[assignment]

    caught_warnings: list[dict[str, str]] = []
    with warnings.catch_warnings(record=True) as warning_records:
        warnings.simplefilter("always")
        for module_name in ("torch", "gallop", "gallop.ui.server"):
            record: dict[str, Any] = {"module": module_name, "ok": False}
            started = time.monotonic()
            try:
                module = importlib.import_module(module_name)
                record["ok"] = True
                record["file"] = str(getattr(module, "__file__", "") or "")
                if module_name == "torch":
                    record["version"] = str(getattr(module, "__version__", ""))
                    try:
                        record["torch_version_cuda"] = str(
                            getattr(getattr(module, "version", None), "cuda", "")
                        )
                    except Exception as exc:  # noqa: BLE001
                        record["torch_version_cuda_error"] = repr(exc)
                    try:
                        record["cuda_is_available"] = bool(
                            module.cuda.is_available()  # type: ignore[attr-defined]
                        )
                    except Exception as exc:  # noqa: BLE001
                        record["cuda_is_available_error"] = repr(exc)
            except BaseException as exc:  # noqa: BLE001 - must capture loader failures
                record["error"] = repr(exc)
                record["traceback"] = traceback.format_exc()
                record["duration_seconds"] = time.monotonic() - started
                import_records.append(record)
                break
            record["duration_seconds"] = time.monotonic() - started
            import_records.append(record)
        caught_warnings = [
            {
                "category": item.category.__name__,
                "message": str(item.message),
                "filename": item.filename,
                "lineno": item.lineno,
            }
            for item in warning_records
        ]

    vc_probe: list[dict[str, Any]] = []
    for dll_name in KEY_VC_DLLS:
        item: dict[str, Any] = {"name": dll_name, "ok": False}
        try:
            win_dll = getattr(ctypes, "WinDLL", None)
            if win_dll is not None:
                library = win_dll(dll_name)
                item["ok"] = True
                item["handle"] = int(getattr(library, "_handle", 0) or 0)
            else:
                item["error"] = "ctypes.WinDLL unavailable on this platform"
        except Exception as exc:  # noqa: BLE001
            item["error"] = repr(exc)
        vc_probe.append(item)

    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    payload: dict[str, Any] = {
        "ok": True,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python_version": sys.version,
        "executable": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "process_executable": _process_executable_path(),
        "sys_path": sys.path,
        "pyvenv_cfg": _read_pyvenv_cfg(Path(sys.prefix)),
        "environment": _allowed_environment(os.environ),
        "add_dll_directory_calls": add_dll_calls,
        "imports": import_records,
        "warnings": caught_warnings,
        "vc_dll_probe": vc_probe,
        "system_dirs": [
            str(Path(system_root) / "System32"),
            str(Path(system_root)),
        ],
        "path_dirs": [
            entry for entry in os.environ.get("PATH", "").split(os.pathsep) if entry
        ],
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if output_path is not None:
        output_path.write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")
    return 0


def _import_test_main(prepend_dirs: Sequence[str]) -> int:
    """Try importing torch in a fresh process, optionally adding DLL dirs."""
    handles: list[Any] = []
    add_directory = getattr(os, "add_dll_directory", None)
    for raw in prepend_dirs:
        if not raw or add_directory is None:
            continue
        try:
            handles.append(add_directory(raw))
        except OSError as exc:
            sys.stdout.write(f"add_dll_directory failed for {raw}: {exc}\n")
    try:
        import torch

        sys.stdout.write(
            "IMPORT_OK torch="
            + str(getattr(torch, "__version__", ""))
            + " torch_file="
            + str(getattr(torch, "__file__", ""))
            + "\n"
        )
        return 0
    except BaseException:
        sys.stdout.write(traceback.format_exc())
        return 1


def _loader_probe_main(output_path: Path | None) -> int:
    """Load Torch/NVIDIA/VC DLLs directly to capture Windows loader errors."""
    payload: dict[str, Any] = {
        "ok": False,
        "platform": sys.platform,
        "executable": sys.executable,
        "process_executable": _process_executable_path(),
        "added_directories": [],
        "add_directory_errors": [],
        "load_results": [],
        "failed_loads": [],
    }
    if os.name != "nt":
        payload["error"] = "loader probe only runs on Windows"
    else:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        load_library = kernel32.LoadLibraryExW
        load_library.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint32]
        load_library.restype = ctypes.c_void_p
        flags = 0x00001100  # DLL_LOAD_DIR | DEFAULT_DIRS

        def try_load(path: Path) -> dict[str, Any]:
            """Load one DLL/pyd by absolute path and capture Win32 errors."""
            handle = load_library(str(path), None, flags)
            if handle:
                return {
                    "path": str(path),
                    "ok": True,
                    "error_code": 0,
                    "error": "",
                }
            code = int(ctypes.get_last_error())
            try:
                formatter = getattr(ctypes, "FormatError", None)
                message = (
                    formatter(code) if formatter is not None else os.strerror(code)
                )
            except Exception:  # noqa: BLE001
                message = str(code)
            return {
                "path": str(path),
                "ok": False,
                "error_code": code,
                "error": str(message),
            }

        env_dir = Path(sys.prefix)
        site = env_dir / "Lib" / "site-packages"
        torch_lib = site / "torch" / "lib"
        nvidia_cuda_bin = site / "nvidia" / "cu13" / "bin" / "x86_64"
        nvidia_cudnn_bin = site / "nvidia" / "cudnn" / "bin"
        for directory in (torch_lib, nvidia_cuda_bin, nvidia_cudnn_bin):
            if not directory.is_dir():
                continue
            try:
                add_directory = getattr(os, "add_dll_directory", None)
                if add_directory is not None:
                    add_directory(str(directory))
                payload["added_directories"].append(str(directory))
            except OSError as exc:
                payload["add_directory_errors"].append(
                    {"path": str(directory), "error": repr(exc)}
                )

        targets: list[Path] = []
        nvidia_dir = site / "nvidia"
        if nvidia_dir.is_dir():
            targets.extend(sorted(nvidia_dir.glob("**/*.dll")))
        if torch_lib.is_dir():
            targets.extend(sorted(torch_lib.glob("*.dll")))
        if (site / "torch").is_dir():
            targets.extend(sorted((site / "torch").glob("_C*.pyd")))
        for path in targets:
            result = try_load(path)
            payload["load_results"].append(result)
            if not result["ok"]:
                payload["failed_loads"].append(result)

        system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        vc_results: list[dict[str, Any]] = []
        for name in KEY_VC_DLLS:
            for base in (system_root / "System32", env_dir / "Scripts", env_dir):
                candidate = base / name
                if candidate.is_file():
                    vc_results.append(try_load(candidate))
        payload["vc_load_results"] = vc_results
        payload["ok"] = True
        for result in vc_results:
            if not result["ok"]:
                payload["failed_loads"].append(result)

    text = json.dumps(payload, indent=2, sort_keys=True)
    if output_path is not None:
        output_path.write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")
    return 0


def _run_import_experiments(
    env_dir: Path, app_dir: Path, env_python: Path
) -> dict[str, Any]:
    """Test import outcomes under targeted environment/DLL-path variations."""
    script = str(Path(__file__).resolve())
    base_command = [str(env_python), script, "--import-test"]
    results: dict[str, Any] = {}

    def run_experiment(
        name: str,
        *,
        env: Mapping[str, str] | None = None,
        prepend_dir: Path | None = None,
    ) -> None:
        """Run one fresh-process import test and record its output."""
        command = list(base_command)
        if prepend_dir is not None:
            command.extend(["--prepend-dll-dir", str(prepend_dir)])
        result = _run_capture(
            command,
            cwd=app_dir,
            env=env,
            timeout=300,
        )
        output = str(result.get("output", ""))
        if len(output) > 20000:
            output = output[-20000:]
        result["output"] = output
        results[name] = result

    run_experiment("baseline")
    run_experiment("add_env_scripts", prepend_dir=env_dir / "Scripts")

    stripped_env = dict(os.environ)
    for key in list(stripped_env):
        upper = key.upper()
        if upper.startswith(("CUDA_PATH", "NVTOOLSEXT_PATH")):
            stripped_env.pop(key, None)
    path_entries = []
    for entry in stripped_env.get("PATH", "").split(os.pathsep):
        upper = entry.upper()
        if entry and "CUDA" not in upper and "NVIDIA" not in upper:
            path_entries.append(entry)
    stripped_env["PATH"] = os.pathsep.join(path_entries)
    run_experiment("strip_cuda_nvidia_path", env=stripped_env)
    run_experiment(
        "add_env_scripts_strip_cuda_nvidia_path",
        env=stripped_env,
        prepend_dir=env_dir / "Scripts",
    )
    return results


def _load_installer_helpers(app_dir: Path) -> tuple[Any, Any]:
    """Import detect_profile/setup_runtime from the installed payload."""
    candidates = [
        app_dir / "tools",
        Path(__file__).resolve().parent,
    ]
    for candidate in candidates:
        if (candidate / "setup_runtime.py").is_file():
            sys.path.insert(0, str(candidate))
            break
    else:
        raise FileNotFoundError(
            f"setup_runtime.py not found under {app_dir / 'tools'} or script directory"
        )
    import detect_profile  # type: ignore[import-not-found]
    import setup_runtime  # type: ignore[import-not-found]

    return detect_profile, setup_runtime


def _has_torch_environment(env_dir: Path) -> bool:
    """Return True when env_dir looks like a complete GALLOP environment."""
    if os.name == "nt":
        python_path = env_dir / "Scripts" / "python.exe"
    else:
        python_path = env_dir / "bin" / "python"
    return (
        python_path.is_file() and (env_dir / "Lib" / "site-packages" / "torch").is_dir()
    )


def _create_diagnostic_environment(
    app_dir: Path,
    env_dir: Path,
    profile_name: str,
    *,
    recreate: bool,
) -> tuple[list[str], str]:
    """Create a preserved diagnostic environment using the installer command."""
    if _has_torch_environment(env_dir) and not recreate:
        return ["Reusing existing diagnostic environment: " + str(env_dir)], "reused"

    _detect_profile, setup_runtime = _load_installer_helpers(app_dir)
    plan = setup_runtime.build_install_plan(
        app_dir,
        profile_name=profile_name,
        log_path=app_dir / "logs" / "diagnose-install.log",
    )
    plan = replace(
        plan, env_dir=env_dir, log_path=app_dir / "logs" / "diagnose-install.log"
    )
    uv_env = setup_runtime.uv_environment()
    lines = [
        f"Creating diagnostic environment at {env_dir}",
        f"Resolved profile: {plan.profile.profile_id}",
        f"Torch requirement: {plan.profile.torch_requirement}",
    ]
    venv_command = [
        str(plan.uv_executable),
        "venv",
        "--no-config",
        "--relocatable",
        "--clear",
        "--python",
        str(plan.python_executable),
        str(env_dir),
    ]
    lines.append("Running: " + " ".join(venv_command))
    venv_result = _run_capture(
        venv_command,
        cwd=app_dir,
        env=uv_env,
        timeout=300,
    )
    lines.append(_format_command_output(venv_result))
    if venv_result["exit_code"] != 0:
        return lines, "venv_failed"
    env_python = setup_runtime.environment_python(env_dir)
    install_command = setup_runtime.build_uv_install_command(plan, env_python)
    lines.append("Running: " + " ".join(install_command))
    install_result = _run_capture(
        install_command,
        cwd=app_dir,
        env=uv_env,
        timeout=3600,
    )
    lines.append(_format_command_output(install_result))
    return lines, "created" if install_result["exit_code"] == 0 else "install_failed"


def _collect_runtime_files(
    env_dir: Path, app_dir: Path, probe_data: Mapping[str, Any]
) -> dict[str, Any]:
    """Record presence and sizes of key DLLs and environment files."""
    environment = probe_data.get("environment", {})
    if not isinstance(environment, Mapping):
        environment = {}
    system_root = str(
        environment.get("SystemRoot") or os.environ.get("SystemRoot", r"C:\Windows")
    )
    system32 = Path(system_root) / "System32"
    windows_dir = Path(system_root)
    torch_lib = env_dir / "Lib" / "site-packages" / "torch" / "lib"
    nvidia_cudnn = env_dir / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin"
    search_places = _normalise_dirs(
        [
            system32,
            windows_dir,
            env_dir / "Scripts",
            env_dir,
            env_dir / "Library" / "bin",
            torch_lib,
            nvidia_cudnn,
            app_dir / "python",
            app_dir / "python" / "DLLs",
        ]
    )
    found: dict[str, list[dict[str, Any]]] = {}
    for name in (*KEY_VC_DLLS, *KEY_CUDA_DLLS):
        matches: list[dict[str, Any]] = []
        for directory in search_places:
            candidate = directory / name
            if candidate.is_file():
                try:
                    size = candidate.stat().st_size
                except OSError:
                    size = -1
                matches.append({"path": str(candidate), "size": size})
        found[name] = matches
    scripts_dlls: list[str] = []
    scripts = env_dir / "Scripts"
    if scripts.is_dir():
        try:
            scripts_dlls = sorted(
                path.name
                for path in scripts.iterdir()
                if path.is_file() and path.suffix.lower() in {".dll", ".pyd"}
            )
        except OSError:
            pass
    torch_lib_dlls: list[str] = []
    if torch_lib.is_dir():
        try:
            torch_lib_dlls = sorted(
                path.name
                for path in torch_lib.iterdir()
                if path.suffix.lower() == ".dll"
            )
        except OSError:
            pass
    return {
        "key_dll_search_places": [str(path) for path in search_places],
        "key_dlls": found,
        "scripts_dlls": scripts_dlls,
        "torch_lib_dlls": torch_lib_dlls,
    }


def _build_search_dirs(
    env_dir: Path,
    app_dir: Path,
    probe_data: Mapping[str, Any],
) -> list[Path]:
    """Build the ordered DLL search directories reported by the live probe."""
    raw: list[str | Path] = []
    process_executable = probe_data.get("process_executable")
    if process_executable:
        raw.append(Path(str(process_executable)).parent)
    for call in probe_data.get("add_dll_directory_calls", []):
        if isinstance(call, Mapping) and call.get("ok"):
            raw.append(str(call.get("path", "")))
    raw.extend(probe_data.get("system_dirs", []))
    raw.extend(probe_data.get("path_dirs", []))
    raw.extend(
        [
            probe_data.get("cwd", ""),
            env_dir / "Scripts",
            env_dir / "bin",
            env_dir,
            env_dir / "Library" / "bin",
            app_dir / "python",
            app_dir / "python" / "DLLs",
        ]
    )
    return _normalise_dirs(raw)


def _collect_pe_files(env_dir: Path) -> list[Path]:
    """List Torch/NVIDIA PE binaries to inspect."""
    site = env_dir / "Lib" / "site-packages"
    files: list[Path] = []
    torch_dir = site / "torch"
    if torch_dir.is_dir():
        files.extend(sorted(torch_dir.glob("_C*.pyd")))
        torch_lib = torch_dir / "lib"
        if torch_lib.is_dir():
            files.extend(sorted(torch_lib.glob("*.dll")))
    nvidia = site / "nvidia"
    if nvidia.is_dir():
        files.extend(sorted(nvidia.glob("**/*.dll")))
    files.extend(sorted(site.glob("msvc_runtime*.pyd")))
    unique: list[Path] = []
    seen: set[str] = set()
    for path in files:
        key = os.path.normcase(str(path))
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _collect_env_dll_map(env_dir: Path) -> dict[str, list[Path]]:
    """Map lowercase DLL basenames to locations under the environment."""
    site = env_dir / "Lib" / "site-packages"
    roots = [
        site / "torch" / "lib",
        site / "nvidia",
        site / "msvc_runtime",
        env_dir / "Scripts",
        env_dir,
    ]
    mapping: dict[str, list[Path]] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.glob("**/*.dll")):
            mapping.setdefault(path.name.lower(), []).append(path)
    return mapping


def analyze_pe_dependencies(
    env_dir: Path,
    app_dir: Path,
    probe_data: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve PE imports of Torch/NVIDIA DLLs against observed search dirs."""
    search_dirs = _build_search_dirs(env_dir, app_dir, probe_data)
    env_dll_map = _collect_env_dll_map(env_dir)
    pe_files = _collect_pe_files(env_dir)
    missing: list[dict[str, str]] = []
    not_on_search_path: list[dict[str, str]] = []
    key_modules: dict[str, list[dict[str, str]]] = {}
    parse_errors: list[str] = []
    scanned = 0
    key_names = {"torch_python.dll"}
    key_names.update(
        path.name.lower() for path in pe_files if path.name.lower().startswith("_c")
    )
    for pe_file in pe_files:
        try:
            data = pe_file.read_bytes()
            imports = parse_pe_imports(data)
        except Exception as exc:  # noqa: BLE001 - report every unreadable binary
            parse_errors.append(f"{pe_file}: {exc}")
            continue
        scanned += 1
        importer_dirs = _normalise_dirs([pe_file.parent, *search_dirs])
        key_rows: list[dict[str, str]] = []
        for imported in imports:
            if _is_system_api_set(imported):
                continue
            resolved = _find_dll(imported, importer_dirs)
            if resolved is not None:
                status = "resolved"
                detail = str(resolved)
            else:
                alternatives = env_dll_map.get(imported.lower(), [])
                if alternatives:
                    status = "not_on_search_path"
                    detail = "; ".join(str(path) for path in alternatives)
                    not_on_search_path.append(
                        {
                            "module": str(pe_file),
                            "import": imported,
                            "found_at": detail,
                        }
                    )
                else:
                    status = "missing"
                    detail = ""
                    missing.append({"module": str(pe_file), "import": imported})
            if pe_file.name.lower() in key_names:
                key_rows.append(
                    {"import": imported, "status": status, "detail": detail}
                )
        if key_rows:
            key_modules[str(pe_file)] = key_rows
    return {
        "search_dirs": [str(path) for path in search_dirs],
        "scanned_file_count": scanned,
        "parse_errors": parse_errors,
        "missing": missing,
        "not_on_search_path": not_on_search_path,
        "key_modules": key_modules,
    }


def _collect_payload_summary(app_dir: Path) -> dict[str, Any]:
    """Record what installer payload and runtime artifacts are present."""
    wheels = sorted(str(path) for path in (app_dir / "wheel").glob("gallop-*.whl"))
    tools = sorted(str(path) for path in (app_dir / "tools").glob("*"))
    runtime_json = app_dir / "runtime.json"
    runtime_text = ""
    if runtime_json.is_file():
        try:
            runtime_text = runtime_json.read_text(encoding="utf-8", errors="replace")
        except OSError:
            runtime_text = ""
    return {
        "app_dir": str(app_dir),
        "payload_files": {
            "python": str(app_dir / "python" / "python.exe"),
            "python_exists": (app_dir / "python" / "python.exe").is_file(),
            "uv": str(app_dir / "uv.exe"),
            "uv_exists": (app_dir / "uv.exe").is_file(),
            "wheels": wheels,
            "tools": tools,
            "icon_exists": (app_dir / "gallop.ico").is_file(),
        },
        "runtime_json_text": runtime_text,
        "env_exists": (app_dir / "env").exists(),
        "env_old_exists": (app_dir / "env.old").exists(),
        "env_new_exists": (app_dir / "env.new").exists(),
    }


def _run_console_script_check(env_dir: Path, app_dir: Path) -> dict[str, Any]:
    """Run the installed gallop-ui console script with --help."""
    if os.name == "nt":
        script = env_dir / "Scripts" / "gallop-ui.exe"
    else:
        script = env_dir / "bin" / "gallop-ui"
    if not script.is_file():
        return {
            "command": [str(script), "--help"],
            "exit_code": None,
            "timed_out": False,
            "duration_seconds": 0.0,
            "output": f"console script missing: {script}",
        }
    return _run_capture(
        [str(script), "--help"],
        cwd=app_dir,
        timeout=600,
    )


def _write_report(
    output_path: Path,
    *,
    app_dir: Path,
    env_dir: Path,
    profile_requested: str,
    install_lines: Sequence[str],
    install_state: str,
    payload_summary: Mapping[str, Any],
    env_versions: Mapping[str, str],
    pyvenv_cfg: str,
    probe_output: Mapping[str, Any],
    probe_process: Mapping[str, Any],
    loader_probe: Mapping[str, Any],
    loader_process: Mapping[str, Any],
    import_experiments: Mapping[str, Any],
    console_result: Mapping[str, Any],
    runtime_files: Mapping[str, Any],
    pe_report: Mapping[str, Any],
) -> None:
    """Write the full plain-text diagnostic report and JSON summary."""
    summary_probe_imports = [
        {
            "module": item.get("module"),
            "ok": item.get("ok"),
            "error": item.get("error", ""),
        }
        for item in probe_output.get("imports", [])
        if isinstance(item, Mapping)
    ]
    summary = {
        "app_dir": str(app_dir),
        "env_dir": str(env_dir),
        "profile_requested": profile_requested,
        "install_state": install_state,
        "payload": payload_summary,
        "env_versions": env_versions,
        "probe_imports": summary_probe_imports,
        "probe_warnings": probe_output.get("warnings", []),
        "loader_failed_loads": loader_probe.get("failed_loads", []),
        "import_experiments": {
            name: {
                "exit_code": result.get("exit_code"),
                "ok": result.get("exit_code") == 0,
                "last_output": str(result.get("output", "")).strip().splitlines()[-3:],
            }
            for name, result in import_experiments.items()
            if isinstance(result, Mapping)
        },
        "console_exit_code": console_result.get("exit_code"),
        "pe_missing": pe_report.get("missing", []),
        "pe_not_on_search_path": pe_report.get("not_on_search_path", []),
        "pe_search_dirs": pe_report.get("search_dirs", []),
    }
    lines = [
        "GALLOP Windows runtime diagnosis",
        "=" * 34,
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Host: {platform.platform()} ({platform.machine()})",
        f"App dir: {app_dir}",
        f"Diagnostic env dir: {env_dir}",
        f"Profile requested: {profile_requested}",
        f"Environment state: {install_state}",
        "",
        "=== Environment creation ===",
        *install_lines,
        "",
        "=== Payload and existing env state ===",
        json.dumps(payload_summary, indent=2, sort_keys=True),
        "",
        "=== pyvenv.cfg ===",
        pyvenv_cfg.rstrip() or "(missing or empty)",
        "",
        "=== Runtime-relevant package versions ===",
        json.dumps(env_versions, indent=2, sort_keys=True),
        "",
        "=== Python probe ===",
        "Parent process: "
        + json.dumps(
            {
                "executable": sys.executable,
                "pid": os.getpid(),
                "cwd": os.getcwd(),
                "argv": sys.argv,
            },
            sort_keys=True,
        ),
        _format_command_output(probe_process),
        json.dumps(probe_output, indent=2, sort_keys=True),
        "",
        "=== Direct DLL loader probe ===",
        _format_command_output(loader_process),
        json.dumps(loader_probe, indent=2, sort_keys=True),
        "",
        "=== Import experiments ===",
        json.dumps(import_experiments, indent=2, sort_keys=True),
        "",
        "=== gallop-ui.exe --help ===",
        _format_command_output(console_result),
        "",
        "=== Key runtime DLL files ===",
        json.dumps(runtime_files, indent=2, sort_keys=True),
        "",
        "=== PE dependency analysis ===",
        json.dumps(pe_report, indent=2, sort_keys=True),
        "",
        "=== JSON summary ===",
        json.dumps(summary, indent=2, sort_keys=True),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the diagnostic workflow or probe mode and return an exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--app-dir",
        type=Path,
        default=None,
        help="Installed GALLOP app directory (default: %%LOCALAPPDATA%%\\Programs\\GALLOP).",
    )
    parser.add_argument(
        "--profile",
        default="auto",
        help="Profile id or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--env-dir",
        type=Path,
        default=None,
        help="Diagnostic environment directory (default: <app-dir>\\env.diag).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("gallop-runtime-diagnosis.txt"),
        help="Report output path.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete/recreate the diagnostic environment even if it exists.",
    )
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--loader-probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--import-test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--prepend-dll-dir", action="append", default=[], help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--probe-output", type=Path, default=None, help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)
    if args.import_test:
        return _import_test_main(args.prepend_dll_dir)
    if args.loader_probe:
        return _loader_probe_main(args.probe_output)
    if args.probe:
        return _probe_main(args.probe_output)

    app_dir: Path
    if args.app_dir is None:
        local_appdata = os.environ.get("LOCALAPPDATA")
        if not local_appdata:
            parser.error("--app-dir is required when LOCALAPPDATA is unavailable")
        app_dir = Path(local_appdata) / "Programs" / "GALLOP"
    else:
        app_dir = args.app_dir
    app_dir = app_dir.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    env_dir = (args.env_dir or (app_dir / "env.diag")).expanduser().resolve()
    if not app_dir.is_dir():
        parser.error(f"app directory does not exist: {app_dir}")
    if not (app_dir / "python" / "python.exe").is_file():
        parser.error(f"bundled python missing under {app_dir / 'python'}")
    if not (app_dir / "uv.exe").is_file():
        parser.error(f"bundled uv.exe missing under {app_dir}")

    install_lines, install_state = _create_diagnostic_environment(
        app_dir,
        env_dir,
        args.profile,
        recreate=bool(args.recreate),
    )

    env_python = (
        env_dir / "Scripts" / "python.exe"
        if os.name == "nt"
        else env_dir / "bin" / "python"
    )
    probe_output: dict[str, Any] = {}
    probe_process: dict[str, Any] = {
        "command": [str(env_python), str(Path(__file__).resolve()), "--probe"],
        "exit_code": None,
        "timed_out": False,
        "duration_seconds": 0.0,
        "output": f"probe skipped: python missing at {env_python}",
    }
    loader_probe: dict[str, Any] = {}
    loader_process: dict[str, Any] = {
        "command": [
            str(env_python),
            str(Path(__file__).resolve()),
            "--loader-probe",
        ],
        "exit_code": None,
        "timed_out": False,
        "duration_seconds": 0.0,
        "output": f"loader probe skipped: python missing at {env_python}",
    }
    import_experiments: dict[str, Any] = {}
    if env_python.is_file():
        with tempfile.TemporaryDirectory(prefix="gallop-diagnose-") as temp_dir:
            probe_json_path = Path(temp_dir) / "probe.json"
            probe_process = _run_capture(
                [
                    str(env_python),
                    str(Path(__file__).resolve()),
                    "--probe",
                    "--probe-output",
                    str(probe_json_path),
                ],
                cwd=app_dir,
                timeout=600,
            )
            if probe_json_path.is_file():
                try:
                    probe_output = json.loads(
                        probe_json_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError) as exc:
                    probe_output = {"ok": False, "load_error": repr(exc)}

            loader_json_path = Path(temp_dir) / "loader.json"
            loader_process = _run_capture(
                [
                    str(env_python),
                    str(Path(__file__).resolve()),
                    "--loader-probe",
                    "--probe-output",
                    str(loader_json_path),
                ],
                cwd=app_dir,
                timeout=600,
            )
            if loader_json_path.is_file():
                try:
                    loader_probe = json.loads(
                        loader_json_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError) as exc:
                    loader_probe = {"ok": False, "load_error": repr(exc)}
        import_experiments = _run_import_experiments(env_dir, app_dir, env_python)

    console_result = _run_console_script_check(env_dir, app_dir)
    runtime_files = _collect_runtime_files(env_dir, app_dir, probe_output)
    pe_report = analyze_pe_dependencies(env_dir, app_dir, probe_output)
    payload_summary = _collect_payload_summary(app_dir)
    env_versions = _collect_site_package_versions(env_dir)
    pyvenv_cfg = _read_pyvenv_cfg(env_dir)
    _write_report(
        output_path,
        app_dir=app_dir,
        env_dir=env_dir,
        profile_requested=args.profile,
        install_lines=install_lines,
        install_state=install_state,
        payload_summary=payload_summary,
        env_versions=env_versions,
        pyvenv_cfg=pyvenv_cfg,
        probe_output=probe_output,
        probe_process=probe_process,
        loader_probe=loader_probe,
        loader_process=loader_process,
        import_experiments=import_experiments,
        console_result=console_result,
        runtime_files=runtime_files,
        pe_report=pe_report,
    )
    sys.stdout.write(f"Diagnosis written to: {output_path}\n")
    if pe_report.get("missing"):
        sys.stdout.write(f"Missing PE imports recorded: {len(pe_report['missing'])}\n")
    if pe_report.get("not_on_search_path"):
        sys.stdout.write(
            "PE imports found in env but not on loader search path: "
            f"{len(pe_report['not_on_search_path'])}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

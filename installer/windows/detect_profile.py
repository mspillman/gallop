"""Detect the local GPU and select a GALLOP Windows installation profile.

This helper runs with the bundled standalone Python before GALLOP or PyTorch is
installed, so it must use only the standard library. It does not assume that
``nvidia-smi`` is on PATH or even present: the primary Windows probe calls the
CUDA driver API in ``nvcuda.dll`` directly, then falls back to NVML, known
``nvidia-smi`` locations, and finally the display-driver registry entries.

The output is a line-oriented ``key=value`` document that the Inno Setup script
can read without a JSON parser. Use ``--format json`` for diagnostics.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CUDA_11_8 = (11, 8)
CUDA_12_4 = (12, 4)
CUDA_12_6 = (12, 6)
CUDA_13_2 = (13, 2)

MIN_SUPPORTED_ARCH = (5, 0)
LEGACY_ARCH_THRESHOLD = (7, 0)
TURING_ARCH_THRESHOLD = (8, 0)
OFFICIAL_TRITON_ARCH_THRESHOLD = (7, 0)

PYTORCH_INDEX_URLS: dict[str, str] = {
    "cpu": "https://download.pytorch.org/whl/cpu",
    "cu118": "https://download.pytorch.org/whl/cu118",
    "cu124": "https://download.pytorch.org/whl/cu124",
    "cu126": "https://download.pytorch.org/whl/cu126",
    "cu132": "https://download.pytorch.org/whl/cu132",
}


@dataclass(frozen=True)
class GpuDevice:
    """One NVIDIA device reported by a hardware probe."""

    name: str
    compute_capability: tuple[int, int] | None = None


@dataclass(frozen=True)
class ProbeObservation:
    """Result of one hardware probe provider or merged detection."""

    devices: tuple[GpuDevice, ...] = ()
    driver_version: str | None = None
    cuda_driver_version: tuple[int, int] | None = None
    source: str = "none"
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class InstallProfile:
    """Exact package pins and runtime policy for one installation profile."""

    profile_id: str
    display_name: str
    description: str
    torch_version: str
    torch_index: str
    triton_version: str | None
    triton_windows_version: str | None
    backend: str

    @property
    def torch_index_url(self) -> str:
        """Return the PyTorch package index URL for this profile."""
        return PYTORCH_INDEX_URLS[self.torch_index]

    @property
    def torch_requirement(self) -> str:
        """Return the exact local-version Torch requirement for this profile."""
        suffix = "cpu" if self.torch_index == "cpu" else self.torch_index
        return f"torch=={self.torch_version}+{suffix}"


@dataclass(frozen=True)
class ProfileSelection:
    """Selected profile plus human-readable detection details."""

    profile: InstallProfile
    status: str
    reason: str
    gpu: GpuDevice | None
    driver_version: str | None
    cuda_driver_version: tuple[int, int] | None
    source: str
    needs_manual_override: bool = False


CPU_PROFILE = InstallProfile(
    profile_id="cpu",
    display_name="CPU only",
    description="CPU-only PyTorch and GALLOP; no NVIDIA CUDA runtime required.",
    torch_version="2.16.0",
    torch_index="cpu",
    triton_version=None,
    triton_windows_version=None,
    backend="reference",
)

LATEST_CU132_PROFILE = InstallProfile(
    profile_id="gpu-latest-cu132",
    display_name="Latest GPU stack (CUDA 13.2)",
    description=(
        "Modern NVIDIA GPU profile with Torch 2.16 / Triton 3.9 / CUDA 13.2. "
        "Requires an NVIDIA driver supporting CUDA 13.2 (driver 580+)."
    ),
    torch_version="2.16.0",
    torch_index="cu132",
    triton_version="3.9.0",
    triton_windows_version="3.9.0.post30",
    backend="auto",
)

LATEST_CU126_PROFILE = InstallProfile(
    profile_id="gpu-latest-cu126",
    display_name="Latest GPU stack (CUDA 12.6)",
    description=(
        "Modern NVIDIA GPU profile with Torch 2.14.1 / Triton 3.8 / CUDA 12.6. "
        "Requires an NVIDIA driver supporting CUDA 12.6."
    ),
    torch_version="2.14.1",
    torch_index="cu126",
    triton_version="3.8.0",
    triton_windows_version="3.8.0.post29",
    backend="auto",
)

LEGACY_CU126_PROFILE = InstallProfile(
    profile_id="gpu-legacy-cu126",
    display_name="Official Turing/older GPU stack (CUDA 12.6)",
    description=(
        "Officially supported Turing/Volta stack with Torch 2.6 / Triton 3.2 / "
        "CUDA 12.6. Requires an NVIDIA driver supporting CUDA 12.6."
    ),
    torch_version="2.6.0",
    torch_index="cu126",
    triton_version="3.2.0",
    triton_windows_version="3.2.0.post21",
    backend="auto",
)

LEGACY_CU124_PROFILE = InstallProfile(
    profile_id="gpu-legacy-cu124",
    display_name="Official Turing/older GPU stack (CUDA 12.4)",
    description=(
        "Officially supported Turing/Volta stack with Torch 2.6 / Triton 3.2 / "
        "CUDA 12.4. Requires an NVIDIA driver supporting CUDA 12.4."
    ),
    torch_version="2.6.0",
    torch_index="cu124",
    triton_version="3.2.0",
    triton_windows_version="3.2.0.post21",
    backend="auto",
)

LEGACY_CU118_PROFILE = InstallProfile(
    profile_id="gpu-legacy-cu118",
    display_name="Official Turing/older GPU stack (CUDA 11.8)",
    description=(
        "Officially supported Turing/Volta stack with Torch 2.6 / Triton 3.2 / "
        "CUDA 11.8. Requires an NVIDIA driver supporting CUDA 11.8."
    ),
    torch_version="2.6.0",
    torch_index="cu118",
    triton_version="3.2.0",
    triton_windows_version="3.2.0.post21",
    backend="auto",
)

LEGACY_REFERENCE_CU118_PROFILE = InstallProfile(
    profile_id="gpu-legacy-reference-cu118",
    display_name="Older GPU CUDA reference stack (CUDA 11.8)",
    description=(
        "For Maxwell/Pascal GPUs where Triton is not supported. Installs "
        "Torch 2.6 CUDA 11.8 without Triton and uses GALLOP's CUDA reference "
        "backend (slower than fused CUDA kernels, but still GPU-accelerated)."
    ),
    torch_version="2.6.0",
    torch_index="cu118",
    triton_version=None,
    triton_windows_version=None,
    backend="reference",
)

PROFILES: dict[str, InstallProfile] = {
    profile.profile_id: profile
    for profile in (
        CPU_PROFILE,
        LATEST_CU132_PROFILE,
        LATEST_CU126_PROFILE,
        LEGACY_CU126_PROFILE,
        LEGACY_CU124_PROFILE,
        LEGACY_CU118_PROFILE,
        LEGACY_REFERENCE_CU118_PROFILE,
    )
}

_CUDA_VERSION_PATTERN = re.compile(r"CUDA Version:\s*(\d+)\.(\d+)")
_COMPUTE_CAP_PATTERN = re.compile(r"^\s*(\d+)\s*[.,]\s*(\d+)\s*$")
_NVIDIA_NAME_PATTERN = re.compile(r"nvidia|geforce|quadro|tesla|rtx|gtx|titan", re.I)


def parse_cuda_version(text: str) -> tuple[int, int] | None:
    """Parse a CUDA version such as ``13.2`` or an nvidia-smi header field."""
    match = _CUDA_VERSION_PATTERN.search(text)
    if match is not None:
        return int(match.group(1)), int(match.group(2))
    parts = text.strip().split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]), int(parts[1])
    return None


def parse_compute_capability(text: str) -> tuple[int, int] | None:
    """Parse a compute capability such as ``7.5`` into a major/minor tuple."""
    match = _COMPUTE_CAP_PATTERN.match(text)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def parse_nvidia_smi_query_output(text: str) -> tuple[GpuDevice, ...]:
    """Parse ``name, driver_version, compute_cap`` CSV output rows."""
    devices: list[GpuDevice] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 2:
            continue
        name = fields[0]
        if not name:
            continue
        capability = (
            parse_compute_capability(fields[2])
            if len(fields) >= 3 and fields[2]
            else None
        )
        devices.append(GpuDevice(name=name, compute_capability=capability))
    return tuple(devices)


def parse_nvidia_smi_driver_version(text: str) -> str | None:
    """Return the driver version from the first query-output row, if present."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 2 and fields[1]:
            return fields[1]
    return None


def parse_nvidia_smi_standard_output(text: str) -> ProbeObservation:
    """Parse standard nvidia-smi table output for CUDA version and device names."""
    cuda_version = parse_cuda_version(text)
    names: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if any(
            marker in line
            for marker in ("NVIDIA-SMI", "Driver Version:", "CUDA Version:")
        ):
            continue
        if not _NVIDIA_NAME_PATTERN.search(line):
            continue
        candidate = line
        if "|" in line:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            for cell in cells:
                if _NVIDIA_NAME_PATTERN.search(cell):
                    candidate = re.sub(r"^\d+\s+", "", cell).strip()
                    candidate = re.sub(
                        r"\s+(?:WDDM|TCC|MIG)\b.*$", "", candidate
                    ).strip()
                    break
        if candidate and candidate not in names:
            names.append(candidate)
    devices = tuple(GpuDevice(name=name) for name in names)
    return ProbeObservation(
        devices=devices,
        cuda_driver_version=cuda_version,
        source="nvidia-smi",
    )


def _nvidia_smi_candidates(env: Mapping[str, str] | None = None) -> Iterator[Path]:
    """Yield plausible nvidia-smi paths in preference order.

    Modern DCH drivers place the executable in ``System32`` while older
    standard drivers use ``Program Files\\NVIDIA Corporation\\NVSMI``. Neither is
    guaranteed to be on PATH, and some driver installs place a copy under the
    DriverStore repository.
    """
    environment = env if env is not None else os.environ
    which = shutil.which("nvidia-smi")
    if which:
        yield Path(which)
    if sys.platform != "win32":
        return
    system_root = Path(environment.get("SystemRoot", r"C:\Windows"))
    program_files = Path(environment.get("ProgramFiles", r"C:\Program Files"))
    yield system_root / "System32" / "nvidia-smi.exe"
    yield (program_files / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe")
    yield program_files / "NVIDIA" / "NVSMI" / "nvidia-smi.exe"
    driver_store = system_root / "System32" / "DriverStore" / "FileRepository"
    if driver_store.is_dir():
        for candidate in sorted(
            driver_store.glob("nv_dispi.inf_amd64_*/nvidia-smi.exe")
        ):
            yield candidate


def _subprocess_kwargs() -> dict[str, object]:
    """Return Windows-safe subprocess options that avoid a console window."""
    if sys.platform != "win32":
        return {}
    export = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": export} if export else {}


def _probe_nvidia_smi() -> ProbeObservation | None:
    """Probe through nvidia-smi only when a known executable location exists."""
    executable: Path | None = None
    for candidate in _nvidia_smi_candidates():
        try:
            if candidate.is_file():
                executable = candidate
                break
        except OSError:
            continue
    if executable is None:
        return None
    try:
        query = subprocess.run(
            [
                str(executable),
                "--query-gpu=name,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            **_subprocess_kwargs(),
        )
        standard = subprocess.run(
            [str(executable)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            **_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if query.returncode != 0:
        query = subprocess.run(
            [
                str(executable),
                "--query-gpu=name,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            **_subprocess_kwargs(),
        )
    devices = (
        parse_nvidia_smi_query_output(query.stdout) if query.returncode == 0 else ()
    )
    driver_version = (
        parse_nvidia_smi_driver_version(query.stdout) if query.returncode == 0 else None
    )
    standard_info = parse_nvidia_smi_standard_output(standard.stdout)
    cuda_version = standard_info.cuda_driver_version
    if not devices and standard_info.devices:
        devices = standard_info.devices
    if not devices and cuda_version is None and not driver_version:
        return None
    return ProbeObservation(
        devices=devices,
        driver_version=driver_version,
        cuda_driver_version=cuda_version,
        source="nvidia-smi",
    )


def _windows_dll_paths(filename: str) -> tuple[Path, ...]:
    """Return known Windows locations for NVIDIA driver libraries."""
    if sys.platform != "win32":
        return ()
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    candidates = [
        system_root / "System32" / filename,
        program_files / "NVIDIA Corporation" / "NVSMI" / filename,
        program_files / "NVIDIA" / "NVSMI" / filename,
    ]
    return tuple(candidates)


def _load_windows_dll(filename: str) -> Any:
    """Load a Windows DLL from System32 or known NVIDIA directories."""
    if sys.platform != "win32":
        return None
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return None
    for candidate in _windows_dll_paths(filename):
        try:
            if candidate.is_file():
                return win_dll(str(candidate))
        except OSError:
            continue
    try:
        return win_dll(filename)
    except OSError:
        return None


def _decode_name(raw: bytes) -> str:
    """Decode a NUL-terminated device-name buffer without failing on bad bytes."""
    return raw.split(b"\0", 1)[0].decode("utf-8", errors="replace").strip()


def _probe_nvcuda() -> ProbeObservation | None:
    """Query the CUDA Driver API in nvcuda.dll directly.

    This is the primary Windows probe because nvcuda.dll is part of the NVIDIA
    display driver, is normally loadable from System32, and provides device
    compute capability and the driver CUDA version without relying on an
    executable being present on PATH.
    """
    if sys.platform != "win32":
        return None
    lib_cuda = _load_windows_dll("nvcuda.dll")
    if lib_cuda is None:
        return None
    cu_init = lib_cuda.cuInit
    cu_init.argtypes = [ctypes.c_uint]
    cu_init.restype = ctypes.c_int
    if cu_init(0) != 0:
        return None
    cu_driver_get_version = lib_cuda.cuDriverGetVersion
    cu_driver_get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cu_driver_get_version.restype = ctypes.c_int
    raw_version = ctypes.c_int()
    if cu_driver_get_version(ctypes.byref(raw_version)) != 0:
        return None
    cuda_driver_version = (
        raw_version.value // 1000,
        (raw_version.value % 1000) // 10,
    )
    cu_device_get_count = lib_cuda.cuDeviceGetCount
    cu_device_get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cu_device_get_count.restype = ctypes.c_int
    count = ctypes.c_int()
    if cu_device_get_count(ctypes.byref(count)) != 0 or count.value <= 0:
        return None
    cu_device_get = lib_cuda.cuDeviceGet
    cu_device_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cu_device_get.restype = ctypes.c_int
    cu_device_get_name = lib_cuda.cuDeviceGetName
    cu_device_get_name.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    cu_device_get_name.restype = ctypes.c_int
    cu_device_get_attribute = lib_cuda.cuDeviceGetAttribute
    cu_device_get_attribute.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    cu_device_get_attribute.restype = ctypes.c_int
    devices: list[GpuDevice] = []
    for index in range(count.value):
        device = ctypes.c_int()
        if cu_device_get(ctypes.byref(device), index) != 0:
            continue
        name_buffer = ctypes.create_string_buffer(256)
        if cu_device_get_name(name_buffer, 256, device.value) != 0:
            continue
        major = ctypes.c_int()
        minor = ctypes.c_int()
        has_major = cu_device_get_attribute(ctypes.byref(major), 75, device.value) == 0
        has_minor = cu_device_get_attribute(ctypes.byref(minor), 76, device.value) == 0
        capability = (major.value, minor.value) if has_major and has_minor else None
        name = _decode_name(name_buffer.value)
        if name:
            devices.append(GpuDevice(name=name, compute_capability=capability))
    if not devices:
        return None
    return ProbeObservation(
        devices=tuple(devices),
        cuda_driver_version=cuda_driver_version,
        source="nvcuda.dll",
    )


def _probe_nvml() -> ProbeObservation | None:
    """Query NVML for device names, compute capability and driver information."""
    if sys.platform != "win32":
        return None
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return None
    library = None
    for candidate in (*_windows_dll_paths("nvml.dll"), Path("nvml.dll")):
        try:
            library = win_dll(str(candidate))
            break
        except OSError:
            continue
    if library is None:
        return None
    try:
        nvml_init = library.nvmlInit_v2
        nvml_init.restype = ctypes.c_int
        if nvml_init() != 0:
            return None
        nvml_shutdown = library.nvmlShutdown
        nvml_shutdown.restype = ctypes.c_int
        driver_buffer = ctypes.create_string_buffer(80)
        nvml_system_get_driver_version = library.nvmlSystemGetDriverVersion
        nvml_system_get_driver_version.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        nvml_system_get_driver_version.restype = ctypes.c_int
        driver_version: str | None = None
        if nvml_system_get_driver_version(driver_buffer, 80) == 0:
            driver_version = _decode_name(driver_buffer.value) or None
        cuda_version: tuple[int, int] | None = None
        if hasattr(library, "nvmlSystemGetCudaDriverVersion_v2"):
            raw = ctypes.c_int()
            get_cuda = library.nvmlSystemGetCudaDriverVersion_v2
            get_cuda.argtypes = [ctypes.POINTER(ctypes.c_int)]
            get_cuda.restype = ctypes.c_int
            if get_cuda(ctypes.byref(raw)) == 0:
                cuda_version = (raw.value // 1000, (raw.value % 1000) // 10)
        count = ctypes.c_uint()
        nvml_device_get_count = library.nvmlDeviceGetCount_v2
        nvml_device_get_count.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        nvml_device_get_count.restype = ctypes.c_int
        if nvml_device_get_count(ctypes.byref(count)) != 0:
            nvml_shutdown()
            return None
        devices: list[GpuDevice] = []
        for index in range(count.value):
            handle = ctypes.c_void_p()
            nvml_device_get_handle = library.nvmlDeviceGetHandleByIndex_v2
            nvml_device_get_handle.argtypes = [
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            nvml_device_get_handle.restype = ctypes.c_int
            if nvml_device_get_handle(index, ctypes.byref(handle)) != 0:
                continue
            name_buffer = ctypes.create_string_buffer(256)
            nvml_device_get_name = library.nvmlDeviceGetName
            nvml_device_get_name.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            nvml_device_get_name.restype = ctypes.c_int
            name_version = ""
            if nvml_device_get_name(handle, name_buffer, 256) == 0:
                name_version = _decode_name(name_buffer.value)
            capability: tuple[int, int] | None = None
            if hasattr(library, "nvmlDeviceGetCudaComputeCapability"):
                major = ctypes.c_int()
                minor = ctypes.c_int()
                get_capability = library.nvmlDeviceGetCudaComputeCapability
                get_capability.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int),
                ]
                get_capability.restype = ctypes.c_int
                if (
                    get_capability(handle, ctypes.byref(major), ctypes.byref(minor))
                    == 0
                ):
                    capability = (major.value, minor.value)
            if name_version:
                devices.append(
                    GpuDevice(name=name_version, compute_capability=capability)
                )
        nvml_shutdown()
        if not devices:
            return None
        return ProbeObservation(
            devices=tuple(devices),
            driver_version=driver_version,
            cuda_driver_version=cuda_version,
            source="nvml.dll",
        )
    except (AttributeError, ctypes.ArgumentError, OSError):
        return None


def _probe_windows_registry() -> ProbeObservation | None:
    """Detect NVIDIA display adapters from the Windows display-class registry."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:
        return None
    class_key = (
        r"SYSTEM\CurrentControlSet\Control\Class"
        r"\{4d36e968-e325-11ce-bfc1-08002be10318}"
    )
    devices: list[GpuDevice] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_key) as root:
            index = 0
            while True:
                try:
                    subkey_name = winreg.EnumKey(root, index)
                except OSError:
                    break
                index += 1
                if not subkey_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, subkey_name) as subkey:
                        desc = winreg.QueryValueEx(subkey, "DriverDesc")[0]
                        if isinstance(desc, str) and _NVIDIA_NAME_PATTERN.search(desc):
                            devices.append(GpuDevice(name=desc))
                except OSError:
                    continue
    except OSError:
        return None
    if not devices:
        return None
    return ProbeObservation(devices=tuple(devices), source="windows-registry")


def detect_hardware(
    providers: Sequence[Callable[[], ProbeObservation | None]] | None = None,
) -> ProbeObservation:
    """Run probes in order and return the first provider that finds devices.

    The provider sequence is injectable so unit tests can exercise the
    selection logic on any platform without real NVIDIA hardware.
    """
    probe_list = providers or (
        _probe_nvcuda,
        _probe_nvml,
        _probe_nvidia_smi,
        _probe_windows_registry,
    )
    notes: list[str] = []
    for provider in probe_list:
        try:
            observation = provider()
        except Exception as exc:  # noqa: BLE001 - installer must never crash
            notes.append(f"{getattr(provider, '__name__', 'probe')}: {exc}")
            continue
        if observation is not None and observation.devices:
            if notes:
                observation = ProbeObservation(
                    devices=observation.devices,
                    driver_version=observation.driver_version,
                    cuda_driver_version=observation.cuda_driver_version,
                    source=observation.source,
                    notes=tuple(notes),
                )
            return observation
    return ProbeObservation(notes=tuple(notes))


def _version_text(version: tuple[int, int] | None) -> str:
    """Format a major/minor version tuple for display and output."""
    return f"{version[0]}.{version[1]}" if version is not None else "unknown"


def _cpu_selection(
    *,
    status: str,
    reason: str,
    gpu: GpuDevice | None,
    observation: ProbeObservation,
    needs_manual_override: bool = False,
) -> ProfileSelection:
    """Build a CPU fallback selection with consistent diagnostics."""
    return ProfileSelection(
        profile=CPU_PROFILE,
        status=status,
        reason=reason,
        gpu=gpu,
        driver_version=observation.driver_version,
        cuda_driver_version=observation.cuda_driver_version,
        source=observation.source,
        needs_manual_override=needs_manual_override,
    )


def _choose_gpu_profile(
    *,
    capability: tuple[int, int],
    driver_cuda: tuple[int, int],
    allow_latest_turing: bool,
) -> InstallProfile | None:
    """Choose a validated modern or officially supported stack for a capable GPU."""
    modern_arch = capability >= TURING_ARCH_THRESHOLD
    if modern_arch:
        if driver_cuda >= CUDA_13_2:
            return LATEST_CU132_PROFILE
        if driver_cuda >= CUDA_12_6:
            return LATEST_CU126_PROFILE
    elif (
        capability >= OFFICIAL_TRITON_ARCH_THRESHOLD
        and allow_latest_turing
        and driver_cuda >= CUDA_13_2
    ):
        # The latest CUDA 13.2 stack has been validated on Turing (sm_75).
        # For older CUDA 12.x drivers keep the officially supported Triton 3.2
        # stack because Torch 2.14/Triton 3.8 has not been Turing-validated.
        return LATEST_CU132_PROFILE
    if driver_cuda >= CUDA_12_6:
        return LEGACY_CU126_PROFILE
    if driver_cuda >= CUDA_12_4:
        return LEGACY_CU124_PROFILE
    if driver_cuda >= CUDA_11_8:
        return LEGACY_CU118_PROFILE
    return None


def select_profile(
    observation: ProbeObservation,
    *,
    allow_latest_turing: bool = True,
) -> ProfileSelection:
    """Select an installation profile from a hardware probe observation.

    Args:
        observation: Devices and driver CUDA version returned by a probe.
        allow_latest_turing: Whether Turing/Volta devices with a CUDA 13.2+
            driver may use the latest stack. This was validated on an RTX 2060;
            set false to force the officially supported Torch 2.6/Triton 3.2
            stack for all Turing installations.
    """
    if not observation.devices:
        return _cpu_selection(
            status="ok",
            reason="No NVIDIA GPU detected; using the CPU-only profile.",
            gpu=None,
            observation=observation,
        )
    capable_devices = [
        device
        for device in observation.devices
        if device.compute_capability is not None
    ]
    if not capable_devices:
        return _cpu_selection(
            status="needs_manual_override",
            reason=(
                "NVIDIA adapter detected, but its CUDA compute capability could "
                "not be determined. Update the NVIDIA driver or choose a profile "
                "manually."
            ),
            gpu=observation.devices[0],
            observation=observation,
            needs_manual_override=True,
        )
    primary = max(
        capable_devices,
        key=lambda device: device.compute_capability or (-1, -1),
    )
    capability = primary.compute_capability
    assert capability is not None
    if capability < MIN_SUPPORTED_ARCH:
        return _cpu_selection(
            status="needs_manual_override",
            reason=(
                f"GPU compute capability {_version_text(capability)} is older than "
                "the minimum supported by PyTorch CUDA wheels "
                f"({_version_text(MIN_SUPPORTED_ARCH)}). Use the CPU-only profile."
            ),
            gpu=primary,
            observation=observation,
            needs_manual_override=True,
        )
    driver_cuda = observation.cuda_driver_version
    if driver_cuda is None:
        return _cpu_selection(
            status="needs_manual_override",
            reason=(
                "NVIDIA GPU detected, but the driver CUDA version could not be "
                "queried. Update the NVIDIA driver or choose a profile manually."
            ),
            gpu=primary,
            observation=observation,
            needs_manual_override=True,
        )
    if capability < LEGACY_ARCH_THRESHOLD:
        if driver_cuda < CUDA_11_8:
            return _cpu_selection(
                status="needs_manual_override",
                reason=(
                    f"GPU compute capability {_version_text(capability)} needs the "
                    f"CUDA 11.8 reference profile, but the driver reports CUDA "
                    f"{_version_text(driver_cuda)}. Update the NVIDIA driver or "
                    "use the CPU-only profile."
                ),
                gpu=primary,
                observation=observation,
                needs_manual_override=True,
            )
        return ProfileSelection(
            profile=LEGACY_REFERENCE_CU118_PROFILE,
            status="ok",
            reason=(
                f"GPU compute capability {_version_text(capability)} does not "
                "support modern Triton kernels; using the CUDA reference profile."
            ),
            gpu=primary,
            driver_version=observation.driver_version,
            cuda_driver_version=driver_cuda,
            source=observation.source,
        )
    chosen = _choose_gpu_profile(
        capability=capability,
        driver_cuda=driver_cuda,
        allow_latest_turing=allow_latest_turing,
    )
    if chosen is None:
        return _cpu_selection(
            status="needs_manual_override",
            reason=(
                f"GPU driver reports CUDA {_version_text(driver_cuda)}, but the "
                "minimum supported NVIDIA CUDA wheel is CUDA 11.8. Update the "
                "NVIDIA driver or use the CPU-only profile."
            ),
            gpu=primary,
            observation=observation,
            needs_manual_override=True,
        )
    return ProfileSelection(
        profile=chosen,
        status="ok",
        reason=(
            f"Selected {chosen.display_name} for compute capability "
            f"{_version_text(capability)} with driver CUDA "
            f"{_version_text(driver_cuda)}."
        ),
        gpu=primary,
        driver_version=observation.driver_version,
        cuda_driver_version=driver_cuda,
        source=observation.source,
    )


def selection_lines(selection: ProfileSelection) -> dict[str, str]:
    """Flatten a selection into single-line key/value pairs for Inno Setup."""
    profile = selection.profile
    values: dict[str, str] = {
        "status": selection.status,
        "profile": profile.profile_id,
        "display_name": profile.display_name,
        "description": profile.description,
        "torch_version": profile.torch_version,
        "torch_index": profile.torch_index,
        "torch_index_url": profile.torch_index_url,
        "triton_version": profile.triton_version or "",
        "triton_windows_version": profile.triton_windows_version or "",
        "backend": profile.backend,
        "gpu_name": selection.gpu.name if selection.gpu else "",
        "compute_capability": (
            _version_text(selection.gpu.compute_capability)
            if selection.gpu and selection.gpu.compute_capability
            else ""
        ),
        "driver_version": selection.driver_version or "",
        "driver_cuda_version": _version_text(selection.cuda_driver_version),
        "source": selection.source,
        "reason": selection.reason,
        "needs_manual_override": "true" if selection.needs_manual_override else "false",
    }
    return {
        key: " ".join(str(value).splitlines()).strip() for key, value in values.items()
    }


def selection_json(selection: ProfileSelection) -> str:
    """Serialise a selection as an indented JSON document."""
    payload = {
        **selection_lines(selection),
        "profile_details": asdict(selection.profile),
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def format_lines(selection: ProfileSelection) -> str:
    """Format a selection as newline-separated key=value lines."""
    return "\n".join(
        f"{key}={value}" for key, value in selection_lines(selection).items()
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the detector helper."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--format",
        choices=("lines", "json"),
        default="lines",
        help="Output format for the Inno Setup script or diagnostics.",
    )
    parser.add_argument(
        "--conservative-turing",
        action="store_true",
        help="Force the official Torch 2.6/Triton 3.2 stack for Turing GPUs.",
    )
    parser.add_argument(
        "--output",
        help="Write the output to this file instead of stdout (for Inno Setup).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Detect hardware, select a profile and print it to stdout."""
    args = build_parser().parse_args(argv)
    observation = detect_hardware()
    selection = select_profile(
        observation,
        allow_latest_turing=not bool(args.conservative_turing),
    )
    if args.format == "json":
        text = selection_json(selection) + "\n"
    else:
        text = format_lines(selection) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

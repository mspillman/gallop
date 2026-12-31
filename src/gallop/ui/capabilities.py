"""Host capability probing and backend-resolution previews.

Capability decisions stay on the server: the browser only renders the resolved
preview and validation issues. Resolution mirrors ``Runner._build_metadata``
using the public backend selector predicates.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

import gallop
from gallop.config import RunSettings
from gallop.core import intensities as intensities_core
from gallop.core.backends import (
    TRITON_UNAVAILABLE_REASON,
    BackendUnavailableError,
    compile_unavailable_reason,
    resolve_chain_backend,
    resolve_intensity_backend,
)

from . import UI_VERSION
from .models import BackendPreview, Issue, ResourceStats
from .settings_schema import default_settings_dict

ENV_PREFIX = "GALLOP_"


def _triton_available() -> bool:
    """Return whether the Triton package can be imported in this environment."""
    return importlib.util.find_spec("triton") is not None


def _triton_version() -> str:
    """Return the installed Triton version, or 'absent'."""
    try:
        return importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def probe_devices() -> list[dict[str, Any]]:
    """Enumerate CUDA devices defensively, returning availability details."""
    devices: list[dict[str, Any]] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            available = bool(torch.cuda.is_available())
            count = int(torch.cuda.device_count()) if available else 0
    except Exception as exc:  # pragma: no cover - defensive driver probe
        return [
            {
                "index": None,
                "name": "CUDA probe failed",
                "total_memory_bytes": None,
                "capability": None,
                "available": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }
        ]
    for index in range(count):
        try:
            properties = torch.cuda.get_device_properties(index)
            name = str(torch.cuda.get_device_name(index))
            memory = int(properties.total_memory)
            major, minor = torch.cuda.get_device_capability(index)
            capability = f"sm_{major}{minor}"
            devices.append(
                {
                    "index": index,
                    "name": name,
                    "total_memory_bytes": memory,
                    "capability": capability,
                    "available": True,
                    "reason": None,
                }
            )
        except Exception as exc:  # pragma: no cover - defensive driver probe
            devices.append(
                {
                    "index": index,
                    "name": f"CUDA device {index}",
                    "total_memory_bytes": None,
                    "capability": None,
                    "available": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
    return devices


def _resolve_preview_device(
    settings: RunSettings, devices: list[dict[str, Any]]
) -> tuple[str | None, str | None]:
    """Return (device string, error message) for the configured device setting."""
    available_indices = {
        int(item["index"])
        for item in devices
        if item.get("available") and item.get("index") is not None
    }
    requested = settings.run.device
    if requested == "auto":
        if available_indices:
            return f"cuda:{min(available_indices)}", None
        return "cpu", None
    if requested == "cpu":
        return "cpu", None
    if requested == "multi":
        division = settings.run.particle_division or []
        if len(division) < 2:
            return None, "Multiple GPUs requires at least two selected GPU splits"
        missing = [
            gpu for gpu, _weight in division if int(gpu) not in available_indices
        ]
        if missing:
            missing_text = ", ".join(f"GPU {gpu}" for gpu in missing)
            return None, f"{missing_text} is not available on this host"
        return f"cuda:{int(division[0][0])}", None
    if requested.startswith("cuda:"):
        index = int(requested.split(":", 1)[1])
        if index not in available_indices:
            return None, f"GPU {index} is not available on this host"
        return requested, None
    return None, f"Unsupported device {requested!r}"


def preview_backend(
    settings: RunSettings, devices: list[dict[str, Any]] | None = None
) -> BackendPreview:
    """Resolve the requested backend against host capabilities without running."""
    device_list = devices if devices is not None else probe_devices()
    device_str, device_error = _resolve_preview_device(settings, device_list)
    triton_available = _triton_available()
    compile_reason = compile_unavailable_reason(
        allow_compile=settings.backend.allow_compile
    )
    compile_available = (
        compile_reason is None and not intensities_core.compilation_disabled()
    )
    notes: list[str] = []
    if device_error is not None:
        return BackendPreview(
            requested=str(settings.backend.backend),
            resolved=None,
            device=None,
            fused_available=False,
            compile_available=compile_available,
            notes=notes,
            error=device_error,
            error_kind="device",
        )
    assert device_str is not None
    if not device_str.startswith("cuda"):
        fused_reason: str | None = "device is not CUDA"
    elif not triton_available:
        fused_reason = "fused CUDA kernels are not available"
    else:
        fused_reason = None
    if (
        device_str.startswith("cuda")
        and not triton_available
        and compile_reason is None
    ):
        compile_reason = TRITON_UNAVAILABLE_REASON
    compile_available = (
        compile_reason is None and not intensities_core.compilation_disabled()
    )
    geometry_request: str | None = settings.backend.geometry_backend
    if geometry_request is None:
        geometry_request = str(settings.backend.backend)
    intensity_request: str | None = settings.backend.intensities_backend
    if intensity_request is None:
        intensity_request = str(settings.backend.backend)
    try:
        geometry_backend = resolve_chain_backend(
            geometry_request,
            fused_reason,
            fused_available=triton_available,
        )
    except BackendUnavailableError as exc:
        notes.append(str(exc))
        return BackendPreview(
            requested=str(settings.backend.backend),
            resolved=None,
            device=device_str,
            fused_available=triton_available and fused_reason is None,
            compile_available=compile_available,
            notes=notes,
            error=str(exc),
            error_kind="backend",
        )
    try:
        intensity_backend = resolve_intensity_backend(
            intensity_request,
            fused_reason,
            compile_reason,
            fused_available=triton_available,
            compile_available=compile_available,
            is_cuda=device_str.startswith("cuda"),
        )
    except BackendUnavailableError as exc:
        notes.append(str(exc))
        return BackendPreview(
            requested=str(settings.backend.backend),
            resolved=None,
            geometry_backend=geometry_backend.value,
            device=device_str,
            fused_available=triton_available and fused_reason is None,
            compile_available=compile_available,
            notes=notes,
            error=str(exc),
            error_kind="backend",
        )
    if geometry_backend is intensity_backend:
        resolved = geometry_backend.value
    else:
        resolved = f"{geometry_backend.value}+{intensity_backend.value}"
    if str(settings.backend.backend) == "auto":
        if device_str.startswith("cuda") and fused_reason is None:
            notes.append("Auto resolved to fused CUDA kernels on CUDA.")
        elif device_str.startswith("cuda"):
            notes.append(f"Auto fell back to reference: {fused_reason}.")
        else:
            notes.append("Auto resolved to reference backends on CPU.")
    if device_str.startswith("cuda") and settings.backend.backend == "compile":
        notes.append(
            "Explicit compile on CUDA requires the Inductor/C++ toolchain; the first call has a start-up cost."
        )
    if settings.backend.geometry_backend is not None or (
        settings.backend.intensities_backend is not None
    ):
        notes.append("Explicit per-domain backend override in use.")
    return BackendPreview(
        requested=str(settings.backend.backend),
        resolved=resolved,
        geometry_backend=geometry_backend.value,
        intensities_backend=intensity_backend.value,
        device=device_str,
        fused_available=triton_available and fused_reason is None,
        compile_available=compile_available,
        notes=notes,
        error=None,
    )


def backend_issues(preview: BackendPreview) -> list[Issue]:
    """Turn a failed backend preview into a blocking field-addressed issue."""
    if preview.error is None:
        return []
    kind = preview.error_kind
    if kind is None:
        kind = "backend" if "backend" in preview.error.lower() else "device"
    if kind == "device":
        return [
            Issue(
                path="run.device",
                severity="error",
                code="device_unavailable",
                message=preview.error,
                action="Use Auto",
            )
        ]
    message = (
        "Requested backend is unavailable on this host: "
        f"{preview.error}. Choose Auto or a supported backend."
    )
    return [
        Issue(
            path="backend.backend",
            severity="error",
            code="backend_unavailable",
            message=message,
            action="Use Auto",
        )
    ]


def env_overrides() -> dict[str, str]:
    """Return GALLOP_* environment overrides present in the server process."""
    return {
        key: value
        for key, value in sorted(os.environ.items())
        if key.startswith(ENV_PREFIX)
    }


def _nvidia_smi_utilization() -> dict[int, float]:
    """Read per-GPU utilisation percentages via nvidia-smi when available."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
    except Exception:
        return {}
    if result.returncode != 0:
        return {}
    values: dict[int, float] = {}
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            values[int(parts[0])] = float(parts[1])
        except ValueError:
            continue
    return values


def _gpu_resource_stats(devices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Best-effort per-GPU memory and utilisation sample for available devices."""
    gpus: list[dict[str, Any]] = []
    smi_utilization: dict[int, float] | None = None
    for device in devices:
        if not device.get("available") or device.get("index") is None:
            continue
        index = int(device["index"])
        name = str(device.get("name") or f"CUDA device {index}")
        memory_used: int | None = None
        memory_total: int | None = (
            int(device["total_memory_bytes"])
            if device.get("total_memory_bytes") is not None
            else None
        )
        utilization: float | None = None
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            memory_total = int(total_bytes)
            memory_used = int(total_bytes - free_bytes)
        except Exception:
            pass
        try:
            util_fn = getattr(torch.cuda, "utilization", None)
            if util_fn is not None:
                value = util_fn(index)
                if isinstance(value, (int, float)):
                    utilization = float(value)
        except Exception:
            pass
        if utilization is None:
            if smi_utilization is None:
                smi_utilization = _nvidia_smi_utilization()
            utilization = smi_utilization.get(index)
        gpus.append(
            {
                "index": index,
                "name": name,
                "memory_used_bytes": memory_used,
                "memory_total_bytes": memory_total,
                "utilization_percent": utilization,
            }
        )
    return gpus


_RESOURCE_CACHE: tuple[float, ResourceStats] | None = None


def gather_resource_stats() -> ResourceStats:
    """Sample host CPU, memory, load average and GPU usage without crashing."""
    global _RESOURCE_CACHE
    now_monotonic = time.monotonic()
    if _RESOURCE_CACHE is not None and now_monotonic - _RESOURCE_CACHE[0] < 1.5:
        return _RESOURCE_CACHE[1]
    timestamp = datetime.now(timezone.utc).isoformat()
    cpu_percent: float | None = None
    memory_used: int | None = None
    memory_total: int | None = None
    load_average: list[float] | None = None
    try:
        import psutil

        cpu_percent = float(psutil.cpu_percent(interval=None))
        memory = psutil.virtual_memory()
        memory_used = int(memory.used)
        memory_total = int(memory.total)
    except Exception:
        pass
    try:
        load_average = [float(value) for value in os.getloadavg()]
    except (OSError, AttributeError):
        load_average = None
    gpus: list[dict[str, Any]] = []
    try:
        gpus = _gpu_resource_stats(probe_devices())
    except Exception:
        gpus = []
    stats = ResourceStats(
        timestamp=timestamp,
        cpu_percent=cpu_percent,
        memory_used_bytes=memory_used,
        memory_total_bytes=memory_total,
        load_average=load_average,
        gpus=gpus,
    )
    _RESOURCE_CACHE = (now_monotonic, stats)
    return stats


def gather_system(
    workspace_root: Path,
    default_workspace: str,
    host: str = "127.0.0.1",
    port: int = 8765,
    workspace_notices: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect host diagnostics, capability flags and the default backend preview."""
    devices = probe_devices()
    default_settings = RunSettings.model_validate(default_settings_dict())
    default_preview = preview_backend(default_settings, devices)
    triton_available = _triton_available()
    return {
        "app": {
            "name": "GALLOP UI",
            "version": UI_VERSION,
            "gallop_version": gallop.__version__,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "gallop": gallop.__version__,
        },
        "cuda_available": any(item.get("available") for item in devices),
        "device_count": len([item for item in devices if item.get("available")]),
        "devices": devices,
        "triton": {
            "available": triton_available,
            "version": _triton_version(),
        },
        "compile": {
            "available": compile_unavailable_reason(allow_compile=True) is None
            and not intensities_core.compilation_disabled(),
            "disabled_in_process": intensities_core.compilation_disabled(),
        },
        "default_device": default_preview.device,
        "default_backend": default_preview.model_dump(),
        "env_overrides": env_overrides(),
        "workspace_root": str(workspace_root),
        "default_workspace": default_workspace,
        "workspace_notices": workspace_notices or [],
        "server": {
            "host": host,
            "port": port,
            "loopback": host in {"127.0.0.1", "localhost", "::1"},
            "bind_host": host,
        },
        "ui_limits": {
            "local_progress_streaming": True,
            "lr_sweep_curve": True,
            "animation_playback": False,
            "multi_gpu_progress_per_device": False,
            "remote_auth_token": False,
        },
    }

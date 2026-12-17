"""Backend metadata resolution, fallback notes and merging for API execution."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from typing import Any

from gallop.core import geometry as geometry_core
from gallop.core import intensities as intensities_core
from gallop.core import restraints as restraints_core
from gallop.core.backends import (
    Backend,
    compile_unavailable_reason,
    parse_backend,
    resolve_chain_backend,
    resolve_intensity_backend,
)
from gallop.optim.settings import Settings

FUSED_DISABLED_REASON = "fused kernels disabled after an earlier failure"
GEOMETRY_FUSED_FALLBACK_NOTE = (
    "fused geometry fallback: the fused ZM->Cart kernels were disabled after a "
    "failure; geometry fell back to the reference implementation"
)
COMPILE_FALLBACK_NOTE = (
    "compile intensity fallback: the compile tier was disabled after a "
    "failure; intensities fell back to the eager reference"
)
RESTRAINTS_FUSED_FALLBACK_NOTE = (
    "fused restraint fallback: the fused restraint kernels were disabled after a "
    "failure; restraint penalties fell back to the eager reference implementation"
)
_DISABLE_FLAGS = (
    "geometry_fused_disabled",
    "intensities_fused_disabled",
    "restraints_fused_disabled",
    "compile_disabled",
)
_MERGE_FLAGS = (*_DISABLE_FLAGS, "fused_disabled")
_BACKEND_RANKS = {
    "geometry_backend": {Backend.REFERENCE.value: 0, Backend.FUSED.value: 1},
    "intensities_backend": {
        Backend.REFERENCE.value: 0,
        Backend.COMPILE.value: 1,
        Backend.FUSED.value: 2,
    },
}


def triton_available() -> bool:
    """Return whether a Triton package can be imported in this environment."""
    return importlib.util.find_spec("triton") is not None


def intensity_fused_fallback_note(backend: Backend) -> str:
    """Return the fallback note for a disabled fused intensity tier."""
    return (
        "fused intensity fallback: the fused intensity kernels were disabled after "
        f"a failure; intensities fell back to the {backend.value} tier"
    )


def backend_disable_state() -> dict[str, bool]:
    """Return process-local fused and compile disable flags from the core backends."""
    return {
        "geometry_fused_disabled": geometry_core.fused_disabled(),
        "intensities_fused_disabled": intensities_core.fused_disabled(),
        "restraints_fused_disabled": restraints_core.fused_disabled(),
        "compile_disabled": intensities_core.compilation_disabled(),
    }


def _requested_geometry_backend(settings: Settings) -> Backend | str:
    """Return the configured geometry request, falling back to the shared backend."""
    if settings.geometry_backend is not None:
        return settings.geometry_backend
    return settings.backend


def _requested_intensity_backend(settings: Settings) -> Backend | str:
    """Return the configured intensity request, falling back to the shared backend."""
    if settings.intensities_backend is not None:
        return settings.intensities_backend
    return settings.backend


def _resolve_geometry_after_run(
    request: Backend | str,
    *,
    is_cuda: bool,
    triton_available: bool,
    geometry_fused_disabled: bool,
) -> Backend:
    """Resolve the geometry tier observed after a run without raising on disabled tiers."""
    explicit = parse_backend(request)
    if not is_cuda:
        fused_reason: str | None = "device is not CUDA"
    elif not triton_available:
        fused_reason = "Triton kernels are not available"
    else:
        fused_reason = None
    if geometry_fused_disabled:
        fused_reason = fused_reason or FUSED_DISABLED_REASON
    if explicit is Backend.FUSED and fused_reason is not None:
        return Backend.REFERENCE
    return resolve_chain_backend(
        explicit, fused_reason, fused_available=triton_available
    )


def _resolve_intensity_after_run(
    request: Backend | str,
    *,
    is_cuda: bool,
    triton_available: bool,
    allow_compile: bool,
    intensities_fused_disabled: bool,
    compile_disabled: bool,
) -> Backend:
    """Resolve the intensity tier observed after a run without raising on disabled tiers."""
    explicit = parse_backend(request)
    if not is_cuda:
        fused_reason: str | None = "device is not CUDA"
    elif not triton_available:
        fused_reason = "Triton kernels are not available"
    else:
        fused_reason = None
    compile_reason = compile_unavailable_reason(allow_compile=allow_compile)
    if intensities_fused_disabled:
        fused_reason = fused_reason or FUSED_DISABLED_REASON
    if explicit is Backend.FUSED and fused_reason is not None:
        return Backend.REFERENCE
    if explicit is Backend.COMPILE and (compile_disabled or compile_reason is not None):
        return Backend.REFERENCE
    return resolve_intensity_backend(
        explicit,
        fused_reason,
        compile_reason,
        fused_available=triton_available,
        compile_available=not compile_disabled,
        is_cuda=is_cuda,
    )


def resolved_backend_metadata(
    settings: Settings,
    *,
    is_cuda: bool,
    triton_available: bool,
    disable_state: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Resolve observed backend tiers and fallback metadata after a run or worker pass."""
    state = backend_disable_state()
    if disable_state is not None:
        for key in _DISABLE_FLAGS:
            state[key] = bool(state[key] or disable_state.get(key, False))
    geometry_request = _requested_geometry_backend(settings)
    intensity_request = _requested_intensity_backend(settings)
    geometry_backend = _resolve_geometry_after_run(
        geometry_request,
        is_cuda=is_cuda,
        triton_available=triton_available,
        geometry_fused_disabled=state["geometry_fused_disabled"],
    )
    intensity_backend = _resolve_intensity_after_run(
        intensity_request,
        is_cuda=is_cuda,
        triton_available=triton_available,
        allow_compile=settings.allow_compile,
        intensities_fused_disabled=state["intensities_fused_disabled"],
        compile_disabled=state["compile_disabled"],
    )
    geometry_explicit = parse_backend(geometry_request)
    intensity_explicit = parse_backend(intensity_request)
    notes: list[str] = []
    if (
        state["geometry_fused_disabled"]
        and geometry_explicit in (None, Backend.FUSED)
        and geometry_backend is not Backend.FUSED
    ):
        notes.append(GEOMETRY_FUSED_FALLBACK_NOTE)
    if (
        state["intensities_fused_disabled"]
        and intensity_explicit in (None, Backend.FUSED)
        and intensity_backend is not Backend.FUSED
    ):
        notes.append(intensity_fused_fallback_note(intensity_backend))
    restraint_explicit = parse_backend(settings.backend)
    if state["restraints_fused_disabled"] and restraint_explicit in (
        None,
        Backend.FUSED,
    ):
        notes.append(RESTRAINTS_FUSED_FALLBACK_NOTE)
    compile_possible = intensity_explicit is Backend.COMPILE or (
        intensity_explicit is None
        and is_cuda
        and intensity_backend is not Backend.FUSED
    )
    if (
        state["compile_disabled"]
        and compile_possible
        and intensity_backend is not Backend.COMPILE
    ):
        notes.append(COMPILE_FALLBACK_NOTE)
    resolved = (
        geometry_backend.value
        if geometry_backend is intensity_backend
        else f"{geometry_backend.value}+{intensity_backend.value}"
    )
    metadata: dict[str, Any] = {
        "geometry_backend": geometry_backend.value,
        "intensities_backend": intensity_backend.value,
        "resolved_backend": resolved,
    }
    any_fused = (
        state["geometry_fused_disabled"]
        or state["intensities_fused_disabled"]
        or state["restraints_fused_disabled"]
    )
    if any_fused:
        metadata["fused_disabled"] = True
    for flag in _DISABLE_FLAGS:
        if state[flag]:
            metadata[flag] = True
    if notes:
        metadata["fallback_note"] = "; ".join(notes)
    return metadata


def _lowest_tier_backend(key: str, values: set[str]) -> str:
    """Choose the most-fallback backend value from per-slice worker values."""
    ranks = _BACKEND_RANKS[key]
    return min(sorted(values), key=lambda value: (ranks.get(value, 0), value))


def merge_backend_metadata(metadatas: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge per-slice metadata, OR-ing disable flags and deduplicating fallback notes."""
    merged: dict[str, Any] = {}
    notes: list[str] = []
    backend_values: dict[str, set[str]] = {
        "geometry_backend": set(),
        "intensities_backend": set(),
    }
    for metadata in metadatas:
        for key, value in metadata.items():
            if key == "fallback_note":
                if value is None:
                    continue
                for part in str(value).split("; "):
                    if part and part not in notes:
                        notes.append(part)
            elif key in _MERGE_FLAGS:
                merged[key] = bool(merged.get(key, False) or value)
            elif key in backend_values:
                if value is not None:
                    backend_values[key].add(str(value))
            else:
                merged[key] = value
    for key, values in backend_values.items():
        if values:
            merged[key] = _lowest_tier_backend(key, values)
    if "geometry_backend" in merged and "intensities_backend" in merged:
        geometry_value = str(merged["geometry_backend"])
        intensity_value = str(merged["intensities_backend"])
        merged["resolved_backend"] = (
            geometry_value
            if geometry_value == intensity_value
            else f"{geometry_value}+{intensity_value}"
        )
    if any(
        merged.get(flag)
        for flag in (
            "geometry_fused_disabled",
            "intensities_fused_disabled",
            "restraints_fused_disabled",
        )
    ):
        merged["fused_disabled"] = True
    if notes:
        merged["fallback_note"] = "; ".join(notes)
    return merged

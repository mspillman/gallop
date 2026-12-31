"""Backend metadata resolution, fallback notes and merging for API execution.

Process-global disable flags record failures that disable a backend tier for the
process. Per-input ``Unsupported`` fallbacks in core dispatch are call-local and
intentionally do not set process-wide disable flags or metadata notes; they
only select the next capable tier for that call.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from gallop.core import geometry as geometry_core
from gallop.core import intensities as intensities_core
from gallop.core import restraints as restraints_core
from gallop.core.backends import (
    FUSED_DISABLED_REASON,
    TRITON_UNAVAILABLE_REASON,
    Backend,
    compile_unavailable_reason,
    parse_backend,
    resolve_chain_backend,
    resolve_intensity_backend,
)
from gallop.optim.settings import Settings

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
FALLBACK_NOTE_SEPARATOR = "\n"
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


def merge_disable_state(*states: Mapping[str, Any] | None) -> dict[str, bool]:
    """Merge backend disable flags from several metadata-like mappings."""
    merged: dict[str, bool] = {}
    for flag in _DISABLE_FLAGS:
        merged[flag] = any(bool(state.get(flag)) for state in states if state)
    return merged


def fallback_note_list(value: Any) -> list[str]:
    """Return full fallback-note strings from a joined string or note sequence."""
    if value is None:
        return []
    if isinstance(value, str):
        parts = value.split(FALLBACK_NOTE_SEPARATOR)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        parts = [str(item) for item in value]
    else:
        parts = [str(value)]
    return [part for part in parts if part]


def combine_fallback_notes(*payloads: Any) -> str | None:
    """Combine fallback-note payloads into one separated string of unique notes."""
    notes: list[str] = []
    for payload in payloads:
        for note in fallback_note_list(payload):
            if note not in notes:
                notes.append(note)
    if not notes:
        return None
    return FALLBACK_NOTE_SEPARATOR.join(notes)


def _requested_geometry_backend(settings: Settings) -> Backend | str | None:
    """Return the configured geometry request, falling back to the shared backend."""
    if settings.geometry_backend is not None:
        return settings.geometry_backend
    return settings.backend


def _requested_intensity_backend(settings: Settings) -> Backend | str | None:
    """Return the configured intensity request, falling back to the shared backend."""
    if settings.intensities_backend is not None:
        return settings.intensities_backend
    return settings.backend


def _resolve_geometry_tier(
    request: Backend | str | None,
    *,
    is_cuda: bool,
    triton_available: bool,
    geometry_fused_disabled: bool,
    strict: bool,
) -> Backend:
    """Resolve the geometry tier for a request, optionally raising for explicit tiers.

    Strict initial resolution follows the core capability contract: a runtime
    fused-disable flag only suppresses automatic selection, while an explicit
    fused request still surfaces its capability reason or attempts the kernel.
    After-run resolution treats a disabled tier as an observed fallback.
    """
    explicit = parse_backend(request)
    if not is_cuda:
        capability_reason: str | None = "device is not CUDA"
    elif not triton_available:
        capability_reason = TRITON_UNAVAILABLE_REASON
    else:
        capability_reason = None
    if geometry_fused_disabled:
        if explicit is None:
            capability_reason = capability_reason or FUSED_DISABLED_REASON
        elif explicit is Backend.FUSED and not strict:
            return Backend.REFERENCE
    if not strict and explicit is Backend.FUSED and capability_reason is not None:
        return Backend.REFERENCE
    return resolve_chain_backend(
        explicit, capability_reason, fused_available=triton_available
    )


def _resolve_intensity_tier(
    request: Backend | str | None,
    *,
    is_cuda: bool,
    triton_available: bool,
    allow_compile: bool,
    intensities_fused_disabled: bool,
    compile_disabled: bool,
    strict: bool,
) -> Backend:
    """Resolve the intensity tier for a request, optionally raising for explicit tiers."""
    explicit = parse_backend(request)
    if not is_cuda:
        fused_reason: str | None = "device is not CUDA"
    elif not triton_available:
        fused_reason = TRITON_UNAVAILABLE_REASON
    else:
        fused_reason = None
    compile_reason = compile_unavailable_reason(allow_compile=allow_compile)
    if is_cuda and not triton_available and compile_reason is None:
        compile_reason = TRITON_UNAVAILABLE_REASON
    if intensities_fused_disabled:
        fused_reason = fused_reason or FUSED_DISABLED_REASON
    if not strict:
        if explicit is Backend.FUSED and fused_reason is not None:
            return resolve_intensity_backend(
                None,
                fused_reason,
                compile_reason,
                fused_available=triton_available,
                compile_available=not compile_disabled,
                is_cuda=is_cuda,
            )
        if explicit is Backend.COMPILE and (
            compile_disabled or compile_reason is not None
        ):
            return Backend.REFERENCE
    return resolve_intensity_backend(
        explicit,
        fused_reason,
        compile_reason,
        fused_available=triton_available,
        compile_available=not compile_disabled,
        is_cuda=is_cuda,
    )


def _backend_metadata_from_state(
    settings: Settings,
    *,
    is_cuda: bool,
    triton_available: bool,
    state: Mapping[str, bool],
    has_restraints: bool,
    strict: bool,
) -> dict[str, Any]:
    """Build backend tiers, disable flags and fallback notes for one disable state."""
    geometry_request = _requested_geometry_backend(settings)
    intensity_request = _requested_intensity_backend(settings)
    geometry_backend = _resolve_geometry_tier(
        geometry_request,
        is_cuda=is_cuda,
        triton_available=triton_available,
        geometry_fused_disabled=state["geometry_fused_disabled"],
        strict=strict,
    )
    intensity_backend = _resolve_intensity_tier(
        intensity_request,
        is_cuda=is_cuda,
        triton_available=triton_available,
        allow_compile=settings.allow_compile,
        intensities_fused_disabled=state["intensities_fused_disabled"],
        compile_disabled=state["compile_disabled"],
        strict=strict,
    )
    geometry_explicit = parse_backend(geometry_request)
    intensity_explicit = parse_backend(intensity_request)
    fused_available = is_cuda and triton_available
    compile_available = compile_unavailable_reason(
        allow_compile=settings.allow_compile
    ) is None and not (is_cuda and not triton_available)
    notes: list[str] = []
    if (
        fused_available
        and state["geometry_fused_disabled"]
        and geometry_explicit in (None, Backend.FUSED)
        and geometry_backend is not Backend.FUSED
    ):
        notes.append(GEOMETRY_FUSED_FALLBACK_NOTE)
    if (
        fused_available
        and state["intensities_fused_disabled"]
        and intensity_explicit in (None, Backend.FUSED)
        and intensity_backend is not Backend.FUSED
    ):
        notes.append(intensity_fused_fallback_note(intensity_backend))
    restraint_explicit = parse_backend(settings.backend)
    if (
        fused_available
        and state["restraints_fused_disabled"]
        and restraint_explicit in (None, Backend.FUSED)
        and has_restraints
    ):
        notes.append(RESTRAINTS_FUSED_FALLBACK_NOTE)
    compile_possible = compile_available and (
        intensity_explicit is Backend.COMPILE
        or (
            intensity_explicit is None
            and is_cuda
            and intensity_backend is not Backend.FUSED
        )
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
    fallback_note = combine_fallback_notes(notes)
    if fallback_note is not None:
        metadata["fallback_note"] = fallback_note
    return metadata


def resolved_backend_metadata(
    settings: Settings,
    *,
    is_cuda: bool,
    triton_available: bool,
    has_restraints: bool | None = None,
    disable_state: Mapping[str, bool] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Resolve backend tiers, disable flags and fallback notes for a run or worker pass.

    When ``disable_state`` is supplied it replaces the process-local core
    disable flags (missing keys count as ``False``); otherwise the process-local
    flags are used. ``has_restraints`` gates the restraint fallback note and
    defaults to whether the settings declare restraints. When ``strict`` is
    true explicitly requested unavailable tiers raise instead of resolving a
    fallback tier.
    """
    state = backend_disable_state()
    if disable_state is not None:
        for key in _DISABLE_FLAGS:
            state[key] = bool(disable_state.get(key, False))
    restraints_present = (
        bool(settings.restraints) if has_restraints is None else bool(has_restraints)
    )
    return _backend_metadata_from_state(
        settings,
        is_cuda=is_cuda,
        triton_available=triton_available,
        state=state,
        has_restraints=restraints_present,
        strict=strict,
    )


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
                for note in fallback_note_list(value):
                    if note not in notes:
                        notes.append(note)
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
        merged["fallback_note"] = FALLBACK_NOTE_SEPARATOR.join(notes)
    return merged

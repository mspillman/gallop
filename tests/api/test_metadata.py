"""Backend fallback metadata resolution and merging tests."""

from __future__ import annotations

from typing import Any

import pytest

from gallop.api.metadata import (
    COMPILE_FALLBACK_NOTE,
    FALLBACK_NOTE_SEPARATOR,
    GEOMETRY_FUSED_FALLBACK_NOTE,
    RESTRAINTS_FUSED_FALLBACK_NOTE,
    combine_fallback_notes,
    fallback_note_list,
    intensity_fused_fallback_note,
    merge_backend_metadata,
    resolved_backend_metadata,
)
from gallop.core.backends import Backend, BackendUnavailableError
from gallop.core.backends import state as backend_state
from gallop.core.backends.state import BackendDomain
from gallop.optim.settings import Settings

_ALL_DISABLED = {
    "geometry_fused_disabled": True,
    "intensities_fused_disabled": True,
    "restraints_fused_disabled": True,
    "compile_disabled": True,
}
_ALL_ENABLED = dict.fromkeys(_ALL_DISABLED, False)
_RESTRAINT = {
    "type": "distance",
    "atom1": "C1",
    "atom2": "O1",
    "value": 1.5,
    "weight": 0.5,
}


def test_resolved_backend_metadata_multi_note_payload_is_exact() -> None:
    """Disabled fused, restraint and compile tiers emit exact ordered fallback notes."""
    settings = Settings(
        backend="auto", allow_compile=True, restraints=(dict(_RESTRAINT),)
    )
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=True,
        disable_state=_ALL_DISABLED,
    )
    expected_note = FALLBACK_NOTE_SEPARATOR.join(
        [
            GEOMETRY_FUSED_FALLBACK_NOTE,
            intensity_fused_fallback_note(Backend.REFERENCE),
            RESTRAINTS_FUSED_FALLBACK_NOTE,
            COMPILE_FALLBACK_NOTE,
        ]
    )
    assert metadata == {
        "geometry_backend": "reference",
        "intensities_backend": "reference",
        "resolved_backend": "reference",
        "fused_disabled": True,
        "geometry_fused_disabled": True,
        "intensities_fused_disabled": True,
        "restraints_fused_disabled": True,
        "compile_disabled": True,
        "fallback_note": expected_note,
    }


def test_resolved_backend_metadata_auto_intensity_falls_back_to_compile() -> None:
    """An auto CUDA intensity request falls to the compile tier when fused is disabled."""
    settings = Settings(
        backend="auto",
        geometry_backend=Backend.REFERENCE,
        allow_compile=True,
    )
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=True,
        disable_state={"intensities_fused_disabled": True},
    )
    assert metadata == {
        "geometry_backend": "reference",
        "intensities_backend": "compile",
        "resolved_backend": "reference+compile",
        "fused_disabled": True,
        "intensities_fused_disabled": True,
        "fallback_note": intensity_fused_fallback_note(Backend.COMPILE),
    }


def test_resolved_backend_metadata_explicit_fused_falls_back_to_compile() -> None:
    """A disabled explicit fused request reports the compile fallback on capable CUDA."""
    settings = Settings(
        backend=Backend.FUSED,
        geometry_backend=Backend.REFERENCE,
        allow_compile=True,
    )
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=True,
        disable_state={"intensities_fused_disabled": True},
    )
    assert metadata["intensities_backend"] == "compile"
    assert metadata["resolved_backend"] == "reference+compile"
    assert metadata["fallback_note"] == intensity_fused_fallback_note(Backend.COMPILE)


def test_resolved_backend_metadata_omits_restraint_note_without_restraints() -> None:
    """The restraint disable flag without restraints does not emit a restraint note."""
    settings = Settings(backend="auto", allow_compile=True)
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=True,
        disable_state=_ALL_DISABLED,
    )
    assert metadata["restraints_fused_disabled"] is True
    assert metadata["fallback_note"] == FALLBACK_NOTE_SEPARATOR.join(
        [
            GEOMETRY_FUSED_FALLBACK_NOTE,
            intensity_fused_fallback_note(Backend.REFERENCE),
            COMPILE_FALLBACK_NOTE,
        ]
    )


def test_resolved_backend_metadata_omits_notes_for_explicit_reference() -> None:
    """Explicit reference requests never record fallback notes despite disable flags."""
    settings = Settings(
        backend=Backend.REFERENCE,
        allow_compile=True,
        restraints=(dict(_RESTRAINT),),
    )
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=True,
        disable_state=_ALL_DISABLED,
    )
    assert metadata["resolved_backend"] == "reference"
    assert metadata["fused_disabled"] is True
    assert metadata["geometry_fused_disabled"] is True
    assert metadata["intensities_fused_disabled"] is True
    assert metadata["restraints_fused_disabled"] is True
    assert metadata["compile_disabled"] is True
    assert "fallback_note" not in metadata


def test_resolved_backend_metadata_disable_state_overrides_core_flags() -> None:
    """A supplied disable_state replaces process-local flags instead of OR-ing them."""
    backend_state.mark_fused_disabled(BackendDomain.GEOMETRY)
    backend_state.mark_fused_disabled(BackendDomain.INTENSITIES)
    backend_state.mark_fused_disabled(BackendDomain.RESTRAINTS)
    backend_state.disable_compilation()
    settings = Settings(backend="auto", allow_compile=False)
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=True,
        disable_state=_ALL_ENABLED,
    )
    assert metadata == {
        "geometry_backend": "fused",
        "intensities_backend": "fused",
        "resolved_backend": "fused",
    }


def test_resolved_backend_metadata_strict_raises_for_unavailable_explicit_tier() -> (
    None
):
    """Strict resolution raises for an explicit unavailable tier that non-strict falls back."""
    settings = Settings(backend=Backend.FUSED, allow_compile=False)
    with pytest.raises(BackendUnavailableError):
        resolved_backend_metadata(
            settings,
            is_cuda=False,
            triton_available=True,
            disable_state=_ALL_ENABLED,
            strict=True,
        )
    fallback = resolved_backend_metadata(
        settings,
        is_cuda=False,
        triton_available=True,
        disable_state=_ALL_ENABLED,
    )
    assert fallback["resolved_backend"] == "reference"
    assert "fallback_note" not in fallback


def test_resolved_backend_metadata_explicit_geometry_fused_ignores_runtime_disable() -> (
    None
):
    """Strict geometry resolution matches core capability: runtime disable only affects auto selection."""
    settings = Settings(backend=Backend.FUSED, allow_compile=False)
    disable_state = {"geometry_fused_disabled": True}
    initial = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=True,
        disable_state=disable_state,
        strict=True,
    )
    assert initial["geometry_backend"] == "fused"
    assert initial["geometry_fused_disabled"] is True
    assert "fallback_note" not in initial
    fallback = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=True,
        disable_state=disable_state,
    )
    assert fallback["geometry_backend"] == "reference"
    assert fallback["intensities_backend"] == "fused"
    assert fallback["resolved_backend"] == "reference+fused"
    assert fallback["fallback_note"] == GEOMETRY_FUSED_FALLBACK_NOTE


def test_merge_backend_metadata_deduplicates_real_note_constants() -> None:
    """Merging keeps full note constants intact while removing cross-slice duplicates."""
    geometry_note = GEOMETRY_FUSED_FALLBACK_NOTE
    intensity_note = intensity_fused_fallback_note(Backend.REFERENCE)
    first: dict[str, Any] = {
        "geometry_backend": "reference",
        "intensities_backend": "fused",
        "geometry_fused_disabled": True,
        "fallback_note": FALLBACK_NOTE_SEPARATOR.join([geometry_note, intensity_note]),
    }
    second: dict[str, Any] = {
        "geometry_backend": "fused",
        "intensities_backend": "compile",
        "compile_disabled": True,
        "fallback_note": FALLBACK_NOTE_SEPARATOR.join(
            [intensity_note, COMPILE_FALLBACK_NOTE]
        ),
    }
    merged = merge_backend_metadata([first, second])
    assert merged["geometry_backend"] == "reference"
    assert merged["intensities_backend"] == "compile"
    assert merged["resolved_backend"] == "reference+compile"
    assert merged["geometry_fused_disabled"] is True
    assert merged["compile_disabled"] is True
    assert merged["fused_disabled"] is True
    assert merged["fallback_note"] == FALLBACK_NOTE_SEPARATOR.join(
        [geometry_note, intensity_note, COMPILE_FALLBACK_NOTE]
    )


def test_merge_backend_metadata_accepts_list_payloads_and_preserves_semicolons() -> (
    None
):
    """List note payloads merge like joined strings without splitting note prose."""
    merged = merge_backend_metadata(
        [
            {
                "fallback_note": [
                    GEOMETRY_FUSED_FALLBACK_NOTE,
                    RESTRAINTS_FUSED_FALLBACK_NOTE,
                ]
            },
            {"fallback_note": RESTRAINTS_FUSED_FALLBACK_NOTE},
        ]
    )
    assert merged["fallback_note"] == FALLBACK_NOTE_SEPARATOR.join(
        [GEOMETRY_FUSED_FALLBACK_NOTE, RESTRAINTS_FUSED_FALLBACK_NOTE]
    )


def test_combine_and_split_fallback_notes_round_trip() -> None:
    """Combined note payloads split back into the exact original note strings."""
    combined = combine_fallback_notes(
        [GEOMETRY_FUSED_FALLBACK_NOTE],
        RESTRAINTS_FUSED_FALLBACK_NOTE,
        None,
        RESTRAINTS_FUSED_FALLBACK_NOTE,
    )
    assert combined == FALLBACK_NOTE_SEPARATOR.join(
        [GEOMETRY_FUSED_FALLBACK_NOTE, RESTRAINTS_FUSED_FALLBACK_NOTE]
    )
    assert fallback_note_list(combined) == [
        GEOMETRY_FUSED_FALLBACK_NOTE,
        RESTRAINTS_FUSED_FALLBACK_NOTE,
    ]


def test_resolved_backend_metadata_suppresses_fused_notes_on_cpu() -> None:
    """Process-wide fused disable flags emit no fused notes on non-CUDA runs."""
    settings = Settings(
        backend="auto", allow_compile=True, restraints=(dict(_RESTRAINT),)
    )
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=False,
        triton_available=True,
        disable_state=_ALL_DISABLED,
    )
    assert metadata["resolved_backend"] == "reference"
    assert metadata["geometry_fused_disabled"] is True
    assert metadata["intensities_fused_disabled"] is True
    assert metadata["restraints_fused_disabled"] is True
    assert "fallback_note" not in metadata


def test_resolved_backend_metadata_suppresses_fused_notes_without_triton() -> None:
    """Without Triton, CUDA auto resolution uses reference instead of compile."""
    settings = Settings(
        backend="auto", allow_compile=True, restraints=(dict(_RESTRAINT),)
    )
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=False,
        disable_state={
            "geometry_fused_disabled": True,
            "intensities_fused_disabled": True,
            "restraints_fused_disabled": True,
            "compile_disabled": False,
        },
    )
    assert metadata["geometry_backend"] == "reference"
    assert metadata["intensities_backend"] == "reference"
    assert metadata["resolved_backend"] == "reference"
    assert "fallback_note" not in metadata


def test_resolved_backend_metadata_no_triton_rejects_explicit_compile() -> None:
    """An explicit CUDA compile request fails clearly without Triton."""
    settings = Settings(
        backend=Backend.REFERENCE,
        intensities_backend=Backend.COMPILE,
        allow_compile=True,
    )
    fallback = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=False,
        strict=False,
    )
    assert fallback["intensities_backend"] == "reference"
    assert fallback["resolved_backend"] == "reference"
    with pytest.raises(BackendUnavailableError, match="Triton kernels"):
        resolved_backend_metadata(
            settings,
            is_cuda=True,
            triton_available=False,
            strict=True,
        )


def test_resolved_backend_metadata_omits_compile_note_when_allow_compile_is_false() -> (
    None
):
    """A disabled compile tier emits no note when compilation is not permitted."""
    settings = Settings(backend="auto", allow_compile=False)
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=True,
        disable_state={
            "geometry_fused_disabled": True,
            "intensities_fused_disabled": True,
            "compile_disabled": True,
        },
    )
    assert metadata["resolved_backend"] == "reference"
    assert metadata["fallback_note"] == FALLBACK_NOTE_SEPARATOR.join(
        [
            GEOMETRY_FUSED_FALLBACK_NOTE,
            intensity_fused_fallback_note(Backend.REFERENCE),
        ]
    )
    assert COMPILE_FALLBACK_NOTE not in metadata["fallback_note"]


def test_resolved_backend_metadata_omits_explicit_compile_note_when_unavailable() -> (
    None
):
    """An explicit compile request that cannot compile emits no compile fallback note."""
    settings = Settings(
        backend=Backend.REFERENCE,
        intensities_backend=Backend.COMPILE,
        allow_compile=False,
    )
    metadata = resolved_backend_metadata(
        settings,
        is_cuda=True,
        triton_available=True,
        disable_state={"compile_disabled": True},
    )
    assert metadata["intensities_backend"] == "reference"
    assert "fallback_note" not in metadata

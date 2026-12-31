"""Triton block-size probing, deterministic selection and persistent caching.

The tuner measures the real Triton wrappers on the actual run tensors and
shapes for four kernel families:

* ``geometry``: the ZM-to-Cartesian chain and rigid-body transform wrapper
  :func:`gallop.core.backends.zmchain_triton.get_asymmetric_coords`, timed as
  one forward-plus-backward kernel step per sample-block candidate.
* ``restraints``: the fused restraint wrapper
  :func:`gallop.core.backends.restraints_triton.calculate_restraint_penalties`,
  timed as a forward-plus-backward step when restraint inputs are present.
* ``intensity_fast_trig``: the fused intensity wrapper
  :func:`gallop.core.backends.intensities_triton.calculate_fallback_intensities`
  with ``fast_trig=True``, timed for four-block tile candidates.
* ``intensity_accurate_trig``: the same intensity wrapper with
  ``fast_trig=False``, tuned and cached separately.

Every candidate is warmed up outside the timed region so JIT compilation is
excluded, then timed for several repeats with CUDA synchronisation and reduced
throughput medians. Failed or timed-out candidates become failed
:class:`~gallop.tuning.CandidateMeasurement` entries; the tested defaults are
returned with fallback provenance when no candidate succeeds. Selection keeps
the tested default when it is within the configured throughput plateau
tolerance of the best candidate and otherwise takes the deterministic fastest
candidate.

Persistent cache entries use :class:`gallop.tuning.TuningCache` in a
caller-supplied directory. Cache keys include the tuning layer, cache schema,
GPU name and compute capability, Triton and PyTorch versions, kernel identity
and version, shape/topology bucket, dtype, fast-trig mode, backend mode and the
candidate grid. Missing, corrupt, mismatched or obsolete-schema entries are
misses; fresh probes replace them. Failed fallback results are not cached.

Run-path integration
--------------------
A future tuner-aware minimiser should call
:func:`resolve_triton_blocks` once during run preparation, before creating the
immutable run snapshot, using the same tensors, restraint container and
backend settings that the run will use::

    selection = resolve_triton_blocks(
        prepared.tensors,
        restraint_inputs=prepared.restraint_inputs,
        asymmetric_frac_coords=None,
        triton_block_s=config.backend.triton_block_s,
        triton_block_mode=config.backend.triton_block_mode,
        intensity_triton_blocks=config.backend.intensity_triton_blocks,
        fast_trig=resolve_intensity_kernel_options().fast_trig,
        atom_major=prepared.prefer_atom_major,
        cache_dir=workspace_cache_dir,
        force_refresh=False,
    )

The caller then passes ``selection.triton_block_s`` to the geometry and
restraint calls and resolves the intensity options from the concrete tuple::

    options = resolve_intensity_kernel_options(
        fast_trig=selection.fast_trig,
        blocks=selection.intensity_blocks,
    )
    calculated = calculate_intensities(..., kernel_options=options)

``selection.results`` maps each tuned family to its
:class:`~gallop.tuning.TritonBlockTuningResult`, including the intermediate
``sample_block`` combination of geometry and restraint timings, and
``selection.sample_block_result`` / ``selection.intensity_result`` expose the
two resolved records directly for run provenance.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import logging
import math
import signal
import statistics
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import torch
from torch import Tensor

from gallop.core.backends import selector
from gallop.core.backends import state as backend_state
from gallop.core.device import resolve_device
from gallop.tuning import (
    TUNING_CACHE_SCHEMA_VERSION,
    CandidateMeasurement,
    TritonBlockTuningResult,
    TuningCache,
    TuningCacheEntry,
    TuningProvenance,
    TuningSource,
    cache_key_for,
)

if TYPE_CHECKING:
    from gallop.core.chisqd_inputs.models import ChisqdInputs
    from gallop.core.restraints import RestraintInputs

logger = logging.getLogger(__name__)

TRITON_TUNING_LAYER = "triton_block_tuning"
TRITON_KERNEL_TUNING_VERSION = "1"
DEFAULT_SAMPLE_BLOCK_S = 128
SAMPLE_BLOCK_CANDIDATES: tuple[int, ...] = (32, 64, 128, 256)
INTENSITY_BLOCK_SIZE_NAMES: tuple[str, ...] = (
    "forward_sample",
    "forward_reflection",
    "backward_sample",
    "backward_atom",
)
SAMPLE_BLOCK_SIZE_NAMES: tuple[str, ...] = ("triton_block_s",)

GEOMETRY_FAMILY = "geometry"
RESTRAINTS_FAMILY = "restraints"
SAMPLE_BLOCK_FAMILY = "sample_block"
INTENSITY_FAST_TRIG_FAMILY = "intensity_fast_trig"
INTENSITY_ACCURATE_TRIG_FAMILY = "intensity_accurate_trig"
ALL_KERNEL_FAMILIES: tuple[str, ...] = (
    GEOMETRY_FAMILY,
    RESTRAINTS_FAMILY,
    INTENSITY_FAST_TRIG_FAMILY,
    INTENSITY_ACCURATE_TRIG_FAMILY,
)

_INTENSITY_BLOCK_BITS = 32
_INTENSITY_BLOCK_MASK = (1 << _INTENSITY_BLOCK_BITS) - 1
_FALLBACK_FAST_TRIG_BLOCKS: tuple[int, int, int, int] = (128, 16, 128, 8)
_FALLBACK_ACCURATE_TRIG_BLOCKS: tuple[int, int, int, int] = (32, 16, 128, 4)

BlockCandidate: TypeAlias = int | tuple[int, int, int, int]
TimingHook: TypeAlias = Callable[[Callable[[], None]], float]


class TritonProbeTimeout(TimeoutError):
    """Raised when one candidate probe exceeds its per-candidate timeout."""


class TritonProbeBudgetExceeded(TimeoutError):
    """Raised when the whole family probe exceeds its time budget."""


@dataclass(frozen=True, slots=True)
class TritonDeviceInfo:
    """Hardware and runtime identity used in cache keys and provenance.

    Attributes:
        name: GPU device name reported by PyTorch, or ``"cpu"`` off CUDA.
        compute_capability: CUDA compute capability formatted as ``major.minor``.
        triton_version: Installed Triton distribution version or ``"absent"``.
        torch_version: Installed PyTorch version string.
    """

    name: str
    compute_capability: str
    triton_version: str
    torch_version: str

    def __post_init__(self) -> None:
        """Reject missing hardware or runtime identity strings."""
        for field_name in (
            "name",
            "compute_capability",
            "triton_version",
            "torch_version",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class TritonProbePolicy:
    """Warm-up, repeat, timeout and plateau policy for one candidate probe.

    Attributes:
        warmup: Number of untimed warm-up calls per candidate; at least one so
            Triton compilation is always outside the timed region.
        repeats: Number of timed calls per candidate; the median is reported.
        candidate_timeout_seconds: Optional per-candidate timeout in seconds.
        probe_time_budget_seconds: Optional total family probe budget in
            seconds; candidates started after the budget fail as timed out.
        plateau_tolerance: Default-retention plateau tolerance in ``[0, 1]``.
    """

    warmup: int = 2
    repeats: int = 5
    candidate_timeout_seconds: float | None = 30.0
    probe_time_budget_seconds: float | None = 120.0
    plateau_tolerance: float = 0.05

    def __post_init__(self) -> None:
        """Validate warm-up, repeat, timeout and tolerance values."""
        if isinstance(self.warmup, bool) or self.warmup < 1:
            raise ValueError("warmup must be a positive integer")
        if isinstance(self.repeats, bool) or self.repeats < 1:
            raise ValueError("repeats must be a positive integer")
        if self.candidate_timeout_seconds is not None and (
            not math.isfinite(self.candidate_timeout_seconds)
            or self.candidate_timeout_seconds <= 0.0
        ):
            raise ValueError(
                "candidate_timeout_seconds must be positive and finite when supplied"
            )
        if self.probe_time_budget_seconds is not None and (
            not math.isfinite(self.probe_time_budget_seconds)
            or self.probe_time_budget_seconds <= 0.0
        ):
            raise ValueError(
                "probe_time_budget_seconds must be positive and finite when supplied"
            )
        if (
            not math.isfinite(self.plateau_tolerance)
            or self.plateau_tolerance < 0.0
            or self.plateau_tolerance > 1.0
        ):
            raise ValueError("plateau_tolerance must be a finite number in [0, 1]")


@dataclass(frozen=True, slots=True)
class TritonBlockSelection:
    """Concrete block values and tuning provenance resolved for one run context.

    Attributes:
        triton_block_s: Resolved sample block for the fused geometry, restraint
            and Z-matrix wrappers.
        intensity_blocks: Resolved four-block tuple ordered as forward sample,
            forward reflection, backward sample and backward atom.
        fast_trig: Trig path the resolved intensity blocks were tuned for.
        triton_block_mode: Requested sample-block mode (``manual`` or ``auto``).
        intensity_triton_blocks: Requested intensity-block mode (``default`` or
            ``auto``).
        results: Per-family tuning results keyed by family name, including the
            combined ``sample_block`` result.
        sample_block_result: Combined sample-block result, when resolved.
        intensity_result: Intensity result for the active trig path, when
            resolved.
    """

    triton_block_s: int
    intensity_blocks: tuple[int, int, int, int]
    fast_trig: bool
    triton_block_mode: str
    intensity_triton_blocks: str
    results: Mapping[str, TritonBlockTuningResult]
    sample_block_result: TritonBlockTuningResult | None = None
    intensity_result: TritonBlockTuningResult | None = None

    def __post_init__(self) -> None:
        """Validate the resolved concrete block values."""
        if self.triton_block_s <= 0:
            raise ValueError("triton_block_s must be a positive integer")
        intensity_blocks = tuple(self.intensity_blocks)
        if len(intensity_blocks) != 4:
            raise ValueError("intensity_blocks must contain four block sizes")
        normalized = tuple(
            _validate_block_value(value, INTENSITY_BLOCK_SIZE_NAMES[index])
            for index, value in enumerate(intensity_blocks)
        )
        object.__setattr__(
            self,
            "intensity_blocks",
            (
                normalized[0],
                normalized[1],
                normalized[2],
                normalized[3],
            ),
        )


def _is_power_of_two(value: int) -> bool:
    """Return whether an integer is a positive power of two."""
    return value > 0 and (value & (value - 1)) == 0


def _validate_block_value(value: Any, label: str) -> int:
    """Validate one block extent as a positive power-of-two integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} block size must be an integer")
    if not _is_power_of_two(value):
        raise ValueError(
            f"{label} block size must be a positive power of two, got {value}"
        )
    return value


def _validate_intensity_tuple(value: Sequence[int]) -> tuple[int, int, int, int]:
    """Validate four intensity block extents in canonical kernel order."""
    if len(value) != 4:
        raise ValueError("intensity block tuple must contain four values")
    normalized = tuple(
        _validate_block_value(item, INTENSITY_BLOCK_SIZE_NAMES[index])
        for index, item in enumerate(value)
    )
    return (normalized[0], normalized[1], normalized[2], normalized[3])


def encode_intensity_blocks(blocks: tuple[int, int, int, int]) -> int:
    """Encode a scored intensity block tuple as a stable positive candidate id.

    ``CandidateMeasurement.candidate`` is an integer, so four-block intensity
    candidates are packed into one integer using 32 bits per block extent.
    The encoding is reversible with :func:`decode_intensity_blocks`.

    Args:
        blocks: Four block extents ordered as forward sample, forward
            reflection, backward sample and backward atom.

    Returns:
        Positive integer candidate identifier.

    Raises:
        ValueError: If any extent is not a positive power of two or does not
            fit in the 32-bit encoding slot.
    """
    validated = _validate_intensity_tuple(blocks)
    for value in validated:
        if value > _INTENSITY_BLOCK_MASK:
            raise ValueError("intensity block size does not fit the candidate encoding")
    return (
        (validated[0] << (3 * _INTENSITY_BLOCK_BITS))
        | (validated[1] << (2 * _INTENSITY_BLOCK_BITS))
        | (validated[2] << _INTENSITY_BLOCK_BITS)
        | validated[3]
    )


def decode_intensity_blocks(candidate: int) -> tuple[int, int, int, int]:
    """Decode a packed intensity candidate identifier back to four block extents.

    Args:
        candidate: Integer identifier produced by :func:`encode_intensity_blocks`.

    Returns:
        Four block extents in canonical order.

    Raises:
        ValueError: If the integer is not a valid packed power-of-two tuple.
    """
    if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate <= 0:
        raise ValueError("intensity candidate id must be a positive integer")
    if candidate >> (4 * _INTENSITY_BLOCK_BITS):
        raise ValueError("intensity candidate id has out-of-range bits")
    values = (
        (candidate >> (3 * _INTENSITY_BLOCK_BITS)) & _INTENSITY_BLOCK_MASK,
        (candidate >> (2 * _INTENSITY_BLOCK_BITS)) & _INTENSITY_BLOCK_MASK,
        (candidate >> _INTENSITY_BLOCK_BITS) & _INTENSITY_BLOCK_MASK,
        candidate & _INTENSITY_BLOCK_MASK,
    )
    return _validate_intensity_tuple(values)


def _validate_block_size_names(block_size_names: Sequence[str]) -> tuple[str, ...]:
    """Validate and return the block parameter names for one kernel family."""
    names = tuple(block_size_names)
    if not names:
        raise ValueError("block_size_names must contain at least one name")
    if len(set(names)) != len(names):
        raise ValueError("block_size_names must be unique")
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError("block_size_names must be non-empty strings")
    if len(names) not in (1, len(INTENSITY_BLOCK_SIZE_NAMES)):
        raise ValueError(
            "block_size_names must name either one sample block or four intensity blocks"
        )
    return names


def _normalize_candidate(
    candidate: BlockCandidate, *, block_size_names: Sequence[str]
) -> BlockCandidate:
    """Validate one scalar or tuple candidate against the family block names."""
    if len(block_size_names) == 1:
        if isinstance(candidate, bool) or not isinstance(candidate, int):
            raise ValueError(
                f"{block_size_names[0]} candidate must be a positive power-of-two integer"
            )
        return _validate_block_value(candidate, block_size_names[0])
    if not isinstance(candidate, tuple):
        raise ValueError("intensity candidates must be four-block tuples")
    if len(candidate) != len(block_size_names):
        raise ValueError(
            f"intensity candidate must contain {len(block_size_names)} block sizes"
        )
    return _validate_intensity_tuple(candidate)


def _candidate_id(candidate: BlockCandidate, *, block_size_names: Sequence[str]) -> int:
    """Return the integer candidate identifier used by measurement records."""
    if len(block_size_names) == 1:
        return int(cast(int, candidate))
    return encode_intensity_blocks(cast(tuple[int, int, int, int], candidate))


def _candidate_block_map(
    candidate: BlockCandidate, *, block_size_names: Sequence[str]
) -> dict[str, int]:
    """Expand one candidate into a mapping keyed by block parameter name."""
    if len(block_size_names) == 1:
        return {block_size_names[0]: int(cast(int, candidate))}
    values = cast(tuple[int, int, int, int], candidate)
    return dict(zip(block_size_names, values, strict=True))


def _normalize_candidates(
    candidates: Sequence[BlockCandidate],
    *,
    default_candidate: BlockCandidate,
    block_size_names: Sequence[str],
) -> tuple[list[BlockCandidate], BlockCandidate]:
    """Validate, deduplicate and default-check a family candidate grid."""
    normalized: list[BlockCandidate] = []
    seen: set[BlockCandidate] = set()
    for candidate in candidates:
        value = _normalize_candidate(candidate, block_size_names=block_size_names)
        if value in seen:
            continue
        seen.add(value)
        normalized.append(value)
    if not normalized:
        raise ValueError("candidates must contain at least one block configuration")
    default_value = _normalize_candidate(
        default_candidate, block_size_names=block_size_names
    )
    if default_value not in seen:
        raise ValueError(
            "candidates must include the tested default block configuration"
        )
    return normalized, default_value


def sample_block_candidates(
    default: int = DEFAULT_SAMPLE_BLOCK_S,
) -> tuple[int, ...]:
    """Return the sample-block candidate grid including the tested default.

    Args:
        default: Tested sample block that must be present in the grid.

    Returns:
        Candidate sample block sizes, all positive powers of two.

    Raises:
        ValueError: If ``default`` is not a positive power of two.
    """
    validated_default = _validate_block_value(default, "triton_block_s")
    values = list(SAMPLE_BLOCK_CANDIDATES)
    if validated_default not in values:
        values.append(validated_default)
    return tuple(sorted(set(values)))


def default_intensity_blocks(fast_trig: bool) -> tuple[int, int, int, int]:
    """Return the tested default intensity block tuple for one trig path.

    The defaults are read from the intensity backend module when it is
    importable so the tuner tracks the shipped kernel constants; CPU-only
    environments without Triton fall back to the documented tested values.

    Args:
        fast_trig: Whether to resolve the fast-trig or accurate-trig defaults.

    Returns:
        Four block extents ordered as forward sample, forward reflection,
        backward sample and backward atom.
    """
    fallback = (
        _FALLBACK_FAST_TRIG_BLOCKS if fast_trig else _FALLBACK_ACCURATE_TRIG_BLOCKS
    )
    try:
        module = backend_state.load_backend_module("intensities_triton")
        options = module.resolve_intensity_kernel_options(fast_trig=fast_trig)
        values = tuple(int(value) for value in options.blocks)
        if len(values) == 4:
            return _validate_intensity_tuple(values)
    except Exception:  # pragma: no cover - absent Triton or import errors
        logger.debug(
            "using documented intensity defaults because the fused intensity "
            "module could not be queried",
            exc_info=True,
        )
    return fallback


def intensity_block_candidates(
    fast_trig: bool, *, default: tuple[int, int, int, int] | None = None
) -> tuple[tuple[int, int, int, int], ...]:
    """Return a small intensity block grid around the tested default.

    One dimension is varied at a time from the tested default so the grid stays
    small while covering forward sample, forward reflection, backward sample
    and backward atom tiles. Every block extent is a positive power of two and
    the tested default is always present.

    Args:
        fast_trig: Whether the grid targets the fast-trig or accurate-trig path.
        default: Optional explicit default tuple; uses
            :func:`default_intensity_blocks` when omitted.

    Returns:
        Ordered candidate tuples without duplicates, starting with the default.

    Raises:
        ValueError: If the default tuple is not four positive powers of two.
    """
    base = (
        default_intensity_blocks(fast_trig)
        if default is None
        else _validate_intensity_tuple(default)
    )
    forward_sample, forward_reflection, backward_sample, backward_atom = base
    variations: list[tuple[int, int, int, int]] = [base]
    for index, low, high in (
        (0, max(16, forward_sample // 2), min(256, forward_sample * 2)),
        (1, max(4, forward_reflection // 2), min(64, forward_reflection * 2)),
        (2, max(16, backward_sample // 2), min(512, backward_sample * 2)),
        (3, max(2, backward_atom // 2), min(32, backward_atom * 2)),
    ):
        for value in (low, high):
            if value == base[index] or not _is_power_of_two(value):
                continue
            variant = list(base)
            variant[index] = value
            candidate = _validate_intensity_tuple(variant)
            if candidate not in variations:
                variations.append(candidate)
    return tuple(variations)


def detect_triton_device_info(
    device: torch.device | str | None = None,
) -> TritonDeviceInfo:
    """Return hardware and runtime identity for Triton tuning cache keys.

    Args:
        device: Optional device selector; defaults to the current CUDA device
            when one is available and the CPU otherwise.

    Returns:
        Device name, compute capability, Triton version and PyTorch version.
    """
    resolved = resolve_device(device)
    if resolved.type == "cuda" and torch.cuda.is_available():
        index = (
            torch.cuda.current_device() if resolved.index is None else resolved.index
        )
        name = str(torch.cuda.get_device_name(index))
        major, minor = torch.cuda.get_device_capability(index)
        capability = f"{int(major)}.{int(minor)}"
    else:
        name = resolved.type if resolved.type == "cpu" else str(resolved)
        capability = "0.0"
    try:
        triton_version = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        triton_version = "absent"
    return TritonDeviceInfo(
        name=name,
        compute_capability=capability,
        triton_version=triton_version,
        torch_version=str(torch.__version__),
    )


def _count_bucket(value: int) -> int:
    """Return the next power-of-two bucket for a non-negative count."""
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _inputs_n_samples(inputs: ChisqdInputs) -> int:
    """Return the sample count represented by a typed chisqd input container."""
    if inputs.external is not None:
        return int(inputs.external.shape[0])
    if inputs.asymmetric_frac_coords is not None:
        return int(inputs.asymmetric_frac_coords.shape[0])
    return 1


def _inputs_dtype(inputs: ChisqdInputs) -> str:
    """Return the working dtype string for cache keys and probe records."""
    tensor = inputs.external if inputs.external is not None else inputs.hkl
    return str(tensor.dtype)


def _geometry_shape_bucket(inputs: ChisqdInputs, *, atom_major: bool) -> dict[str, Any]:
    """Return the topology/shape bucket used to cache geometry block tuning."""
    fragments: list[dict[str, int]] = []
    for index, dof in enumerate(inputs.zmatrices_degrees_of_freedom):
        n_atoms = (
            int(inputs.initial_D2[index].shape[0])
            if index < len(inputs.initial_D2)
            else 0
        )
        n_torsions = (
            int(inputs.torsion_refinable_indices[index].numel())
            if index < len(inputs.torsion_refinable_indices)
            else 0
        )
        fragments.append({"dof": int(dof), "atoms": n_atoms, "torsions": n_torsions})
    return {
        "n_samples": _count_bucket(_inputs_n_samples(inputs)),
        "fragments": fragments,
        "atom_major": bool(atom_major),
    }


def _restraint_shape_bucket(
    inputs: ChisqdInputs,
    restraint_inputs: RestraintInputs,
    *,
    atom_major: bool,
) -> dict[str, Any]:
    """Return the topology/shape bucket used to cache restraint block tuning."""
    n_atoms = sum(
        int(tensor.shape[0]) for tensor in inputs.initial_D2 if tensor is not None
    )
    return {
        "n_samples": _count_bucket(_inputs_n_samples(inputs)),
        "n_atoms": n_atoms,
        "n_fragments": len(inputs.zmatrices_degrees_of_freedom),
        "distance": int(restraint_inputs.distance_atoms.shape[0]),
        "angle": int(restraint_inputs.angle_atoms.shape[0]),
        "torsion": int(restraint_inputs.torsion_atoms.shape[0]),
        "atom_major": bool(atom_major),
    }


def _intensity_shape_bucket(
    inputs: ChisqdInputs, *, atom_major: bool
) -> dict[str, Any]:
    """Return the shape/topology bucket used to cache intensity block tuning."""
    n_symops = int(inputs.affine.shape[0])
    n_cell_atoms = int(inputs.prefix_full.shape[1])
    n_atoms_asymmetric = n_cell_atoms // n_symops if n_symops else 0
    return {
        "n_samples": _count_bucket(_inputs_n_samples(inputs)),
        "n_reflections": _count_bucket(int(inputs.hkl.shape[1])),
        "n_atoms_asymmetric": n_atoms_asymmetric,
        "n_symops": n_symops,
        "centrosymmetric": bool(inputs.centrosymmetric),
        "atom_major": bool(atom_major),
    }


def triton_block_cache_key(
    *,
    kernel: str,
    kernel_version: str,
    device_info: TritonDeviceInfo,
    shape_bucket: Mapping[str, Any],
    dtype: str,
    fast_trig: bool | None,
    backend_mode: str,
    candidates: Sequence[BlockCandidate],
) -> str:
    """Return the canonical cache key for one kernel-family tuning probe.

    Args:
        kernel: Kernel family identifier such as ``"geometry"`` or
            ``"intensity_fast_trig"``.
        kernel_version: Version marker for the kernel/probe identity.
        device_info: GPU name, compute capability and runtime versions.
        shape_bucket: JSON-serialisable shape/topology bucket for the probe.
        dtype: Working tensor dtype string.
        fast_trig: Fast-trig mode for intensity probes, or ``None`` for
            sample-block kernels where trig mode does not apply.
        backend_mode: Settings-derived backend mode included in the key.
        candidates: Candidate grid measured by the probe.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 cache key.

    Raises:
        ValueError: If ``kernel``, ``kernel_version`` or ``backend_mode`` is
            empty, or the payload is not canonically serialisable.
    """
    for label, value in (
        ("kernel", kernel),
        ("kernel_version", kernel_version),
        ("backend_mode", backend_mode),
    ):
        if not value:
            raise ValueError(f"{label} must be a non-empty string")
    encoded_candidates: list[int | list[int]] = []
    for candidate in candidates:
        if isinstance(candidate, tuple):
            encoded_candidates.append(list(_validate_intensity_tuple(candidate)))
        else:
            encoded_candidates.append(
                int(_validate_block_value(candidate, "candidate"))
            )
    payload: dict[str, Any] = {
        "layer": TRITON_TUNING_LAYER,
        "schema_version": TUNING_CACHE_SCHEMA_VERSION,
        "kernel": kernel,
        "kernel_version": kernel_version,
        "gpu_name": device_info.name,
        "compute_capability": device_info.compute_capability,
        "triton_version": device_info.triton_version,
        "torch_version": device_info.torch_version,
        "shape_bucket": dict(shape_bucket),
        "dtype": dtype,
        "fast_trig": fast_trig,
        "backend_mode": backend_mode,
        "candidates": encoded_candidates,
    }
    return cache_key_for(payload)


def _measurement_to_payload(measurement: CandidateMeasurement) -> dict[str, Any]:
    """Serialise one candidate measurement into a strict JSON object."""
    return {
        "candidate": measurement.candidate,
        "throughput": measurement.throughput,
        "step_time_seconds": measurement.step_time_seconds,
        "predicted_iteration_seconds": measurement.predicted_iteration_seconds,
        "peak_memory_bytes": measurement.peak_memory_bytes,
        "succeeded": measurement.succeeded,
        "failure_reason": measurement.failure_reason,
    }


def _measurement_from_payload(payload: Any) -> CandidateMeasurement:
    """Parse and validate one candidate measurement from a cache payload."""
    if not isinstance(payload, Mapping):
        raise ValueError("measurement payload must be a mapping")
    candidate = payload["candidate"]
    succeeded = payload["succeeded"]
    if not isinstance(candidate, int):
        raise ValueError("measurement candidate must be an integer")
    if not isinstance(succeeded, bool):
        raise ValueError("measurement succeeded flag must be a boolean")
    if succeeded:
        throughput = payload["throughput"]
        step_time = payload.get("step_time_seconds")
        if not isinstance(throughput, (int, float)):
            raise ValueError("measurement throughput must be numeric")
        return CandidateMeasurement(
            candidate=candidate,
            throughput=float(throughput),
            step_time_seconds=(
                None if step_time is None else float(cast(float, step_time))
            ),
            predicted_iteration_seconds=(
                None
                if payload.get("predicted_iteration_seconds") is None
                else float(payload["predicted_iteration_seconds"])
            ),
            peak_memory_bytes=payload.get("peak_memory_bytes"),
            succeeded=True,
        )
    reason = payload.get("failure_reason")
    if not isinstance(reason, str) or not reason:
        raise ValueError("failed measurement must carry a failure reason")
    return CandidateMeasurement.failed(
        candidate,
        reason,
        peak_memory_bytes=payload.get("peak_memory_bytes"),
    )


def _serialise_result(result: TritonBlockTuningResult) -> dict[str, Any]:
    """Serialise a successful tuning result into a strict JSON cache payload."""
    return {
        "kernel": result.kernel,
        "block_sizes": dict(result.block_sizes),
        "selected_candidate": result.selected_candidate,
        "measurements": [
            _measurement_to_payload(measurement) for measurement in result.measurements
        ],
        "predicted_step_seconds": result.predicted_step_seconds,
        "predicted_iteration_seconds": result.predicted_iteration_seconds,
        "predicted_throughput": result.predicted_throughput,
    }


def _result_from_cache_entry(
    entry: TuningCacheEntry,
    *,
    kernel: str,
    block_size_names: Sequence[str],
    requested_mode: str,
    wall_clock: Callable[[], float],
) -> TritonBlockTuningResult | None:
    """Reconstruct a tuning result from a cache entry, returning None if invalid."""
    payload = entry.payload
    try:
        if payload.get("kernel") != kernel:
            return None
        block_sizes_payload = payload["block_sizes"]
        if not isinstance(block_sizes_payload, Mapping):
            return None
        if set(block_sizes_payload) != set(block_size_names):
            return None
        block_sizes: dict[str, int] = {}
        for name in block_size_names:
            value = block_sizes_payload[name]
            if isinstance(value, bool) or not isinstance(value, int):
                return None
            block_sizes[name] = _validate_block_value(value, name)
        measurements_payload = payload["measurements"]
        if not isinstance(measurements_payload, list) or not measurements_payload:
            return None
        measurements = tuple(
            _measurement_from_payload(item) for item in measurements_payload
        )
        selected_candidate = payload.get("selected_candidate")
        if (
            isinstance(selected_candidate, bool)
            or not isinstance(selected_candidate, int)
            or selected_candidate <= 0
        ):
            return None
        expected_selected = (
            block_sizes[block_size_names[0]]
            if len(block_size_names) == 1
            else encode_intensity_blocks(
                cast(
                    tuple[int, int, int, int],
                    tuple(block_sizes[name] for name in block_size_names),
                )
            )
        )
        if selected_candidate != expected_selected:
            return None
        selected_measurement = next(
            (
                measurement
                for measurement in measurements
                if measurement.succeeded and measurement.candidate == selected_candidate
            ),
            None,
        )
        if selected_measurement is None:
            return None
        predicted_step = payload.get("predicted_step_seconds")
        predicted_throughput = payload.get("predicted_throughput")
        predicted_iteration = payload.get("predicted_iteration_seconds")
        age = max(0.0, float(wall_clock()) - float(entry.created_at))
        provenance = TuningProvenance(
            source=TuningSource.CACHE,
            cache_key=entry.key,
            cache_age_seconds=age,
            requested_mode=requested_mode,
        )
        return TritonBlockTuningResult(
            block_sizes=block_sizes,
            provenance=provenance,
            kernel=kernel,
            selected_candidate=selected_candidate,
            selected_measurement=selected_measurement,
            measurements=measurements,
            predicted_step_seconds=(
                None if predicted_step is None else float(cast(float, predicted_step))
            ),
            predicted_iteration_seconds=(
                None
                if predicted_iteration is None
                else float(cast(float, predicted_iteration))
            ),
            predicted_throughput=(
                None
                if predicted_throughput is None
                else float(cast(float, predicted_throughput))
            ),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _cuda_event_elapsed_seconds(start_event: Any, end_event: Any) -> float:
    """Return the elapsed milliseconds between two recorded CUDA events in seconds."""
    return float(start_event.elapsed_time(end_event)) / 1000.0


def _noop_synchronize() -> None:
    """Do nothing for CPU or synthetic probes without a CUDA synchronisation point."""


@contextlib.contextmanager
def _candidate_timeout(seconds: float | None) -> Iterator[None]:
    """Raise :class:`TritonProbeTimeout` when a candidate exceeds its timeout.

    A hard interruption uses ``SIGALRM`` on POSIX main threads; other platforms
    and worker threads still enforce the overall probe budget between kernel
    calls and report compilation/timeout failures as failed measurements.
    """
    if seconds is None:
        yield
        return
    setitimer = getattr(signal, "setitimer", None)
    alarm_signal = getattr(signal, "SIGALRM", None)
    real_timer = getattr(signal, "ITIMER_REAL", None)
    if (
        setitimer is None
        or alarm_signal is None
        or real_timer is None
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return
    timer_callable = cast(Callable[..., tuple[float, float]], setitimer)
    signal_number = cast(int, alarm_signal)
    timer_number = cast(int, real_timer)

    def raise_timeout(signum: int, frame: Any) -> None:
        """Raise a probe timeout from the alarm signal handler."""
        del signum, frame
        raise TritonProbeTimeout(f"candidate probe exceeded {seconds:g} seconds")

    previous_handler = signal.signal(signal_number, raise_timeout)
    previous_delay, previous_interval = timer_callable(timer_number, seconds)
    try:
        yield
    finally:
        signal.signal(signal_number, previous_handler)
        timer_callable(timer_number, previous_delay, previous_interval)


def _check_probe_deadline(
    deadline: float | None, monotonic: Callable[[], float]
) -> None:
    """Raise :class:`TritonProbeBudgetExceeded` once the probe budget is spent."""
    if deadline is not None and monotonic() >= deadline:
        raise TritonProbeBudgetExceeded("probe time budget exceeded")


def _time_candidate(
    benchmark: Callable[[BlockCandidate], None],
    candidate: BlockCandidate,
    *,
    policy: TritonProbePolicy,
    deadline: float | None,
    monotonic: Callable[[], float],
    synchronize: Callable[[], None],
    use_cuda_events: bool,
    timing_hook: TimingHook | None,
) -> float:
    """Warm up one candidate and return its median timed duration in seconds."""
    with _candidate_timeout(policy.candidate_timeout_seconds):

        def run_once() -> None:
            """Invoke the candidate benchmark once."""
            benchmark(candidate)

        for _ in range(policy.warmup):
            _check_probe_deadline(deadline, monotonic)
            run_once()
        synchronize()
        samples: list[float] = []
        for _ in range(policy.repeats):
            _check_probe_deadline(deadline, monotonic)
            if timing_hook is not None:
                elapsed = float(timing_hook(run_once))
            elif use_cuda_events:
                synchronize()
                start_event = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
                end_event = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
                start_event.record()  # type: ignore[no-untyped-call]
                run_once()
                end_event.record()  # type: ignore[no-untyped-call]
                synchronize()
                elapsed = _cuda_event_elapsed_seconds(start_event, end_event)
            else:
                synchronize()
                start_time = time.perf_counter()
                run_once()
                synchronize()
                elapsed = time.perf_counter() - start_time
            if not math.isfinite(elapsed) or elapsed <= 0.0:
                raise RuntimeError(
                    f"kernel timing must be positive and finite, got {elapsed!r}"
                )
            samples.append(elapsed)
        synchronize()
        return float(statistics.median(samples))


def _select_candidate(
    pairs: Sequence[tuple[BlockCandidate, CandidateMeasurement]],
    *,
    default_candidate: BlockCandidate,
    block_size_names: Sequence[str],
    tolerance: float,
) -> tuple[BlockCandidate, CandidateMeasurement] | None:
    """Apply the default-preference plateau policy to measured candidates."""
    successful = [(candidate, item) for candidate, item in pairs if item.succeeded]
    if not successful:
        return None
    best_throughput = max(item.throughput for _, item in successful)
    threshold = best_throughput * (1.0 - tolerance)
    default_id = _candidate_id(default_candidate, block_size_names=block_size_names)
    for candidate, item in successful:
        if (
            _candidate_id(candidate, block_size_names=block_size_names) == default_id
            and item.throughput >= threshold
        ):
            return candidate, item
    best = successful[0]
    for candidate, item in successful[1:]:
        if item.throughput > best[1].throughput:
            best = (candidate, item)
    return best


def _failure_summary(measurements: Sequence[CandidateMeasurement]) -> str:
    """Return a concise failure reason summarising failed measurements."""
    reasons = [
        measurement.failure_reason
        for measurement in measurements
        if measurement.failure_reason
    ]
    if not reasons:
        return "no candidate measurements were produced"
    first = reasons[0]
    return first if len(reasons) == 1 else f"{first} ({len(reasons)} failed candidates)"


def _fallback_result(
    *,
    kernel: str,
    default_candidate: BlockCandidate,
    block_size_names: Sequence[str],
    reason: str,
    measurements: Sequence[CandidateMeasurement] = (),
    cache_key: str | None = None,
    requested_mode: str = "auto",
) -> TritonBlockTuningResult:
    """Build a tested-default fallback result with fallback provenance."""
    return TritonBlockTuningResult(
        block_sizes=_candidate_block_map(
            default_candidate, block_size_names=block_size_names
        ),
        provenance=TuningProvenance(
            source=TuningSource.FALLBACK,
            cache_key=cache_key,
            fallback_reason=reason,
            requested_mode=requested_mode,
        ),
        kernel=kernel,
        measurements=tuple(measurements),
    )


def tune_block_family(
    *,
    kernel: str,
    candidates: Sequence[BlockCandidate],
    default_candidate: BlockCandidate,
    block_size_names: Sequence[str],
    benchmark: Callable[[BlockCandidate], None],
    device_info: TritonDeviceInfo,
    shape_bucket: Mapping[str, Any],
    dtype: str,
    fast_trig: bool | None,
    backend_mode: str,
    cache: TuningCache | None = None,
    force_refresh: bool = False,
    policy: TritonProbePolicy | None = None,
    kernel_version: str = TRITON_KERNEL_TUNING_VERSION,
    requested_mode: str = "auto",
    use_cuda_events: bool = False,
    synchronize: Callable[[], None] | None = None,
    monotonic: Callable[[], float] | None = None,
    wall_clock: Callable[[], float] | None = None,
    timing_hook: TimingHook | None = None,
) -> TritonBlockTuningResult:
    """Benchmark, select and cache block candidates for one kernel family.

    Args:
        kernel: Kernel family identifier stored on the result and cache key.
        candidates: Valid power-of-two block candidates; must include
            ``default_candidate``.
        default_candidate: Tested default block configuration retained when it
            is within the plateau tolerance or when probing fails.
        block_size_names: Parameter names for the resolved block map: one
            sample-block name or the four intensity block names.
        benchmark: Callable that runs the real wrapper once for one candidate.
        device_info: Hardware/runtime identity for the cache key.
        shape_bucket: Shape/topology bucket for the cache key.
        dtype: Working tensor dtype string for the cache key.
        fast_trig: Trig mode for intensity families, ``None`` otherwise.
        backend_mode: Settings-derived backend mode for the cache key.
        cache: Optional persistent cache rooted at a caller-supplied directory.
        force_refresh: Skip any cached entry and replace it after probing.
        policy: Warm-up, repeat, timeout and plateau policy.
        kernel_version: Kernel/probe identity version for the cache key.
        requested_mode: Requested mode label recorded in provenance.
        use_cuda_events: Time repeats with CUDA events when true.
        synchronize: Optional device synchronisation callback.
        monotonic: Monotonic clock used for budgets (injectable in tests).
        wall_clock: Wall clock used for cache ages (injectable in tests).
        timing_hook: Optional timing callback replacing device timers.

    Returns:
        Tuning result whose provenance reports default, cache, probe or fallback
        resolution.

    Raises:
        ValueError: If the family names, candidate grid or default candidate are
            malformed or the candidate grid omits the default.
    """
    if not kernel:
        raise ValueError("kernel must be a non-empty string")
    names = _validate_block_size_names(block_size_names)
    normalized_candidates, normalized_default = _normalize_candidates(
        candidates, default_candidate=default_candidate, block_size_names=names
    )
    resolved_policy = policy if policy is not None else TritonProbePolicy()
    monotonic_clock = monotonic if monotonic is not None else time.monotonic
    wall_clock_fn = wall_clock if wall_clock is not None else time.time
    synchronize_fn = synchronize if synchronize is not None else _noop_synchronize
    cache_key = triton_block_cache_key(
        kernel=kernel,
        kernel_version=kernel_version,
        device_info=device_info,
        shape_bucket=shape_bucket,
        dtype=dtype,
        fast_trig=fast_trig,
        backend_mode=backend_mode,
        candidates=normalized_candidates,
    )
    if cache is not None and not force_refresh:
        entry = cache.read(cache_key)
        if entry is not None:
            cached = _result_from_cache_entry(
                entry,
                kernel=kernel,
                block_size_names=names,
                requested_mode=requested_mode,
                wall_clock=wall_clock_fn,
            )
            if cached is not None:
                return cached
            logger.info(
                "ignoring invalid cached Triton block tuning entry %s", cache_key
            )

    start_time = monotonic_clock()
    deadline = (
        None
        if resolved_policy.probe_time_budget_seconds is None
        else start_time + resolved_policy.probe_time_budget_seconds
    )
    pairs: list[tuple[BlockCandidate, CandidateMeasurement]] = []
    budget_exhausted_reason: str | None = None
    for candidate in normalized_candidates:
        candidate_id = _candidate_id(candidate, block_size_names=names)
        if budget_exhausted_reason is not None:
            pairs.append(
                (
                    candidate,
                    CandidateMeasurement.failed(candidate_id, budget_exhausted_reason),
                )
            )
            continue
        try:
            step_seconds = _time_candidate(
                benchmark,
                candidate,
                policy=resolved_policy,
                deadline=deadline,
                monotonic=monotonic_clock,
                synchronize=synchronize_fn,
                use_cuda_events=use_cuda_events,
                timing_hook=timing_hook,
            )
        except TritonProbeBudgetExceeded as exc:
            budget_exhausted_reason = str(exc)
            pairs.append(
                (
                    candidate,
                    CandidateMeasurement.failed(candidate_id, budget_exhausted_reason),
                )
            )
        except TritonProbeTimeout as exc:
            pairs.append(
                (candidate, CandidateMeasurement.failed(candidate_id, str(exc)))
            )
        except Exception as exc:
            logger.warning(
                "Triton block tuning candidate %s failed for %s: %s",
                candidate_id,
                kernel,
                exc,
            )
            pairs.append(
                (
                    candidate,
                    CandidateMeasurement.failed(
                        candidate_id, f"{type(exc).__name__}: {exc}"
                    ),
                )
            )
        else:
            throughput = 1.0 / step_seconds
            pairs.append(
                (
                    candidate,
                    CandidateMeasurement(
                        candidate=candidate_id,
                        throughput=throughput,
                        step_time_seconds=step_seconds,
                        predicted_iteration_seconds=None,
                    ),
                )
            )

    measurements = tuple(measurement for _, measurement in pairs)
    selected = _select_candidate(
        pairs,
        default_candidate=normalized_default,
        block_size_names=names,
        tolerance=resolved_policy.plateau_tolerance,
    )
    if selected is None:
        return _fallback_result(
            kernel=kernel,
            default_candidate=normalized_default,
            block_size_names=names,
            reason=f"all {kernel} candidates failed: {_failure_summary(measurements)}",
            measurements=measurements,
            cache_key=cache_key,
            requested_mode=requested_mode,
        )
    selected_candidate, selected_measurement = selected
    result = TritonBlockTuningResult(
        block_sizes=_candidate_block_map(selected_candidate, block_size_names=names),
        provenance=TuningProvenance(
            source=TuningSource.PROBE,
            cache_key=cache_key,
            requested_mode=requested_mode,
        ),
        kernel=kernel,
        selected_candidate=_candidate_id(selected_candidate, block_size_names=names),
        selected_measurement=selected_measurement,
        measurements=measurements,
        predicted_step_seconds=selected_measurement.step_time_seconds,
        predicted_throughput=selected_measurement.throughput,
    )
    if cache is not None:
        try:
            cache.write(cache_key, _serialise_result(result))
        except (OSError, TypeError, ValueError):
            logger.warning(
                "could not write Triton block tuning cache entry %s", cache_key
            )
    return result


def _resolve_probe_coordinates(
    inputs: ChisqdInputs,
    asymmetric_frac_coords: Tensor | None,
    *,
    atom_major: bool,
) -> Tensor:
    """Return detached probe coordinates in the requested layout."""
    if asymmetric_frac_coords is not None:
        return asymmetric_frac_coords.detach().contiguous()
    from gallop.core import geometry as geometry_core

    coords = geometry_core.asymmetric_coords(
        inputs,
        atom_major=atom_major,
        backend=None,
        triton_block_s=DEFAULT_SAMPLE_BLOCK_S,
    )
    return coords.detach().contiguous()


def _geometry_benchmark(
    inputs: ChisqdInputs, *, atom_major: bool
) -> Callable[[BlockCandidate], None]:
    """Build the real ZM-to-Cart wrapper benchmark for one input container."""
    if inputs.external is None or inputs.internal is None:
        raise ValueError("geometry tuning requires external and internal coordinates")
    module = backend_state.load_backend_module("zmchain_triton")
    external = inputs.external.detach().clone().requires_grad_(True)
    internal = inputs.internal.detach().clone().requires_grad_(True)
    position = list(inputs.position)
    rotation = list(inputs.rotation)
    torsion = list(inputs.torsion)
    initial_d2 = list(inputs.initial_D2)
    degrees_of_freedom = list(inputs.zmatrices_degrees_of_freedom)
    bond_connection = list(inputs.bond_connection)
    angle_connection = list(inputs.angle_connection)
    torsion_connection = list(inputs.torsion_connection)
    torsion_refinable_indices = list(inputs.torsion_refinable_indices)
    lattice_inv = inputs.lattice_inv
    init_cart_coords = list(inputs.init_cart_coords)

    def benchmark(candidate: BlockCandidate) -> None:
        """Run the fused geometry wrapper forward and backward once."""
        if isinstance(candidate, bool) or not isinstance(candidate, int):
            raise TypeError("geometry block candidate must be an integer")
        external.grad = None
        internal.grad = None
        output = module.get_asymmetric_coords(
            external,
            internal,
            position,
            rotation,
            torsion,
            initial_d2,
            degrees_of_freedom,
            bond_connection,
            angle_connection,
            torsion_connection,
            torsion_refinable_indices,
            lattice_inv,
            init_cart_coords,
            atom_major=atom_major,
            block_s=candidate,
        )
        output.pow(2).sum().backward()

    return benchmark


def _restraint_benchmark(
    coords: Tensor,
    restraint_inputs: RestraintInputs,
    *,
    atom_major: bool,
) -> Callable[[BlockCandidate], None]:
    """Build the real fused restraint wrapper benchmark for one input container."""
    module = backend_state.load_backend_module("restraints_triton")
    coords_leaf = coords.detach().clone().requires_grad_(True)
    coords_sample_major = not atom_major

    def benchmark(candidate: BlockCandidate) -> None:
        """Run the fused restraint wrapper forward and backward once."""
        if isinstance(candidate, bool) or not isinstance(candidate, int):
            raise TypeError("restraint block candidate must be an integer")
        coords_leaf.grad = None
        penalty = module.calculate_restraint_penalties(
            coords_leaf,
            restraint_inputs,
            coords_sample_major=coords_sample_major,
            block_s=candidate,
        )
        penalty.pow(2).sum().backward()

    return benchmark


def _intensity_benchmark(
    coords: Tensor,
    inputs: ChisqdInputs,
    *,
    fast_trig: bool,
    atom_major: bool,
) -> Callable[[BlockCandidate], None]:
    """Build the real fused intensity wrapper benchmark for one trig path."""
    module = backend_state.load_backend_module("intensities_triton")
    coords_leaf = coords.detach().clone().requires_grad_(True)
    hkl = inputs.hkl
    prefix_full = inputs.prefix_full
    affine = inputs.affine
    centrosymmetric = bool(inputs.centrosymmetric)
    coords_sample_major = not atom_major

    def benchmark(candidate: BlockCandidate) -> None:
        """Run the fused intensity wrapper forward and backward once."""
        if not isinstance(candidate, tuple) or len(candidate) != 4:
            raise TypeError("intensity block candidate must be a four-block tuple")
        options = module.resolve_intensity_kernel_options(
            fast_trig=fast_trig, blocks=candidate
        )
        coords_leaf.grad = None
        intensities = module.calculate_fallback_intensities(
            coords_leaf,
            hkl,
            prefix_full,
            affine,
            centrosymmetric,
            coords_sample_major=coords_sample_major,
            kernel_options=options,
        )
        intensities.pow(2).sum().backward()

    return benchmark


def intensity_family_name(fast_trig: bool) -> str:
    """Return the kernel family identifier for one intensity trig path."""
    return INTENSITY_FAST_TRIG_FAMILY if fast_trig else INTENSITY_ACCURATE_TRIG_FAMILY


def _intensity_family_fast_trig(family: str) -> bool | None:
    """Return the trig mode for an intensity family name, or None otherwise."""
    if family == INTENSITY_FAST_TRIG_FAMILY:
        return True
    if family == INTENSITY_ACCURATE_TRIG_FAMILY:
        return False
    return None


def _probe_unavailable_reason(
    inputs: ChisqdInputs, restraint_inputs: RestraintInputs | None
) -> str | None:
    """Return why CUDA Triton probing cannot run, or None when it is available."""
    if not torch.cuda.is_available():
        return "CUDA device unavailable"
    if not selector.triton_available():
        return "Triton package unavailable"
    if not inputs.hkl.is_cuda:
        return f"inputs are on {inputs.hkl.device}, not a CUDA device"
    if inputs.hkl.dtype != torch.float32:
        return f"inputs dtype {inputs.hkl.dtype} is not float32"
    if restraint_inputs is not None and not restraint_inputs.has_restraints:
        return None
    if restraint_inputs is not None and not restraint_inputs.lattice_matrix.is_cuda:
        return (
            f"restraint inputs are on {restraint_inputs.lattice_matrix.device}, "
            "not a CUDA device"
        )
    return None


def _default_family_candidate(family: str) -> BlockCandidate:
    """Return the tested default candidate for one kernel family."""
    fast_trig = _intensity_family_fast_trig(family)
    if fast_trig is not None:
        return default_intensity_blocks(fast_trig)
    return DEFAULT_SAMPLE_BLOCK_S


def _family_block_size_names(family: str) -> tuple[str, ...]:
    """Return the resolved block parameter names for one kernel family."""
    if _intensity_family_fast_trig(family) is not None:
        return INTENSITY_BLOCK_SIZE_NAMES
    return SAMPLE_BLOCK_SIZE_NAMES


def _candidate_grid_for_family(
    family: str,
    *,
    sample_candidates: Sequence[int] | None,
    intensity_candidates: Mapping[bool, Sequence[tuple[int, int, int, int]]] | None,
) -> tuple[BlockCandidate, ...]:
    """Return the validated candidate grid for one kernel family."""
    fast_trig = _intensity_family_fast_trig(family)
    candidates: Sequence[BlockCandidate]
    default_candidate: BlockCandidate
    names: tuple[str, ...]
    if fast_trig is None:
        candidates = (
            sample_block_candidates()
            if sample_candidates is None
            else tuple(sample_candidates)
        )
        default_candidate = DEFAULT_SAMPLE_BLOCK_S
        names = SAMPLE_BLOCK_SIZE_NAMES
    else:
        default_candidate = default_intensity_blocks(fast_trig)
        candidates = (
            intensity_block_candidates(fast_trig)
            if intensity_candidates is None or fast_trig not in intensity_candidates
            else tuple(intensity_candidates[fast_trig])
        )
        names = INTENSITY_BLOCK_SIZE_NAMES
    normalized, _default = _normalize_candidates(
        candidates,
        default_candidate=default_candidate,
        block_size_names=names,
    )
    return tuple(normalized)


def _family_fallback_result(
    family: str,
    *,
    reason: str,
    cache_key: str | None = None,
    requested_mode: str = "auto",
) -> TritonBlockTuningResult:
    """Return a tested-default fallback result for one family without probing."""
    default_candidate = _default_family_candidate(family)
    return _fallback_result(
        kernel=family,
        default_candidate=default_candidate,
        block_size_names=_family_block_size_names(family),
        reason=reason,
        cache_key=cache_key,
        requested_mode=requested_mode,
    )


def tune_triton_kernels(
    inputs: ChisqdInputs,
    *,
    restraint_inputs: RestraintInputs | None = None,
    asymmetric_frac_coords: Tensor | None = None,
    fast_trig_modes: Sequence[bool] = (True, False),
    families: Sequence[str] | None = None,
    atom_major: bool = False,
    cache_dir: Path | str | None = None,
    force_refresh: bool = False,
    backend_mode: str = "auto",
    device_info: TritonDeviceInfo | None = None,
    policy: TritonProbePolicy | None = None,
    sample_block_candidates: Sequence[int] | None = None,
    intensity_block_candidates: Mapping[bool, Sequence[tuple[int, int, int, int]]]
    | None = None,
    use_cuda_events: bool | None = None,
    synchronize: Callable[[], None] | None = None,
    monotonic: Callable[[], float] | None = None,
    wall_clock: Callable[[], float] | None = None,
    timing_hook: TimingHook | None = None,
) -> dict[str, TritonBlockTuningResult]:
    """Benchmark selected Triton kernel families for one input context.

    Args:
        inputs: Actual run input tensors providing shapes, topology, dtype and
            device for the probes.
        restraint_inputs: Frozen restraint inputs from run preparation; the
            restraint family is probed only when active restraints exist.
        asymmetric_frac_coords: Optional precomputed coordinates for restraint
            and intensity probes in the ``atom_major`` layout; computed once
            from ``inputs`` when omitted.
        fast_trig_modes: Trig modes to tune when ``families`` is omitted.
        families: Optional explicit family subset; when omitted, probes geometry
            when ZM coordinates exist, restraints when active and each requested
            intensity trig mode.
        atom_major: Whether coordinates use the fused atom-major layout.
        cache_dir: Optional caller-supplied persistent cache directory.
        force_refresh: Ignore cached entries and replace them with fresh probes.
        backend_mode: Settings-derived backend mode included in cache keys.
        device_info: Optional hardware/runtime identity override.
        policy: Warm-up, repeat, timeout and plateau policy.
        sample_block_candidates: Optional custom sample-block grid; defaults to
            :func:`sample_block_candidates`.
        intensity_block_candidates: Optional custom intensity grids keyed by
            trig mode; defaults to :func:`intensity_block_candidates`.
        use_cuda_events: Timing mode override; defaults to CUDA events on CUDA.
        synchronize: Optional synchronisation callback override.
        monotonic: Monotonic clock override for timeouts and budgets.
        wall_clock: Wall clock override for cache ages.
        timing_hook: Optional timing callback replacing device timers.

    Returns:
        Mapping of kernel family identifier to its tuning result. Families
        that cannot probe still return tested-default fallback results.

    Raises:
        ValueError: If ``families`` names an unknown family or a custom
            candidate grid is malformed or omits the tested default.
    """
    resolved_policy = policy if policy is not None else TritonProbePolicy()
    resolved_device_info = (
        device_info
        if device_info is not None
        else detect_triton_device_info(inputs.hkl.device)
    )
    if families is None:
        selected_families: list[str] = []
        if inputs.external is not None and inputs.internal is not None:
            selected_families.append(GEOMETRY_FAMILY)
        if restraint_inputs is not None and restraint_inputs.has_restraints:
            selected_families.append(RESTRAINTS_FAMILY)
        for fast_trig_mode in fast_trig_modes:
            selected_families.append(intensity_family_name(bool(fast_trig_mode)))
    else:
        selected_families = []
        for family in families:
            if family not in ALL_KERNEL_FAMILIES:
                allowed = ", ".join(ALL_KERNEL_FAMILIES)
                raise ValueError(
                    f"unknown Triton kernel family {family!r}; choose {allowed}"
                )
            if family not in selected_families:
                selected_families.append(family)
    if not selected_families:
        return {}
    cache = TuningCache(cache_dir) if cache_dir is not None else None
    unavailable_reason = _probe_unavailable_reason(inputs, restraint_inputs)
    if unavailable_reason is not None:
        results: dict[str, TritonBlockTuningResult] = {}
        for family in selected_families:
            default_candidate = _default_family_candidate(family)
            names = _family_block_size_names(family)
            candidates = _candidate_grid_for_family(
                family,
                sample_candidates=sample_block_candidates,
                intensity_candidates=intensity_block_candidates,
            )
            family_fast_trig = _intensity_family_fast_trig(family)
            shape_bucket = _shape_bucket_for_family(
                family,
                inputs,
                restraint_inputs,
                atom_major=atom_major,
            )
            cache_key = triton_block_cache_key(
                kernel=family,
                kernel_version=TRITON_KERNEL_TUNING_VERSION,
                device_info=resolved_device_info,
                shape_bucket=shape_bucket,
                dtype=_inputs_dtype(inputs),
                fast_trig=family_fast_trig,
                backend_mode=backend_mode,
                candidates=candidates,
            )
            results[family] = _fallback_result(
                kernel=family,
                default_candidate=default_candidate,
                block_size_names=names,
                reason=unavailable_reason,
                cache_key=cache_key,
            )
        return results

    resolved_use_cuda_events = (
        bool(inputs.hkl.is_cuda) if use_cuda_events is None else use_cuda_events
    )
    synchronize_fn = (
        synchronize
        if synchronize is not None
        else (torch.cuda.synchronize if resolved_use_cuda_events else _noop_synchronize)
    )
    coords: Tensor | None = (
        asymmetric_frac_coords.detach().contiguous()
        if asymmetric_frac_coords is not None
        else None
    )
    coords_error: str | None = None
    needs_coords = any(
        family
        in (
            RESTRAINTS_FAMILY,
            INTENSITY_FAST_TRIG_FAMILY,
            INTENSITY_ACCURATE_TRIG_FAMILY,
        )
        for family in selected_families
    )
    if needs_coords and coords is None:
        if inputs.external is None or inputs.internal is None:
            coords_error = "inputs have no Z-matrix coordinates for coordinate probes"
        else:
            try:
                coords = _resolve_probe_coordinates(inputs, None, atom_major=atom_major)
            except Exception as exc:
                coords_error = (
                    f"could not prepare probe coordinates: {type(exc).__name__}: {exc}"
                )

    results = {}
    for family in selected_families:
        default_candidate = _default_family_candidate(family)
        names = _family_block_size_names(family)
        candidates = _candidate_grid_for_family(
            family,
            sample_candidates=sample_block_candidates,
            intensity_candidates=intensity_block_candidates,
        )
        family_fast_trig = _intensity_family_fast_trig(family)
        shape_bucket = _shape_bucket_for_family(
            family,
            inputs,
            restraint_inputs,
            atom_major=atom_major,
        )
        cache_key = triton_block_cache_key(
            kernel=family,
            kernel_version=TRITON_KERNEL_TUNING_VERSION,
            device_info=resolved_device_info,
            shape_bucket=shape_bucket,
            dtype=_inputs_dtype(inputs),
            fast_trig=family_fast_trig,
            backend_mode=backend_mode,
            candidates=candidates,
        )
        build_error: str | None = None
        benchmark: Callable[[BlockCandidate], None] | None = None
        try:
            if family == GEOMETRY_FAMILY:
                if inputs.external is None or inputs.internal is None:
                    build_error = (
                        "inputs have no Z-matrix coordinates for geometry tuning"
                    )
                else:
                    benchmark = _geometry_benchmark(inputs, atom_major=atom_major)
            elif family == RESTRAINTS_FAMILY:
                if restraint_inputs is None or not restraint_inputs.has_restraints:
                    build_error = "no active restraints for restraint block tuning"
                elif coords_error is not None or coords is None:
                    build_error = coords_error or "probe coordinates unavailable"
                else:
                    benchmark = _restraint_benchmark(
                        coords, restraint_inputs, atom_major=atom_major
                    )
            else:
                assert family_fast_trig is not None
                if coords_error is not None or coords is None:
                    build_error = coords_error or "probe coordinates unavailable"
                else:
                    benchmark = _intensity_benchmark(
                        coords,
                        inputs,
                        fast_trig=family_fast_trig,
                        atom_major=atom_major,
                    )
        except Exception as exc:
            build_error = (
                f"could not prepare {family} probe: {type(exc).__name__}: {exc}"
            )
        if build_error is not None or benchmark is None:
            results[family] = _fallback_result(
                kernel=family,
                default_candidate=default_candidate,
                block_size_names=names,
                reason=build_error or f"{family} probe unavailable",
                cache_key=cache_key,
            )
            continue
        results[family] = tune_block_family(
            kernel=family,
            candidates=candidates,
            default_candidate=default_candidate,
            block_size_names=names,
            benchmark=benchmark,
            device_info=resolved_device_info,
            shape_bucket=shape_bucket,
            dtype=_inputs_dtype(inputs),
            fast_trig=family_fast_trig,
            backend_mode=backend_mode,
            cache=cache,
            force_refresh=force_refresh,
            policy=resolved_policy,
            requested_mode=backend_mode,
            use_cuda_events=resolved_use_cuda_events,
            synchronize=synchronize_fn,
            monotonic=monotonic,
            wall_clock=wall_clock,
            timing_hook=timing_hook,
        )
    return results


def _shape_bucket_for_family(
    family: str,
    inputs: ChisqdInputs,
    restraint_inputs: RestraintInputs | None,
    *,
    atom_major: bool,
) -> dict[str, Any]:
    """Return the cache shape/topology bucket for one kernel family."""
    if family == GEOMETRY_FAMILY:
        return _geometry_shape_bucket(inputs, atom_major=atom_major)
    if family == RESTRAINTS_FAMILY:
        if restraint_inputs is None:
            return {"n_samples": _count_bucket(_inputs_n_samples(inputs))}
        return _restraint_shape_bucket(inputs, restraint_inputs, atom_major=atom_major)
    return _intensity_shape_bucket(inputs, atom_major=atom_major)


def _intensity_block_map(blocks: tuple[int, int, int, int]) -> dict[str, int]:
    """Map a validated intensity block tuple to its named block-size dictionary."""
    return dict(zip(INTENSITY_BLOCK_SIZE_NAMES, blocks, strict=True))


def _intensity_blocks_from_result(
    result: TritonBlockTuningResult,
) -> tuple[int, int, int, int]:
    """Read and validate the resolved intensity tuple from a result block map."""
    values = tuple(result.block_sizes[name] for name in INTENSITY_BLOCK_SIZE_NAMES)
    return _validate_intensity_tuple(values)


def _synthetic_resolved_result(
    *,
    kernel: str,
    blocks: Mapping[str, int],
    source: TuningSource,
    requested_mode: str,
    fallback_reason: str | None = None,
) -> TritonBlockTuningResult:
    """Build a default or manual tuning result with no probe measurements."""
    return TritonBlockTuningResult(
        block_sizes=dict(blocks),
        provenance=TuningProvenance(
            source=source,
            fallback_reason=fallback_reason,
            requested_mode=requested_mode,
        ),
        kernel=kernel,
    )


def _combine_sample_block_results(
    family_results: Mapping[str, TritonBlockTuningResult],
    *,
    default_block: int,
    tolerance: float,
) -> TritonBlockTuningResult:
    """Combine geometry and restraint timings into one sample-block result."""
    if not family_results:
        return _synthetic_resolved_result(
            kernel=SAMPLE_BLOCK_FAMILY,
            blocks={"triton_block_s": default_block},
            source=TuningSource.DEFAULT,
            requested_mode="auto",
        )
    ordered_results = list(family_results.values())
    sources = [result.provenance.source for result in ordered_results]
    single_result = ordered_results[0] if len(ordered_results) == 1 else None
    if single_result is not None:
        single_source = single_result.provenance.source
        combined_provenance = TuningProvenance(
            source=single_source,
            cache_key=single_result.provenance.cache_key,
            cache_age_seconds=single_result.provenance.cache_age_seconds,
            fallback_reason=single_result.provenance.fallback_reason,
            requested_mode="auto",
        )
        if single_source is TuningSource.FALLBACK:
            return TritonBlockTuningResult(
                block_sizes=dict(single_result.block_sizes),
                provenance=combined_provenance,
                kernel=SAMPLE_BLOCK_FAMILY,
                measurements=single_result.measurements,
            )
        return TritonBlockTuningResult(
            block_sizes=dict(single_result.block_sizes),
            provenance=combined_provenance,
            kernel=SAMPLE_BLOCK_FAMILY,
            selected_candidate=single_result.selected_candidate,
            selected_measurement=single_result.selected_measurement,
            measurements=single_result.measurements,
            predicted_step_seconds=single_result.predicted_step_seconds,
            predicted_iteration_seconds=single_result.predicted_iteration_seconds,
            predicted_throughput=single_result.predicted_throughput,
        )

    candidate_order = [
        measurement.candidate for measurement in ordered_results[0].measurements
    ]
    combined_measurements: list[CandidateMeasurement] = []
    for candidate in candidate_order:
        total_seconds = 0.0
        failure_reasons: list[str] = []
        for result in ordered_results:
            match = next(
                (
                    measurement
                    for measurement in result.measurements
                    if measurement.candidate == candidate
                ),
                None,
            )
            if match is None or not match.succeeded or match.step_time_seconds is None:
                reason = (
                    match.failure_reason
                    if match is not None and match.failure_reason
                    else "missing successful measurement"
                )
                failure_reasons.append(f"{result.kernel or 'kernel'}: {reason}")
            else:
                total_seconds += match.step_time_seconds
        if failure_reasons:
            combined_measurements.append(
                CandidateMeasurement.failed(candidate, "; ".join(failure_reasons))
            )
        else:
            combined_measurements.append(
                CandidateMeasurement(
                    candidate=candidate,
                    throughput=1.0 / total_seconds,
                    step_time_seconds=total_seconds,
                )
            )
    combined_pairs = [
        (cast(BlockCandidate, measurement.candidate), measurement)
        for measurement in combined_measurements
    ]
    fallback_reasons = [
        f"{result.kernel or 'kernel'}: {result.provenance.fallback_reason}"
        for result in ordered_results
        if result.provenance.source is TuningSource.FALLBACK
        and result.provenance.fallback_reason
    ]
    if fallback_reasons:
        provenance = TuningProvenance(
            source=TuningSource.FALLBACK,
            fallback_reason="; ".join(fallback_reasons),
            requested_mode="auto",
        )
    elif any(source is TuningSource.PROBE for source in sources):
        provenance = TuningProvenance(source=TuningSource.PROBE, requested_mode="auto")
    elif all(source is TuningSource.CACHE for source in sources):
        ages = [
            result.provenance.cache_age_seconds
            for result in ordered_results
            if result.provenance.cache_age_seconds is not None
        ]
        provenance = TuningProvenance(
            source=TuningSource.CACHE,
            cache_age_seconds=max(ages) if ages else None,
            requested_mode="auto",
        )
    else:
        provenance = TuningProvenance(
            source=TuningSource.DEFAULT, requested_mode="auto"
        )
    selected = _select_candidate(
        combined_pairs,
        default_candidate=default_block,
        block_size_names=SAMPLE_BLOCK_SIZE_NAMES,
        tolerance=tolerance,
    )
    if selected is None or provenance.source is TuningSource.FALLBACK:
        reason = (
            provenance.fallback_reason
            or f"no common successful sample-block candidate: {_failure_summary(combined_measurements)}"
        )
        return TritonBlockTuningResult(
            block_sizes={"triton_block_s": default_block},
            provenance=TuningProvenance(
                source=TuningSource.FALLBACK,
                fallback_reason=reason,
                requested_mode="auto",
            ),
            kernel=SAMPLE_BLOCK_FAMILY,
            measurements=tuple(combined_measurements),
        )
    selected_candidate, selected_measurement = selected
    selected_block = int(cast(int, selected_candidate))
    return TritonBlockTuningResult(
        block_sizes={"triton_block_s": selected_block},
        provenance=provenance,
        kernel=SAMPLE_BLOCK_FAMILY,
        selected_candidate=selected_block,
        selected_measurement=selected_measurement,
        measurements=tuple(combined_measurements),
        predicted_step_seconds=selected_measurement.step_time_seconds,
        predicted_throughput=selected_measurement.throughput,
    )


def resolve_triton_blocks(
    inputs: ChisqdInputs,
    *,
    restraint_inputs: RestraintInputs | None = None,
    asymmetric_frac_coords: Tensor | None = None,
    triton_block_s: int = DEFAULT_SAMPLE_BLOCK_S,
    triton_block_mode: str = "manual",
    intensity_triton_blocks: str = "default",
    fast_trig: bool = True,
    atom_major: bool = False,
    cache_dir: Path | str | None = None,
    force_refresh: bool = False,
    device_info: TritonDeviceInfo | None = None,
    policy: TritonProbePolicy | None = None,
    timing_hook: TimingHook | None = None,
) -> TritonBlockSelection:
    """Resolve concrete run block sizes from settings, cache or fresh probes.

    This is the run-preparation entry point for a future tuner-aware minimiser.
    Manual and default modes return configured or tested values without probing
    or touching the cache. Auto modes consult the persistent cache and probe
    the real wrappers when needed; geometry and restraint timings are combined
    into one sample block because the fused wrappers share that setting.

    Args:
        inputs: Actual run input tensors for shapes, topology and dtype.
        restraint_inputs: Frozen restraint inputs from run preparation.
        asymmetric_frac_coords: Optional precomputed coordinates in the
            ``atom_major`` layout for restraint/intensity probes.
        triton_block_s: Configured manual sample block (default 128).
        triton_block_mode: Sample-block mode, ``"manual"`` or ``"auto"``.
        intensity_triton_blocks: Intensity-block mode, ``"default"`` or
            ``"auto"``.
        fast_trig: Trig path the intensity blocks are resolved for.
        atom_major: Whether geometry/intensity use the atom-major layout.
        cache_dir: Optional caller-supplied persistent cache directory.
        force_refresh: Ignore cached entries and replace them with fresh probes.
        device_info: Optional hardware/runtime identity override.
        policy: Warm-up, repeat, timeout and plateau policy.
        timing_hook: Optional timing callback replacing device timers.

    Returns:
        Concrete block selection with per-family tuning results and provenance.

    Raises:
        ValueError: If a mode is not recognised or ``triton_block_s`` is not a
            positive integer.
    """
    if triton_block_mode not in ("manual", "auto"):
        raise ValueError("triton_block_mode must be 'manual' or 'auto'")
    if intensity_triton_blocks not in ("default", "auto"):
        raise ValueError("intensity_triton_blocks must be 'default' or 'auto'")
    if isinstance(triton_block_s, bool) or not isinstance(triton_block_s, int):
        raise ValueError("triton_block_s must be a positive integer")
    if triton_block_s <= 0:
        raise ValueError("triton_block_s must be a positive integer")
    resolved_policy = policy if policy is not None else TritonProbePolicy()
    results: dict[str, TritonBlockTuningResult] = {}
    if triton_block_mode == "manual":
        sample_result = _synthetic_resolved_result(
            kernel=SAMPLE_BLOCK_FAMILY,
            blocks={"triton_block_s": triton_block_s},
            source=TuningSource.MANUAL,
            requested_mode="manual",
        )
        sample_block_value = triton_block_s
    else:
        present_families: list[str] = []
        if inputs.external is not None and inputs.internal is not None:
            present_families.append(GEOMETRY_FAMILY)
        if restraint_inputs is not None and restraint_inputs.has_restraints:
            present_families.append(RESTRAINTS_FAMILY)
        if not present_families:
            sample_result = _synthetic_resolved_result(
                kernel=SAMPLE_BLOCK_FAMILY,
                blocks={"triton_block_s": DEFAULT_SAMPLE_BLOCK_S},
                source=TuningSource.DEFAULT,
                requested_mode="auto",
            )
        else:
            sample_family_results = tune_triton_kernels(
                inputs,
                restraint_inputs=restraint_inputs,
                asymmetric_frac_coords=asymmetric_frac_coords,
                families=present_families,
                atom_major=atom_major,
                cache_dir=cache_dir,
                force_refresh=force_refresh,
                backend_mode="auto",
                device_info=device_info,
                policy=resolved_policy,
                timing_hook=timing_hook,
            )
            results.update(sample_family_results)
            sample_result = _combine_sample_block_results(
                sample_family_results,
                default_block=DEFAULT_SAMPLE_BLOCK_S,
                tolerance=resolved_policy.plateau_tolerance,
            )
        sample_block_value = int(sample_result.block_sizes["triton_block_s"])
    results[SAMPLE_BLOCK_FAMILY] = sample_result

    intensity_family = intensity_family_name(fast_trig)
    default_blocks = default_intensity_blocks(fast_trig)
    if intensity_triton_blocks == "default":
        intensity_result = _synthetic_resolved_result(
            kernel=intensity_family,
            blocks=_intensity_block_map(default_blocks),
            source=TuningSource.DEFAULT,
            requested_mode="default",
        )
        resolved_intensity_blocks = default_blocks
    else:
        intensity_family_results = tune_triton_kernels(
            inputs,
            restraint_inputs=restraint_inputs,
            asymmetric_frac_coords=asymmetric_frac_coords,
            families=(intensity_family,),
            atom_major=atom_major,
            cache_dir=cache_dir,
            force_refresh=force_refresh,
            backend_mode="auto",
            device_info=device_info,
            policy=resolved_policy,
            timing_hook=timing_hook,
        )
        intensity_result = intensity_family_results[intensity_family]
        resolved_intensity_blocks = _intensity_blocks_from_result(intensity_result)
    results[intensity_family] = intensity_result
    return TritonBlockSelection(
        triton_block_s=sample_block_value,
        intensity_blocks=resolved_intensity_blocks,
        fast_trig=bool(fast_trig),
        triton_block_mode=triton_block_mode,
        intensity_triton_blocks=intensity_triton_blocks,
        results=results,
        sample_block_result=sample_result,
        intensity_result=intensity_result,
    )

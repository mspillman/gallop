"""Tests for Triton block-size probing, selection, caching and numerical parity."""

from __future__ import annotations

import json
import signal
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import pytest
import torch

from gallop.core import chisqd_inputs, geometry, intensities, restraints
from gallop.core.backends import triton_tuning
from gallop.core.backends import triton_tuning as tt
from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix
from gallop.tuning import TuningCache, TuningSource
from tests.core.backend_fixtures import (
    _nonuniform_weights,
    _rel_max,
)


def _device_info() -> tt.TritonDeviceInfo:
    """Return a fixed synthetic device identity for cache-key tests."""
    return tt.TritonDeviceInfo(
        name="Test GPU",
        compute_capability="7.5",
        triton_version="3.3.1",
        torch_version="2.7.1",
    )


def _family_kwargs(
    *,
    kernel: str = "geometry",
    candidates: tuple[tt.BlockCandidate, ...] = (32, 64, 128, 256),
    default_candidate: tt.BlockCandidate = 128,
    block_size_names: tuple[str, ...] = ("triton_block_s",),
    benchmark: Callable[[tt.BlockCandidate], None] | None = None,
    cache: TuningCache | None = None,
    policy: tt.TritonProbePolicy | None = None,
    timing_hook: tt.TimingHook | None = None,
    monotonic: Callable[[], float] | None = None,
    wall_clock: Callable[[], float] | None = None,
    shape_bucket: dict[str, Any] | None = None,
    fast_trig: bool | None = None,
    backend_mode: str = "auto",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Build common keyword arguments for a synthetic family probe."""
    return {
        "kernel": kernel,
        "candidates": candidates,
        "default_candidate": default_candidate,
        "block_size_names": block_size_names,
        "benchmark": benchmark if benchmark is not None else (lambda candidate: None),
        "device_info": _device_info(),
        "shape_bucket": shape_bucket or {"n_samples": 64},
        "dtype": "torch.float32",
        "fast_trig": fast_trig,
        "backend_mode": backend_mode,
        "cache": cache,
        "force_refresh": force_refresh,
        "policy": policy
        if policy is not None
        else tt.TritonProbePolicy(warmup=1, repeats=1),
        "timing_hook": timing_hook,
        "monotonic": monotonic,
        "wall_clock": wall_clock,
    }


def _cpu_inputs(data_dir: Path, n_samples: int = 4) -> chisqd_inputs.ChisqdInputs:
    """Build a small CPU Famotidine input container for fallback tests."""
    structure = Crystal(name="Famotidine_tuning_cpu", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return chisqd_inputs.build_chisqd_inputs(
        structure,
        n_samples=n_samples,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
    )


def _cpu_restraint_inputs() -> restraints.RestraintInputs:
    """Build a small CPU restraint container on one atom."""
    device = torch.device("cpu")
    dtype = torch.float32
    return restraints.RestraintInputs(
        lattice_matrix=torch.eye(3, dtype=dtype, device=device),
        active_types=frozenset({restraints.RestraintType.DISTANCE}),
        distance_atoms=torch.tensor([[0, 1]], dtype=torch.long, device=device),
        distances=torch.tensor([2.5], dtype=dtype, device=device),
        distance_weights=torch.tensor([0.5], dtype=dtype, device=device),
        angle_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
        cos_angles=torch.empty((0,), dtype=dtype, device=device),
        angle_weights=torch.empty((0,), dtype=dtype, device=device),
        torsion_atoms=torch.empty((0, 4), dtype=torch.long, device=device),
        sin_torsions=torch.empty((0,), dtype=dtype, device=device),
        cos_torsions=torch.empty((0,), dtype=dtype, device=device),
        torsion_weights=torch.empty((0,), dtype=dtype, device=device),
    )


def _write_cache_file(cache: TuningCache, key: str, text: str) -> None:
    """Write raw text to one cache entry for corrupt/old-schema tests."""
    cache.root.mkdir(parents=True, exist_ok=True)
    (cache.root / f"{key}.json").write_text(text, encoding="utf-8")


def test_sample_block_candidates_are_powers_of_two_and_include_default() -> None:
    """The sample-block grid covers the tested default and only powers of two."""
    candidates = tt.sample_block_candidates()
    assert 128 in candidates
    assert all(value > 0 and value & (value - 1) == 0 for value in candidates)
    assert tt.sample_block_candidates(default=64) == candidates
    assert 512 in tt.sample_block_candidates(default=512)


@pytest.mark.parametrize("fast_trig", [True, False])
def test_intensity_block_candidates_include_default_and_are_power_of_two(
    fast_trig: bool,
) -> None:
    """Each intensity grid includes its tested default and valid powers of two."""
    default = tt.default_intensity_blocks(fast_trig)
    candidates = tt.intensity_block_candidates(fast_trig)
    assert candidates[0] == default
    assert default in candidates
    assert len(candidates) >= 5
    for candidate in candidates:
        assert len(candidate) == 4
        assert all(value > 0 and value & (value - 1) == 0 for value in candidate)
    assert tt.encode_intensity_blocks(default) == tt.encode_intensity_blocks(default)
    assert tt.decode_intensity_blocks(tt.encode_intensity_blocks(default)) == default


def test_intensity_candidate_encoding_round_trips_and_rejects_invalid_values() -> None:
    """Packed intensity candidate identifiers are reversible and validated."""
    blocks = (128, 16, 128, 8)
    encoded = tt.encode_intensity_blocks(blocks)
    assert encoded > 0
    assert tt.decode_intensity_blocks(encoded) == blocks
    with pytest.raises(ValueError, match="power of two"):
        tt.encode_intensity_blocks((128, 24, 128, 8))
    with pytest.raises(ValueError, match="power of two"):
        tt.decode_intensity_blocks(3)
    with pytest.raises(ValueError, match="positive integer"):
        tt.decode_intensity_blocks(0)


def test_tune_block_family_selects_fastest_candidate_when_default_is_slow() -> None:
    """A candidate more than the plateau tolerance faster than default wins."""
    durations = iter([0.020, 0.010, 0.0104, 0.005])
    result = tt.tune_block_family(
        **_family_kwargs(
            timing_hook=lambda _run: next(durations),
        )
    )
    assert result.block_sizes == {"triton_block_s": 256}
    assert result.selected_candidate == 256
    assert result.selected_measurement is not None
    assert result.selected_measurement.step_time_seconds == pytest.approx(0.005)
    assert result.predicted_step_seconds == pytest.approx(0.005)
    assert result.predicted_throughput == pytest.approx(200.0)
    assert result.provenance.source is TuningSource.PROBE
    assert len(result.measurements) == 4


def test_tune_block_family_keeps_default_within_plateau_tolerance() -> None:
    """The tested default is retained when a faster candidate is within tolerance."""
    durations = iter([0.012, 0.011, 0.0105, 0.02])
    result = tt.tune_block_family(
        **_family_kwargs(
            timing_hook=lambda _run: next(durations),
        )
    )
    assert result.block_sizes == {"triton_block_s": 128}
    assert result.selected_candidate == 128
    assert result.provenance.source is TuningSource.PROBE


def test_tune_block_family_ignores_failed_candidates_and_keeps_default() -> None:
    """A compilation failure in one candidate does not prevent probing others."""

    def benchmark(candidate: tt.BlockCandidate) -> None:
        """Raise for the smallest candidate and succeed otherwise."""
        if candidate == 32:
            raise RuntimeError("compile failed")

    durations = iter([0.020, 0.0104, 0.012])
    result = tt.tune_block_family(
        **_family_kwargs(
            benchmark=benchmark,
            timing_hook=lambda _run: next(durations),
        )
    )
    assert result.selected_candidate == 128
    assert result.provenance.source is TuningSource.PROBE
    failed = [item for item in result.measurements if not item.succeeded]
    assert len(failed) == 1
    assert failed[0].candidate == 32
    assert "RuntimeError: compile failed" in str(failed[0].failure_reason)


def test_tune_block_family_falls_back_when_all_candidates_fail(tmp_path: Path) -> None:
    """All failing candidates return the tested default with fallback provenance."""
    cache = TuningCache(tmp_path / "tuning")

    def benchmark(_candidate: tt.BlockCandidate) -> None:
        """Simulate a kernel compilation failure for every candidate."""
        raise RuntimeError("triton compile error")

    result = tt.tune_block_family(
        **_family_kwargs(
            benchmark=benchmark,
            cache=cache,
        )
    )
    assert result.block_sizes == {"triton_block_s": 128}
    assert result.provenance.source is TuningSource.FALLBACK
    assert "triton compile error" in str(result.provenance.fallback_reason)
    assert all(not item.succeeded for item in result.measurements)
    assert not cache.root.exists()


def test_tune_block_family_time_budget_exhaustion_falls_back() -> None:
    """An exhausted probe budget marks remaining candidates failed and falls back."""
    clock = iter([0.0, 10.0])
    result = tt.tune_block_family(
        **_family_kwargs(
            policy=tt.TritonProbePolicy(
                warmup=1,
                repeats=1,
                candidate_timeout_seconds=None,
                probe_time_budget_seconds=1.0,
            ),
            timing_hook=lambda _run: 0.01,
            monotonic=lambda: next(clock),
        )
    )
    assert result.block_sizes == {"triton_block_s": 128}
    assert result.provenance.source is TuningSource.FALLBACK
    assert "probe time budget exceeded" in str(result.provenance.fallback_reason)
    assert len(result.measurements) == 4
    assert all(not item.succeeded for item in result.measurements)


def test_tune_block_family_partial_budget_exhaustion_keeps_first_candidate() -> None:
    """A partially completed probe selects from successful candidates only."""
    clock = iter([0.0, 0.0, 0.0, 10.0])
    result = tt.tune_block_family(
        **_family_kwargs(
            policy=tt.TritonProbePolicy(
                warmup=1,
                repeats=1,
                candidate_timeout_seconds=None,
                probe_time_budget_seconds=1.0,
            ),
            timing_hook=lambda _run: 0.01,
            monotonic=lambda: next(clock),
        )
    )
    assert result.selected_candidate == 32
    assert result.block_sizes == {"triton_block_s": 32}
    assert result.provenance.source is TuningSource.PROBE
    assert result.measurements[0].succeeded is True
    assert all(not item.succeeded for item in result.measurements[1:])


@pytest.mark.skipif(
    not hasattr(signal, "SIGALRM"),
    reason="hard per-candidate timeout signal is unavailable on this platform",
)
def test_tune_block_family_candidate_timeout_falls_back() -> None:
    """A slow candidate is interrupted by its timeout and falls back cleanly."""

    def benchmark(_candidate: tt.BlockCandidate) -> None:
        """Sleep longer than the configured candidate timeout."""
        time.sleep(0.2)

    result = tt.tune_block_family(
        **_family_kwargs(
            candidates=(128,),
            benchmark=benchmark,
            policy=tt.TritonProbePolicy(
                warmup=1,
                repeats=1,
                candidate_timeout_seconds=0.01,
                probe_time_budget_seconds=None,
            ),
        )
    )
    assert result.block_sizes == {"triton_block_s": 128}
    assert result.provenance.source is TuningSource.FALLBACK
    assert "exceeded" in str(result.provenance.fallback_reason)


def test_tune_block_family_rejects_invalid_candidates() -> None:
    """Non-power-of-two grids and grids missing the default are rejected."""
    with pytest.raises(ValueError, match="power of two"):
        tt.tune_block_family(**_family_kwargs(candidates=(48, 128)))
    with pytest.raises(ValueError, match="include the tested default"):
        tt.tune_block_family(**_family_kwargs(candidates=(32, 64)))
    with pytest.raises(ValueError, match="must contain 4"):
        tt.tune_block_family(
            **_family_kwargs(
                kernel=tt.INTENSITY_FAST_TRIG_FAMILY,
                candidates=((128, 16, 128),),  # type: ignore[arg-type]
                default_candidate=(128, 16, 128, 8),
                block_size_names=tt.INTENSITY_BLOCK_SIZE_NAMES,
                fast_trig=True,
            )
        )


def test_intensity_tuple_candidates_map_selected_blocks() -> None:
    """Tuple intensity candidates select one configuration and expose named blocks."""
    default = (128, 16, 128, 8)
    alternate = (64, 16, 128, 8)
    durations = iter([0.020, 0.010])
    result = tt.tune_block_family(
        **_family_kwargs(
            kernel=tt.INTENSITY_FAST_TRIG_FAMILY,
            candidates=(default, alternate),
            default_candidate=default,
            block_size_names=tt.INTENSITY_BLOCK_SIZE_NAMES,
            fast_trig=True,
            timing_hook=lambda _run: next(durations),
        )
    )
    assert result.block_sizes == dict(
        zip(tt.INTENSITY_BLOCK_SIZE_NAMES, alternate, strict=True)
    )
    assert result.selected_candidate == tt.encode_intensity_blocks(alternate)
    assert result.selected_measurement is not None
    assert result.selected_measurement.candidate == tt.encode_intensity_blocks(
        alternate
    )


def _cache_probe_result(
    cache: TuningCache,
    counter: list[int],
    *,
    force_refresh: bool = False,
    fail: bool = False,
) -> Any:
    """Run one synthetic family probe against a cache and count benchmark calls."""

    def benchmark(_candidate: tt.BlockCandidate) -> None:
        """Count benchmark calls and optionally fail a fresh probe."""
        counter[0] += 1
        if fail:
            raise RuntimeError("probe failed")

    return tt.tune_block_family(
        **_family_kwargs(
            benchmark=benchmark,
            cache=cache,
            policy=tt.TritonProbePolicy(warmup=1, repeats=1),
            timing_hook=lambda _run: 0.01,
            force_refresh=force_refresh,
            wall_clock=lambda: 100.0,
        )
    )


def test_cache_hit_refresh_and_invalid_entry_recovery(tmp_path: Path) -> None:
    """Cache hits skip probing; refresh and corrupt/old entries re-probe."""
    cache = TuningCache(tmp_path / "tuning")
    counter = [0]
    first = _cache_probe_result(cache, counter)
    assert first.provenance.source is TuningSource.PROBE
    assert counter[0] == 4

    cached = _cache_probe_result(cache, counter)
    assert cached.provenance.source is TuningSource.CACHE
    assert cached.provenance.cache_key == first.provenance.cache_key
    assert cached.provenance.cache_age_seconds == pytest.approx(0.0)
    assert cached.block_sizes == first.block_sizes
    assert cached.selected_measurement is not None
    assert cached.selected_measurement.step_time_seconds == pytest.approx(0.01)
    assert counter[0] == 4

    refreshed = _cache_probe_result(cache, counter, force_refresh=True)
    assert refreshed.provenance.source is TuningSource.PROBE
    assert counter[0] == 8

    key = str(first.provenance.cache_key)
    _write_cache_file(cache, key, "{not valid json")
    recovered = _cache_probe_result(cache, counter)
    assert recovered.provenance.source is TuningSource.PROBE
    assert counter[0] == 12

    old_envelope = {
        "schema_version": 0,
        "key": key,
        "created_at": 50.0,
        "payload": {},
    }
    _write_cache_file(cache, key, json.dumps(old_envelope))
    recovered_old = _cache_probe_result(cache, counter)
    assert recovered_old.provenance.source is TuningSource.PROBE
    assert counter[0] == 16

    wrong_payload = {
        "schema_version": 1,
        "key": key,
        "created_at": 50.0,
        "payload": {"kernel": "geometry", "block_sizes": {"bad": 128}},
    }
    _write_cache_file(cache, key, json.dumps(wrong_payload))
    recovered_payload = _cache_probe_result(cache, counter)
    assert recovered_payload.provenance.source is TuningSource.PROBE
    assert counter[0] == 20


def test_force_refresh_failure_returns_fallback_without_reusing_cache(
    tmp_path: Path,
) -> None:
    """A failed forced probe returns fallback rather than the stale cached value."""
    cache = TuningCache(tmp_path / "tuning")
    counter = [0]
    _cache_probe_result(cache, counter)
    fallback = _cache_probe_result(cache, counter, force_refresh=True, fail=True)
    assert fallback.provenance.source is TuningSource.FALLBACK
    assert fallback.block_sizes == {"triton_block_s": 128}
    assert "probe failed" in str(fallback.provenance.fallback_reason)


def test_cache_key_includes_hardware_runtime_kernel_shape_dtype_and_modes() -> None:
    """Every documented cache-key input changes the canonical key."""
    base = {
        "kernel": "geometry",
        "kernel_version": tt.TRITON_KERNEL_TUNING_VERSION,
        "device_info": _device_info(),
        "shape_bucket": {"n_samples": 64, "atoms": 20},
        "dtype": "torch.float32",
        "fast_trig": None,
        "backend_mode": "auto",
        "candidates": (32, 64, 128, 256),
    }
    key = tt.triton_block_cache_key(**base)
    assert len(key) == 64
    assert key == tt.triton_block_cache_key(
        **{
            **base,
            "shape_bucket": {"atoms": 20, "n_samples": 64},
            "candidates": [32, 64, 128, 256],
        }
    )
    assert key == tt.triton_block_cache_key(**_reordered_key_payload(base))
    changes: list[dict[str, Any]] = [
        {"kernel": "restraints"},
        {"kernel_version": "2"},
        {"device_info": tt.TritonDeviceInfo("Other GPU", "7.5", "3.3.1", "2.7.1")},
        {"device_info": tt.TritonDeviceInfo("Test GPU", "8.6", "3.3.1", "2.7.1")},
        {"device_info": tt.TritonDeviceInfo("Test GPU", "7.5", "3.3.2", "2.7.1")},
        {"device_info": tt.TritonDeviceInfo("Test GPU", "7.5", "3.3.1", "2.8.0")},
        {"shape_bucket": {"n_samples": 128, "atoms": 20}},
        {"dtype": "torch.float64"},
        {"fast_trig": True},
        {"backend_mode": "manual"},
        {"candidates": (32, 64, 128)},
    ]
    for change in changes:
        assert tt.triton_block_cache_key(**{**base, **change}) != key


def _reordered_key_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a cache-key payload with reordered top-level keys."""
    return {name: payload[name] for name in reversed(list(payload))}


def test_resolve_triton_blocks_manual_and_default_modes_do_not_probe(
    data_dir: Path, tmp_path: Path
) -> None:
    """Manual sample and default intensity modes return configured values directly."""
    inputs = _cpu_inputs(data_dir)
    cache_dir = tmp_path / "unused-cache"
    selection = tt.resolve_triton_blocks(
        inputs,
        triton_block_s=64,
        triton_block_mode="manual",
        intensity_triton_blocks="default",
        fast_trig=False,
        cache_dir=cache_dir,
    )
    assert selection.triton_block_s == 64
    assert selection.intensity_blocks == tt.default_intensity_blocks(False)
    assert selection.fast_trig is False
    assert selection.sample_block_result is not None
    assert selection.sample_block_result.provenance.source is TuningSource.MANUAL
    assert selection.intensity_result is not None
    assert selection.intensity_result.provenance.source is TuningSource.DEFAULT
    assert not cache_dir.exists()


def test_resolve_triton_blocks_auto_falls_back_on_cpu(
    data_dir: Path, tmp_path: Path
) -> None:
    """Auto modes on CPU tensors fall back to tested defaults with a clear reason."""
    inputs = _cpu_inputs(data_dir)
    selection = tt.resolve_triton_blocks(
        inputs,
        restraint_inputs=_cpu_restraint_inputs(),
        triton_block_mode="auto",
        intensity_triton_blocks="auto",
        fast_trig=True,
        cache_dir=tmp_path / "cache",
    )
    assert selection.triton_block_s == tt.DEFAULT_SAMPLE_BLOCK_S
    assert selection.intensity_blocks == tt.default_intensity_blocks(True)
    assert selection.sample_block_result is not None
    assert selection.sample_block_result.provenance.source is TuningSource.FALLBACK
    assert "CUDA" in str(selection.sample_block_result.provenance.fallback_reason)
    assert selection.intensity_result is not None
    assert selection.intensity_result.provenance.source is TuningSource.FALLBACK
    assert "CUDA" in str(selection.intensity_result.provenance.fallback_reason)
    assert not (tmp_path / "cache").exists()


def test_tune_triton_kernels_cpu_fallback_covers_requested_families(
    data_dir: Path,
) -> None:
    """The multi-family tuner returns fallback records for every requested family."""
    inputs = _cpu_inputs(data_dir)
    results = tt.tune_triton_kernels(
        inputs,
        restraint_inputs=_cpu_restraint_inputs(),
        fast_trig_modes=(True, False),
    )
    assert set(results) == {
        tt.GEOMETRY_FAMILY,
        tt.RESTRAINTS_FAMILY,
        tt.INTENSITY_FAST_TRIG_FAMILY,
        tt.INTENSITY_ACCURATE_TRIG_FAMILY,
    }
    for family, result in results.items():
        assert result.provenance.source is TuningSource.FALLBACK
        assert "CUDA" in str(result.provenance.fallback_reason)
        assert result.predicted_step_seconds is None
        assert family == result.kernel


def test_resolve_triton_blocks_validates_modes_and_blocks(data_dir: Path) -> None:
    """Invalid modes and non-positive manual blocks raise clear errors."""
    inputs = _cpu_inputs(data_dir)
    with pytest.raises(ValueError, match="triton_block_mode"):
        tt.resolve_triton_blocks(inputs, triton_block_mode="sometimes")
    with pytest.raises(ValueError, match="intensity_triton_blocks"):
        tt.resolve_triton_blocks(inputs, intensity_triton_blocks="manual")
    with pytest.raises(ValueError, match="positive integer"):
        tt.resolve_triton_blocks(inputs, triton_block_s=0)
    with pytest.raises(ValueError, match="positive integer"):
        tt.resolve_triton_blocks(inputs, triton_block_s=True)  # type: ignore[arg-type]


def test_combine_sample_block_results_selects_combined_plateau() -> None:
    """Geometry and restraint timings are summed before selecting one block."""
    from gallop.tuning import CandidateMeasurement, TuningProvenance

    geometry_durations = {32: 0.020, 64: 0.010, 128: 0.0102, 256: 0.020}
    restraint_durations = {32: 0.020, 64: 0.010, 128: 0.011, 256: 0.005}

    def build_result(kernel: str, durations: dict[int, float]) -> Any:
        """Build one synthetic scalar family tuning result."""
        measurements = tuple(
            CandidateMeasurement(
                candidate=candidate,
                throughput=1.0 / duration,
                step_time_seconds=duration,
            )
            for candidate, duration in durations.items()
        )
        return triton_tuning.TritonBlockTuningResult(
            block_sizes={"triton_block_s": 128},
            provenance=TuningProvenance(
                source=TuningSource.PROBE, requested_mode="auto"
            ),
            kernel=kernel,
            selected_candidate=128,
            selected_measurement=measurements[2],
            measurements=measurements,
            predicted_step_seconds=durations[128],
            predicted_throughput=1.0 / durations[128],
        )

    combined = triton_tuning._combine_sample_block_results(
        {
            tt.GEOMETRY_FAMILY: build_result(tt.GEOMETRY_FAMILY, geometry_durations),
            tt.RESTRAINTS_FAMILY: build_result(
                tt.RESTRAINTS_FAMILY, restraint_durations
            ),
        },
        default_block=128,
        tolerance=0.05,
    )
    totals = {
        candidate: geometry_durations[candidate] + restraint_durations[candidate]
        for candidate in geometry_durations
    }
    assert combined.kernel == tt.SAMPLE_BLOCK_FAMILY
    assert combined.block_sizes == {"triton_block_s": 64}
    assert combined.provenance.source is TuningSource.PROBE
    assert combined.predicted_step_seconds == pytest.approx(totals[64])
    assert combined.selected_measurement is not None
    assert combined.selected_measurement.candidate == 64


# ---------------------------------------------------------------------------
# GPU/Triton checks
# ---------------------------------------------------------------------------


def _gpu_case(
    data_dir: Path, *, n_samples: int = 64, with_restraints: bool = True
) -> tuple[
    chisqd_inputs.ChisqdInputs,
    restraints.RestraintInputs | None,
]:
    """Build a small CUDA Famotidine input container and optional restraints."""
    structure = Crystal(name="Famotidine_tuning_gpu", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    names = list(structure.zmatrices[0].atom_names_no_H)
    if with_restraints:
        for index in range(2):
            structure.add_restraint(
                {
                    "type": "distance",
                    "atom1": names[index],
                    "atom2": names[index + 3],
                    "value": 2.5,
                    "weight": 0.5,
                }
            )
        structure.add_restraint(
            {
                "type": "angle",
                "atom1": names[0],
                "atom2": names[1],
                "atom3": names[2],
                "atom4": names[3],
                "value": 109.5,
                "weight": 0.25,
            }
        )
        structure.add_restraint(
            {
                "type": "torsion",
                "atom1": names[1],
                "atom2": names[2],
                "atom3": names[3],
                "atom4": names[4],
                "value": 60.0,
                "weight": 0.1,
            }
        )
    structure.get_total_degrees_of_freedom(verbose=False)
    device = torch.device("cuda")
    inputs = chisqd_inputs.build_chisqd_inputs(
        structure,
        n_samples=n_samples,
        device=device,
        dtype=torch.float32,
        verbose=False,
        requires_grad=True,
    )
    restraint_inputs = (
        chisqd_inputs.get_restraint_tensors(structure, torch.float32, device)
        if with_restraints
        else None
    )
    return inputs, restraint_inputs


def _clone_input_leaves(
    inputs: chisqd_inputs.ChisqdInputs,
) -> chisqd_inputs.ChisqdInputs:
    """Return a copy of inputs with fresh gradient-tracking coordinate leaves."""
    assert inputs.external is not None and inputs.internal is not None
    return replace(
        inputs,
        external=inputs.external.detach().clone().requires_grad_(True),
        internal=inputs.internal.detach().clone().requires_grad_(True),
    )


def _weighted_geometry_parity(
    inputs: chisqd_inputs.ChisqdInputs, block_s: int
) -> tuple[float, float]:
    """Return forward and weighted-gradient relative errors for one geometry block."""
    reference_inputs = _clone_input_leaves(inputs)
    reference_out = geometry.asymmetric_coords(reference_inputs, backend="reference")
    weights = _nonuniform_weights(tuple(reference_out.shape), reference_out.device)
    reference_grads = torch.autograd.grad(
        (reference_out * weights).sum(),
        (reference_inputs.external, reference_inputs.internal),
    )
    fused_inputs = _clone_input_leaves(inputs)
    fused_out = geometry.asymmetric_coords(
        fused_inputs, backend="fused", triton_block_s=block_s
    )
    fused_grads = torch.autograd.grad(
        (fused_out * weights).sum(),
        (fused_inputs.external, fused_inputs.internal),
    )
    forward_error = _rel_max(fused_out.detach(), reference_out.detach())
    gradient_error = max(
        _rel_max(fused_grad, reference_grad)
        for fused_grad, reference_grad in zip(fused_grads, reference_grads, strict=True)
    )
    return forward_error, gradient_error


def _weighted_restraint_parity(
    coords: torch.Tensor,
    restraint_inputs: restraints.RestraintInputs,
    block_s: int,
) -> tuple[float, float]:
    """Return forward and weighted-gradient relative errors for one restraint block."""
    reference_leaf = coords.detach().clone().requires_grad_(True)
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, restraint_inputs, backend="reference"
    )
    weights = _nonuniform_weights(
        tuple(reference_penalty.shape), reference_penalty.device
    )
    reference_grad = torch.autograd.grad(
        (reference_penalty * weights).sum(), reference_leaf
    )[0]
    fused_leaf = coords.detach().clone().requires_grad_(True)
    fused_penalty = restraints.get_restraint_penalties(
        fused_leaf,
        restraint_inputs,
        backend="fused",
        triton_block_s=block_s,
    )
    fused_grad = torch.autograd.grad((fused_penalty * weights).sum(), fused_leaf)[0]
    return (
        _rel_max(fused_penalty.detach(), reference_penalty.detach()),
        _rel_max(fused_grad, reference_grad),
    )


def _weighted_intensity_parity(
    inputs: chisqd_inputs.ChisqdInputs,
    coords: torch.Tensor,
    *,
    fast_trig: bool,
    blocks: tuple[int, int, int, int],
) -> tuple[float, float]:
    """Return forward and weighted-gradient errors for one intensity block tuple."""
    intensity_triton = pytest.importorskip("gallop.core.backends.intensities_triton")
    reference_leaf = coords.detach().clone().requires_grad_(True)
    reference = intensities.calculate_intensities(
        inputs, reference_leaf, backend="reference"
    )
    weights = _nonuniform_weights(tuple(reference.shape), reference.device)
    reference_grad = torch.autograd.grad((reference * weights).sum(), reference_leaf)[0]
    fused_leaf = coords.detach().clone().requires_grad_(True)
    options = intensity_triton.resolve_intensity_kernel_options(
        fast_trig=fast_trig, blocks=blocks
    )
    fused = intensity_triton.calculate_intensities(
        fused_leaf,
        inputs.hkl,
        inputs.prefix_full,
        inputs.affine,
        bool(inputs.centrosymmetric),
        kernel_options=options,
    )
    fused_grad = torch.autograd.grad((fused * weights).sum(), fused_leaf)[0]
    return (
        _rel_max(fused.detach(), reference.detach()),
        _rel_max(fused_grad, reference_grad),
    )


@pytest.mark.triton
def test_triton_tuner_caches_real_wrappers_and_preserves_tolerances(
    data_dir: Path, tmp_path: Path
) -> None:
    """Real probes populate cache entries and tuned blocks keep numerical parity."""
    inputs, restraint_inputs = _gpu_case(data_dir, n_samples=64)
    fast_default = tt.default_intensity_blocks(True)
    accurate_default = tt.default_intensity_blocks(False)
    fast_alternate = tt.intensity_block_candidates(True)[1]
    accurate_alternate = tt.intensity_block_candidates(False)[1]
    policy = tt.TritonProbePolicy(
        warmup=1,
        repeats=2,
        candidate_timeout_seconds=60.0,
        probe_time_budget_seconds=300.0,
    )
    cache_dir = tmp_path / "tuning-cache"
    results = tt.tune_triton_kernels(
        inputs,
        restraint_inputs=restraint_inputs,
        fast_trig_modes=(True, False),
        cache_dir=cache_dir,
        policy=policy,
        sample_block_candidates=(64, 128),
        intensity_block_candidates={
            True: (fast_default, fast_alternate),
            False: (accurate_default, accurate_alternate),
        },
    )
    assert set(results) == {
        tt.GEOMETRY_FAMILY,
        tt.RESTRAINTS_FAMILY,
        tt.INTENSITY_FAST_TRIG_FAMILY,
        tt.INTENSITY_ACCURATE_TRIG_FAMILY,
    }
    for family, result in results.items():
        assert result.provenance.source is TuningSource.PROBE, family
        assert result.selected_candidate is not None
        assert all(
            value > 0 and value & (value - 1) == 0
            for value in result.block_sizes.values()
        )
        assert result.predicted_step_seconds is not None
        assert result.predicted_step_seconds > 0.0
        assert result.predicted_throughput is not None
        assert result.predicted_throughput > 0.0
        assert any(item.succeeded for item in result.measurements)

    def fail_if_called(_run: Callable[[], None]) -> float:
        """Fail if a cache-hit tuning request attempts to time a candidate."""
        raise AssertionError("cache hit should not time any candidate")

    cached_results = tt.tune_triton_kernels(
        inputs,
        restraint_inputs=restraint_inputs,
        fast_trig_modes=(True, False),
        cache_dir=cache_dir,
        policy=policy,
        sample_block_candidates=(64, 128),
        intensity_block_candidates={
            True: (fast_default, fast_alternate),
            False: (accurate_default, accurate_alternate),
        },
        timing_hook=fail_if_called,
    )
    for family, result in cached_results.items():
        assert result.provenance.source is TuningSource.CACHE, family
        assert result.block_sizes == results[family].block_sizes
        assert result.provenance.cache_age_seconds is not None

    geometry_block = results[tt.GEOMETRY_FAMILY].block_sizes["triton_block_s"]
    restraint_result = results[tt.RESTRAINTS_FAMILY]
    restraint_block = restraint_result.block_sizes["triton_block_s"]
    assert geometry_block in (64, 128)
    assert restraint_block in (64, 128)

    with torch.no_grad():
        coords = geometry.asymmetric_coords(inputs, backend="reference").detach()
    for block_s in (tt.DEFAULT_SAMPLE_BLOCK_S, geometry_block):
        forward_error, gradient_error = _weighted_geometry_parity(inputs, block_s)
        assert forward_error <= 1e-5
        assert gradient_error <= 5e-5
    assert restraint_inputs is not None
    for block_s in (tt.DEFAULT_SAMPLE_BLOCK_S, restraint_block):
        forward_error, gradient_error = _weighted_restraint_parity(
            coords, restraint_inputs, block_s
        )
        assert forward_error <= 5e-5
        assert gradient_error <= 5e-5
    for fast_trig, family in (
        (True, tt.INTENSITY_FAST_TRIG_FAMILY),
        (False, tt.INTENSITY_ACCURATE_TRIG_FAMILY),
    ):
        default_blocks = fast_default if fast_trig else accurate_default
        selected_blocks = tt._intensity_blocks_from_result(results[family])
        for blocks in (default_blocks, selected_blocks):
            forward_error, gradient_error = _weighted_intensity_parity(
                inputs, coords, fast_trig=fast_trig, blocks=blocks
            )
            assert forward_error <= 2e-4
            assert gradient_error <= 1e-5


@pytest.mark.triton
def test_resolve_triton_blocks_auto_probes_and_reuses_cache(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run helper probes small auto families and reuses concrete cached blocks."""
    inputs, _restraint_inputs = _gpu_case(data_dir, n_samples=64, with_restraints=False)
    fast_default = tt.default_intensity_blocks(True)
    fast_alternate = tt.intensity_block_candidates(True)[1]

    def small_sample_candidates(
        default: int = tt.DEFAULT_SAMPLE_BLOCK_S,
    ) -> tuple[int, ...]:
        """Return a two-block sample grid including the default."""
        del default
        return (64, 128)

    def small_intensity_candidates(
        fast_trig: bool, *, default: tuple[int, int, int, int] | None = None
    ) -> tuple[tuple[int, int, int, int], ...]:
        """Return a two-candidate fast-trig grid including the default."""
        del default
        assert fast_trig is True
        return (fast_default, fast_alternate)

    monkeypatch.setattr(tt, "sample_block_candidates", small_sample_candidates)
    monkeypatch.setattr(tt, "intensity_block_candidates", small_intensity_candidates)
    policy = tt.TritonProbePolicy(
        warmup=1,
        repeats=2,
        candidate_timeout_seconds=60.0,
        probe_time_budget_seconds=300.0,
    )
    cache_dir = tmp_path / "resolver-cache"
    first = tt.resolve_triton_blocks(
        inputs,
        triton_block_mode="auto",
        intensity_triton_blocks="auto",
        fast_trig=True,
        cache_dir=cache_dir,
        policy=policy,
    )
    assert first.triton_block_s in (64, 128)
    assert first.intensity_blocks in (fast_default, fast_alternate)
    assert first.sample_block_result is not None
    assert first.sample_block_result.provenance.source is TuningSource.PROBE
    assert first.intensity_result is not None
    assert first.intensity_result.provenance.source is TuningSource.PROBE

    second = tt.resolve_triton_blocks(
        inputs,
        triton_block_mode="auto",
        intensity_triton_blocks="auto",
        fast_trig=True,
        cache_dir=cache_dir,
        policy=policy,
    )
    assert second.triton_block_s == first.triton_block_s
    assert second.intensity_blocks == first.intensity_blocks
    assert second.sample_block_result is not None
    assert second.sample_block_result.provenance.source is TuningSource.CACHE
    assert second.intensity_result is not None
    assert second.intensity_result.provenance.source is TuningSource.CACHE

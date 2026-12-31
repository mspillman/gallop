"""Fused Triton kernel and baseline-artifact contract tests."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from gallop.core import chisqd, chisqd_inputs, geometry, intensities, restraints
from gallop.core.backends import state as backend_state
from gallop.core.crystal import Crystal
from gallop.io import cif as io_cif
from tests.core.backend_fixtures import (
    _clone_zm,
    _cpu_problem,
    _geometry_inputs,
    _gpu_problem,
    _inputs_from_parts,
    _intensity_inputs,
    _nonuniform_weights,
    _rel_max,
)


@pytest.mark.triton
def test_fused_chain_matches_reference_and_is_selected_on_cuda(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fused ZM->Cart matches reference coordinates and weighted grads and logs its selection."""
    import logging

    _structure, zm, _intt, _chit = _gpu_problem(data_dir, n_samples=32)
    fused_zm = _clone_zm(zm)
    reference_zm = _clone_zm(zm)
    fused = geometry.asymmetric_coords(_geometry_inputs(fused_zm), backend="fused")
    reference = geometry.asymmetric_coords(
        _geometry_inputs(reference_zm), backend="reference"
    )
    assert _rel_max(fused, reference) <= 1e-5
    weights = _nonuniform_weights(tuple(fused.shape), fused.device)
    (fused * weights).sum().backward()
    (reference * weights).sum().backward()
    assert _rel_max(fused_zm["external"].grad, reference_zm["external"].grad) <= 5e-5
    assert _rel_max(fused_zm["internal"].grad, reference_zm["internal"].grad) <= 5e-5

    backend_state.reset_backend_state()
    caplog.set_level(logging.INFO, logger="gallop.core.backends.zmchain_triton")
    caplog.clear()
    auto_out = geometry.asymmetric_coords(_geometry_inputs(_clone_zm(zm)))
    assert auto_out.shape == reference.shape
    messages = [
        record.getMessage()
        for record in caplog.records
        if "Triton ZM->Cart" in record.getMessage()
    ]
    assert len(messages) == 1


@pytest.mark.triton
def test_fused_atom_major_layout_is_exact_and_shapes_survive_n1(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fused atom-major output is an exact permutation of sample-major output, including at N=1."""
    for n_samples in (8, 1):
        _structure, zm, _intt, _chit = _gpu_problem(data_dir, n_samples=n_samples)
        sample = geometry.asymmetric_coords(
            _geometry_inputs(_clone_zm(zm)), backend="fused", atom_major=False
        )
        atom = geometry.asymmetric_coords(
            _geometry_inputs(_clone_zm(zm)), backend="fused", atom_major=True
        )
        assert atom.shape == (sample.shape[1], 3, n_samples)
        assert torch.equal(atom.permute(2, 0, 1).contiguous(), sample)


@pytest.mark.triton
def test_fused_intensities_match_reference_on_allowed_mask_and_weighted_grads(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fused intensities match the reference tier on allowed reflections and weighted gradients."""
    _structure, zm, intt, _chit = _gpu_problem(data_dir, n_samples=32)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(_clone_zm(zm)), backend="reference"
    ).detach()
    fused_coords = coords.clone().requires_grad_(True)
    reference_coords = coords.clone().requires_grad_(True)
    fused = intensities.calculate_intensities(
        _intensity_inputs(intt), fused_coords, backend="fused"
    )
    reference = intensities.calculate_intensities(
        _intensity_inputs(intt), reference_coords, backend="reference"
    )
    allowed = reference.abs() > 1e-8 * max(float(reference.abs().max().item()), 1e-30)
    assert bool(allowed.any().item())
    masked_error = torch.where(
        allowed, (fused - reference).abs(), torch.zeros_like(fused)
    )
    scale = max(float(reference.abs().max().item()), 1e-30)
    assert float(masked_error.max().item()) / scale <= 2e-4
    weights = _nonuniform_weights(tuple(fused.shape), fused.device)
    (fused * weights).sum().backward()
    (reference * weights).sum().backward()
    assert _rel_max(fused_coords.grad, reference_coords.grad) <= 1e-5


def _top50_ranking_matches(
    new: np.ndarray, ref: np.ndarray, gate: float = 1e-6
) -> bool:
    """Return whether two chi-squared rankings match under the documented near-tie rule."""
    new_order = np.argsort(new, kind="stable")
    ref_order = np.argsort(ref, kind="stable")
    scale = max(float(np.max(np.abs(ref))), 1e-30)
    tol = gate * scale
    gap = min(
        float(ref[ref_order[50]] - ref[ref_order[49]]),
        float(new[new_order[50]] - new[new_order[49]]),
    )
    if gap > tol:
        return bool(np.array_equal(new_order[:50], ref_order[:50]))
    ref_tied = {
        int(i)
        for i in range(len(ref))
        if abs(float(ref[i]) - float(ref[ref_order[49]])) <= tol
    }
    new_tied = {
        int(i)
        for i in range(len(new))
        if abs(float(new[i]) - float(new[new_order[49]])) <= tol
    }
    ref_top = {int(i) for i in ref_order[:50]}
    new_top = {int(i) for i in new_order[:50]}
    return ref_tied == new_tied and (ref_top - ref_tied) == (new_top - new_tied)


@pytest.mark.triton
def test_fused_end_to_end_chisqd_matches_reference_and_ranking(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fused chain/intensity pipeline matches reference chi-squared, weighted grads and top-50 ranking."""
    _structure, zm, intt, chit = _gpu_problem(data_dir, n_samples=64)
    fused_zm = _clone_zm(zm)
    fused = chisqd.get_chisqd(_inputs_from_parts(fused_zm, intt, chit), backend="fused")

    reference_zm = _clone_zm(zm)
    reference = chisqd.get_chisqd(
        _inputs_from_parts(reference_zm, intt, chit), backend="reference"
    )
    assert _rel_max(fused, reference) <= 1e-6
    weights = _nonuniform_weights(tuple(fused.shape), fused.device)
    (fused * weights).sum().backward()
    (reference * weights).sum().backward()
    assert _rel_max(fused_zm["external"].grad, reference_zm["external"].grad) <= 2e-4
    assert _rel_max(fused_zm["internal"].grad, reference_zm["internal"].grad) <= 2e-4
    fused_np = fused.detach().cpu().numpy()
    reference_np = reference.detach().cpu().numpy()
    assert _top50_ranking_matches(fused_np, reference_np)


@pytest.mark.triton
def test_fused_and_reference_chisqd_match_with_dw_annealing_boost(
    data_dir: Path,
) -> None:
    """Fused and reference intensity paths agree on gradients with a global DW boost."""
    structure, zm, _intt, _chit = _gpu_problem(data_dir, n_samples=8)
    external = zm["external"].detach().cpu().numpy()
    internal = zm["internal"].detach().cpu().numpy()

    def build_inputs(boost: float) -> chisqd_inputs.ChisqdInputs:
        """Build CUDA chisqd inputs at fixed coordinates with the requested DW boost."""
        return chisqd_inputs.build_chisqd_inputs(
            structure,
            external=external,
            internal=internal,
            n_samples=8,
            n_reflections=32,
            device=torch.device("cuda"),
            dtype=torch.float32,
            verbose=False,
            include_dw_factors=True,
            dw_annealing_boost=boost,
            requires_grad=True,
        )

    fused_inputs = build_inputs(20.0)
    reference_inputs = build_inputs(20.0)
    base_inputs = build_inputs(0.0)
    assert not torch.allclose(fused_inputs.prefix_full, base_inputs.prefix_full)
    fused = chisqd.get_chisqd(fused_inputs, backend="fused")
    reference = chisqd.get_chisqd(reference_inputs, backend="reference")
    assert _rel_max(fused, reference) <= 1e-6
    weights = _nonuniform_weights(tuple(fused.shape), fused.device)
    (fused * weights).sum().backward()
    (reference * weights).sum().backward()
    assert _rel_max(fused_inputs.external.grad, reference_inputs.external.grad) <= 2e-4
    assert _rel_max(fused_inputs.internal.grad, reference_inputs.internal.grad) <= 2e-4


@pytest.mark.triton
def test_fused_n1_and_cif_chisqd_match_reference(
    data_dir: Path,
    test_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fused path matches reference chi-squared for N=1 and for the CIF coordinate route."""
    _structure, zm, intt, chit = _gpu_problem(data_dir, n_samples=1)
    fused = chisqd.get_chisqd(
        _inputs_from_parts(_clone_zm(zm), intt, chit), backend="fused"
    )
    reference = chisqd.get_chisqd(
        _inputs_from_parts(_clone_zm(zm), intt, chit), backend="reference"
    )
    assert _rel_max(fused, reference) <= 1e-6

    structure = Crystal(name="Famotidine_cif_backends", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    io_cif.get_cif_atomic_coords_and_species(
        structure, str(test_data_dir / "cif" / "synthetic_famotidine.cif")
    )
    fused_cif = chisqd.get_chisqd_from_cif(
        structure,
        n_reflections=16,
        include_dw_factors=True,
        dtype=torch.float32,
        device=torch.device("cuda"),
        backend="auto",
        allow_compile=True,
    )
    reference_cif = chisqd.get_chisqd_from_cif(
        structure,
        n_reflections=16,
        include_dw_factors=True,
        dtype=torch.float32,
        device=torch.device("cuda"),
        backend="reference",
    )
    scale = max(float(np.max(np.abs(reference_cif))), 1e-30)
    assert float(np.max(np.abs(fused_cif - reference_cif))) / scale <= 1e-6


@pytest.mark.triton
@pytest.mark.parametrize("dataset", ["verap", "fam"])
def test_fused_fallback_kernel_matches_reference_centric_and_acentric(
    data_dir: Path,
    dataset: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fused fallback kernel matches the generic reference for centric and acentric inputs."""
    import gallop.core.backends.intensities_triton as ti

    _structure, zm, intt, _chit = _gpu_problem(data_dir, n_samples=32, dataset=dataset)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(_clone_zm(zm)), backend="reference"
    ).detach()
    hkl = intt["hkl"]
    prefix = intt["intensity_calc_prefix_fs"]
    affine = intt["affine_matrices"]
    frac_all = intensities.get_symmetry_equivalent_points(coords, affine)
    weights = _nonuniform_weights((coords.shape[0], hkl.shape[1]), coords.device)
    for centric in (True, False):
        reference = intensities.intensities_from_full_cell_contents(
            frac_all, hkl, prefix, centric
        )
        with torch.no_grad():
            fused = ti.calculate_fallback_intensities(
                coords, hkl, prefix, affine, centric
            )
        assert _rel_max(fused, reference) <= 2e-4
        fused_leaf = coords.detach().clone().requires_grad_(True)
        reference_leaf = coords.detach().clone().requires_grad_(True)
        fused_out = ti.calculate_fallback_intensities(
            fused_leaf, hkl, prefix, affine, centric
        )
        reference_out = intensities.intensities_from_full_cell_contents(
            intensities.get_symmetry_equivalent_points(reference_leaf, affine),
            hkl,
            prefix,
            centric,
        )
        fused_grad = torch.autograd.grad((fused_out * weights).sum(), fused_leaf)[0]
        reference_grad = torch.autograd.grad(
            (reference_out * weights).sum(), reference_leaf
        )[0]
        assert _rel_max(fused_grad, reference_grad) <= 1e-5
    ref_centric = intensities.intensities_from_full_cell_contents(
        frac_all, hkl, prefix, True
    )
    threshold = 1e-8 * max(float(ref_centric.max().item()), 1e-30)
    allowed = (ref_centric > threshold).any(dim=0)
    reference = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="reference"
    )
    fused_centric = ti.calculate_fallback_intensities(coords, hkl, prefix, affine, True)
    assert _rel_max(reference[:, allowed], fused_centric[:, allowed]) <= 2e-4
    routed = ti.calculate_intensities(coords, hkl, prefix, affine, True)
    assert _rel_max(routed, fused_centric) <= 2e-4


@pytest.mark.triton
@pytest.mark.parametrize("dataset", ["verap", "fam"])
def test_fast_trig_kernel_matches_accurate_trig(
    data_dir: Path,
    dataset: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast trig agrees with accurate trig for forward, weighted grads, N=1 and end-to-end chisqd."""
    _structure, zm, intt, chit = _gpu_problem(data_dir, n_samples=32, dataset=dataset)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(_clone_zm(zm)), backend="reference"
    ).detach()
    weights = _nonuniform_weights(
        (coords.shape[0], intt["hkl"].shape[1]), coords.device
    )
    weights_one = weights[:1]
    outcomes: dict[
        str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = {}
    from gallop.core.backends import intensities_triton as ti

    for fast in (False, True):
        ti.configure_kernel_options(fast_trig=fast)
        with torch.no_grad():
            forward = intensities.calculate_intensities(
                _intensity_inputs(intt), coords, backend="fused"
            )
            forward_one = intensities.calculate_intensities(
                _intensity_inputs(intt), coords[:1], backend="fused"
            )
        leaf = coords.detach().clone().requires_grad_(True)
        grad_out = intensities.calculate_intensities(
            _intensity_inputs(intt), leaf, backend="fused"
        )
        grad = torch.autograd.grad((grad_out * weights).sum(), leaf)[0]
        leaf_one = coords[:1].detach().clone().requires_grad_(True)
        grad_one_out = intensities.calculate_intensities(
            _intensity_inputs(intt), leaf_one, backend="fused"
        )
        grad_one = torch.autograd.grad((grad_one_out * weights_one).sum(), leaf_one)[0]
        with torch.no_grad():
            chisqd_fast = chisqd.get_chisqd(
                _inputs_from_parts(_clone_zm(zm), intt, chit)
            )
        outcomes["fast" if fast else "accurate"] = (
            forward.detach(),
            grad.detach(),
            forward_one.detach(),
            chisqd_fast.detach(),
        )
        assert grad_one.shape == coords[:1].shape
    accurate_forward, accurate_grad, accurate_one, accurate_chisqd = outcomes[
        "accurate"
    ]
    fast_forward, fast_grad, fast_one, fast_chisqd = outcomes["fast"]
    assert _rel_max(fast_forward, accurate_forward) <= 2e-4
    assert _rel_max(fast_grad, accurate_grad) <= 1e-5
    assert _rel_max(fast_one, accurate_one) <= 2e-4
    assert _rel_max(fast_chisqd, accurate_chisqd) <= 1e-6


@pytest.mark.triton
def test_fused_noncontiguous_hkl_matches_contiguous(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transposed-stride hkl through the fused intensity tier matches contiguous hkl."""
    _structure, zm, intt, _chit = _gpu_problem(data_dir, n_samples=8)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(_clone_zm(zm)), backend="reference"
    ).detach()
    hkl = intt["hkl"]
    hkl_noncontig = hkl.t().contiguous().t()
    assert not hkl_noncontig.is_contiguous()
    contiguous = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="fused"
    )
    noncontig = intensities.calculate_intensities(
        _intensity_inputs({**intt, "hkl": hkl_noncontig}), coords, backend="fused"
    )
    assert _rel_max(noncontig, contiguous) <= 1e-6


@pytest.mark.slow
@pytest.mark.characterisation
def test_compile_tier_first_call_cost_is_characterised(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    """Record compile-tier first-call overhead on CPU while checking correctness without a timing gate."""
    torch.manual_seed(2)
    _structure, zm, intt = _cpu_problem(data_dir, n_samples=4)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    backend_state.reset_compilation_state()
    start = time.perf_counter()
    first = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    first_elapsed = time.perf_counter() - start
    start = time.perf_counter()
    second = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    warm_elapsed = time.perf_counter() - start
    reference = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="reference"
    )
    assert torch.allclose(first, reference, rtol=1e-5, atol=1e-5)
    assert torch.allclose(second, reference, rtol=1e-5, atol=1e-5)
    assert first_elapsed >= 0.0 and warm_elapsed >= 0.0
    record_property("compile_first_call_seconds", first_elapsed)
    record_property("compile_warm_call_seconds", warm_elapsed)


def test_compile_vs_reference_baseline_artifact_records_measurements(
    baselines_dir: Path,
) -> None:
    """The tracked compile-vs-reference baseline records both devices, timings and errors."""
    path = baselines_dir / "compile_vs_reference.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["dataset"] == "Famotidine"
    assert data["example"] == "Famotidine"
    assert data["dtype"] == "float32"
    assert data["measurement"] == "compile_vs_reference_first_call_and_warm"
    assert data["compiled_callable"] == "_intensities_from_symmetry_expansion"
    assert data["git_dirty"] is False
    assert isinstance(data["git_sha"], str) and len(data["git_sha"]) == 40
    assert "break-even" in data["note"]
    assert "CUDA warm compile/reference ratio" in data["note"]
    assert int(data["n_samples"]) > 0
    assert int(data["n_reflections"]) > 0
    devices = data["devices"]
    assert {"cpu", "cuda"} <= set(devices)
    assert devices["cpu"]["tier"].startswith("CPU")
    assert devices["cuda"]["tier"].startswith("non-Triton CUDA")
    for name in ("cpu", "cuda"):
        entry = devices[name]
        assert entry["device"] == name
        assert (
            entry["break_even_calls"] is None or float(entry["break_even_calls"]) > 0.0
        )
        for phase in ("first_call", "warm"):
            timings = entry[phase]
            for key in ("fwd_ms", "bwd_ms", "fwd_bwd_ms"):
                assert isinstance(timings[key], (int, float))
                assert float(timings[key]) >= 0.0
            assert float(timings["rel_error_intensities"]) <= 2e-4
            assert float(timings["rel_error_grad_coords"]) <= 1e-5
            reference_timings = entry["reference"][phase]
            for key in ("fwd_ms", "bwd_ms", "fwd_bwd_ms"):
                assert isinstance(reference_timings[key], (int, float))
                assert float(reference_timings[key]) >= 0.0


def test_restraint_profile_baseline_artifact_records_provenance_thresholds_and_errors(
    baselines_dir: Path,
) -> None:
    """The tracked restraint profile records clean provenance, thresholds, workloads and errors."""
    path = baselines_dir / "restraint_profile.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["measurement"] == "restraint_pipeline_cost_breakdown"
    assert data["dataset"] == "Famotidine"
    assert data["dtype"] == "float32"
    assert isinstance(data["git_sha"], str) and len(data["git_sha"]) == 40
    assert data["git_dirty"] is False
    assert data["git_status"] == []
    thresholds = data["decision_thresholds"]["values"]
    assert thresholds["min_penalty_forward_backward_speedup"] >= 1.0
    assert thresholds["min_high_count_loop_saving_percent"] > 0.0
    assert {"high", "low"} <= set(data["workloads"])
    for arm in ("high", "low"):
        workload = data["workloads"][arm]
        assert set(workload["restraint_counts"]) == {"distance", "angle", "torsion"}
        assert workload["restraint_counts"]["distance"] > 0
        assert {"cpu", "cuda"} <= set(workload["devices"])
        cuda = workload["devices"]["cuda"]
        assert cuda["fused_penalty"] is not None
        accuracy = cuda["fused_vs_reference_accuracy"]
        for component in ("forward", "weighted_gradient"):
            errors = accuracy[component]
            for key in (
                "max_abs_error",
                "max_abs_reference",
                "mean_abs_reference",
                "error_over_max_abs_reference",
                "error_over_mean_abs_reference",
            ):
                assert isinstance(errors[key], (int, float))
        assert accuracy["forward"] != accuracy["weighted_gradient"]
    kernels = data["triton_kernels"]
    assert len(kernels["source_sha256"]) == 64
    for label in ("forward", "backward"):
        entry = kernels["kernels"][label]
        assert entry["name"]
        assert entry["jit_hash"]
        assert entry["compiled"]
        assert entry["compiled"][0]["arch"]
    decision = data["decision"]
    assert decision["fused_triton_restraint_kernel"] in {
        "adopted",
        "no-go",
        "not evaluated",
    }
    assert decision["thresholds"] == thresholds
    if decision["fused_triton_restraint_kernel"] == "adopted":
        assert all(decision["checks"].values())
        assert decision["failed_checks"] == []
    if decision["fused_triton_restraint_kernel"] == "no-go":
        assert decision["failed_checks"]


def test_restraint_profile_artifact_pins_kernel_source_and_identifiers(
    repo_root: Path,
    baselines_dir: Path,
) -> None:
    """The tracked restraint profile matches the shipped Triton source digest and kernel identifiers."""
    path = baselines_dir / "restraint_profile.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    source_path = (
        repo_root
        / "src"
        / "gallop"
        / "core"
        / "backends"
        / "restraints_triton_kernels.py"
    )
    kernels = data["triton_kernels"]
    assert kernels["module"] == "gallop.core.backends.restraints_triton_kernels"
    assert (
        kernels["source_sha256"] == hashlib.sha256(source_path.read_bytes()).hexdigest()
    )
    for label, kernel_name in (
        ("forward", "_restraint_forward_kernel"),
        ("backward", "_restraint_backward_kernel"),
    ):
        entry = kernels["kernels"][label]
        assert entry["name"] == kernel_name
        assert entry["entry_point"] == kernel_name
        assert entry["module"] == "gallop.core.backends.restraints_triton_kernels"
        assert isinstance(entry["jit_hash"], str) and entry["jit_hash"]
        assert entry["compiled"]
        for compiled in entry["compiled"]:
            assert compiled["name"] == kernel_name
            assert compiled["arch"]
            assert compiled["backend"]
            assert isinstance(compiled["hash"], str) and len(compiled["hash"]) == 64


@pytest.mark.triton
def test_fused_sample_major_output_consumed_by_restraints(data_dir: Path) -> None:
    """Fused sample-major coordinates feed a non-empty restraint input container with matching gradients."""
    structure, zm, _intt, _chit = _gpu_problem(data_dir, n_samples=8)
    names = list(structure.zmatrices[0].atom_names_no_H)
    structure.add_restraint(
        {
            "type": "distance",
            "atom1": names[0],
            "atom2": names[1],
            "value": 2.0,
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
            "atom1": names[0],
            "atom2": names[1],
            "atom3": names[2],
            "atom4": names[3],
            "value": 60.0,
            "weight": 0.1,
        }
    )
    coords = geometry.asymmetric_coords(_geometry_inputs(_clone_zm(zm)))
    assert coords.ndim == 3 and coords.shape[2] == 3
    inputs = chisqd_inputs.get_restraint_tensors(
        structure, torch.float32, coords.device
    )
    assert inputs.has_restraints
    assert inputs.active_types == frozenset(
        {
            restraints.RestraintType.DISTANCE,
            restraints.RestraintType.ANGLE,
            restraints.RestraintType.TORSION,
        }
    )
    fused_leaf = coords.detach().clone().requires_grad_(True)
    reference_leaf = coords.detach().clone().requires_grad_(True)
    fused_penalty = restraints.get_restraint_penalties(
        fused_leaf, inputs, coords_sample_major=True
    )
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf,
        inputs,
        coords_sample_major=True,
        backend="reference",
    )
    assert fused_penalty.shape == (8,)
    assert fused_penalty.abs().max().item() > 0.0
    gradient_output = _nonuniform_weights((8,), coords.device)
    fused_grad = torch.autograd.grad(
        (fused_penalty * gradient_output).sum(), fused_leaf
    )[0]
    reference_grad = torch.autograd.grad(
        (reference_penalty * gradient_output).sum(), reference_leaf
    )[0]
    assert _rel_max(fused_penalty, reference_penalty) <= 5e-5
    assert _rel_max(fused_grad, reference_grad) <= 5e-5

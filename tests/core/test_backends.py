"""Backend capability, routing, layout, compile-tier and cache-contract tests."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from gallop.core import chisqd, chisqd_inputs, geometry, intensities, restraints
from gallop.core.backends import selector as backends
from gallop.core.backends import state as backend_state
from gallop.core.backends.cache import backend_cache, clear_process_caches
from gallop.core.backends.state import BackendDomain
from gallop.core.crystal import Crystal
from gallop.io import cif as io_cif
from gallop.io.zmatrix import add_zmatrix


def _cpu_problem(
    data_dir: Path, n_samples: int = 6
) -> tuple[Crystal, dict[str, Any], dict[str, Any]]:
    """Build a small CPU Famotidine problem with Z-matrix and intensity tensor dictionaries."""
    structure = Crystal(name="Famotidine_backends", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    inputs = chisqd_inputs.build_chisqd_inputs(
        structure,
        n_samples=n_samples,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=False,
    )
    return structure, _geometry_from_inputs(inputs), _intensity_from_inputs(inputs)


_GPU_DATASETS = {
    "fam": ("Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
    "verap": (
        "Verapamil",
        "Verap.sdi",
        ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"],
    ),
}


def _gpu_problem(
    data_dir: Path,
    n_samples: int = 32,
    dataset: str = "fam",
) -> tuple[Crystal, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build a small CUDA problem for a repository-owned example with all tensor dictionaries."""
    name, sdi, zms = _GPU_DATASETS[dataset]
    structure = Crystal(name=f"{name}_backends", ignore_H_atoms=True)
    structure.add_data(str(data_dir / sdi), source="DASH")
    for zmat in zms:
        add_zmatrix(structure, str(data_dir / zmat), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    inputs = chisqd_inputs.build_chisqd_inputs(
        structure,
        n_samples=n_samples,
        device=torch.device("cuda"),
        dtype=torch.float32,
        verbose=False,
        requires_grad=True,
    )
    return (
        structure,
        _geometry_from_inputs(inputs),
        _intensity_from_inputs(inputs),
        _chisqd_from_inputs(inputs),
    )


def _geometry_from_inputs(
    inputs: chisqd_inputs.ChisqdInputs,
) -> dict[str, Any]:
    """Expose the explicit geometry keywords for a typed input container in tests."""
    return {
        "external": inputs.external,
        "internal": inputs.internal,
        "position": list(inputs.position),
        "rotation": list(inputs.rotation),
        "torsion": list(inputs.torsion),
        "initial_D2": list(inputs.initial_D2),
        "zmatrices_degrees_of_freedom": list(inputs.zmatrices_degrees_of_freedom),
        "bond_connection": list(inputs.bond_connection),
        "angle_connection": list(inputs.angle_connection),
        "torsion_connection": list(inputs.torsion_connection),
        "torsion_refinable_indices": list(inputs.torsion_refinable_indices),
        "lattice_inv_matrix": inputs.lattice_inv,
        "init_cart_coords": list(inputs.init_cart_coords),
    }


def _intensity_from_inputs(inputs: chisqd_inputs.ChisqdInputs) -> dict[str, Any]:
    """Expose the explicit intensity keywords for a typed input container in tests."""
    return {
        "hkl": inputs.hkl,
        "intensity_calc_prefix_fs": inputs.prefix_full,
        "affine_matrices": inputs.affine,
        "centrosymmetric": inputs.centrosymmetric,
    }


def _chisqd_from_inputs(inputs: chisqd_inputs.ChisqdInputs) -> dict[str, Any]:
    """Expose the explicit chi-squared keywords for a typed input container in tests."""
    return {
        "inverse_covariance_matrix": inputs.inv_cov,
        "observed_intensities": inputs.observed,
        "chisqd_scale_sum_1_1": inputs.chisqd_scale_sum_1_1,
    }


def _inputs_from_parts(
    zm: dict[str, Any], intt: dict[str, Any], chit: dict[str, Any]
) -> chisqd_inputs.ChisqdInputs:
    """Assemble a typed input container from test-local explicit keyword dictionaries."""
    return chisqd_inputs.ChisqdInputs(
        external=zm["external"],
        internal=zm["internal"],
        hkl=intt["hkl"],
        prefix_full=intt["intensity_calc_prefix_fs"],
        affine=intt["affine_matrices"],
        lattice_inv=zm["lattice_inv_matrix"],
        observed=chit["observed_intensities"],
        inv_cov=chit["inverse_covariance_matrix"],
        chisqd_scale_sum_1_1=chit["chisqd_scale_sum_1_1"],
        centrosymmetric=bool(intt["centrosymmetric"]),
        position=tuple(zm["position"]),
        rotation=tuple(zm["rotation"]),
        torsion=tuple(zm["torsion"]),
        initial_D2=tuple(zm["initial_D2"]),
        zmatrices_degrees_of_freedom=tuple(zm["zmatrices_degrees_of_freedom"]),
        bond_connection=tuple(zm["bond_connection"]),
        angle_connection=tuple(zm["angle_connection"]),
        torsion_connection=tuple(zm["torsion_connection"]),
        torsion_refinable_indices=tuple(zm["torsion_refinable_indices"]),
        init_cart_coords=tuple(zm["init_cart_coords"]),
        asymmetric_frac_coords=intt.get("asymmetric_frac_coords"),
    )


def _geometry_inputs(zm: dict[str, Any]) -> chisqd_inputs.ChisqdInputs:
    """Construct a minimal input container carrying geometry fields from a test dict."""
    return chisqd_inputs.ChisqdInputs(
        external=zm["external"],
        internal=zm["internal"],
        hkl=torch.zeros((3, 1)),
        prefix_full=torch.ones((1, 1)),
        affine=torch.eye(4).unsqueeze(0),
        lattice_inv=zm["lattice_inv_matrix"],
        observed=torch.zeros(1),
        inv_cov=torch.eye(1),
        chisqd_scale_sum_1_1=torch.zeros(1),
        centrosymmetric=True,
        position=tuple(zm["position"]),
        rotation=tuple(zm["rotation"]),
        torsion=tuple(zm["torsion"]),
        initial_D2=tuple(zm["initial_D2"]),
        zmatrices_degrees_of_freedom=tuple(zm["zmatrices_degrees_of_freedom"]),
        bond_connection=tuple(zm["bond_connection"]),
        angle_connection=tuple(zm["angle_connection"]),
        torsion_connection=tuple(zm["torsion_connection"]),
        torsion_refinable_indices=tuple(zm["torsion_refinable_indices"]),
        init_cart_coords=tuple(zm["init_cart_coords"]),
    )


def _intensity_inputs(intt: dict[str, Any]) -> chisqd_inputs.ChisqdInputs:
    """Construct a minimal input container carrying intensity fields from a test dict."""
    hkl = intt["hkl"]
    n_refl = int(hkl.shape[1])
    return chisqd_inputs.ChisqdInputs(
        external=torch.zeros((1, 1)),
        internal=torch.zeros((1, 1)),
        hkl=hkl,
        prefix_full=intt["intensity_calc_prefix_fs"],
        affine=intt["affine_matrices"],
        lattice_inv=torch.eye(3),
        observed=torch.zeros(n_refl),
        inv_cov=torch.eye(n_refl),
        chisqd_scale_sum_1_1=torch.zeros(n_refl),
        centrosymmetric=bool(intt["centrosymmetric"]),
        position=(),
        rotation=(),
        torsion=(),
        initial_D2=(),
        zmatrices_degrees_of_freedom=(),
        bond_connection=(),
        angle_connection=(),
        torsion_connection=(),
        torsion_refinable_indices=(),
        init_cart_coords=(),
    )


def _clone_zm(zm: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of the Z-matrix dictionary with fresh gradient leaves."""
    external = zm["external"].detach().clone().requires_grad_(True)
    internal = zm["internal"].detach().clone().requires_grad_(True)
    return dict(zm, external=external, internal=internal)


def _rel_max(new: torch.Tensor, ref: torch.Tensor) -> float:
    """Return max absolute error relative to the maximum reference magnitude."""
    return float(
        (new - ref).abs().max().item() / max(float(ref.abs().max().item()), 1e-30)
    )


def _nonuniform_weights(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Return a deterministic non-uniform upstream gradient with a zero and negative entries."""
    count = int(np.prod(shape))
    values = torch.linspace(-1.0, 1.0, steps=count, device=device)
    values[0] = 0.0
    return values.reshape(shape)


def _always_cuda(tensor: torch.Tensor) -> bool:
    """Pretend every tensor is on a CUDA device for pure predicate tests."""
    del tensor
    return True


def _never_cuda(tensor: torch.Tensor) -> bool:
    """Pretend no tensor is on a CUDA device for pure predicate tests."""
    del tensor
    return False


def _fake_triton_intensities(
    calls: list[str],
    sentinel: torch.Tensor | None = None,
) -> SimpleNamespace:
    """Build a fake fused intensity module that records calls and returns a sentinel."""
    result = torch.full((1,), 7.0) if sentinel is None else sentinel

    def calculate_intensities(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record the fused intensity call and return a distinct sentinel."""
        del args, kwargs
        calls.append("fused")
        return result

    class FakeUnsupported(Exception):
        """Stand-in exception raised by the fake fused module."""

    return SimpleNamespace(
        calculate_intensities=calculate_intensities,
        Unsupported=FakeUnsupported,
    )


def test_parse_backend_accepts_auto_and_known_names_and_rejects_unknown() -> None:
    """Backend parsing maps auto to automatic selection and rejects unknown names."""
    assert backends.parse_backend(None) is None
    assert backends.parse_backend("auto") is None
    assert backends.parse_backend("fused") is backends.Backend.FUSED
    assert backends.parse_backend("compile") is backends.Backend.COMPILE
    assert backends.parse_backend("reference") is backends.Backend.REFERENCE
    with pytest.raises(ValueError, match="unknown backend"):
        backends.parse_backend("mystery")


def test_backend_unavailable_error_is_a_value_error() -> None:
    """An explicit incapable backend error is catchable as ValueError."""
    assert issubclass(backends.BackendUnavailableError, ValueError)
    with pytest.raises(ValueError):
        raise backends.BackendUnavailableError("fused backend unavailable: CPU input")


def test_backend_resolution_order_and_explicit_errors() -> None:
    """Automatic resolution tries fused then compile then reference; explicit failures raise."""
    assert backends.resolve_chain_backend(None, None) is backends.Backend.FUSED
    assert (
        backends.resolve_chain_backend(None, "not CUDA") is backends.Backend.REFERENCE
    )
    assert (
        backends.resolve_chain_backend("reference", None) is backends.Backend.REFERENCE
    )
    with pytest.raises(backends.BackendUnavailableError, match="compile"):
        backends.resolve_chain_backend("compile", None)
    with pytest.raises(backends.BackendUnavailableError, match="not CUDA"):
        backends.resolve_chain_backend("fused", "not CUDA")
    assert (
        backends.resolve_intensity_backend(None, None, None) is backends.Backend.FUSED
    )
    assert (
        backends.resolve_intensity_backend(None, "not CUDA", None)
        is backends.Backend.REFERENCE
    )
    assert (
        backends.resolve_intensity_backend(None, "not CUDA", None, is_cuda=True)
        is backends.Backend.COMPILE
    )
    assert (
        backends.resolve_intensity_backend(
            None, "Triton kernels are not available", None, is_cuda=True
        )
        is backends.Backend.COMPILE
    )
    assert (
        backends.resolve_intensity_backend(
            None, "not CUDA", "compilation is disabled", is_cuda=True
        )
        is backends.Backend.REFERENCE
    )
    assert (
        backends.resolve_intensity_backend("compile", "not CUDA", None)
        is backends.Backend.COMPILE
    )
    with pytest.raises(backends.BackendUnavailableError, match="not CUDA"):
        backends.resolve_intensity_backend("fused", "not CUDA", None)
    with pytest.raises(
        backends.BackendUnavailableError, match="compilation is disabled"
    ):
        backends.resolve_intensity_backend("compile", None, "compilation is disabled")
    with pytest.raises(
        backends.BackendUnavailableError, match="compilation is disabled"
    ):
        backends.resolve_intensity_backend(
            "compile", None, None, compile_available=False
        )


def test_chain_capability_resolution_includes_triton_availability_and_disabled_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chain auto-selection requires Triton and an enabled fused path; explicit fused surfaces unavailability."""
    monkeypatch.setattr(backends, "triton_available", lambda: True)
    assert backends.resolve_chain_capability(None, None) is backends.Backend.FUSED
    assert (
        backends.resolve_chain_capability(None, "external tensor is not on CUDA")
        is backends.Backend.REFERENCE
    )
    assert (
        backends.resolve_chain_capability(None, None, fused_disabled=True)
        is backends.Backend.REFERENCE
    )
    assert (
        backends.resolve_chain_capability("fused", None, fused_disabled=True)
        is backends.Backend.FUSED
    )
    with pytest.raises(
        backends.BackendUnavailableError, match="external tensor is not on CUDA"
    ):
        backends.resolve_chain_capability(
            "fused", "external tensor is not on CUDA", fused_disabled=True
        )

    monkeypatch.setattr(backends, "triton_available", lambda: False)
    assert backends.resolve_chain_capability(None, None) is backends.Backend.REFERENCE
    with pytest.raises(
        backends.BackendUnavailableError, match="Triton kernels are not available"
    ):
        backends.resolve_chain_capability("fused", None)


def test_compile_capability_predicate_is_space_group_agnostic() -> None:
    """The compile tier accepts every space group when compilation is enabled."""
    assert backends.compile_capable()
    assert backends.compile_unavailable_reason() is None
    assert not backends.compile_capable(allow_compile=False)
    assert "disabled" in str(backends.compile_unavailable_reason(allow_compile=False))


def test_chain_capability_predicate_matrix(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chain capability predicate accepts valid CUDA float32 input and names each refusal."""
    _structure, zm, _intt = _cpu_problem(data_dir)
    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    assert backends.chain_capable(_geometry_inputs(zm))
    assert backends.chain_unavailable_reason(_geometry_inputs(zm)) is None

    monkeypatch.setattr(backends, "_is_cuda", _never_cuda)
    assert "CUDA" in str(backends.chain_unavailable_reason(_geometry_inputs(zm)))
    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)

    double_zm = dict(zm, external=zm["external"].double())
    assert "float32" in str(
        backends.chain_unavailable_reason(_geometry_inputs(double_zm))
    )

    mismatch_zm = dict(zm, internal=zm["internal"][:-1])
    assert "sample count" in str(
        backends.chain_unavailable_reason(_geometry_inputs(mismatch_zm))
    )

    widened = torch.cat(
        [zm["internal"], torch.zeros((zm["internal"].shape[0], 1))], dim=1
    )
    shadow_zm = dict(zm, internal=widened)
    assert "torsion shadowing" in str(
        backends.chain_unavailable_reason(_geometry_inputs(shadow_zm))
    )

    flexible = [
        i for i, dof in enumerate(zm["zmatrices_degrees_of_freedom"]) if dof > 7
    ]
    assert flexible
    first_fragment = flexible[0]
    refs = [r.clone() for r in zm["torsion_refinable_indices"]]
    refs[first_fragment][0] = 0
    first_three_zm = dict(zm, torsion_refinable_indices=refs)
    assert "first 3 atoms" in str(
        backends.chain_unavailable_reason(_geometry_inputs(first_three_zm))
    )

    nonuniform_d2s = [d.clone() for d in zm["initial_D2"]]
    nonuniform_d2s[first_fragment][-1] = nonuniform_d2s[first_fragment][-1] + 1.0
    nonuniform_zm = dict(zm, initial_D2=nonuniform_d2s)
    assert "sample-invariant" in str(
        backends.chain_unavailable_reason(_geometry_inputs(nonuniform_zm))
    )
    d2s = [d.clone() for d in zm["initial_D2"]]
    d2s[first_fragment] = d2s[first_fragment][:, :3, :]
    small_zm = dict(zm, initial_D2=d2s)
    assert "too small" in str(
        backends.chain_unavailable_reason(_geometry_inputs(small_zm))
    )
    internal_double = dict(zm, internal=zm["internal"].double())
    assert "internal dtype" in str(
        backends.chain_unavailable_reason(_geometry_inputs(internal_double))
    )


def test_intensity_capability_predicate_matrix(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The intensity capability predicate accepts CUDA float32 layouts and names each refusal."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    atom_major = coords.permute(1, 2, 0).contiguous()
    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    assert backends.intensities_capable(
        coords, intt["hkl"], intt["intensity_calc_prefix_fs"], intt["affine_matrices"]
    )
    assert backends.intensities_capable(
        atom_major,
        intt["hkl"],
        intt["intensity_calc_prefix_fs"],
        intt["affine_matrices"],
        coords_sample_major=False,
    )

    assert "prefix" in str(
        backends.intensities_unavailable_reason(
            coords, intt["hkl"], None, intt["affine_matrices"]
        )
    )
    assert "float32" in str(
        backends.intensities_unavailable_reason(
            coords.double(),
            intt["hkl"],
            intt["intensity_calc_prefix_fs"],
            intt["affine_matrices"],
        )
    )
    assert "(n_refl, n_cell)" in str(
        backends.intensities_unavailable_reason(
            coords,
            intt["hkl"],
            intt["intensity_calc_prefix_fs"].unsqueeze(0),
            intt["affine_matrices"],
        )
    )
    assert "n_samples, n_atoms, 3" in str(
        backends.intensities_unavailable_reason(
            coords[..., :2],
            intt["hkl"],
            intt["intensity_calc_prefix_fs"],
            intt["affine_matrices"],
        )
    )
    assert "does not match" in str(
        backends.intensities_unavailable_reason(
            coords,
            intt["hkl"],
            intt["intensity_calc_prefix_fs"][:, :-1],
            intt["affine_matrices"],
        )
    )
    assert "hkl must" in str(
        backends.intensities_unavailable_reason(
            coords,
            intt["hkl"][0],
            intt["intensity_calc_prefix_fs"],
            intt["affine_matrices"],
        )
    )
    assert "affine matrices must" in str(
        backends.intensities_unavailable_reason(
            coords,
            intt["hkl"],
            intt["intensity_calc_prefix_fs"],
            intt["affine_matrices"][:, :3, :3],
        )
    )
    monkeypatch.setattr(backends, "_is_cuda", _never_cuda)
    assert "CUDA" in str(
        backends.intensities_unavailable_reason(
            coords,
            intt["hkl"],
            intt["intensity_calc_prefix_fs"],
            intt["affine_matrices"],
        )
    )


def test_chain_dispatch_routes_auto_and_explicit_backends(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chain dispatch honours automatic selection, explicit overrides and compile refusal."""

    _structure, zm, _intt = _cpu_problem(data_dir)
    calls: list[str] = []
    fused_sentinel = torch.full((1,), 3.0)
    reference_sentinel = torch.full((1,), 4.0)

    def fake_fused(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record a fused call and return the fused sentinel."""
        del args, kwargs
        calls.append("fused")
        return fused_sentinel

    class FakeUnsupported(Exception):
        """Stand-in exception for the fake fused module."""

    def fake_reference(inputs: chisqd_inputs.ChisqdInputs) -> torch.Tensor:
        """Record a reference call and return the reference sentinel."""
        del inputs
        calls.append("reference")
        return reference_sentinel

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    monkeypatch.setattr(backends, "triton_available", lambda: True)
    fake_module = SimpleNamespace(
        get_asymmetric_coords=fake_fused, Unsupported=FakeUnsupported
    )
    monkeypatch.setattr(
        "gallop.core.backends.zmchain_triton", fake_module, raising=False
    )
    monkeypatch.setattr(geometry, "_get_asymmetric_coords_reference", fake_reference)

    assert geometry.asymmetric_coords(_geometry_inputs(zm)) is fused_sentinel
    assert calls[-1] == "fused"
    assert (
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="reference")
        is reference_sentinel
    )
    assert calls[-1] == "reference"
    assert (
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="fused")
        is fused_sentinel
    )
    assert calls[-1] == "fused"
    assert (
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="reference")
        is reference_sentinel
    )
    assert calls[-1] == "reference"
    with pytest.raises(backends.BackendUnavailableError, match="compile"):
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="compile")


def test_intensity_dispatch_routes_auto_and_explicit_backends(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Intensity dispatch honours fused/reference overrides and never calls fused for reference."""

    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    calls: list[str] = []
    fused_sentinel = torch.full((1,), 5.0)
    reference_sentinel = torch.full((1,), 6.0)

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record a reference-tier call and return the reference sentinel."""
        del args, kwargs
        calls.append("reference")
        return reference_sentinel

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    monkeypatch.setattr(
        "gallop.core.backends.intensities_triton",
        _fake_triton_intensities(calls, fused_sentinel),
        raising=False,
    )
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )

    assert (
        intensities.calculate_intensities(_intensity_inputs(intt), coords)
        is fused_sentinel
    )
    assert calls[-1] == "fused"
    assert (
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="reference"
        )
        is reference_sentinel
    )
    assert calls[-1] == "reference"
    assert (
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="fused"
        )
        is fused_sentinel
    )
    assert calls[-1] == "fused"
    assert (
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="reference"
        )
        is reference_sentinel
    )
    assert calls[-1] == "reference"
    with pytest.raises(
        backends.BackendUnavailableError, match="compilation is disabled"
    ):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="compile", allow_compile=False
        )


def test_auto_dispatch_falls_back_after_mid_run_fused_failure(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Automatic selection logs once and disables fused after a runtime kernel failure."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    reference_sentinel = torch.full((1,), 4.0)
    calls: list[str] = []

    class _FakeUnsupported(Exception):
        """Stand-in unsupported exception for the failing fused module."""

    def failing_fused(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Raise a runtime failure to exercise automatic fallback."""
        del args, kwargs
        calls.append("fused")
        raise RuntimeError("launch failure")

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Return a known reference-tier sentinel."""
        del args, kwargs
        calls.append("reference")
        return reference_sentinel

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    monkeypatch.setattr(backends, "triton_available", lambda: True)
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    backend_state.reset_fused_state(BackendDomain.INTENSITIES)
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    monkeypatch.setattr(
        "gallop.core.backends.zmchain_triton",
        SimpleNamespace(
            get_asymmetric_coords=failing_fused, Unsupported=_FakeUnsupported
        ),
        raising=False,
    )
    monkeypatch.setattr(
        "gallop.core.backends.intensities_triton",
        _fake_triton_intensities(calls, reference_sentinel),
        raising=False,
    )
    monkeypatch.setattr(geometry, "_get_asymmetric_coords_reference", fake_reference)
    caplog.set_level("WARNING", logger="gallop.core.geometry")
    assert geometry.asymmetric_coords(_geometry_inputs(zm)) is reference_sentinel
    assert geometry.fused_disabled() is True
    assert calls.count("fused") == 1
    assert any("failed" in record.getMessage() for record in caplog.records)
    assert geometry.asymmetric_coords(_geometry_inputs(zm)) is reference_sentinel
    assert calls.count("fused") == 1
    # Explicit fused still surfaces the runtime error.
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    with pytest.raises(RuntimeError, match="launch failure"):
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="fused")

    class _RuntimeTritonModule:
        """Fake fused intensity module whose entry point raises at runtime."""

        class Unsupported(Exception):
            """Stand-in unsupported exception."""

        @staticmethod
        def calculate_intensities(*args: Any, **kwargs: Any) -> torch.Tensor:
            """Raise a runtime kernel failure."""
            del args, kwargs
            calls.append("intensity_fused")
            raise RuntimeError("intensity launch failure")

    monkeypatch.setattr(
        "gallop.core.backends.intensities_triton",
        _RuntimeTritonModule,
        raising=False,
    )
    caplog.clear()
    caplog.set_level("WARNING", logger="gallop.core.intensities")
    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, allow_compile=False
    )
    assert out is reference_sentinel
    assert intensities.fused_disabled() is True
    assert calls.count("intensity_fused") == 1
    assert any("failed" in record.getMessage() for record in caplog.records)
    assert (
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, allow_compile=False
        )
        is reference_sentinel
    )
    assert calls.count("intensity_fused") == 1
    backend_state.reset_fused_state(BackendDomain.INTENSITIES)
    with pytest.raises(RuntimeError, match="intensity launch failure"):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="fused"
        )


def test_explicit_fused_errors_name_the_unmet_conditions(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit fused requests fail loudly with the capability reason instead of falling back."""
    _structure, zm, intt = _cpu_problem(data_dir)
    with pytest.raises(backends.BackendUnavailableError, match="not on CUDA"):
        geometry.asymmetric_coords(_geometry_inputs(zm), backend="fused")
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    with pytest.raises(backends.BackendUnavailableError, match="not on CUDA"):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, backend="fused"
        )
    with pytest.raises(backends.BackendUnavailableError, match="prefix"):
        intensities.calculate_intensities(
            _intensity_inputs({**intt, "intensity_calc_prefix_fs": None}),
            coords,
            backend="fused",
        )

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    with pytest.raises(backends.BackendUnavailableError, match="float32"):
        geometry.asymmetric_coords(
            _geometry_inputs({**zm, "external": zm["external"].double()}),
            backend="fused",
        )
    widened = torch.cat(
        [zm["internal"], torch.zeros((zm["internal"].shape[0], 1))], dim=1
    )
    with pytest.raises(backends.BackendUnavailableError, match="torsion shadowing"):
        geometry.asymmetric_coords(
            _geometry_inputs({**zm, "internal": widened}), backend="fused"
        )


def test_compile_tier_trace_failure_disables_compile_and_falls_back(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failing first compile trace disables compilation for the process and uses the eager path."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compile_calls: list[str] = []
    eager_calls: list[str] = []

    def failing_compiled(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Raise during trace to exercise the compile fallback path."""
        del args, kwargs
        compile_calls.append("call")
        raise RuntimeError("trace failure")

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Return a fake compiled callable without invoking Inductor."""
        del fn, mode, dynamic
        compile_calls.append("compile")
        return failing_compiled

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record an eager reference call and return a sentinel."""
        del args, kwargs
        eager_calls.append("eager")
        return torch.full((1,), 9.0)

    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    backend_state.reset_compilation_state()
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    caplog.set_level("WARNING", logger="gallop.core.intensities")

    first = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(first, torch.full((1,), 9.0))
    assert intensities.compilation_disabled() is True
    trace_state = backend_state.compiled_intensities_state()
    assert trace_state.callable is None
    assert trace_state.mode is None
    assert compile_calls == ["compile", "call"]
    assert eager_calls == ["eager"]
    second = intensities.calculate_intensities(_intensity_inputs(intt), coords)
    assert torch.equal(second, torch.full((1,), 9.0))
    assert compile_calls == ["compile", "call"]
    assert eager_calls == ["eager", "eager"]
    assert any("failed to trace" in record.getMessage() for record in caplog.records)


def test_compile_tier_construction_failure_disables_compile_and_falls_back(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A torch.compile construction failure disables compilation and uses the eager reference."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compile_calls: list[str] = []
    eager_calls: list[str] = []
    eager_sentinel = torch.full((1,), 21.0)

    def failing_compile(
        fn: Any, *, mode: str = "default", dynamic: bool = False
    ) -> Any:
        """Raise while constructing the compiled callable."""
        del fn, mode, dynamic
        compile_calls.append("compile")
        raise RuntimeError("construction failure")

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record an eager reference call and return a sentinel."""
        del args, kwargs
        eager_calls.append("eager")
        return eager_sentinel

    monkeypatch.setattr(intensities.torch, "compile", failing_compile)
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    backend_state.reset_compilation_state()
    caplog.set_level("WARNING", logger="gallop.core.intensities")

    first = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(first, eager_sentinel)
    assert intensities.compilation_disabled() is True
    assert compile_calls == ["compile"]
    assert eager_calls == ["eager"]
    second = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="auto"
    )
    assert torch.equal(second, eager_sentinel)
    assert compile_calls == ["compile"]
    assert eager_calls == ["eager", "eager"]
    assert any(
        "failed to construct" in record.getMessage() for record in caplog.records
    )


def test_compile_tier_compiles_generic_expansion_for_every_space_group(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compile tier compiles the branch-free generic expansion with the requested mode."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compile_calls: list[tuple[str, str, bool]] = []
    default_sentinel = torch.full((1,), 7.0)
    overhead_sentinel = torch.full((1,), 17.0)

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Record the compiled function and return a mode-specific sentinel."""
        compile_calls.append((fn.__name__, mode, dynamic))
        sentinel = default_sentinel if mode == "default" else overhead_sentinel
        return lambda *args, **kwargs: sentinel

    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    backend_state.reset_compilation_state()
    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(out, default_sentinel)
    assert compile_calls == [("_intensities_from_symmetry_expansion", "default", False)]

    out = intensities.calculate_intensities(
        _intensity_inputs(intt),
        coords,
        backend="compile",
        compile_mode="reduce-overhead",
    )
    assert torch.equal(out, overhead_sentinel)
    assert compile_calls == [
        ("_intensities_from_symmetry_expansion", "default", False),
        ("_intensities_from_symmetry_expansion", "reduce-overhead", False),
    ]
    with pytest.raises(ValueError, match="unsupported compile_mode"):
        intensities.calculate_intensities(
            _intensity_inputs(intt), coords, compile_mode="fast"
        )


def test_compile_tier_warm_call_failure_disables_compile_and_falls_back(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A compiled failure after warm-up disables compilation and falls back to eager."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compiled_calls: list[str] = []
    eager_calls: list[str] = []
    compiled_sentinel = torch.full((1,), 13.0)
    eager_sentinel = torch.full((1,), 14.0)

    def flaky_compiled(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Succeed on the first call and raise on later warm calls."""
        del args, kwargs
        compiled_calls.append("call")
        if len(compiled_calls) == 1:
            return compiled_sentinel
        raise RuntimeError("runtime failure")

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Return the flaky compiled callable without invoking Inductor."""
        del fn, mode, dynamic
        return flaky_compiled

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record an eager reference call and return a sentinel."""
        del args, kwargs
        eager_calls.append("eager")
        return eager_sentinel

    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    backend_state.reset_compilation_state()
    caplog.set_level("WARNING", logger="gallop.core.intensities")

    first = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(first, compiled_sentinel)
    assert backend_state.compiled_intensities_state().warmed is True
    second = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(second, eager_sentinel)
    assert intensities.compilation_disabled() is True
    assert compiled_calls == ["call", "call"]
    assert eager_calls == ["eager"]
    assert any("failed to run" in record.getMessage() for record in caplog.records)


def test_cpu_auto_selection_skips_compile_and_uses_reference(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic CPU selection resolves to the reference tier without calling torch.compile."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compile_calls: list[str] = []
    reference_calls: list[str] = []
    reference_sentinel = torch.full((1,), 11.0)

    def unexpected_compile(
        fn: Any, *, mode: str = "default", dynamic: bool = False
    ) -> Any:
        """Record and fail if automatic CPU selection attempts to compile."""
        del fn, mode, dynamic
        compile_calls.append("compile")
        raise AssertionError("CPU automatic selection must not compile")

    def fake_reference(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Record a reference-tier call and return a sentinel."""
        del args, kwargs
        reference_calls.append("reference")
        return reference_sentinel

    monkeypatch.setattr(intensities.torch, "compile", unexpected_compile)
    monkeypatch.setattr(
        intensities, "_intensities_from_symmetry_expansion", fake_reference
    )
    backend_state.reset_compilation_state()
    backend_state.reset_fused_state(BackendDomain.INTENSITIES)

    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="auto", allow_compile=True
    )
    assert torch.equal(out, reference_sentinel)
    default_out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, allow_compile=True
    )
    assert torch.equal(default_out, reference_sentinel)
    assert compile_calls == []
    assert reference_calls == ["reference", "reference"]


def test_cuda_auto_selection_compiles_generic_expansion_when_fused_unavailable(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic CUDA selection falls through to the compiled generic expansion."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    compile_calls: list[tuple[str, str, bool]] = []
    compiled_sentinel = torch.full((1,), 12.0)

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Record the compiled generic expansion without running Inductor."""
        compile_calls.append((fn.__name__, mode, dynamic))
        return lambda *args, **kwargs: compiled_sentinel

    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    backend_state.mark_fused_disabled(BackendDomain.INTENSITIES)
    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    backend_state.reset_compilation_state()

    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="auto", allow_compile=True
    )
    assert torch.equal(out, compiled_sentinel)
    assert compile_calls == [("_intensities_from_symmetry_expansion", "default", False)]


def test_compile_selection_logs_once_without_stdout(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Successful compile-tier selection logs one INFO record per process and emits no stdout."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()

    def fake_compiled(*args: Any, **kwargs: Any) -> torch.Tensor:
        """Return a compiled-tier sentinel."""
        del args, kwargs
        return torch.full((1,), 8.0)

    def fake_compile(fn: Any, *, mode: str = "default", dynamic: bool = False) -> Any:
        """Return the fake compiled callable without running Inductor."""
        del fn, mode, dynamic
        return fake_compiled

    monkeypatch.setattr(intensities.torch, "compile", fake_compile)
    backend_state.reset_compilation_state()
    caplog.set_level("INFO", logger="gallop.core.intensities")

    first = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    second = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="compile"
    )
    assert torch.equal(first, torch.full((1,), 8.0))
    assert torch.equal(second, torch.full((1,), 8.0))
    messages = [
        record.getMessage()
        for record in caplog.records
        if "using torch.compile" in record.getMessage()
    ]
    assert len(messages) == 1
    assert capsys.readouterr().out == ""


def test_reference_dispatch_emits_no_stdout(
    data_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reference-tier coordinate and intensity dispatch do not write announcements to stdout."""
    _structure, zm, intt = _cpu_problem(data_dir)
    capsys.readouterr()
    coords = geometry.asymmetric_coords(_geometry_inputs(zm), backend="reference")
    out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="reference"
    )
    assert out.shape[0] == coords.shape[0]
    assert capsys.readouterr().out == ""


def test_coordinate_layout_conversion_is_exact_and_shapes_survive_n1(
    data_dir: Path,
) -> None:
    """Sample-major and atom-major conversion is an exact permutation, including at one sample."""
    _structure, zm, intt = _cpu_problem(data_dir, n_samples=5)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    atom_major = coords.permute(1, 2, 0).contiguous()
    assert atom_major.shape == (coords.shape[1], 3, coords.shape[0])
    assert torch.equal(atom_major.permute(2, 0, 1).contiguous(), coords)

    sample_out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="reference"
    )
    atom_out = intensities.calculate_intensities(
        _intensity_inputs(intt),
        atom_major,
        backend="reference",
        coords_sample_major=False,
    )
    assert torch.equal(sample_out, atom_out)

    coords_one = coords[:1]
    atom_one = coords_one.permute(1, 2, 0).contiguous()
    out_one = intensities.calculate_intensities(
        _intensity_inputs(intt),
        atom_one,
        backend="reference",
        coords_sample_major=False,
    )
    assert coords_one.shape == (1, coords.shape[1], 3)
    assert atom_one.shape == (coords.shape[1], 3, 1)
    assert out_one.shape == (1, sample_out.shape[1])


def test_noncontiguous_hkl_matches_contiguous_reference_output(
    data_dir: Path,
) -> None:
    """Transposed-stride hkl through the reference tier gives identical intensities."""
    _structure, zm, intt = _cpu_problem(data_dir)
    coords = geometry.asymmetric_coords(
        _geometry_inputs(zm), backend="reference"
    ).detach()
    hkl = intt["hkl"]
    hkl_noncontig = hkl.t().contiguous().t()
    assert not hkl_noncontig.is_contiguous()
    contiguous_out = intensities.calculate_intensities(
        _intensity_inputs(intt), coords, backend="reference"
    )
    noncontig_out = intensities.calculate_intensities(
        _intensity_inputs({**intt, "hkl": hkl_noncontig}), coords, backend="reference"
    )
    assert torch.equal(contiguous_out, noncontig_out)


def test_coset_halving_handles_fractional_translations_modulo_lattice() -> None:
    """Centric halving recognises inversion cosets when translations differ by lattice vectors."""
    pytest.importorskip("triton")
    from gallop.core.backends import intensities_triton as ti
    from gallop.core.space_group import resolve_space_group

    for it_number, setting in ((14, "b1"), (48, "1")):
        space_group = resolve_space_group(it_number=it_number, setting=setting)
        affine = torch.tensor(space_group.affine_matrices, dtype=torch.float64)
        _tinv, reps = ti._coset_halving(affine)
        assert len(reps) == len(space_group.symmetry_ops) // 2


def test_static_intensity_cache_reuses_coset_analysis_and_keys_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated static-tensor lookups recompute coset analysis once and dtype is part of the key."""
    pytest.importorskip("triton")
    from gallop.core.backends import intensities_triton as ti

    affine = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    hkl = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    prefix = torch.ones((2, 2), dtype=torch.float32)
    original = ti._coset_halving
    calls: list[str] = []

    def counted(affine_in: torch.Tensor) -> tuple[Any, ...]:
        """Count coset-halving calls and delegate to the original implementation."""
        calls.append("coset")
        return original(affine_in)

    clear_process_caches()
    monkeypatch.setattr(ti, "_coset_halving", counted)
    first = ti._static_tensors(affine, hkl, prefix, True)
    for _ in range(199):
        again = ti._static_tensors(affine, hkl, prefix, True)
        assert again is first
    assert len(calls) == 1
    cache_key = ti._static_cache_key(affine, hkl, prefix, True)
    keepalive = backend_cache("static")[cache_key][-1]
    assert keepalive[0] is affine
    assert keepalive[1] is hkl
    assert keepalive[2] is prefix

    key32 = ti._static_cache_key(affine, hkl, prefix, True)
    key64 = ti._static_cache_key(affine.double(), hkl, prefix.double(), True)
    assert str(torch.float32) in key32
    assert str(torch.float64) in key64
    assert key32 != key64
    assert str(affine.device) in key32
    assert str(affine.double().device) in key64
    hkl_strided = torch.as_strided(hkl, hkl.shape, (1, 3))
    assert ti._static_cache_key(affine, hkl_strided, prefix, True) != key32


def test_cart_cache_key_includes_strides() -> None:
    """The shared-cartesian cache key distinguishes equal-shape views with different strides."""
    pytest.importorskip("triton")
    from gallop.core.backends import zmchain_triton as zt

    storage = torch.zeros((32,), dtype=torch.float32)
    contiguous = torch.as_strided(storage, (2, 3, 3), (9, 3, 1))
    strided = torch.as_strided(storage, (2, 3, 3), (1, 3, 9))
    assert contiguous.data_ptr() == strided.data_ptr()
    assert zt._cart_cache_key(contiguous) != zt._cart_cache_key(strided)
    assert zt._cart_cache_key(contiguous)[2] == contiguous.stride()


def test_fragment_cache_key_includes_shape_dtype_and_device() -> None:
    """The fragment topology key combines object identity with shape, dtype and device."""
    pytest.importorskip("triton")
    from gallop.core.backends import zmchain_triton as zt

    base = torch.zeros((4, 3), dtype=torch.float32)
    changed_shape = torch.zeros((5, 3), dtype=torch.float32)
    changed_dtype = torch.zeros((4, 3), dtype=torch.float64)
    changed_device = torch.empty((4, 3), dtype=torch.float32, device="meta")
    base_key = zt._tensor_cache_key(base)
    assert base_key == (id(base), (4, 3), str(torch.float32), str(base.device))
    assert zt._tensor_cache_key(changed_shape)[1] == (5, 3)
    assert zt._tensor_cache_key(changed_dtype)[2] == str(torch.float64)
    assert zt._tensor_cache_key(changed_device)[3] == str(changed_device.device)
    assert (
        len(
            {
                base_key,
                zt._tensor_cache_key(changed_shape),
                zt._tensor_cache_key(changed_dtype),
                zt._tensor_cache_key(changed_device),
            }
        )
        == 4
    )
    assert zt._fragment_cache_key((base, changed_shape)) == (
        base_key,
        zt._tensor_cache_key(changed_shape),
    )


def test_backend_selection_has_no_ambient_environment_access() -> None:
    """Backend dispatch and kernel modules receive configuration explicitly."""
    backends_dir = Path(backends.__file__).parent
    core_dir = backends_dir.parent
    for path in (
        core_dir / "geometry.py",
        core_dir / "intensities.py",
        backends_dir / "zmchain_triton.py",
        backends_dir / "zmchain_triton_kernels.py",
        backends_dir / "intensities_triton.py",
        backends_dir / "intensities_triton_kernels.py",
        backends_dir / "restraints_triton.py",
        backends_dir / "restraints_triton_kernels.py",
    ):
        assert "os.environ" not in path.read_text()
    from gallop.core.backends import zmchain_triton

    assert zmchain_triton.DEFAULT_BLOCK_S == 128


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

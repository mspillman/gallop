"""Backend selector, capability predicate and explicit-tier tests."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from gallop.core import geometry
from gallop.core.backends import selector as backends
from tests.core.backend_fixtures import (
    _always_cuda,
    _cpu_problem,
    _geometry_inputs,
    _never_cuda,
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
    interior_d2s = [d.clone() for d in zm["initial_D2"]]
    interior_d2s[first_fragment][1] = interior_d2s[first_fragment][1] + 1.0
    interior_zm = dict(zm, initial_D2=interior_d2s)
    assert "sample-invariant" in str(
        backends.chain_unavailable_reason(_geometry_inputs(interior_zm))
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


def test_chain_capability_validates_every_rigid_cartesian_row(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rigid Cartesian inputs must be present, sample-invariant and CUDA float32."""
    _structure, zm, _intt = _cpu_problem(data_dir)
    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    n_samples = int(zm["external"].shape[0])
    base_cart = torch.zeros((n_samples, 4, 3), dtype=torch.float32)
    rigid_inputs = dataclasses.replace(
        _geometry_inputs(zm),
        external=torch.zeros((n_samples, 7), dtype=torch.float32),
        internal=torch.zeros((n_samples, 0), dtype=torch.float32),
        position=(torch.tensor([0, 1, 2]),),
        rotation=(torch.tensor([3, 4, 5, 6]),),
        torsion=(torch.empty(0, dtype=torch.long),),
        initial_D2=(torch.zeros((n_samples, 4, 3), dtype=torch.float32),),
        zmatrices_degrees_of_freedom=(7,),
        torsion_refinable_indices=(torch.empty(0, dtype=torch.long),),
        init_cart_coords=(base_cart.clone(),),
    )
    assert backends.chain_unavailable_reason(rigid_inputs) is None
    interior_cart = base_cart.clone()
    interior_cart[1] = interior_cart[1] + 1.0
    assert "sample-invariant" in str(
        backends.chain_unavailable_reason(
            dataclasses.replace(rigid_inputs, init_cart_coords=(interior_cart,))
        )
    )
    assert "missing Cartesian" in str(
        backends.chain_unavailable_reason(
            dataclasses.replace(rigid_inputs, init_cart_coords=(None,))
        )
    )
    assert "require gradients" in str(
        backends.chain_unavailable_reason(
            dataclasses.replace(
                rigid_inputs,
                init_cart_coords=(base_cart.clone().requires_grad_(True),),
            )
        )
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


def test_capability_cache_key_distinguishes_internal_dtype_and_device(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached capability results are invalidated when internal dtype or device changes."""
    _structure, zm, _intt = _cpu_problem(data_dir)
    monkeypatch.setattr(backends, "_is_cuda", _always_cuda)
    inputs = _geometry_inputs(zm)
    assert backends.chain_unavailable_reason(inputs) is None
    replaced = dataclasses.replace(inputs, internal=inputs.internal.double())
    reason = backends.chain_unavailable_reason(replaced)
    assert reason is not None and "internal dtype" in reason

"""Shared fixtures and helpers for the backend contract test modules."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from gallop.core import chisqd_inputs
from gallop.core.crystal import Crystal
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

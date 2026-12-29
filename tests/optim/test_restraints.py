"""Restraint objective-weighting and end-to-end optimiser tests on CPU and CUDA."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from gallop.core import chisqd as chisqd_core
from gallop.core import chisqd_inputs, geometry, intensities, restraints
from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix
from gallop.optim import local, seed_everything
from gallop.optim.settings import Settings
from gallop.result import RunResult


def _famotidine_with_restraints(data_dir: Path) -> Crystal:
    """Build packaged Famotidine with one restraint of each geometric family."""
    structure = Crystal(name="Famotidine_restraint_test", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    structure.add_restraint(
        {"type": "distance", "atom1": "S2", "atom2": "C3", "value": 2.0, "weight": 0.5}
    )
    structure.add_restraint(
        {
            "type": "angle",
            "atom1": "S2",
            "atom2": "C3",
            "atom3": "C4",
            "atom4": "C2",
            "value": 109.5,
            "weight": 0.25,
        }
    )
    structure.add_restraint(
        {
            "type": "torsion",
            "atom1": "S2",
            "atom2": "C3",
            "atom3": "C4",
            "atom4": "C2",
            "value": 180.0,
            "weight": 0.1,
        }
    )
    return structure


def _fixed_dofs(
    structure: Crystal, n_samples: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic external and internal degrees of freedom."""
    seed_everything(1234)
    rng = np.random.default_rng(5)
    external = rng.random(
        (n_samples, structure.total_external_degrees_of_freedom)
    ).astype(np.float32)
    n_pos = structure.total_position_degrees_of_freedom
    external[:, n_pos:] = rng.uniform(
        -1.0, 1.0, (n_samples, structure.total_rotation_degrees_of_freedom)
    ).astype(np.float32)
    internal = rng.uniform(
        -np.pi, np.pi, (n_samples, structure.total_internal_degrees_of_freedom)
    ).astype(np.float32)
    return external, internal


def _reference_settings() -> Settings:
    """Return explicit CPU reference settings for local-minimiser tests."""
    return Settings(backend="reference")


def _max_relative_error(new: torch.Tensor, reference: torch.Tensor) -> float:
    """Return max absolute error divided by the maximum reference magnitude."""
    scale = max(float(reference.abs().max().item()), 1e-30)
    return float((new - reference).abs().max().item() / scale)


def _run_minimise(
    structure: Crystal,
    external: np.ndarray,
    internal: np.ndarray,
    weight_type: str,
    *,
    settings: Settings,
    n_iterations: int = 1,
    loss: str | Callable[..., torch.Tensor] | None = None,
) -> RunResult:
    """Run a short local-minimisation with saved losses and gradients."""
    return local.minimise(
        structure,
        external=external,
        internal=internal,
        n_samples=int(external.shape[0]),
        n_reflections=12,
        n_iterations=n_iterations,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        loss=loss,
        save_CIF=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.02,
        use_restraints=True,
        restraint_weight_type=weight_type,
        save_grad=True,
        save_loss=True,
        settings=settings,
    )


@pytest.mark.parametrize("weight_type", ["constant", "chisqd", "min_chisqd"])
def test_get_loss_weighting_equivalence_and_gradients(weight_type: str) -> None:
    """Loss composition matches manual weighting and detaches the chi-squared scale."""
    chisqd_values = torch.tensor([2.0, 5.0, 9.0], requires_grad=True)
    penalty_values = torch.tensor([0.3, 0.7, 1.1], requires_grad=True)
    if weight_type == "constant":
        scale = torch.ones_like(chisqd_values)
    elif weight_type == "chisqd":
        scale = chisqd_values.detach().clone()
    else:
        scale = torch.full_like(chisqd_values, float(chisqd_values.detach().min()))
    expected_weighted = scale * penalty_values
    for loss in ("sum", "sse", "xlogx"):
        chisqd_leaf = chisqd_values.detach().clone().requires_grad_(True)
        penalty_leaf = penalty_values.detach().clone().requires_grad_(True)
        result = local.get_loss(chisqd_leaf, penalty_leaf, loss, weight_type)
        if loss == "sum":
            expected = (chisqd_leaf + expected_weighted).sum()
        elif loss == "sse":
            expected = ((chisqd_leaf + expected_weighted) ** 2).sum()
        else:
            expected = (torch.log(chisqd_leaf) * chisqd_leaf + expected_weighted).sum()
        assert torch.allclose(result, expected, atol=1e-6)
        result.backward()
        assert chisqd_leaf.grad is not None and penalty_leaf.grad is not None
        if loss == "sse":
            expected_penalty_grad = (
                2.0 * (chisqd_leaf.detach() + expected_weighted.detach()) * scale
            )
        else:
            expected_penalty_grad = scale
        assert torch.allclose(penalty_leaf.grad, expected_penalty_grad, atol=1e-6), (
            f"penalty gradient mismatch for {weight_type}/{loss}"
        )
        expected_chisqd_grad = torch.autograd.grad(
            expected, chisqd_leaf, retain_graph=True
        )[0]
        assert torch.allclose(chisqd_leaf.grad, expected_chisqd_grad, atol=1e-6)


@pytest.mark.parametrize("weight_type", ["constant", "chisqd", "min_chisqd"])
def test_minimise_single_iteration_objective_and_gradients_match_manual(
    data_dir: Path, weight_type: str
) -> None:
    """One local.minimise iteration reproduces the manual reference objective and gradients."""
    structure = _famotidine_with_restraints(data_dir)
    external, internal = _fixed_dofs(structure)
    settings = _reference_settings()
    result = _run_minimise(
        structure, external, internal, weight_type, settings=settings
    )
    assert result.losses is not None
    assert result.gradients is not None
    tensors = chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        n_samples=int(external.shape[0]),
        device=torch.device("cpu"),
        dtype=torch.float32,
        n_reflections=12,
        verbose=False,
        include_dw_factors=True,
        requires_grad=True,
    )
    asymmetric = geometry.asymmetric_coords(tensors, backend="reference")
    calculated = intensities.calculate_intensities(
        tensors, asymmetric, backend="reference"
    )
    manual_chisqd = chisqd_core.calc_int_chisqd(
        calculated,
        inverse_covariance_matrix=tensors.inv_cov,
        observed_intensities=tensors.observed,
        chisqd_scale_sum_1_1=tensors.chisqd_scale_sum_1_1,
    )
    inputs = chisqd_inputs.get_restraint_tensors(
        structure, torch.float32, torch.device("cpu")
    )
    penalty = restraints.get_restraint_penalties(
        asymmetric, inputs, backend="reference"
    )
    manual_loss = local.get_loss(manual_chisqd, penalty, "sum", weight_type)
    manual_loss.backward()
    assert np.allclose(result.chisqd, manual_chisqd.detach().numpy(), atol=1e-5)
    assert np.allclose(
        result.losses, manual_loss.detach().numpy().reshape(1), atol=1e-5
    )
    assert tensors.external is not None and tensors.internal is not None
    assert tensors.external.grad is not None and tensors.internal.grad is not None
    saved_external = np.asarray(result.gradients[0][0])
    saved_internal = np.asarray(result.gradients[0][1])
    assert np.allclose(saved_external, tensors.external.grad.numpy(), atol=1e-5)
    assert np.allclose(saved_internal, tensors.internal.grad.numpy(), atol=1e-5)


def test_restraint_inputs_built_once_per_run(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The optimiser builds the static restraint input container once before the iteration loop."""
    structure = _famotidine_with_restraints(data_dir)
    external, internal = _fixed_dofs(structure)
    original = chisqd_inputs.get_restraint_tensors
    calls = {"count": 0}

    def counting_builder(
        crystal: Crystal, dtype: torch.dtype, device: torch.device | str
    ) -> restraints.RestraintInputs:
        """Count calls to the restraint input container builder and delegate."""
        calls["count"] += 1
        return original(crystal, dtype, device)

    monkeypatch.setattr(chisqd_inputs, "get_restraint_tensors", counting_builder)
    _run_minimise(
        structure,
        external,
        internal,
        "constant",
        settings=_reference_settings(),
        n_iterations=3,
    )
    assert calls["count"] == 1


def test_empty_restraint_fast_path_in_minimise(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit restraint request on a crystal without restraints skips penalty maths."""
    structure = Crystal(name="Famotidine_no_restraints", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    external, internal = _fixed_dofs(structure)

    def fail_reference(*args: object, **kwargs: object) -> torch.Tensor:
        """Fail if the reference penalty is entered for an empty restraint input container."""
        del args, kwargs
        raise AssertionError("empty restraint input container should use the fast path")

    monkeypatch.setattr(restraints, "_reference_restraint_penalties", fail_reference)
    result = _run_minimise(
        structure, external, internal, "constant", settings=_reference_settings()
    )
    assert np.isfinite(result.chisqd).all()
    assert result.gradients is not None and len(result.gradients) == 1


def test_minimise_callable_loss_receives_weighted_penalty(data_dir: Path) -> None:
    """An end-to-end callable loss receives the weighted restraint penalty."""
    structure = _famotidine_with_restraints(data_dir)
    external, internal = _fixed_dofs(structure)
    observed: dict[str, torch.Tensor] = {}

    def callable_loss(
        chisqd_values: torch.Tensor, weighted_penalty: torch.Tensor
    ) -> torch.Tensor:
        """Record the callable arguments and return their sum."""
        observed["chisqd"] = chisqd_values.detach().clone()
        observed["penalty"] = weighted_penalty.detach().clone()
        return (chisqd_values + weighted_penalty).sum()

    result = _run_minimise(
        structure,
        external,
        internal,
        "min_chisqd",
        settings=_reference_settings(),
        loss=callable_loss,
    )
    assert set(observed) == {"chisqd", "penalty"}
    tensors = chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        n_samples=int(external.shape[0]),
        device=torch.device("cpu"),
        dtype=torch.float32,
        n_reflections=12,
        verbose=False,
        include_dw_factors=True,
        requires_grad=False,
    )
    asymmetric = geometry.asymmetric_coords(tensors, backend="reference")
    inputs = chisqd_inputs.get_restraint_tensors(
        structure, torch.float32, torch.device("cpu")
    )
    raw_penalty = restraints.get_restraint_penalties(
        asymmetric, inputs, backend="reference"
    )
    scale = observed["chisqd"].min()
    assert not torch.allclose(observed["penalty"], raw_penalty, atol=1e-4)
    assert torch.allclose(observed["penalty"], scale * raw_penalty, atol=1e-5)
    expected_loss = (observed["chisqd"] + observed["penalty"]).sum()
    assert result.losses is not None
    assert np.allclose(result.losses, expected_loss.reshape(1).numpy(), atol=1e-5)


@pytest.mark.triton
@pytest.mark.parametrize("weight_type", ["constant", "chisqd", "min_chisqd"])
def test_minimise_end_to_end_fused_and_reference_restraints_match(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, weight_type: str
) -> None:
    """Fused and reference restraint backends give equivalent objectives and gradients in a run."""
    structure = _famotidine_with_restraints(data_dir)
    external, internal = _fixed_dofs(structure, n_samples=16)
    settings = Settings(backend="fused")
    original_penalty = restraints.get_restraint_penalties

    def forced_reference(
        coords: torch.Tensor, inputs: restraints.RestraintInputs, **kwargs: object
    ) -> torch.Tensor:
        """Force the restraint reference backend while keeping other stages fused."""
        kwargs["backend"] = "reference"
        return original_penalty(coords, inputs, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(restraints, "get_restraint_penalties", forced_reference)
    reference_result = local.minimise(
        structure,
        external=external,
        internal=internal,
        n_samples=int(external.shape[0]),
        n_reflections=12,
        n_iterations=2,
        n_cooldown=1,
        device=torch.device("cuda"),
        dtype=torch.float32,
        save_CIF=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.02,
        use_restraints=True,
        restraint_weight_type=weight_type,
        save_grad=True,
        save_loss=True,
        settings=settings,
    )

    def forced_fused(
        coords: torch.Tensor, inputs: restraints.RestraintInputs, **kwargs: object
    ) -> torch.Tensor:
        """Force the fused restraint backend while keeping other stages fused."""
        kwargs["backend"] = "fused"
        return original_penalty(coords, inputs, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(restraints, "get_restraint_penalties", forced_fused)
    fused_result = local.minimise(
        structure,
        external=external,
        internal=internal,
        n_samples=int(external.shape[0]),
        n_reflections=12,
        n_iterations=2,
        n_cooldown=1,
        device=torch.device("cuda"),
        dtype=torch.float32,
        save_CIF=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.02,
        use_restraints=True,
        restraint_weight_type=weight_type,
        save_grad=True,
        save_loss=True,
        settings=settings,
    )
    assert np.allclose(
        fused_result.chisqd, reference_result.chisqd, atol=1e-4, rtol=1e-5
    )
    assert fused_result.losses is not None and reference_result.losses is not None
    assert np.allclose(
        fused_result.losses, reference_result.losses, atol=1e-4, rtol=1e-5
    )
    assert fused_result.gradients is not None and reference_result.gradients is not None
    saved_fused = fused_result.gradients[-1]
    saved_reference = reference_result.gradients[-1]
    for fused_array, reference_array in zip(saved_fused, saved_reference):
        scale = max(float(np.max(np.abs(reference_array))), 1e-30)
        max_abs = float(np.max(np.abs(fused_array - reference_array)))
        assert max_abs / scale <= 5e-4, (max_abs, scale)


@pytest.mark.triton
@pytest.mark.parametrize("weight_type", ["constant", "chisqd", "min_chisqd"])
@pytest.mark.parametrize("loss", ["sum", "sse", "xlogx"])
def test_fused_penalty_objective_weighting_matches_reference(
    data_dir: Path, loss: str, weight_type: str
) -> None:
    """Fused penalties compose with every objective weighting and loss equivalently."""
    device = torch.device("cuda")
    structure = _famotidine_with_restraints(data_dir)
    external, internal = _fixed_dofs(structure, n_samples=8)
    tensors = chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        n_samples=8,
        device=device,
        dtype=torch.float32,
        n_reflections=12,
        verbose=False,
        requires_grad=False,
    )
    coords = geometry.asymmetric_coords(tensors, backend="reference").detach()
    inputs = chisqd_inputs.get_restraint_tensors(structure, torch.float32, device)
    fused_leaf = coords.clone().requires_grad_(True)
    reference_leaf = coords.clone().requires_grad_(True)
    fused_penalty = restraints.get_restraint_penalties(
        fused_leaf, inputs, backend="fused"
    )
    reference_penalty = restraints.get_restraint_penalties(
        reference_leaf, inputs, backend="reference"
    )
    chisqd_values = torch.linspace(1.5, 4.0, steps=int(coords.shape[0]), device=device)
    fused_loss = local.get_loss(chisqd_values, fused_penalty, loss, weight_type)
    reference_loss = local.get_loss(chisqd_values, reference_penalty, loss, weight_type)
    assert _max_relative_error(fused_loss, reference_loss) <= 5e-5
    fused_grad = torch.autograd.grad(fused_loss, fused_leaf)[0]
    reference_grad = torch.autograd.grad(reference_loss, reference_leaf)[0]
    assert _max_relative_error(fused_grad, reference_grad) <= 5e-5

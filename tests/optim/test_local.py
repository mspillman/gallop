"""Local minimiser contract, improvement and side-effect tests on CPU."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gallop.core import chisqd, chisqd_inputs, geometry, intensities, restraints
from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix
from gallop.optim import local, seed_everything
from gallop.optim.local import entrypoints as local_minimise_module
from gallop.optim.local import loop as local_loop
from gallop.optim.settings import Settings
from gallop.result import RunResult

N_SAMPLES = 256


class _RecordingOptimizer:
    """Duck-typed optimizer exposing mutable parameter groups and call counters."""

    def __init__(self) -> None:
        """Create one parameter group awaiting trainable parameters."""
        self.param_groups: list[dict[str, Any]] = [{"params": [], "lr": 0.02}]
        self.zero_grad_calls = 0
        self.step_calls = 0

    def zero_grad(self) -> None:
        """Clear gradients on all registered parameters and count calls."""
        self.zero_grad_calls += 1
        for group in self.param_groups:
            for param in group["params"]:
                param.grad = None

    def step(self) -> None:
        """Apply a fixed gradient step to registered parameters and count calls."""
        self.step_calls += 1
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    with torch.no_grad():
                        param -= 0.01 * param.grad


def _reference_settings() -> Settings:
    """Return explicit CPU reference settings for local-minimiser tests."""
    return Settings(backend="reference")


@pytest.fixture(autouse=True)
def _cpu_reference_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep local-minimiser tests on the CPU reference path without compile overhead."""
    monkeypatch.setattr(local_minimise_module, "Settings", _reference_settings)


@pytest.fixture
def _famotidine(data_dir: Path) -> Crystal:
    """Build the packaged Famotidine structure from repository example data."""
    structure = Crystal(name="Famotidine_local_test", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def _fixed_dofs(structure: Crystal) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic external and internal degrees of freedom for a small run."""
    seed_everything(1234)
    rng = np.random.default_rng(5)
    external = rng.random(
        (N_SAMPLES, structure.total_external_degrees_of_freedom)
    ).astype(np.float32)
    n_pos = structure.total_position_degrees_of_freedom
    external[:, n_pos:] = rng.uniform(
        -1.0, 1.0, (N_SAMPLES, structure.total_rotation_degrees_of_freedom)
    ).astype(np.float32)
    internal = rng.uniform(
        -np.pi, np.pi, (N_SAMPLES, structure.total_internal_degrees_of_freedom)
    ).astype(np.float32)
    return external, internal


def _reference_inputs(
    structure: Crystal,
    external: np.ndarray,
    internal: np.ndarray,
    *,
    requires_grad: bool,
) -> chisqd_inputs.ChisqdInputs:
    """Build deterministic CPU reference inputs with the shared reflection and dtype setup."""
    return chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        n_samples=external.shape[0],
        device=torch.device("cpu"),
        dtype=torch.float32,
        n_reflections=32,
        verbose=False,
        requires_grad=requires_grad,
    )


def _initial_chisqd(
    structure: Crystal, external: np.ndarray, internal: np.ndarray
) -> np.ndarray:
    """Evaluate reference chi-squared values for the supplied degrees of freedom."""
    inputs = _reference_inputs(structure, external, internal, requires_grad=False)
    return chisqd.get_chisqd(inputs, backend="reference").detach().numpy()


def _rel_max(new: np.ndarray, ref: np.ndarray) -> float:
    """Return max absolute error relative to the maximum reference magnitude."""
    scale = max(float(np.max(np.abs(ref))), 1e-30)
    return float(np.max(np.abs(np.asarray(new) - np.asarray(ref))) / scale)


def _add_core_restraints(structure: Crystal, *, weight: float = 1.0) -> None:
    """Add one non-bonded distance, angle and torsion restraint using atoms in both index tables."""
    structure.add_restraint(
        {
            "type": "distance",
            "atom1": "C1",
            "atom2": "C6",
            "value": 2.0,
            "weight": weight,
        }
    )
    structure.add_restraint(
        {
            "type": "angle",
            "atom1": "C5",
            "atom2": "C1",
            "atom3": "N4",
            "atom4": "C6",
            "value": 109.5,
            "weight": weight,
        }
    )
    structure.add_restraint(
        {
            "type": "torsion",
            "atom1": "C5",
            "atom2": "C1",
            "atom3": "N4",
            "atom4": "C6",
            "value": 180.0,
            "weight": weight,
        }
    )


def _reference_restraint_penalty(
    structure: Crystal, external: np.ndarray, internal: np.ndarray
) -> np.ndarray:
    """Evaluate the reference restraint penalty per sample at fixed degrees of freedom."""
    inputs = _reference_inputs(structure, external, internal, requires_grad=False)
    with torch.no_grad():
        coords = geometry.asymmetric_coords(inputs, backend="reference")
        restraint_inputs = chisqd_inputs.get_restraint_tensors(
            structure, torch.float32, torch.device("cpu")
        )
        penalty = restraints.get_restraint_penalties(coords, restraint_inputs)
    return penalty.detach().numpy()


def _reference_restrained_objective(
    structure: Crystal,
    external: np.ndarray,
    internal: np.ndarray,
    restraint_weight_type: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, chisqd_inputs.ChisqdInputs]:
    """Recompute chi-squared, restraint penalty, weighted objective and input graph."""
    inputs = _reference_inputs(structure, external, internal, requires_grad=True)
    coords = geometry.asymmetric_coords(inputs, backend="reference")
    calculated = intensities.calculate_intensities(inputs, coords, backend="reference")
    chi = chisqd.calc_int_chisqd(
        calculated,
        inverse_covariance_matrix=inputs.inv_cov,
        observed_intensities=inputs.observed,
        chisqd_scale_sum_1_1=inputs.chisqd_scale_sum_1_1,
    )
    restraint_inputs = chisqd_inputs.get_restraint_tensors(
        structure, torch.float32, torch.device("cpu")
    )
    penalty = restraints.get_restraint_penalties(coords, restraint_inputs)
    if restraint_weight_type == "constant":
        weighted_penalty = penalty
    elif restraint_weight_type == "min_chisqd":
        weighted_penalty = chi.detach().min() * penalty
    else:
        weighted_penalty = chi.detach() * penalty
    return chi, penalty, (chi + weighted_penalty).sum(), inputs


def test_minimise_result_contract_and_profile_outputs(_famotidine: Crystal) -> None:
    """A short run returns the documented arrays, H-inclusive chi-squared and profile estimates."""
    external, internal = _fixed_dofs(_famotidine)
    result = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        n_reflections=32,
        n_iterations=3,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.02,
        run=4,
    )
    assert result.external.shape == external.shape
    assert result.internal.shape == internal.shape
    assert result.chisqd.shape == (N_SAMPLES,)
    assert result.iteration == 4
    assert np.isfinite(result.chisqd).all()
    assert np.isfinite(result.best_chisqd_with_h)
    assert result.calculated_profile.shape == (_famotidine.profile.shape[0],)
    assert np.isfinite(result.profile_chisqd)


def test_minimise_improves_chi_squared_from_fixed_start(_famotidine: Crystal) -> None:
    """Optimisation lowers the best chi-squared relative to the same fixed starting points."""
    external, internal = _fixed_dofs(_famotidine)
    initial = _initial_chisqd(_famotidine, external, internal)
    result = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        n_reflections=32,
        n_iterations=15,
        n_cooldown=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.05,
    )
    assert float(result.chisqd.min()) < float(initial.min())
    assert np.isfinite(result.chisqd).all()


def test_minimise_leaves_ignore_H_atoms_unchanged_and_writes_no_cif_when_disabled(
    _famotidine: Crystal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ignore-H flag is left unchanged and save_cif=False writes no files in the working directory."""
    external, internal = _fixed_dofs(_famotidine)
    monkeypatch.chdir(tmp_path)
    _famotidine.ignore_H_atoms = True
    local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.02,
    )
    # minimise no longer mutates Crystal.ignore_H_atoms, so the configured flag stays set.
    assert _famotidine.ignore_H_atoms is True
    assert list(tmp_path.iterdir()) == []


def test_minimise_torsion_shadowing_requires_internal_coordinates(
    _famotidine: Crystal,
) -> None:
    """Enabling torsion shadowing without explicit internal coordinates raises RuntimeError."""
    with pytest.raises(RuntimeError, match="internal coordinates"):
        local.minimise(
            _famotidine,
            n_samples=N_SAMPLES,
            n_reflections=32,
            n_iterations=1,
            n_cooldown=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            learning_rate_schedule="constant",
            torsion_shadowing=True,
            internal=None,
        )


def test_find_learning_rate_requires_settings_and_reports_trials(
    _famotidine: Crystal,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """find_learning_rate requires settings and returns a named sweep record."""
    with pytest.raises(ValueError, match="settings are required"):
        local.find_learning_rate(_famotidine, settings=None)
    captured: dict[str, object] = {}

    def fake_minimise(Crystal: object, **kwargs: object) -> RunResult:
        """Record arguments and return a fixed loss trace."""
        del Crystal
        captured.update(kwargs)
        return RunResult(
            external=np.zeros((1, 1)),
            internal=np.zeros((1, 1)),
            chisqd=np.array([1.0]),
            iteration=-1,
            losses=np.array([5.0, 2.0, 3.0, 4.0, 6.0]),
        )

    monkeypatch.setattr(local_minimise_module, "minimise", fake_minimise)
    settings = Settings(backend="reference")
    result = local.find_learning_rate(
        _famotidine,
        settings=settings,
        min_lr=-3,
        max_lr=-1,
        n_trials=5,
        plot=False,
        multiplication_factor=0.75,
        dw_annealing_boost=7.5,
    )
    trials = result.trial_values
    losses = result.losses
    factor = result.multiplication_factor
    best = result.learning_rate
    assert np.allclose(trials, np.logspace(-3, -1, 5))
    assert np.array_equal(losses, np.array([5.0, 2.0, 3.0, 4.0, 6.0]))
    assert factor == pytest.approx(0.75)
    assert best == pytest.approx(0.75 * trials[1])
    assert captured["learning_rate_schedule"] == "array"
    assert captured["save_cif"] is False
    assert captured["save_loss"] is True
    assert captured["dw_annealing_boost"] == pytest.approx(7.5)
    assert captured["dw_annealing_final_boost"] == pytest.approx(7.5)


def test_minimise_optional_outputs_and_po_factor(_famotidine: Crystal) -> None:
    """Optional trajectory/loss/gradient/PO flags add the documented result fields."""
    external, internal = _fixed_dofs(_famotidine)
    result = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        n_iterations=2,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.02,
        include_PO=True,
        po_axis=(0, 1, 0),
        save_trajectories=True,
        save_grad=True,
        save_loss=True,
    )
    assert result.po_axis == (0, 1, 0)
    assert result.md_factor.shape == (N_SAMPLES, 1)
    assert len(result.losses) == 2
    assert len(result.trajectories) == 2
    assert len(result.gradients) == 2


def test_minimise_optimizer_selection_and_errors(_famotidine: Crystal) -> None:
    """Supported optimiser names are case-insensitive; unknown names and incompatible objects exit."""
    external, internal = _fixed_dofs(_famotidine)
    for name in ("adam", "yogi", "diffgrad", "Adam", "DiffGrad"):
        result = local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=N_SAMPLES,
            n_reflections=32,
            n_iterations=1,
            n_cooldown=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            optimizer=name,
            learning_rate_schedule="constant",
            learning_rate=0.01,
        )
        assert result.chisqd.shape == (N_SAMPLES,)
    with pytest.raises(ValueError):
        local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=N_SAMPLES,
            n_reflections=32,
            n_iterations=1,
            n_cooldown=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            optimizer="not-an-optimizer",
        )
    with pytest.raises(ValueError):
        local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=N_SAMPLES,
            n_reflections=32,
            n_iterations=1,
            n_cooldown=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            optimizer=object(),
        )


def test_minimise_accepts_duck_typed_custom_optimizer(_famotidine: Crystal) -> None:
    """A custom optimizer exposing param_groups is accepted and stepped by the minimiser."""
    external, internal = _fixed_dofs(_famotidine)
    external = external[:4]
    internal = internal[:4]
    optimizer = _RecordingOptimizer()
    result = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=4,
        n_reflections=32,
        n_iterations=2,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        optimizer=optimizer,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert result.chisqd.shape == (4,)
    assert optimizer.zero_grad_calls == 2
    assert optimizer.step_calls == 1
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01)
    assert len(optimizer.param_groups[0]["params"]) == 2
    assert not np.allclose(result.external, external)
    assert not np.allclose(result.internal, internal)


def test_minimise_loop_applies_learning_rate_schedules(
    _famotidine: Crystal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The minimiser loop applies one-cycle, inverse-square-root and array schedules each step."""
    external, internal = _fixed_dofs(_famotidine)
    external = external[:4]
    internal = internal[:4]
    real_update = local_loop.update_learning_rate
    recorded: list[tuple[int, str, float, float, float]] = []

    def recording_update(
        i: int,
        optimizer: Any,
        learning_rate: float | np.ndarray | list[float],
        learning_rate_schedule: str,
        n_iterations: int,
        n_cooldown: int,
        b_bounds_1_cycle: dict[str, float],
    ) -> float:
        """Record learning rates around the real schedule update and delegate to it."""
        before = float(optimizer.param_groups[0]["lr"])
        value = real_update(
            i,
            optimizer,
            learning_rate,
            learning_rate_schedule,
            n_iterations,
            n_cooldown,
            b_bounds_1_cycle,
        )
        after = float(optimizer.param_groups[0]["lr"])
        recorded.append((i, learning_rate_schedule, value, before, after))
        return value

    monkeypatch.setattr(local_loop, "update_learning_rate", recording_update)
    array_rate = np.logspace(-1.0, -0.4, 4)
    cases: list[tuple[str, float | list[float] | np.ndarray, int, int, list[float]]] = [
        ("1cycle", 0.5, 4, 2, [0.05, 0.5, 0.05, 0.025]),
        ("sqrt", 0.4, 3, 1, [0.4 / np.sqrt(i + 1.0) for i in range(3)]),
        ("array", [0.5, 0.4, 0.3, 0.2], 4, 2, [0.5, 0.4, 0.3, 0.2]),
        ("array", array_rate, 4, 2, [float(rate) for rate in array_rate]),
    ]
    for schedule, learning_rate, n_iterations, n_cooldown, expected in cases:
        recorded.clear()
        result = local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=4,
            n_reflections=32,
            n_iterations=n_iterations,
            n_cooldown=n_cooldown,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            learning_rate_schedule=schedule,
            learning_rate=learning_rate,
        )
        assert result.chisqd.shape == (4,)
        assert np.isfinite(result.chisqd).all()
        assert [entry[0] for entry in recorded] == list(range(n_iterations))
        assert [entry[1] for entry in recorded] == [schedule] * n_iterations
        assert [entry[2] for entry in recorded] == pytest.approx(expected)
        assert [entry[4] for entry in recorded] == pytest.approx(expected)
        initial_rate = (
            learning_rate[0]
            if isinstance(learning_rate, (list, np.ndarray))
            else learning_rate
        )
        assert recorded[0][3] == pytest.approx(float(initial_rate))


def test_minimise_unknown_schedule_raises_before_first_step(
    _famotidine: Crystal,
) -> None:
    """An unknown schedule is rejected at entry before the optimiser takes a step."""
    external, internal = _fixed_dofs(_famotidine)
    external = external[:4]
    internal = internal[:4]
    optimizer = _RecordingOptimizer()
    with pytest.raises(ValueError, match="unknown learning-rate schedule"):
        local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=4,
            n_reflections=32,
            n_iterations=4,
            n_cooldown=2,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            optimizer=optimizer,
            learning_rate_schedule="mystery",
            learning_rate=0.5,
        )
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.5)
    assert optimizer.zero_grad_calls == 1
    assert optimizer.step_calls == 0


@pytest.mark.parametrize(
    ("n_iterations", "n_cooldown"),
    [(5, 0), (5, 4), (2, 1)],
    ids=["zero-cooldown", "too-little-warmup", "two-iterations"],
)
def test_minimise_rejects_invalid_1cycle_cooldown_before_first_step(
    _famotidine: Crystal, n_iterations: int, n_cooldown: int
) -> None:
    """Direct minimise calls reject invalid 1cycle windows before setup or schedule evaluation."""
    external, internal = _fixed_dofs(_famotidine)
    external = external[:4]
    internal = internal[:4]
    optimizer = _RecordingOptimizer()
    with pytest.raises(ValueError, match="n_cooldown"):
        local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=4,
            n_reflections=32,
            n_iterations=n_iterations,
            n_cooldown=n_cooldown,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            optimizer=optimizer,
            learning_rate_schedule="1cycle",
            learning_rate=0.5,
        )
    assert optimizer.zero_grad_calls == 0
    assert optimizer.step_calls == 0


def test_minimise_h_inclusive_chisqd_contract(_famotidine: Crystal) -> None:
    """H-inclusive chi-squared matches the minimum with H kept and differs when H is ignored."""
    external, internal = _fixed_dofs(_famotidine)
    _famotidine.ignore_H_atoms = False
    kept = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert kept.best_chisqd_with_h == pytest.approx(float(kept.chisqd.min()))
    _famotidine.ignore_H_atoms = True
    ignored = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert np.isfinite(ignored.best_chisqd_with_h)
    assert ignored.best_chisqd_with_h != pytest.approx(
        float(ignored.chisqd.min()), rel=1e-6
    )


def test_minimise_profile_h_inclusive_chisqd_contract(_famotidine: Crystal) -> None:
    """Profile runs with H included report H-inclusive intensity chi-squared separately."""
    external, internal = _fixed_dofs(_famotidine)
    _famotidine.ignore_H_atoms = False
    result = local.minimise(
        _famotidine,
        external=external[:4],
        internal=internal[:4],
        n_samples=4,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        profile=True,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert result.best_chisqd_with_h is not None
    assert np.isfinite(result.best_chisqd_with_h)
    assert result.best_chisqd_with_h != pytest.approx(float(result.chisqd.min()))
    assert result.profile_chisqd is not None
    assert result.best_chisqd_with_h != pytest.approx(result.profile_chisqd)


def test_minimise_profile_clamps_oversized_n_reflections(_famotidine: Crystal) -> None:
    """Profile post-processing clamps requested reflections to the available data."""
    external, internal = _fixed_dofs(_famotidine)
    result = local.minimise(
        _famotidine,
        external=external[:4],
        internal=internal[:4],
        n_samples=4,
        n_reflections=len(_famotidine.hkl) + 5,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        profile=True,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert result.calculated_profile is not None
    assert np.isfinite(result.profile_chisqd)


def test_minimise_rejects_non_positive_check_min(_famotidine: Crystal) -> None:
    """check_min=0 is rejected before building minimiser state."""
    external, internal = _fixed_dofs(_famotidine)
    with pytest.raises(ValueError, match="check_min"):
        local.minimise(
            _famotidine,
            external=external[:2],
            internal=internal[:2],
            n_samples=2,
            n_reflections=32,
            check_min=0,
            save_cif=False,
            verbose=False,
        )


def test_minimise_xlogx_is_finite_for_near_zero_chisqd() -> None:
    """xlogx loss and gradient stay finite for non-positive float32 chi-squared values."""
    from gallop.optim.local import losses as local_losses

    values = torch.tensor(
        [-1.0e-8, 0.0, 1.0e-8], dtype=torch.float32, requires_grad=True
    )
    loss_value = local_losses.get_loss(values, 0, "xlogx", "constant")
    loss_value.backward()
    assert torch.isfinite(loss_value)
    assert values.grad is not None and torch.isfinite(values.grad).all()


def test_minimise_sse_adds_restraint_penalty_outside_square() -> None:
    """sse squares chi-squared only, then adds the weighted restraint penalty."""
    from gallop.optim.local import losses as local_losses

    values = torch.tensor([1.0, 2.0], dtype=torch.float32)
    penalty = torch.tensor([0.5, 1.5], dtype=torch.float32)
    loss_value = local_losses.get_loss(values, penalty, "sse", "constant")
    assert float(loss_value) == pytest.approx(5.0 + 2.0)


def test_minimise_restraint_objective_and_gradients(_famotidine: Crystal) -> None:
    """Active distance, angle and torsion restraints enter the objective and gradients."""
    _add_core_restraints(_famotidine)
    external, internal = _fixed_dofs(_famotidine)
    external = external[:16]
    internal = internal[:16]
    restrained = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=16,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
        save_loss=True,
        save_grad=True,
        restraint_weight_type="constant",
    )
    plain = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=16,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
        save_loss=True,
        save_grad=True,
        use_restraints=False,
    )
    chi, penalty, objective, inputs = _reference_restrained_objective(
        _famotidine, restrained.external, restrained.internal, "constant"
    )
    assert np.all(penalty.detach().numpy() > 0.0)
    assert restrained.losses is not None and restrained.losses.shape == (1,)
    assert np.isclose(restrained.losses[0], float(objective.detach()), rtol=1e-6)
    assert plain.losses is not None and plain.losses.shape == (1,)
    assert np.isclose(plain.losses[0], float(chi.detach().sum()), rtol=1e-6)
    assert restrained.losses[0] > plain.losses[0]
    objective.backward()
    assert inputs.external is not None and inputs.external.grad is not None
    assert inputs.internal is not None and inputs.internal.grad is not None
    assert restrained.gradients is not None and plain.gradients is not None
    assert _rel_max(inputs.external.grad.numpy(), restrained.gradients[0][0]) <= 1e-5
    assert _rel_max(inputs.internal.grad.numpy(), restrained.gradients[0][1]) <= 1e-5
    assert _rel_max(restrained.gradients[0][0], plain.gradients[0][0]) > 0.0
    assert _rel_max(restrained.gradients[0][1], plain.gradients[0][1]) > 0.0


def test_reference_distance_restraint_penalty_and_gradient_respond_to_torsions(
    _famotidine: Crystal,
) -> None:
    """The non-bonded distance restraint varies with torsions and yields a non-zero gradient."""
    _famotidine.add_restraint(
        {
            "type": "distance",
            "atom1": "C1",
            "atom2": "C6",
            "value": 2.0,
            "weight": 1.0,
        }
    )
    external, internal = _fixed_dofs(_famotidine)
    external = external[:4]
    internal = internal[:4]
    perturbed = internal.copy()
    perturbed[0, 0] += 0.5
    baseline = _reference_restraint_penalty(_famotidine, external, internal)
    shifted = _reference_restraint_penalty(_famotidine, external, perturbed)
    assert np.all(baseline > 0.0)
    assert not np.allclose(baseline, shifted)
    inputs = _reference_inputs(_famotidine, external, internal, requires_grad=True)
    coords = geometry.asymmetric_coords(inputs, backend="reference")
    restraint_inputs = chisqd_inputs.get_restraint_tensors(
        _famotidine, torch.float32, torch.device("cpu")
    )
    penalty = restraints.get_restraint_penalties(coords, restraint_inputs)
    penalty.sum().backward()
    assert inputs.internal is not None and inputs.internal.grad is not None
    assert float(inputs.internal.grad.abs().max()) > 0.0


def test_minimise_restraint_weighting_modes_scale_penalty(_famotidine: Crystal) -> None:
    """Constant, minimum-chi and per-sample-chi restraint weighting compose matching losses."""
    _add_core_restraints(_famotidine)
    external, internal = _fixed_dofs(_famotidine)
    external = external[:16]
    internal = internal[:16]
    losses: dict[str, float] = {}
    for weight_type in ("chisqd", "min_chisqd", "constant"):
        result = local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=16,
            n_reflections=32,
            n_iterations=1,
            n_cooldown=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            learning_rate_schedule="constant",
            learning_rate=0.01,
            save_loss=True,
            restraint_weight_type=weight_type,
        )
        _, _, objective, _ = _reference_restrained_objective(
            _famotidine, result.external, result.internal, weight_type
        )
        assert result.losses is not None and result.losses.shape == (1,)
        losses[weight_type] = float(result.losses[0])
        assert np.isclose(losses[weight_type], float(objective.detach()), rtol=1e-6)
    assert losses["constant"] != pytest.approx(losses["chisqd"])
    assert losses["min_chisqd"] != pytest.approx(losses["chisqd"])
    assert losses["constant"] != pytest.approx(losses["min_chisqd"])


def test_minimise_active_restraints_reduce_penalty_and_loss(
    _famotidine: Crystal,
) -> None:
    """Optimisation with active restraints lowers both the objective and restraint penalty."""
    _add_core_restraints(_famotidine)
    external, internal = _fixed_dofs(_famotidine)
    external = external[:32]
    internal = internal[:32]
    initial_penalty = _reference_restraint_penalty(_famotidine, external, internal)
    result = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=32,
        n_reflections=32,
        n_iterations=15,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
        save_loss=True,
        restraint_weight_type="chisqd",
    )
    final_penalty = _reference_restraint_penalty(
        _famotidine, result.external, result.internal
    )
    assert result.losses is not None and result.losses.shape == (15,)
    assert np.isfinite(result.losses).all()
    assert float(result.losses[-1]) < float(result.losses[0])
    assert float(final_penalty.mean()) < float(initial_penalty.mean())
    assert float(final_penalty.min()) < float(initial_penalty.min())


def test_minimise_empty_restraint_lists_match_unrestrained_run(
    _famotidine: Crystal,
) -> None:
    """Explicitly enabling restraints on a crystal without restraints matches the plain path."""
    external, internal = _fixed_dofs(_famotidine)
    external = external[:16]
    internal = internal[:16]
    results: dict[bool | None, RunResult] = {}
    for use_restraints in (None, False, True):
        results[use_restraints] = local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=16,
            n_reflections=32,
            n_iterations=1,
            n_cooldown=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            learning_rate_schedule="constant",
            learning_rate=0.01,
            save_loss=True,
            save_grad=True,
            use_restraints=use_restraints,
        )
    base = results[False]
    assert base.losses is not None and base.gradients is not None
    for mode in (None, True):
        result = results[mode]
        assert np.array_equal(result.chisqd, base.chisqd)
        assert result.losses is not None
        assert np.array_equal(result.losses, base.losses)
        assert result.gradients is not None
        assert np.array_equal(result.gradients[0][0], base.gradients[0][0])
        assert np.array_equal(result.gradients[0][1], base.gradients[0][1])


def test_minimise_restraint_indices_follow_ignore_h_setting(
    _famotidine: Crystal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restraint atom indices follow the no-H or full atom table selected by the crystal flag."""
    _add_core_restraints(_famotidine)
    external, internal = _fixed_dofs(_famotidine)
    external = external[:4]
    internal = internal[:4]
    captured: list[restraints.RestraintInputs] = []
    original = restraints.get_restraint_penalties

    def recording_penalties(
        coords: torch.Tensor,
        inputs: restraints.RestraintInputs,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Record the restraint input container and delegate to the reference penalty."""
        captured.append(inputs)
        return original(coords, inputs, **kwargs)

    monkeypatch.setattr(restraints, "get_restraint_penalties", recording_penalties)
    for ignore_h in (True, False):
        _famotidine.ignore_H_atoms = ignore_h
        local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=4,
            n_reflections=32,
            n_iterations=1,
            n_cooldown=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            learning_rate_schedule="constant",
            learning_rate=0.01,
            use_restraints=True,
            restraint_weight_type="constant",
        )
    assert len(captured) == 2
    no_h_inputs, full_inputs = captured
    expected_types = {
        restraints.RestraintType.DISTANCE,
        restraints.RestraintType.ANGLE,
        restraints.RestraintType.TORSION,
    }
    for inputs in (no_h_inputs, full_inputs):
        assert inputs.active_types == expected_types
    assert no_h_inputs.distance_atoms.tolist() == [[5, 7]]
    assert no_h_inputs.angle_atoms.tolist() == [[4, 5, 6, 7]]
    assert no_h_inputs.torsion_atoms.tolist() == [[4, 5, 6, 7]]
    assert full_inputs.distance_atoms.tolist() == [[9, 13]]
    assert full_inputs.angle_atoms.tolist() == [[6, 9, 12, 13]]
    assert full_inputs.torsion_atoms.tolist() == [[6, 9, 12, 13]]


def test_minimise_torsion_shadowing_restores_full_internal_width_and_signs(
    _famotidine: Crystal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shadowed torsions expand back to the full internal width with mapped or acentric signs."""
    external, internal = _fixed_dofs(_famotidine)
    external = external[:4]
    internal = internal[:4]
    base = np.repeat(internal[:, :1], 7, axis=1)
    assert np.all(np.abs(base) > 1e-3)
    expected_signs = np.ones((4, 7), dtype=np.float32)
    expected_signs[1, 6] = -1.0
    expected_signs[2, 5] = -1.0
    expected_signs[3, 5] = -1.0
    expected_signs[3, 6] = -1.0
    for centrosymmetric, mapping in ((True, False), (True, True), (False, False)):
        monkeypatch.setattr(_famotidine, "centrosymmetric", centrosymmetric)
        result = local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=4,
            n_reflections=32,
            n_iterations=1,
            n_cooldown=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            learning_rate_schedule="constant",
            learning_rate=0.01,
            torsion_shadowing=True,
            Z_prime=7,
            mapping=mapping,
        )
        assert result.internal.shape == internal.shape
        expected = base if (centrosymmetric and not mapping) else base * expected_signs
        assert np.allclose(result.internal, expected)


def test_minimise_torsion_shadowing_saves_expanded_trajectory_and_gradients(
    _famotidine: Crystal,
) -> None:
    """Shadowed trajectories, gradients and CIF frames use the expanded internal width."""
    from gallop.io.results import trajectory_cif_frames

    external, internal = _fixed_dofs(_famotidine)
    result = local.minimise(
        _famotidine,
        external=external[:4],
        internal=internal[:4],
        n_samples=4,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
        torsion_shadowing=True,
        Z_prime=7,
        save_trajectories=True,
        save_grad=True,
    )
    assert result.trajectories is not None
    assert result.trajectories[0][1].shape == result.internal.shape
    assert result.gradients is not None
    assert result.gradients[0][1].shape == result.internal.shape
    frames = trajectory_cif_frames(_famotidine, result)
    assert len(frames) == 1
    assert "data_" in frames[0]


def test_minimise_leaves_ignore_h_unchanged_after_post_processing_failure(
    _famotidine: Crystal,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure during post-loop evaluation propagates and leaves the input crystal untouched."""
    external, internal = _fixed_dofs(_famotidine)
    original = chisqd_inputs.build_chisqd_inputs
    calls = {"count": 0}

    def failing_best_tensors(
        *args: object, **kwargs: object
    ) -> chisqd_inputs.ChisqdInputs:
        """Raise when post-loop best-particle inputs are requested."""
        calls["count"] += 1
        if calls["count"] > 1:
            raise RuntimeError("post-loop failure")
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(chisqd_inputs, "build_chisqd_inputs", failing_best_tensors)
    _famotidine.ignore_H_atoms = True
    with pytest.raises(RuntimeError, match="post-loop failure"):
        local.minimise(
            _famotidine,
            external=external,
            internal=internal,
            n_samples=N_SAMPLES,
            n_reflections=32,
            n_iterations=2,
            n_cooldown=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            learning_rate_schedule="constant",
            learning_rate=0.01,
        )
    # minimise no longer mutates Crystal.ignore_H_atoms, so the configured flag stays set.
    assert _famotidine.ignore_H_atoms is True


@pytest.mark.triton
def test_minimise_fused_matches_reference_contract_and_values(
    _famotidine: Crystal,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short CUDA minimisation run matches the reference contract and numeric result arrays."""
    external, internal = _fixed_dofs(_famotidine)

    def run(fused: bool) -> RunResult:
        """Run one short CUDA minimisation on the fused or reference backend."""
        return local.minimise(
            _famotidine,
            settings=Settings(backend="fused" if fused else "reference"),
            external=external.copy(),
            internal=internal.copy(),
            n_samples=N_SAMPLES,
            n_reflections=32,
            n_iterations=3,
            n_cooldown=1,
            device=torch.device("cuda"),
            dtype=torch.float32,
            save_cif=False,
            use_progress_bar=False,
            verbose=False,
            learning_rate_schedule="constant",
            learning_rate=0.02,
        )

    fused = run(True)
    reference = run(False)
    for field in ("external", "internal", "chisqd"):
        fused_values = getattr(fused, field)
        reference_values = getattr(reference, field)
        assert fused_values.shape == reference_values.shape
        assert np.isfinite(fused_values).all()
        assert _rel_max(fused_values, reference_values) <= 1e-4
    assert fused.iteration == reference.iteration
    for field in ("best_chisqd_with_h", "profile_chisqd"):
        assert (
            _rel_max(
                np.asarray([getattr(fused, field)]),
                np.asarray([getattr(reference, field)]),
            )
            <= 1e-4
        )


def test_find_learning_rate_auto_multiplier_and_constant_schedule(
    _famotidine: Crystal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_learning_rate's automatic multiplier and constant-schedule factor are deterministic."""
    traces = {
        "rising": np.array([5.0, 2.0, 3.0, 4.0, 6.0]),
        "falling": np.array([5.0, 2.0, 3.0, 4.0, 1.0]),
    }
    current = {"losses": traces["rising"]}

    def fake_minimise(Crystal: object, **kwargs: object) -> RunResult:
        """Return one fixed loss trace controlled by the test."""
        del Crystal, kwargs
        return RunResult(
            external=np.zeros((1, 1)),
            internal=np.zeros((1, 1)),
            chisqd=np.array([1.0]),
            iteration=-1,
            losses=current["losses"],
        )

    monkeypatch.setattr(local_minimise_module, "minimise", fake_minimise)
    settings = Settings(backend="reference")
    trials, losses, factor, best = local.find_learning_rate(
        _famotidine,
        settings=settings,
        min_lr=-3,
        max_lr=-1,
        n_trials=5,
        plot=False,
        multiplication_factor=None,
    )
    assert factor == pytest.approx(0.5)
    assert best == pytest.approx(0.5 * trials[1])

    current["losses"] = traces["falling"]
    trials, losses, factor, best = local.find_learning_rate(
        _famotidine,
        settings=settings,
        min_lr=-3,
        max_lr=-1,
        n_trials=5,
        plot=False,
        multiplication_factor=None,
    )
    assert factor == pytest.approx(0.75)
    assert best == pytest.approx(0.75 * trials[4])

    constant_settings = Settings(backend="reference", learning_rate_schedule="constant")
    trials, losses, factor, best = local.find_learning_rate(
        _famotidine,
        settings=constant_settings,
        min_lr=-3,
        max_lr=-1,
        n_trials=5,
        plot=False,
        multiplication_factor=0.75,
    )
    assert factor == pytest.approx(0.375)
    assert best == pytest.approx(0.375 * trials[4])


def test_minimise_small_particle_subset_computes_profile_without_broadcast_error(
    _famotidine: Crystal,
) -> None:
    """The DASH profile reconstruction scales the reflection baseline by reflection count."""
    external, internal = _fixed_dofs(_famotidine)
    result = local.minimise(
        _famotidine,
        external=external[:4],
        internal=internal[:4],
        n_samples=4,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert result.chisqd.shape == (4,)
    assert result.calculated_profile is not None
    assert np.isfinite(result.profile_chisqd)


def test_minimise_profile_objective_with_reflection_subset(
    _famotidine: Crystal,
) -> None:
    """Profile optimisation works with a reflection subset smaller than the available data."""
    external, internal = _fixed_dofs(_famotidine)
    result = local.minimise(
        _famotidine,
        external=external[:4],
        internal=internal[:4],
        n_samples=4,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        profile=True,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert np.isfinite(result.chisqd).all()
    assert result.profile_chisqd is not None
    assert np.isfinite(result.profile_chisqd)


def test_minimise_dw_annealing_boost_applies_to_loop_and_reference_outputs(
    _famotidine: Crystal,
) -> None:
    """Objective boost drives optimisation while returned FOM uses final DW baseline."""
    external, internal = _fixed_dofs(_famotidine)
    external = external[:8]
    internal = internal[:8]
    common = {
        "external": external,
        "internal": internal,
        "n_samples": 8,
        "n_reflections": 16,
        "n_iterations": 2,
        "n_cooldown": 1,
        "device": torch.device("cpu"),
        "dtype": torch.float32,
        "save_cif": False,
        "use_progress_bar": False,
        "verbose": False,
        "learning_rate_schedule": "constant",
        "learning_rate": 0.01,
    }
    base = local.minimise(
        _famotidine,
        **common,
        dw_annealing_boost=0.0,
        dw_annealing_final_boost=0.0,
    )
    annealed = local.minimise(
        _famotidine,
        **common,
        dw_annealing_boost=20.0,
        dw_annealing_final_boost=0.0,
    )
    same_boost = local.minimise(
        _famotidine,
        **common,
        dw_annealing_boost=20.0,
        dw_annealing_final_boost=20.0,
    )
    assert base.metadata["dw_annealing_boost"] == pytest.approx(0.0)
    assert base.metadata["dw_annealing_final_boost"] == pytest.approx(0.0)
    assert annealed.metadata["dw_annealing_boost"] == pytest.approx(20.0)
    assert annealed.metadata["dw_annealing_final_boost"] == pytest.approx(0.0)

    def direct_chisqd(result: RunResult, boost: float) -> np.ndarray:
        """Evaluate reference chi-squared at result coordinates with one DW boost."""
        inputs = chisqd_inputs.build_chisqd_inputs(
            _famotidine,
            external=result.external,
            internal=result.internal,
            n_samples=8,
            n_reflections=16,
            device=torch.device("cpu"),
            dtype=torch.float32,
            verbose=False,
            include_dw_factors=True,
            dw_annealing_boost=boost,
            requires_grad=False,
        )
        return chisqd.get_chisqd(inputs, backend="reference").detach().numpy()

    final_expected = direct_chisqd(annealed, 0.0)
    boosted_expected = direct_chisqd(annealed, 20.0)
    assert np.allclose(annealed.chisqd, final_expected, rtol=1e-5, atol=1e-6)
    assert not np.allclose(final_expected, boosted_expected)
    assert np.allclose(
        same_boost.chisqd,
        direct_chisqd(same_boost, 20.0),
        rtol=1e-5,
        atol=1e-6,
    )

    best_index = int(np.argmin(annealed.chisqd))
    best_crystal = copy.copy(_famotidine)
    best_crystal.ignore_H_atoms = False
    best_inputs = chisqd_inputs.build_chisqd_inputs(
        best_crystal,
        external=annealed.external[best_index : best_index + 1],
        internal=annealed.internal[best_index : best_index + 1],
        n_samples=1,
        n_reflections=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        include_dw_factors=True,
        dw_annealing_boost=0.0,
        requires_grad=False,
    )
    with torch.no_grad():
        best_asym = geometry.asymmetric_coords(best_inputs, backend="reference")
        best_intensities = intensities.calculate_intensities(
            best_inputs, best_asym, backend="reference"
        )
        expected_h = chisqd.calc_int_chisqd(
            best_intensities,
            inverse_covariance_matrix=best_inputs.inv_cov,
            observed_intensities=best_inputs.observed,
            chisqd_scale_sum_1_1=best_inputs.chisqd_scale_sum_1_1,
        )[0].item()
    assert annealed.best_chisqd_with_h == pytest.approx(expected_h, rel=1e-5, abs=1e-6)


def test_minimise_dw_annealing_separating_final_boost_uses_final_dw_for_fom(
    _famotidine: Crystal,
) -> None:
    """A non-zero final boost separates strategy from the PSO FOM baseline."""
    external, internal = _fixed_dofs(_famotidine)
    external = external[:8]
    internal = internal[:8]
    result = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=8,
        n_reflections=16,
        n_iterations=2,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
        dw_annealing_boost=20.0,
        dw_annealing_final_boost=5.0,
    )
    assert result.metadata["dw_annealing_boost"] == pytest.approx(20.0)
    assert result.metadata["dw_annealing_final_boost"] == pytest.approx(5.0)
    inputs = chisqd_inputs.build_chisqd_inputs(
        _famotidine,
        external=result.external,
        internal=result.internal,
        n_samples=8,
        n_reflections=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        include_dw_factors=True,
        dw_annealing_boost=5.0,
        requires_grad=False,
    )
    expected = chisqd.get_chisqd(inputs, backend="reference").detach().numpy()
    assert np.allclose(result.chisqd, expected, rtol=1e-5, atol=1e-6)
    best_index = int(np.argmin(result.chisqd))
    best_crystal = copy.copy(_famotidine)
    best_crystal.ignore_H_atoms = False
    best_inputs = chisqd_inputs.build_chisqd_inputs(
        best_crystal,
        external=result.external[best_index : best_index + 1],
        internal=result.internal[best_index : best_index + 1],
        n_samples=1,
        n_reflections=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        include_dw_factors=True,
        dw_annealing_boost=5.0,
        requires_grad=False,
    )
    with torch.no_grad():
        best_asym = geometry.asymmetric_coords(best_inputs, backend="reference")
        best_intensities = intensities.calculate_intensities(
            best_inputs, best_asym, backend="reference"
        )
        expected_h = chisqd.calc_int_chisqd(
            best_intensities,
            inverse_covariance_matrix=best_inputs.inv_cov,
            observed_intensities=best_inputs.observed,
            chisqd_scale_sum_1_1=best_inputs.chisqd_scale_sum_1_1,
        )[0].item()
    assert result.best_chisqd_with_h == pytest.approx(expected_h, rel=1e-5, abs=1e-6)


def test_minimise_dw_annealing_final_fom_with_profile_po_and_shadowing(
    _famotidine: Crystal,
) -> None:
    """Final-DW FOM re-evaluation preserves profile, PO and torsion-shadowing paths."""
    external, internal = _fixed_dofs(_famotidine)
    external = external[:4]
    internal = internal[:4]
    result = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=4,
        n_reflections=16,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        profile=True,
        include_PO=True,
        po_axis=(0, 0, 1),
        torsion_shadowing=True,
        Z_prime=1,
        learning_rate_schedule="constant",
        learning_rate=0.01,
        dw_annealing_boost=20.0,
        dw_annealing_final_boost=5.0,
    )
    assert result.metadata["dw_annealing_final_boost"] == pytest.approx(5.0)
    inputs = chisqd_inputs.build_chisqd_inputs(
        _famotidine,
        external=result.external,
        internal=result.internal,
        n_samples=4,
        n_reflections=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        verbose=False,
        include_dw_factors=True,
        dw_annealing_boost=5.0,
        requires_grad=False,
    )
    cos_p, sin_p, _factor = chisqd_inputs.get_po_tensors(
        _famotidine,
        (0, 0, 1),
        16,
        4,
        torch.device("cpu"),
        torch.float32,
    )
    assert result.md_factor is not None
    po_factor = (
        torch.from_numpy(np.sqrt(result.md_factor)).to(torch.float32).reshape(-1, 1)
    )
    profile_tensors = chisqd_inputs.get_profile_tensors(
        _famotidine,
        1,
        torch.float32,
        torch.device("cpu"),
        n_reflections=16,
    )
    with torch.no_grad():
        coords = geometry.asymmetric_coords(inputs, backend="reference")
        calculated = intensities.calculate_intensities(
            inputs, coords, backend="reference"
        )
        calculated = intensities.apply_md_po_correction(
            calculated, cos_p, sin_p, po_factor
        )
        expected = chisqd.calc_prof_chisqd(calculated, **profile_tensors).numpy()
    assert np.allclose(result.chisqd, expected, rtol=1e-5, atol=1e-5)
    assert result.profile_chisqd is not None and np.isfinite(result.profile_chisqd)


def test_minimise_postprocessing_honours_reflection_and_dw_options(
    _famotidine: Crystal,
) -> None:
    """Best-particle reporting uses the configured reflection subset and DW policy."""
    external, internal = _fixed_dofs(_famotidine)
    subset = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        include_dw_factors=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    all_reflections = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        include_dw_factors=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert subset.best_chisqd_with_h is not None
    assert all_reflections.best_chisqd_with_h is not None
    assert subset.best_chisqd_with_h != pytest.approx(
        all_reflections.best_chisqd_with_h
    )


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_minimise_best_particle_reference_uses_configured_dtype(
    _famotidine: Crystal,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Best-particle reference recomputation passes the configured model dtype to input construction."""
    external, internal = _fixed_dofs(_famotidine)
    external = external[:4].astype(np.float64 if dtype is torch.float64 else np.float32)
    internal = internal[:4].astype(np.float64 if dtype is torch.float64 else np.float32)
    seen_dtypes: list[torch.dtype | None] = []
    original_build = chisqd_inputs.build_chisqd_inputs

    def recording_build(*args: Any, **kwargs: Any) -> chisqd_inputs.ChisqdInputs:
        """Record the requested input dtype and delegate to the real builder."""
        seen_dtypes.append(kwargs.get("dtype"))
        return original_build(*args, **kwargs)

    monkeypatch.setattr(chisqd_inputs, "build_chisqd_inputs", recording_build)
    result = local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=4,
        n_reflections=8,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=dtype,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert len(seen_dtypes) == 2
    assert all(seen_dtype is dtype for seen_dtype in seen_dtypes)
    assert result.best_chisqd_with_h is not None
    assert np.isfinite(result.best_chisqd_with_h)


def test_minimise_does_not_mutate_input_degree_arrays(
    _famotidine: Crystal,
) -> None:
    """The minimiser operates on independent tensor storage and leaves caller NumPy arrays unchanged."""
    external, internal = _fixed_dofs(_famotidine)
    external_before = external.copy()
    internal_before = internal.copy()
    local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert np.array_equal(external, external_before)
    assert np.array_equal(internal, internal_before)


def test_minimise_auto_start_time_is_used_in_cif_filename(
    _famotidine: Crystal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When start_time is None, CIF output still carries an elapsed-minutes suffix."""
    external, internal = _fixed_dofs(_famotidine)
    monkeypatch.chdir(tmp_path)
    local.minimise(
        _famotidine,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        n_reflections=32,
        n_iterations=1,
        n_cooldown=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        save_cif=True,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert list(tmp_path.glob("*_mins.cif"))

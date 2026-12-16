"""Local minimiser contract, improvement and side-effect tests on CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gallop.core import chisqd, chisqd_inputs
from gallop.optim import local, seed_everything
from gallop.optim.settings import Settings
from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix

N_SAMPLES = 256


def _reference_settings() -> Settings:
    """Return explicit CPU reference settings for local-minimiser tests."""
    return Settings(backend="reference")


@pytest.fixture(autouse=True)
def _cpu_reference_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep local-minimiser tests on the CPU reference path without compile overhead."""
    monkeypatch.setattr(local, "Settings", _reference_settings)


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


def _initial_chisqd(
    structure: Crystal, external: np.ndarray, internal: np.ndarray
) -> np.ndarray:
    """Evaluate reference chi-squared values for the supplied degrees of freedom."""
    inputs = chisqd_inputs.build_chisqd_inputs(
        structure,
        external=external,
        internal=internal,
        n_samples=N_SAMPLES,
        device=torch.device("cpu"),
        dtype=torch.float32,
        n_reflections=32,
        verbose=False,
        requires_grad=False,
    )
    return chisqd.get_chisqd(inputs, backend="reference").detach().numpy()


def _rel_max(new: np.ndarray, ref: np.ndarray) -> float:
    """Return max absolute error relative to the maximum reference magnitude."""
    scale = max(float(np.max(np.abs(ref))), 1e-30)
    return float(np.max(np.abs(np.asarray(new) - np.asarray(ref))) / scale)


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
        save_CIF=False,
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
        save_CIF=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.05,
    )
    assert float(result.chisqd.min()) < float(initial.min())
    assert np.isfinite(result.chisqd).all()


def test_minimise_restores_ignore_H_atoms_and_writes_no_cif_when_disabled(
    _famotidine: Crystal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ignore-H flag is restored and save_CIF=False writes no files in the working directory."""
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
        save_CIF=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.02,
    )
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
            save_CIF=False,
            use_progress_bar=False,
            verbose=False,
            torsion_shadowing=True,
            internal=None,
        )


def test_find_learning_rate_requires_settings_and_reports_trials(
    _famotidine: Crystal,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """find_learning_rate logs an error without settings and computes the adjusted best rate from losses."""
    caplog.set_level("ERROR", logger="gallop.optim.local")
    assert local.find_learning_rate(_famotidine, settings=None) is None
    assert "Minimiser Settings are needed" in caplog.text
    captured: dict[str, object] = {}

    def fake_minimise(Crystal: object, **kwargs: object) -> local.RunResult:
        """Record arguments and return a fixed loss trace."""
        del Crystal
        captured.update(kwargs)
        return local.RunResult(
            external=np.zeros((1, 1)),
            internal=np.zeros((1, 1)),
            chisqd=np.array([1.0]),
            iteration=-1,
            losses=np.array([5.0, 2.0, 3.0, 4.0, 6.0]),
        )

    monkeypatch.setattr(local, "minimise", fake_minimise)
    settings = Settings(backend="reference")
    result = local.find_learning_rate(
        _famotidine,
        settings=settings,
        min_lr=-3,
        max_lr=-1,
        n_trials=5,
        plot=False,
        multiplication_factor=0.75,
    )
    assert result is not None
    trials, losses, factor, best = result
    assert np.allclose(trials, np.logspace(-3, -1, 5))
    assert np.array_equal(losses, np.array([5.0, 2.0, 3.0, 4.0, 6.0]))
    assert factor == pytest.approx(0.75)
    assert best == pytest.approx(0.75 * trials[1])
    assert captured["learning_rate_schedule"] == "array"
    assert captured["save_CIF"] is False
    assert captured["save_loss"] is True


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
        save_CIF=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.02,
        include_PO=True,
        PO_axis=(0, 1, 0),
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
    """Supported optimiser names run; unknown names and incompatible objects exit."""
    external, internal = _fixed_dofs(_famotidine)
    for name in ("adam", "yogi", "diffgrad"):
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
            save_CIF=False,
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
            save_CIF=False,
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
            save_CIF=False,
            use_progress_bar=False,
            verbose=False,
            optimizer=object(),
        )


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
        save_CIF=False,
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
        save_CIF=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert np.isfinite(ignored.best_chisqd_with_h)
    assert ignored.best_chisqd_with_h != pytest.approx(
        float(ignored.chisqd.min()), rel=1e-6
    )


@pytest.mark.xfail(
    reason="ignore_H_atoms is restored only after the optimisation loop, so a failure during post-processing leaks the flag",
    strict=True,
)
@pytest.mark.xfail_bug
def test_minimise_restores_ignore_h_after_post_processing_failure(
    _famotidine: Crystal,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure during post-loop intensity evaluation still restores ignore_H_atoms."""
    external, internal = _fixed_dofs(_famotidine)
    original = local.chisqd_inputs.build_chisqd_inputs
    calls = {"count": 0}

    def failing_best_tensors(
        *args: object, **kwargs: object
    ) -> chisqd_inputs.ChisqdInputs:
        """Raise when post-loop best-particle inputs are requested."""
        calls["count"] += 1
        if calls["count"] > 1:
            raise RuntimeError("post-loop failure")
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        local.chisqd_inputs, "build_chisqd_inputs", failing_best_tensors
    )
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
            save_CIF=False,
            use_progress_bar=False,
            verbose=False,
            learning_rate_schedule="constant",
            learning_rate=0.01,
        )
    assert _famotidine.ignore_H_atoms is True


@pytest.mark.triton
def test_minimise_fused_matches_reference_contract_and_values(
    _famotidine: Crystal,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short CUDA minimisation run matches the reference contract and numeric result arrays."""
    external, internal = _fixed_dofs(_famotidine)

    def run(fused: bool) -> local.RunResult:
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
            save_CIF=False,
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

    def fake_minimise(Crystal: object, **kwargs: object) -> local.RunResult:
        """Return one fixed loss trace controlled by the test."""
        del Crystal, kwargs
        return local.RunResult(
            external=np.zeros((1, 1)),
            internal=np.zeros((1, 1)),
            chisqd=np.array([1.0]),
            iteration=-1,
            losses=current["losses"],
        )

    monkeypatch.setattr(local, "minimise", fake_minimise)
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
        save_CIF=False,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert result.chisqd.shape == (4,)
    assert result.calculated_profile is not None
    assert np.isfinite(result.profile_chisqd)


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
        save_CIF=False,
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
        save_CIF=False,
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
        save_CIF=False,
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
        save_CIF=True,
        use_progress_bar=False,
        verbose=False,
        learning_rate_schedule="constant",
        learning_rate=0.01,
    )
    assert list(tmp_path.glob("*_mins.cif"))

"""Focused unit-tests for the local-minimiser orchestration stages on CPU."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from gallop.config.settings import RunSettings
from gallop.core import chisqd as chisqd_core
from gallop.core import chisqd_inputs
from gallop.core.backends import selector as backend_selector
from gallop.core.backends import state as backend_state
from gallop.core.backends.state import BackendDomain
from gallop.optim import local
from gallop.optim.dw_annealing import dw_boost_from_sigma
from gallop.optim.local import config as local_config
from gallop.optim.local import loop as local_loop
from gallop.optim.local import postprocess as local_postprocess
from gallop.optim.local import preparation as local_preparation
from gallop.optim.local.config import MinimiseConfig, MinimiseOverrides
from gallop.optim.settings import Settings
from gallop.result import RunResult


def _inputs(
    *,
    external: torch.Tensor | None = None,
    internal: torch.Tensor | None = None,
    hkl: torch.Tensor | None = None,
) -> chisqd_inputs.ChisqdInputs:
    """Build a minimal typed input container for local-stage unit tests."""
    ext = torch.zeros((2, 1)) if external is None else external
    intn = torch.zeros((2, 1)) if internal is None else internal
    reflections = torch.zeros((3, 2)) if hkl is None else hkl
    n_refl = int(reflections.shape[1])
    return chisqd_inputs.ChisqdInputs(
        external=ext,
        internal=intn,
        hkl=reflections,
        prefix_full=torch.ones((n_refl, 1)),
        affine=torch.eye(4).unsqueeze(0),
        lattice_inv=torch.eye(3),
        observed=torch.zeros(n_refl),
        inv_cov=torch.eye(n_refl),
        chisqd_scale_sum_1_1=torch.zeros(n_refl),
        centrosymmetric=True,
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


def _crystal_without_restraints() -> SimpleNamespace:
    """Return a minimal crystal stand-in with empty restraint lists."""
    return SimpleNamespace(
        distance_restraints=[],
        angle_restraints=[],
        torsion_restraints=[],
    )


def _base_overrides(**overrides: Any) -> MinimiseOverrides:
    """Build explicit minimiser overrides matching the facade defaults."""
    params: dict[str, Any] = {
        "n_iterations": None,
        "n_cooldown": None,
        "device": torch.device("cpu"),
        "dtype": torch.float32,
        "n_reflections": 8,
        "learning_rate_schedule": None,
        "b_bounds_1_cycle": None,
        "check_min": 1,
        "optimizer": None,
        "verbose": False,
        "print_every": 10,
        "learning_rate": None,
        "betas": None,
        "eps": 1e-8,
        "loss": None,
        "start_time": None,
        "run": 1,
        "torsion_shadowing": None,
        "Z_prime": None,
        "mapping": False,
        "save_trajectories": False,
        "save_grad": False,
        "save_loss": False,
        "include_dw_factors": None,
        "dw_annealing_boost": None,
        "dw_annealing_final_boost": None,
        "chisqd_solved": None,
        "use_progress_bar": False,
        "save_cif": False,
        "progress_callback": None,
        "use_restraints": None,
        "restraint_weight_type": None,
        "include_PO": None,
        "po_axis": None,
        "notebook": False,
        "profile": False,
        "step": 1,
        "intensity_block_sizes": None,
        "intensity_fast_trig": None,
    }
    params.update(overrides)
    return MinimiseOverrides(**params)


def _base_config(**overrides: Any) -> MinimiseConfig:
    """Resolve a reference CPU configuration with optional keyword overrides."""
    settings = overrides.pop("settings", Settings(backend="reference"))
    return local_config.resolve_config(
        _crystal_without_restraints(),
        settings,
        _base_overrides(**overrides),
    )


def test_resolve_config_applies_settings_defaults_and_explicit_overrides() -> None:
    """Settings values fill unresolved fields while explicit arguments take precedence."""
    crystal = SimpleNamespace(
        distance_restraints=[],
        angle_restraints=[],
        torsion_restraints=[np.zeros((2, 4))],
    )
    settings = Settings(
        backend="reference",
        lr=0.08,
        n_LO_iters=9,
        n_cooldown=3,
        learning_rate_schedule="sqrt",
        optim="Yogi",
        loss="sse",
        include_PO=True,
        PO_axis=(1, 0, 0),
        triton_block_s=64,
    )
    config = local_config.resolve_config(
        crystal,
        settings,
        _base_overrides(
            dtype=None,
            n_reflections=12,
            check_min=2,
            run=2,
        ),
    )
    assert config.optimiser.n_iterations == 9
    assert config.optimiser.n_cooldown == 3
    assert config.optimiser.learning_rate_schedule == "sqrt"
    assert config.optimiser.learning_rate == pytest.approx(0.08)
    assert config.optimiser.optimizer == "Yogi"
    assert config.optimiser.loss == "sse"
    assert config.model.include_PO is True
    assert config.model.po_axis == (1, 0, 0)
    assert config.model.use_restraints is True
    assert config.model.dtype is torch.float32
    assert config.model.n_reflections == 12
    assert config.optimiser.check_min == 2
    assert config.backend.triton_block_s == 64
    assert config.optimiser.b_bounds_1_cycle == {
        "upperb1": 0.95,
        "lowb1": 0.85,
        "upperb2": 0.9,
        "lowb2": 0.9,
    }
    assert config.optimiser.betas == [0.9, 0.9]
    assert config.output.run == 2

    overridden = _base_config(
        n_iterations=4,
        n_cooldown=1,
        learning_rate_schedule="constant",
        learning_rate=0.01,
        optimizer="Adam",
        loss="sum",
        include_PO=False,
        use_restraints=False,
    )
    assert overridden.optimiser.n_iterations == 4
    assert overridden.optimiser.n_cooldown == 1
    assert overridden.optimiser.learning_rate_schedule == "constant"
    assert overridden.optimiser.learning_rate == pytest.approx(0.01)
    assert overridden.optimiser.optimizer == "Adam"
    assert overridden.model.use_restraints is False


def test_resolve_config_sections_capture_backend_device_and_mapping_policy() -> None:
    """Resolution groups backend, model and output policy values into explicit sections."""
    settings = Settings(
        backend="reference",
        device="cpu",
        geometry_backend="fused",
        intensities_backend="compile",
        allow_compile=False,
        compile_mode="reduce-overhead",
        triton_block_s=32,
        triton_block_mode="auto",
        intensity_triton_blocks="auto",
    )
    config = local_config.resolve_config(
        _crystal_without_restraints(),
        settings,
        _base_overrides(
            device=None,
            dtype=torch.float64,
            mapping=True,
            profile=True,
            step=2,
            verbose=True,
            print_every=5,
            save_cif=True,
            intensity_block_sizes=(32, 8, 64, 4),
            intensity_fast_trig=False,
        ),
    )
    assert config.backend.geometry_backend == "fused"
    assert config.backend.intensity_backend == "compile"
    assert config.backend.restraint_backend == "reference"
    assert config.backend.allow_compile is False
    assert config.backend.compile_mode == "reduce-overhead"
    assert config.backend.triton_block_s == 32
    assert config.backend.triton_block_mode == "auto"
    assert config.backend.intensity_triton_blocks == "auto"
    assert config.backend.intensity_block_sizes == (32, 8, 64, 4)
    assert config.backend.intensity_fast_trig is False
    assert config.model.device == torch.device("cpu")
    assert config.model.dtype is torch.float64
    assert config.model.mapping is True
    assert config.model.profile is True
    assert config.model.step == 2
    assert config.output.verbose is True
    assert config.output.print_every == 5
    assert config.output.save_cif is True


def test_resolve_config_validates_1cycle_cooldown_window() -> None:
    """1cycle resolution accepts n_cooldown=1 and rejects cooldown boundaries before schedule runs."""
    valid = _base_config(n_iterations=5, n_cooldown=1, learning_rate_schedule="1cycle")
    assert valid.optimiser.n_iterations == 5
    assert valid.optimiser.n_cooldown == 1
    for n_iterations, n_cooldown in ((5, 0), (5, 4), (2, 1), (3, 0)):
        with pytest.raises(ValueError, match="n_cooldown"):
            _base_config(
                n_iterations=n_iterations,
                n_cooldown=n_cooldown,
                learning_rate_schedule="1cycle",
            )
    non_cycle = _base_config(
        n_iterations=5, n_cooldown=0, learning_rate_schedule="constant"
    )
    assert non_cycle.optimiser.n_cooldown == 0


def test_build_torsion_permutations_centrosymmetric_and_mapped_signs() -> None:
    """Centrosymmetric shadowing is all ones; non-centrosymmetric or mapping flips signs."""
    internal = np.zeros((4, 6), dtype=np.float32)
    centrosymmetric = SimpleNamespace(centrosymmetric=True)
    nonsymmetric = SimpleNamespace(centrosymmetric=False)

    plain = local_preparation.build_torsion_permutations(
        centrosymmetric, internal, 3, False, torch.float32, torch.device("cpu")
    )
    assert plain.dtype is torch.float32
    assert torch.equal(plain, torch.ones((4, 3)))
    mapped = local_preparation.build_torsion_permutations(
        centrosymmetric, internal, 3, True, torch.float32, torch.device("cpu")
    )
    mirrored = local_preparation.build_torsion_permutations(
        nonsymmetric, internal, 3, False, torch.float32, torch.device("cpu")
    )
    expected = torch.tensor(
        [[1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [1.0, -1.0, -1.0]]
    )
    assert torch.equal(mapped, expected)
    assert torch.equal(mirrored, expected)


def test_build_torsion_permutations_rejects_non_divisible_torsion_count() -> None:
    """Torsion shadowing rejects a torsion count that Z_prime cannot divide exactly."""
    internal = np.zeros((4, 5), dtype=np.float32)
    crystal = SimpleNamespace(centrosymmetric=True)
    with pytest.raises(ValueError, match="divisible by Z_prime"):
        local_preparation.build_torsion_permutations(
            crystal, internal, 2, False, torch.float32, torch.device("cpu")
        )


def test_initial_learning_rate_selects_array_or_scalar_entry() -> None:
    """Array schedules start at the first entry and scalar schedules use the scalar."""
    assert local_preparation.initial_learning_rate(
        [0.4, 0.2], "array"
    ) == pytest.approx(0.4)
    assert local_preparation.initial_learning_rate(
        np.array([0.3, 0.1]), "Array"
    ) == pytest.approx(0.3)
    assert local_preparation.initial_learning_rate(
        (0.4, 0.2), "array"
    ) == pytest.approx(0.4)
    assert local_preparation.initial_learning_rate(0.05, "constant") == pytest.approx(
        0.05
    )


def test_initial_learning_rate_rejects_scalar_and_empty_array_schedule() -> None:
    """The array schedule requires a non-empty sequence of rates during setup."""
    with pytest.raises(ValueError, match="requires a sequence of rates"):
        local_preparation.initial_learning_rate(0.05, "array")
    with pytest.raises(ValueError, match="requires a sequence of rates"):
        local_preparation.initial_learning_rate(np.array(0.05), "array")
    with pytest.raises(ValueError, match="1-D numpy array"):
        local_preparation.initial_learning_rate(np.array([[0.4, 0.2]]), "array")
    with pytest.raises(ValueError, match="must not be empty"):
        local_preparation.initial_learning_rate([], "array")


def test_should_report_matches_progress_interval_rules() -> None:
    """Progress reports on the first iteration and multiples of the print interval."""
    assert local_loop.should_report(1, 10) is True
    assert local_loop.should_report(10, 10) is True
    assert local_loop.should_report(3, 10) is False


def test_iteration_geometry_inputs_expands_shadowed_torsions_without_mutating_source() -> (
    None
):
    """Shadowed torsions are expanded into a new input container and source tensors stay unchanged."""
    source_internal = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    inputs = _inputs(internal=source_internal)
    permutations = torch.tensor([[1.0, 1.0], [1.0, -1.0]])

    plain = local_preparation.iteration_geometry_inputs(inputs, None, 2)
    assert plain.tensors is inputs
    assert plain.expanded_internal is None

    shadowed = local_preparation.iteration_geometry_inputs(inputs, permutations, 2)
    expected = torch.einsum("ij,ik->ikj", source_internal, permutations).reshape(
        source_internal.shape[0], source_internal.shape[1] * 2
    )
    assert shadowed.expanded_internal is not None
    assert torch.equal(shadowed.expanded_internal, expected)
    assert shadowed.tensors.internal is shadowed.expanded_internal
    assert inputs.internal is source_internal
    assert torch.equal(source_internal, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))


def test_iteration_geometry_inputs_expands_torsions_in_copy_major_order() -> None:
    """Multi-torsion shadowing keeps each fragment block coherent per Z' copy."""
    source = torch.tensor([[10.0, 20.0]])
    inputs = _inputs(internal=source)
    permutations = torch.tensor([[1.0, -1.0]])
    shadowed = local_preparation.iteration_geometry_inputs(inputs, permutations, 2)
    assert shadowed.expanded_internal is not None
    assert shadowed.expanded_internal.tolist() == [[10.0, 20.0, -10.0, -20.0]]


def test_prefer_atom_major_layout_is_explicit_and_feature_gated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fused layout is requested only for capable plain passes, never for special variants."""
    monkeypatch.setattr(
        local_preparation.backends,
        "chain_unavailable_reason",
        lambda inputs: None,
    )
    monkeypatch.setattr(backend_selector, "triton_available", lambda: True)
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    inputs = _inputs()
    auto_config = _base_config(settings=Settings(backend="auto"))
    assert local_preparation.prefer_atom_major_layout(inputs, auto_config, None) is True

    reference_config = _base_config()
    assert (
        local_preparation.prefer_atom_major_layout(inputs, reference_config, None)
        is False
    )

    restriction_configs = [
        _base_config(use_restraints=False, include_PO=True),
        _base_config(use_restraints=False, torsion_shadowing=True),
    ]
    for config in restriction_configs:
        assert local_preparation.prefer_atom_major_layout(inputs, config, None) is False
    restraint_config = _base_config(
        use_restraints=True, settings=Settings(backend="auto")
    )
    assert (
        local_preparation.prefer_atom_major_layout(inputs, restraint_config, None)
        is True
    )
    assert (
        local_preparation.prefer_atom_major_layout(
            inputs, reference_config, {"dummy": 1}
        )
        is False
    )


def test_prefer_atom_major_layout_falls_back_without_available_fused_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automatic layout selection follows Triton availability, runtime disable and input refusal."""
    monkeypatch.setattr(
        local_preparation.backends,
        "chain_unavailable_reason",
        lambda inputs: None,
    )
    monkeypatch.setattr(backend_selector, "triton_available", lambda: False)
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    inputs = _inputs()
    auto_config = _base_config(settings=Settings(backend="auto"))
    assert (
        local_preparation.prefer_atom_major_layout(inputs, auto_config, None) is False
    )

    monkeypatch.setattr(backend_selector, "triton_available", lambda: True)
    backend_state.mark_fused_disabled(BackendDomain.GEOMETRY)
    assert (
        local_preparation.prefer_atom_major_layout(inputs, auto_config, None) is False
    )

    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    monkeypatch.setattr(
        local_preparation.backends,
        "chain_unavailable_reason",
        lambda inputs: "external tensor is not on CUDA",
    )
    assert (
        local_preparation.prefer_atom_major_layout(inputs, auto_config, None) is False
    )


def test_evaluate_chisqd_threads_explicit_layout_and_po_correction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unified forward path passes explicit layout flags and applies PO before chi-squared."""
    calls: dict[str, Any] = {}

    def fake_coords(
        inputs: object,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Record geometry kwargs and return one fixed coordinate tensor."""
        del inputs
        calls["coords"] = kwargs
        return torch.zeros((2, 1, 3))

    def fake_intensities(
        inputs: object, asymmetric_frac_coords: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Record intensity kwargs and return fixed intensities."""
        del inputs
        calls["intensities_args"] = asymmetric_frac_coords
        calls["intensities"] = kwargs
        return torch.ones((2, 3))

    def fake_po(
        calculated_intensities: torch.Tensor,
        cos_p: torch.Tensor,
        sin_p: torch.Tensor,
        factor: torch.Tensor,
    ) -> torch.Tensor:
        """Record PO inputs and scale intensities."""
        calls["po"] = (cos_p, sin_p, factor)
        return calculated_intensities * 2.0

    def fake_chisqd(
        calculated_intensities: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Record chi-squared inputs and return fixed values."""
        calls["chisqd"] = kwargs
        calls["chisqd_intensities"] = calculated_intensities
        return torch.tensor([1.0, 2.0])

    monkeypatch.setattr(
        local_preparation.backends,
        "chain_unavailable_reason",
        lambda inputs: None,
    )
    monkeypatch.setattr(backend_selector, "triton_available", lambda: True)
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    monkeypatch.setattr(local_loop.geometry, "asymmetric_coords", fake_coords)
    monkeypatch.setattr(
        local_loop.intensities, "calculate_intensities", fake_intensities
    )
    monkeypatch.setattr(local_loop.intensities, "apply_md_po_correction", fake_po)
    monkeypatch.setattr(local_loop.chisqd_core, "calc_int_chisqd", fake_chisqd)

    inputs = _inputs()
    po_tensors = local_preparation.POTensors(
        cos_p=torch.ones(2), sin_p=torch.zeros(2), factor=torch.ones(2, 1)
    )
    auto_config = _base_config(settings=Settings(backend="auto"), include_PO=True)
    chisqd, coords = local_loop.evaluate_chisqd(inputs, None, po_tensors, auto_config)
    assert coords.shape == (2, 1, 3)
    assert torch.equal(chisqd, torch.tensor([1.0, 2.0]))
    assert calls["coords"].get("atom_major", False) is False
    assert calls["intensities"]["backend"] == "auto"
    assert calls["po"][0] is po_tensors.cos_p
    assert torch.equal(calls["chisqd_intensities"], torch.ones((2, 3)) * 2.0)

    # Plain fused-capable pass requests the atom-major fast path explicitly.
    calls.clear()
    plain_config = _base_config(settings=Settings(backend="auto"))
    local_loop.evaluate_chisqd(inputs, None, None, plain_config)
    assert calls["coords"]["atom_major"] is True
    assert calls["intensities"]["coords_sample_major"] is False


def test_asymmetric_and_intensities_passes_explicit_layout_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unified stage forwards the chosen layout once and lets the backend handle fallback."""
    geometry_calls: list[dict[str, Any]] = []
    intensity_calls: list[dict[str, Any]] = []

    def fake_coords(inputs: object, **kwargs: Any) -> torch.Tensor:
        """Record the geometry call and return dummy coordinates."""
        del inputs
        geometry_calls.append(kwargs)
        return torch.zeros((2, 1, 3))

    def fake_intensities(
        inputs: object, asymmetric_frac_coords: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Record the intensity call and return dummy intensities."""
        del inputs, asymmetric_frac_coords
        intensity_calls.append(kwargs)
        return torch.ones((2, 3))

    monkeypatch.setattr(local_loop.geometry, "asymmetric_coords", fake_coords)
    monkeypatch.setattr(
        local_loop.intensities, "calculate_intensities", fake_intensities
    )
    coords, calculated = local_loop.asymmetric_and_intensities(
        _inputs(), _base_config(), prefer_atom_major=True
    )
    assert len(geometry_calls) == 1
    assert len(intensity_calls) == 1
    assert geometry_calls[0]["atom_major"] is True
    assert intensity_calls[0]["coords_sample_major"] is False
    assert coords.shape == (2, 1, 3)
    assert calculated.shape == (2, 3)


def test_intensity_stage_forwards_resolved_kernel_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolved intensity blocks and fast-trig reach the core intensity dispatcher."""
    calls: list[dict[str, Any]] = []

    def fake_intensities(
        inputs: object, asymmetric_frac_coords: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Record resolved intensity arguments and return fixed intensities."""
        del inputs, asymmetric_frac_coords
        calls.append(kwargs)
        return torch.ones((2, 3))

    monkeypatch.setattr(
        local_loop.intensities, "calculate_intensities", fake_intensities
    )
    config = _base_config(
        intensity_block_sizes=(32, 8, 64, 4),
        intensity_fast_trig=False,
    )
    result = local_loop.intensity_stage(_inputs(), torch.zeros((2, 1, 3)), config)
    assert result.shape == (2, 3)
    assert calls[0]["intensity_block_sizes"] == (32, 8, 64, 4)
    assert calls[0]["intensity_fast_trig"] is False

    default_calls: list[dict[str, Any]] = []

    def record_default_intensities(
        inputs: object, asymmetric_frac_coords: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Record default intensity arguments and return fixed intensities."""
        del inputs, asymmetric_frac_coords
        default_calls.append(kwargs)
        return torch.ones((2, 3))

    monkeypatch.setattr(
        local_loop.intensities, "calculate_intensities", record_default_intensities
    )
    local_loop.intensity_stage(_inputs(), torch.zeros((2, 1, 3)), _base_config())
    assert default_calls[0]["intensity_block_sizes"] is None
    assert default_calls[0]["intensity_fast_trig"] is None


def test_intensities_to_chisqd_uses_intensity_or_profile_formula() -> None:
    """The shared chi-squared step dispatches to intensity or profile implementations."""
    intensities = torch.tensor([[1.0, 2.0, 0.5], [3.0, 4.0, 0.25]])
    chisqd_tensors = {
        "inverse_covariance_matrix": torch.eye(3),
        "observed_intensities": torch.tensor([1.0, 2.0, 0.5]),
        "chisqd_scale_sum_1_1": torch.tensor([1.0, 2.0, 0.5]),
    }
    inputs = chisqd_inputs.ChisqdInputs(
        external=torch.zeros((1, 1)),
        internal=torch.zeros((1, 1)),
        hkl=torch.zeros((3, 3)),
        prefix_full=torch.ones((3, 1)),
        affine=torch.eye(4).unsqueeze(0),
        lattice_inv=torch.eye(3),
        observed=chisqd_tensors["observed_intensities"],
        inv_cov=chisqd_tensors["inverse_covariance_matrix"],
        chisqd_scale_sum_1_1=chisqd_tensors["chisqd_scale_sum_1_1"],
        centrosymmetric=True,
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
    intensity_result = local_loop.intensities_to_chisqd(intensities, inputs, None)
    assert torch.allclose(
        intensity_result, chisqd_core.calc_int_chisqd(intensities, **chisqd_tensors)
    )

    profile_tensors = {
        "baseline_peaks": torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        ),
        "scale_numerator": torch.tensor(1.0),
        "weights": torch.tensor([1.0, 1.0, 1.0, 1.0]),
        "profile": torch.tensor(
            [[0.0, 1.0, 1.0], [1.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]]
        ),
        "n_points": 4,
    }
    profile_result = local_loop.intensities_to_chisqd(
        intensities, chisqd_tensors, profile_tensors
    )
    assert torch.allclose(
        profile_result,
        chisqd_core.calc_prof_chisqd(intensities, **profile_tensors),
    )


def test_get_loss_rejects_unknown_loss_and_weight_names() -> None:
    """Invalid loss and non-canonical restraint-weight names fail with clear ValueErrors."""
    chisqd = torch.tensor([1.0, 2.0], requires_grad=True)
    penalty = torch.tensor([0.5, 0.5])
    with pytest.raises(ValueError, match="unknown loss"):
        local.get_loss(chisqd, penalty, "mystery", "constant")
    for invalid_weight in ("mystery", "MIN_CHISQD", "Constant", "min", "chisqd_extra"):
        with pytest.raises(ValueError, match="unknown restraint weight type"):
            local.get_loss(chisqd, penalty, "sum", invalid_weight)


def test_dash_profile_fields_ignores_missing_crystal_source() -> None:
    """DASH profile fields are skipped when the crystal has no parsed data source."""
    crystal = SimpleNamespace(source=None)
    result = RunResult(
        external=np.zeros((1, 1)),
        internal=np.zeros((1, 1)),
        chisqd=np.array([1.0]),
        iteration=0,
    )
    local_postprocess.dash_profile_fields(crystal, result, torch.ones((1, 2)))
    assert result.profile_chisqd is None
    assert result.calculated_profile is None


def test_verbose_progress_reports_one_based_best_iteration(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verbose progress reports the best improvement at its 1-based iteration number."""
    values = iter([10.0, 12.0, 5.0])

    def fake_evaluate(
        tensors: chisqd_inputs.ChisqdInputs,
        profile_tensors: dict[str, Any] | None,
        po_tensors: local_preparation.POTensors | None,
        config: MinimiseConfig,
        *,
        prefer_atom_major: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the next scripted chi-squared value with grad enabled and dummy coordinates."""
        del tensors, profile_tensors, po_tensors, config, prefer_atom_major
        value = next(values)
        return (
            torch.tensor([value], requires_grad=True),
            torch.zeros((1, 1, 3)),
        )

    monkeypatch.setattr(local_loop, "evaluate_chisqd", fake_evaluate)
    config = _base_config(
        n_iterations=3,
        n_cooldown=1,
        learning_rate_schedule="constant",
        learning_rate=0.02,
        check_min=2,
        verbose=True,
        print_every=1,
    )
    external = torch.zeros((1, 1), requires_grad=True)
    internal = torch.zeros((1, 1), requires_grad=True)
    prepared = local_preparation.PreparedRun(
        tensors=_inputs(external=external, internal=internal),
        torsion_permutations=None,
        profile_tensors=None,
        restraint_inputs=None,
        prefer_atom_major=False,
        po_tensors=None,
        optimizer=torch.optim.SGD([external, internal], lr=0.02),
    )
    caplog.set_level("INFO", logger="gallop.optim.local.loop")
    forward = local_loop.run_forward_optimisation(config, prepared)
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 3
    assert "Best 10.0 in iter 0001" in messages[0]
    assert "Best 10.0 in iter 0001" in messages[1]
    assert "Best 5.0 in iter 0003" in messages[2]
    assert np.allclose(forward.result.chisqd, np.array([5.0]))


@pytest.mark.parametrize(
    ("n_iterations", "n_cooldown", "valid"),
    [
        (3, 1, True),
        (4, 1, True),
        (5, 1, True),
        (10, 8, True),
        (5, 0, False),
        (5, 4, False),
        (2, 1, False),
        (3, 0, False),
        (5, 5, False),
        (2, 2, False),
    ],
)
def test_one_cycle_window_validation_agrees_between_settings_and_local_config(
    n_iterations: int, n_cooldown: int, valid: bool
) -> None:
    """Settings validation and local-config resolution accept and reject the same 1cycle windows."""
    settings_error: str | None = None
    try:
        RunSettings(
            optimiser={
                "n_LO_iters": n_iterations,
                "n_cooldown": n_cooldown,
                "learning_rate_schedule": "1cycle",
            }
        )
    except ValidationError as exc:
        settings_error = str(exc)

    local_error: str | None = None
    try:
        _base_config(
            n_iterations=n_iterations,
            n_cooldown=n_cooldown,
            learning_rate_schedule="1cycle",
        )
    except ValueError as exc:
        local_error = str(exc)

    assert (settings_error is None) is valid
    assert (local_error is None) is valid
    assert (settings_error is None) == (local_error is None)
    if not valid:
        assert settings_error is not None
        assert local_error is not None
        shared_message = "n_cooldown >= 1 and at least 2 iterations outside cooldown"
        assert shared_message in settings_error
        assert shared_message in local_error


def test_resolve_config_dw_annealing_boost_precedence_and_noop() -> None:
    """Global additive DW boost resolves from overrides or settings and is a no-op without DW."""
    default = _base_config()
    assert default.model.dw_annealing_boost == 0.0
    assert default.model.dw_annealing_final_boost == 0.0
    explicit = _base_config(dw_annealing_boost=12.5)
    assert explicit.model.dw_annealing_boost == pytest.approx(12.5)
    assert explicit.model.dw_annealing_final_boost == 0.0
    explicit_final = _base_config(dw_annealing_boost=12.5, dw_annealing_final_boost=3.5)
    assert explicit_final.model.dw_annealing_final_boost == pytest.approx(3.5)
    enabled_settings = Settings(
        backend="reference",
        dw_annealing_enabled=True,
        dw_annealing_start_sigma=0.6,
        dw_annealing_end_sigma=0.25,
        dw_annealing_schedule="cosine",
    )
    configured = _base_config(settings=enabled_settings)
    assert configured.model.dw_annealing_boost == pytest.approx(
        dw_boost_from_sigma(0.6)
    )
    assert configured.model.dw_annealing_final_boost == pytest.approx(
        dw_boost_from_sigma(0.25)
    )
    no_dw = _base_config(
        settings=enabled_settings,
        include_dw_factors=False,
        dw_annealing_boost=12.5,
        dw_annealing_final_boost=3.5,
    )
    assert no_dw.model.dw_annealing_boost == 0.0
    assert no_dw.model.dw_annealing_final_boost == 0.0
    for value, match in (
        (-1.0, "dw_annealing_boost"),
        (float("nan"), "dw_annealing_boost"),
        (501.0, "dw_annealing_boost"),
    ):
        with pytest.raises(ValueError, match=match):
            _base_config(dw_annealing_boost=value)
    for value, match in (
        (-1.0, "dw_annealing_final_boost"),
        (float("nan"), "dw_annealing_final_boost"),
        (501.0, "dw_annealing_final_boost"),
    ):
        with pytest.raises(ValueError, match=match):
            _base_config(dw_annealing_final_boost=value)
    with pytest.raises(ValueError, match="must not exceed"):
        _base_config(dw_annealing_boost=5.0, dw_annealing_final_boost=10.0)
    with pytest.raises(ValueError, match="dw_annealing_schedule"):
        _base_config(
            settings=Settings(backend="reference", dw_annealing_schedule="bogus")
        )
    with pytest.raises(ValueError, match="sigma"):
        _base_config(
            settings=Settings(
                backend="reference",
                dw_annealing_enabled=True,
                dw_annealing_start_sigma=-0.1,
            )
        )

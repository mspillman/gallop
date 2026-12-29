"""Unit tests for the swarm update-rule collaborator."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from gallop.optim.settings import Settings
from gallop.optim.swarm.representation import SwarmConfig, SwarmRepresentation
from gallop.optim.swarm.updates import (
    compute_velocity_update,
    reset_state,
    resolve_inertia,
    select_global_best,
    update_best,
)


def _representation() -> SwarmRepresentation:
    """Angle-space representation for a one-translation synthetic structure."""
    crystal = SimpleNamespace(
        total_position_degrees_of_freedom=1,
        total_rotation_degrees_of_freedom=0,
        total_internal_degrees_of_freedom=0,
    )
    config = SwarmConfig.from_settings(
        Settings(pso_representation="angles", pso_quat_correct=False)
    )
    return SwarmRepresentation(crystal, config)


def test_resolve_inertia_variants() -> None:
    """Inertia resolution handles explicit values and named ranking strategies."""
    array_inertia = np.array([[0.3], [0.7]])
    assert resolve_inertia(0.5, np.array([1.0]), (0.4, 0.9), 2) == 0.5
    assert (
        resolve_inertia(array_inertia, np.array([1.0]), (0.4, 0.9), 2) is array_inertia
    )

    np.random.seed(5)
    random_inertia = resolve_inertia("random", np.array([1.0, 2.0, 3.0]), (0.4, 0.9), 3)
    np.random.seed(5)
    expected_random = np.random.uniform(0.4, 0.9, size=(3, 1))
    assert isinstance(random_inertia, np.ndarray)
    assert np.array_equal(random_inertia, expected_random)

    best = np.array([4.0, 1.0, 9.0])
    ranked = resolve_inertia("ranked", best, (0.0, 1.0), 3)
    assert isinstance(ranked, np.ndarray)
    assert np.allclose(ranked[:, 0], [2.0 / 3.0, 1.0 / 3.0, 1.0])

    r_ranked = resolve_inertia("r_ranked", best, (0.0, 1.0), 3)
    assert isinstance(r_ranked, np.ndarray)
    assert np.allclose(r_ranked[:, 0], [2.0 / 3.0, 1.0, 1.0 / 3.0])

    ranked_all = resolve_inertia("ranked_all", best, (0.0, 1.0), 3)
    assert isinstance(ranked_all, np.ndarray)
    assert np.allclose(ranked_all, ranked)


def test_resolve_inertia_ranks_non_involutive_ordering_correctly() -> None:
    """Ranked inertia assigns the lowest value to the lowest chisqd, not argsort order."""
    best = np.array([4.0, 1.0, 9.0, 2.0])
    ranked = resolve_inertia("ranked", best, (0.0, 1.0), 4)
    assert isinstance(ranked, np.ndarray)
    assert np.allclose(ranked[:, 0], [0.75, 0.25, 1.0, 0.5])
    reverse = resolve_inertia("r_ranked", best, (0.0, 1.0), 4)
    assert isinstance(reverse, np.ndarray)
    assert np.allclose(reverse[:, 0], [0.5, 1.0, 0.25, 0.75])


def test_resolve_inertia_rejects_unknown_and_constant_strategies() -> None:
    """Unsupported and value-less strategy names raise clear ValueErrors."""
    best = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="unknown inertia strategy"):
        resolve_inertia("mystery", best, (0.4, 0.9), 2)
    with pytest.raises(ValueError, match="constant.*numeric inertia value"):
        resolve_inertia("constant", best, (0.4, 0.9), 2)


def test_resolve_inertia_accepts_numeric_scalars_and_rejects_bool() -> None:
    """Integer and NumPy floating scalars become floats while bools raise ValueError."""
    best = np.array([1.0, 2.0])
    integer = resolve_inertia(1, best, (0.4, 0.9), 2)
    assert isinstance(integer, float)
    assert integer == 1.0
    np_integer = resolve_inertia(np.int64(2), best, (0.4, 0.9), 2)
    assert isinstance(np_integer, float)
    assert np_integer == 2.0
    np_float = resolve_inertia(np.float32(0.5), best, (0.4, 0.9), 2)
    assert isinstance(np_float, float)
    assert np_float == pytest.approx(0.5)
    with pytest.raises(ValueError, match="unknown inertia"):
        resolve_inertia(True, best, (0.4, 0.9), 2)
    with pytest.raises(ValueError, match="unknown inertia"):
        resolve_inertia([0.5], best, (0.4, 0.9), 2)  # type: ignore[arg-type]


def test_resolve_inertia_rankings_handle_zero_and_duplicate_minima() -> None:
    """Zero and tied minimum chi-squared values rank without divide warnings."""
    best = np.array([0.0, 0.0, 1.0, 4.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ranked = resolve_inertia("ranked", best, (0.0, 1.0), 4)
        r_ranked = resolve_inertia("r_ranked", best, (0.0, 1.0), 4)
    assert isinstance(ranked, np.ndarray)
    assert isinstance(r_ranked, np.ndarray)
    assert ranked.shape == (4, 1)
    assert r_ranked.shape == (4, 1)
    assert sorted(ranked[:, 0].tolist()) == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert sorted(r_ranked[:, 0].tolist()) == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert sorted(ranked[:2, 0].tolist()) == pytest.approx([0.25, 0.5])
    assert sorted(r_ranked[:2, 0].tolist()) == pytest.approx([0.75, 1.0])


def test_compute_velocity_update_matches_seeded_formula() -> None:
    """The velocity update matches the PSO equation under the representation layout."""
    rep = _representation()
    np.random.seed(17)
    r1 = np.random.uniform(0, 1, size=(1, 1))
    r2 = np.random.uniform(0, 1, size=(1, 1))
    expected = 1.2 * r1 * 0.25 + 0.7 * r2 * 0.5
    np.random.seed(17)
    out = compute_velocity_update(
        rep,
        previous_velocity=np.array([[0.0]]),
        position=np.array([[0.0]]),
        particle_best_pos=np.array([[0.5]]),
        global_best_pos=np.array([[0.25]]),
        best_chisqd=np.array([1.0]),
        inertia=0.5,
        c1=1.2,
        c2=0.7,
        use_matrix=True,
        col_period=np.array([1.0]),
        quat_slices=None,
    )
    assert np.allclose(out, expected)


def test_select_global_best_and_update_best() -> None:
    """Global-best selection picks the first minimum; update_best keeps improvements only."""
    particle_best = np.array([[10.0], [3.0], [5.0]])
    chisqd = np.array([2.0, 1.0, 1.0])
    assert np.array_equal(select_global_best(particle_best, chisqd), [3.0])

    position = np.array([[1.0, 2.0], [3.0, 4.0]])
    best_position = np.zeros((2, 2))
    best_chisqd = np.array([10.0, 10.0])
    update_best(np.array([12.0, 5.0]), position, best_position, best_chisqd)
    assert best_chisqd.tolist() == [10.0, 5.0]
    assert best_position[0].tolist() == [0.0, 0.0]
    assert best_position[1].tolist() == [3.0, 4.0]


def test_select_global_best_returns_consistent_single_particle_shape() -> None:
    """Unique and tied minima both return one particle row with shape (n_dof,)."""
    particle_best = np.array([[10.0, 1.0], [3.0, 4.0], [5.0, 6.0]])
    unique = select_global_best(particle_best, np.array([2.0, 1.0, 3.0]))
    tied = select_global_best(particle_best, np.array([2.0, 1.0, 1.0]))
    assert unique.shape == (2,)
    assert tied.shape == (2,)
    assert np.array_equal(unique, [3.0, 4.0])
    assert np.array_equal(tied, [3.0, 4.0])


def test_reset_state_clears_run_state() -> None:
    """Reset clears per-run best, velocity, progress and subswarm bookkeeping."""
    state = SimpleNamespace(
        particle_best_position=np.ones((2, 2)),
        velocity=np.ones((2, 2)),
        swarm_progress=[[1.0]],
        best_subswarm_chisqd=[1.0],
    )
    reset_state(state)
    assert state.particle_best_position is None
    assert state.velocity is None
    assert state.swarm_progress == []
    assert state.best_subswarm_chisqd == []

"""Fixed-seed initial-state, trajectory and result regression tests for Swarm.

Expected state arrays are recorded in ``tests/baselines/swarm_regression.json``.
The initial sampled coordinates are checked by exact digest; trajectory states
are compared with a tight floating-point tolerance because different CPU SIMD
dispatches and NumPy builds can differ by a few ULPs in transcendental inverse
trigonometry (for example ``arctan2`` in the sin/cos representation). Haar-seeded
initialisation and uniform sampling are seeded from the global RNG; the non-Haar
Latin-hypercube path is unseeded by construction and is therefore excluded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix
from gallop.optim import Swarm, seed_everything
from gallop.optim.settings import Settings

_BASELINE_PATH = (
    Path(__file__).resolve().parents[1] / "baselines" / "swarm_regression.json"
)
_EXPECTED: dict[str, dict[str, object]] = json.loads(
    _BASELINE_PATH.read_text(encoding="utf-8")
)
_TRAJECTORY_TOLERANCE = 1e-12


def _digest(*arrays: np.ndarray) -> str:
    """Return a SHA-256 digest over shapes and contiguous float64 bytes."""
    h = hashlib.sha256()
    for array in arrays:
        arr = np.asarray(array, dtype=np.float64)
        h.update(str(arr.shape).encode())
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _settings(**overrides: object) -> Settings:
    """Build explicit PSO settings for regression cases."""
    base: dict[str, object] = {
        "pso_representation": "angles",
        "pso_quat_correct": True,
        "pso_haar_init": True,
        "pso_asu": True,
        "pso_perm": False,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _structure(data_dir: Path) -> Crystal:
    """Build the repo-owned Famotidine structure with one Z-matrix."""
    structure = Crystal(name="Famotidine", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def _run_case(
    data_dir: Path,
    *,
    settings: Settings,
    n_iter: int,
    n_particles: int = 8,
    n_swarms: int = 2,
    method: str = "latin",
    inertia: str = "ranked",
    global_update: bool = False,
    global_update_freq: int = 10,
) -> dict[str, object]:
    """Seed, sample, run deterministic synthetic updates and digest the state."""
    seed_everything(1234)
    structure = _structure(data_dir)
    swarm = Swarm(
        structure,
        n_particles=n_particles,
        n_swarms=n_swarms,
        settings=settings,
        inertia=inertia,
        global_update=global_update,
        global_update_freq=global_update_freq,
    )
    external, internal = swarm.get_initial_positions(method=method)
    ext = np.asarray(external, float)
    internal_arr = np.asarray(internal, float)
    initial = _digest(ext, internal_arr)
    rng = np.random.default_rng(99)
    for iteration in range(n_iter):
        ext = ext + rng.uniform(-0.02, 0.02, size=ext.shape)
        internal_arr = internal_arr + rng.uniform(-0.05, 0.05, size=ext.shape)
        chisqd = (
            np.abs(ext).sum(axis=1)
            + np.abs(internal_arr).sum(axis=1)
            + 0.1 * np.arange(ext.shape[0])
        )
        ext, internal_arr = swarm.update_position(
            external=ext,
            internal=internal_arr,
            chisqd=chisqd,
            run=iteration,
            global_update=False,
            verbose=False,
        )
        ext = np.asarray(ext, float)
        internal_arr = np.asarray(internal_arr, float)
    return {
        "initial": initial,
        "final_external": ext,
        "final_internal": internal_arr,
        "position": np.asarray(swarm.position),
        "velocity": np.asarray(swarm.velocity),
        "pbest_pos": np.asarray(swarm.particle_best_position),
        "best": np.asarray(swarm.best_chisqd),
        "progress": list(swarm.best_subswarm_chisqd),
        "progress_len": len(swarm.swarm_progress),
    }


@pytest.mark.parametrize("case", sorted(_EXPECTED), ids=sorted(_EXPECTED))
def test_fixed_seed_state_and_trajectory_digests(data_dir: Path, case: str) -> None:
    """Seeded initial state is exact and trajectories match a tight tolerance."""
    expected = _EXPECTED[case]
    settings_by_case = {
        "default_angles_asu": _settings(),
        "sincos_quat_asu": _settings(
            pso_representation="sincos", pso_quat_correct=True, pso_asu=True
        ),
        "sincos_noquat_noasu": _settings(
            pso_representation="sincos", pso_quat_correct=False, pso_asu=False
        ),
        "uniform_haar_false": _settings(
            pso_representation="angles",
            pso_quat_correct=False,
            pso_haar_init=False,
            pso_asu=False,
        ),
        "global_update_ranked_all": _settings(pso_asu=False),
    }
    kwargs: dict[str, object] = {}
    if case == "uniform_haar_false":
        kwargs.update(method="uniform", n_iter=1)
    elif case == "global_update_ranked_all":
        kwargs.update(
            inertia="ranked_all",
            n_iter=2,
            global_update=True,
            global_update_freq=2,
        )
    else:
        kwargs.update(n_iter=2)
    actual = _run_case(
        data_dir,
        settings=settings_by_case[case],
        **kwargs,  # type: ignore[arg-type]
    )
    assert actual["initial"] == expected["initial"], f"{case}.initial"
    for key in (
        "final_external",
        "final_internal",
        "position",
        "velocity",
        "pbest_pos",
        "best",
    ):
        np.testing.assert_allclose(
            np.asarray(actual[key], dtype=np.float64),
            np.asarray(expected[key], dtype=np.float64),
            rtol=_TRAJECTORY_TOLERANCE,
            atol=_TRAJECTORY_TOLERANCE,
            err_msg=f"{case}.{key}",
        )
    assert actual["progress_len"] == expected["progress_len"], f"{case}.progress_len"
    np.testing.assert_allclose(
        np.asarray(actual["progress"], dtype=np.float64),
        np.asarray(expected["progress"], dtype=np.float64),
        rtol=_TRAJECTORY_TOLERANCE,
        atol=_TRAJECTORY_TOLERANCE,
        err_msg=f"{case}.progress",
    )


def test_optimiser_has_no_cif_writer_method() -> None:
    """CIF writing lives in the IO result writer, not on the Swarm optimiser."""
    assert not hasattr(Swarm, "get_CIF_of_best")

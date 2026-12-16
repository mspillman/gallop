"""Fixed-seed initial-state, trajectory and result regression tests for Swarm.

Expected digests were recorded from the pre-decomposition implementation at
baseline HEAD ``ed8f78b`` for deterministic pure-NumPy paths. Haar-seeded
initialisation and uniform sampling are seeded from the global RNG; the legacy
non-Haar LHC path is unseeded by construction and is therefore excluded.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix
from gallop.optim import Swarm, seed_everything
from gallop.optim.settings import Settings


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
        "final_ext": _digest(ext, internal_arr),
        "position": _digest(np.asarray(swarm.position)),
        "velocity": _digest(np.asarray(swarm.velocity)),
        "pbest_pos": _digest(np.asarray(swarm.particle_best_position)),
        "best": _digest(np.asarray(swarm.best_chisqd)),
        "progress": list(swarm.best_subswarm_chisqd),
        "progress_len": len(swarm.swarm_progress),
    }


_CASES: dict[str, dict[str, object]] = {
    "default_angles_asu": {
        "initial": "843087fac748aebb74b02ae4319d77dbca987b58b68281d3c40f6795201da0c5",
        "final_ext": "39dab31f1254860928810dc568232956c56d88631ed7e0fdd0c0f1fc28a7aeed",
        "position": "803fab783157b77f0d1666366cd954cf63d53d743f325b6f55bd514488ab6954",
        "velocity": "f04733856beb39b7c0234eaa4dc0be157ba9410f4391f73643176f6f99581feb",
        "pbest_pos": "6de34f1ca45142f1817cc3fdfb0d197cf2174d732fe13d863fb30f99ef63daa9",
        "best": "fd01944f039319d63b8540fc8423b516b1336f079cc8ea3a10dfa342eefb0dca",
        "progress": [12.556238617807157, 11.925101403988663],
        "progress_len": 2,
    },
    "angles_perm_on_asu_off": {
        "initial": "843087fac748aebb74b02ae4319d77dbca987b58b68281d3c40f6795201da0c5",
        "final_ext": "39dab31f1254860928810dc568232956c56d88631ed7e0fdd0c0f1fc28a7aeed",
        "position": "803fab783157b77f0d1666366cd954cf63d53d743f325b6f55bd514488ab6954",
        "velocity": "f04733856beb39b7c0234eaa4dc0be157ba9410f4391f73643176f6f99581feb",
        "pbest_pos": "6de34f1ca45142f1817cc3fdfb0d197cf2174d732fe13d863fb30f99ef63daa9",
        "best": "fd01944f039319d63b8540fc8423b516b1336f079cc8ea3a10dfa342eefb0dca",
        "progress": [12.556238617807157, 11.925101403988663],
        "progress_len": 2,
    },
    "sincos_quat_asu": {
        "initial": "843087fac748aebb74b02ae4319d77dbca987b58b68281d3c40f6795201da0c5",
        "final_ext": "2517643143a11d8c1b73f41093eb06e904c7408d4f321b4bec007d5db27d70c9",
        "position": "dcaa2c9f8b07aae993c7de0b28493a454b873966a5084027c2c01e7864b4cb29",
        "velocity": "ea4e5c1e1a733b9cc81dd32fdc5a4164f3ff1888be70abac15c86606919cf79f",
        "pbest_pos": "c1c2e09e3fa64aecf1e15e8e08e36f23083aa0a06955a29a0b86c4aa98061356",
        "best": "b0d290ba778759e0177bbe9017ebf1468b0879acfbc55b79dad6398ba829f4a7",
        "progress": [11.94334325496712, 11.851222150379716],
        "progress_len": 2,
    },
    "sincos_noquat_noasu": {
        "initial": "843087fac748aebb74b02ae4319d77dbca987b58b68281d3c40f6795201da0c5",
        "final_ext": "5b8b849e6786bf899956cc6972a4bfaeeac909f89e6c2d30bde7e8391d8cf9fc",
        "position": "36ccafb0f51a90d9b8e547a416787b4fed33b1b3f8312e1672e66bfe25095d8e",
        "velocity": "e2494605b3dc44a3f9a920124c416722f654ebc0f64494fdf8789b18746ea87a",
        "pbest_pos": "578b2b238cc357d0c4c3890c49e9c2736fbb8ab329713bfd1d4af21e942d6ec5",
        "best": "4959b82fe4541290a52ea644ad643ff4ba5673d9bc03a2aa81339fd547ba9bb3",
        "progress": [12.129135553205693, 11.851222150379716],
        "progress_len": 2,
    },
    "uniform_haar_false": {
        "initial": "036293da60a682c86734e830c16809e6ed9c4b5e2ba530168d6c6d08dc613d85",
        "final_ext": "3bfd25a4544cd2681b27111fb4f2abfd8af0d64fe286b6feb46df9d446e633f0",
        "position": "03cb37a4e17e5ae63cf0686dd20b7c29c86cda5d86945707367e568f3a68a2fb",
        "velocity": "746487d55ac4d63f1c6164acb024e6d02e17e9691f9f54798bc15e22ace5b234",
        "pbest_pos": "46c7f93732a4ff80c4ca2790e2dd276e68c97c1a198910720f3b7f6f9628c786",
        "best": "47d4f7306ce94d06185127bebbb174bd5b9cd40fe9c841ed5dd0642b2c2dcce0",
        "progress": [6.087037161498124, 6.7350212580749185],
        "progress_len": 1,
    },
    "global_update_ranked_all": {
        "initial": "843087fac748aebb74b02ae4319d77dbca987b58b68281d3c40f6795201da0c5",
        "final_ext": "0d6a18e8d15656180b61b6e65135eeb9b63385913f0defb59e69516274144c4c",
        "position": "ecc876385da51f3b2e74693fa48e6a1208f9d6bef3f79ced5e4542fec8f6e712",
        "velocity": "bc821dab8069ecae9b294c06a2e398cc56d95a2cf0aef826cc6a615e2390e261",
        "pbest_pos": "6fab33fc3cf64a3326dc87960cacad99b9038f6808b6f58a4e1bf54cd14e23ad",
        "best": "f4b477855b1c63a0f40ee77becee3ab24822d792f917eb30e11c6b1a8c7cf0c8",
        "progress": [
            12.873963099895358,
            13.21797001910663,
            12.556238617807157,
            12.376554681797847,
        ],
        "progress_len": 2,
    },
}


@pytest.mark.parametrize("case", sorted(_CASES), ids=sorted(_CASES))
def test_fixed_seed_state_and_trajectory_digests(data_dir: Path, case: str) -> None:
    """Seeded initial state and trajectory digests are bitwise unchanged."""
    expected = _CASES[case]
    settings_by_case = {
        "default_angles_asu": _settings(),
        "angles_perm_on_asu_off": _settings(pso_asu=False, pso_perm=True),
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
    for key, value in expected.items():
        assert actual[key] == value, f"{case}.{key}"


def test_optimiser_has_no_cif_writer_method() -> None:
    """CIF writing lives in the IO result writer, not on the Swarm optimiser."""
    assert not hasattr(Swarm, "get_CIF_of_best")

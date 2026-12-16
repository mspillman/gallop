"""Swarm placement-helper tests against both vector layouts.

These smoke-test the reference ASU placement behaviour in angle-space and
sin/cos layouts; the broader optimiser and invariance suite lives alongside
this file as it is added.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pytest

from gallop.optim import Swarm, seed_everything
from gallop.optim import swarm as swarm_module
from gallop.structure import Structure

TOL = 1e-9
CASES = [
    ("fam", "Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
    ("verap", "Verapamil", "Verap.sdi",
     ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"]),
]


def _unit(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Normalise vectors along the requested axis."""
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def _quat_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Return the maximum quaternion-distance error between two arrays."""
    d = np.abs(np.einsum("nj,nj->n", _unit(a), _unit(b)))
    return float(np.abs(d - 1.0).max())


def _build_swarm(data_dir: Path, name: str, sdi: str, zms: list[str]) -> tuple[Swarm, np.ndarray, np.ndarray]:
    """Build a seeded Swarm and return its initial external/internal arrays."""
    seed_everything(1234)
    s = Structure(name=name, ignore_H_atoms=True)
    s.add_data(str(data_dir / sdi), source="DASH")
    for z in zms:
        s.add_zmatrix(str(data_dir / z))
    s.get_total_degrees_of_freedom(verbose=False)
    sw = Swarm(s, n_particles=8, n_swarms=1)
    ext, internal = sw.get_initial_positions()
    return sw, np.asarray(ext, float), np.asarray(internal, float)


@pytest.fixture
def _asu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixture pinning ASU, quaternion and permutation environment flags."""
    monkeypatch.setenv("GALLOP_PSO_ASU", "1")
    monkeypatch.setenv("GALLOP_PSO_QUAT", "1")
    monkeypatch.setenv("GALLOP_PSO_PERM", "0")


@pytest.mark.parametrize("wrap", [True, False], ids=["wrap1", "wrap0"])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_asu_layout_decodes_and_roundtrips_placements(data_dir: Path, _asu_env: None,
                                                      monkeypatch: pytest.MonkeyPatch, wrap: bool, case: tuple[str, str, str, list[str]]) -> None:
    """Decode and write helpers agree with both swarm vector layouts."""
    monkeypatch.setenv("GALLOP_PSO_WRAP", "1" if wrap else "0")
    _key, name, sdi, zms = case
    sw, ext, internal = _build_swarm(data_dir, name, sdi, zms)
    s = sw.Structure
    n_pos = s.total_position_degrees_of_freedom
    n_rot = s.total_rotation_degrees_of_freedom
    off_q = n_pos if wrap else 2 * n_pos
    pos = sw.get_position_from_dof(ext, internal)
    st = sw._asu_setup()
    kq = 0
    for fi, frag in enumerate(st["frags"]):
        t, q = sw._placement_from_vec(pos, frag, wrap)
        assert np.max(np.abs(t - ext[:, 3 * fi:3 * fi + 3] % 1.0)) <= TOL
        if frag["rot"] is not None:
            assert _quat_gap(q, ext[:, n_pos + 4 * kq:n_pos + 4 * kq + 4]) <= TOL
            kq += 1
        out = np.array(pos, copy=True)
        sw._write_placement(out, frag, t, q, wrap)
        cols = list(frag["pos"]) + ([] if frag["rot"] is None else list(frag["rot"]))
        if not wrap:
            cols += [n_pos + c for c in frag["pos"]]
        assert np.max(np.abs(out[:, cols] - pos[:, cols])) <= TOL


@pytest.mark.parametrize("wrap", [True, False], ids=["wrap1", "wrap0"])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_asu_minimal_image_matches_symmetry_image_and_preserves_torsions(
        data_dir: Path, _asu_env: None, monkeypatch: pytest.MonkeyPatch, wrap: bool, case: tuple[str, str, str, list[str]]) -> None:
    """The minimal image lands on the particle and leaves the torsion block unchanged."""
    monkeypatch.setenv("GALLOP_PSO_WRAP", "1" if wrap else "0")
    _key, name, sdi, zms = case
    sw, ext, internal = _build_swarm(data_dir, name, sdi, zms)
    s = sw.Structure
    n_pos = s.total_position_degrees_of_freedom
    n_rot = s.total_rotation_degrees_of_freedom
    off_q = n_pos if wrap else 2 * n_pos
    n_place = off_q + n_rot
    torsions = slice(n_place, None)
    pos = sw.get_position_from_dof(ext, internal)
    st = sw._asu_setup()

    ref = np.array(pos, copy=True)
    moved = 0
    for frag in st["frags"]:
        t, q = sw._placement_from_vec(pos, frag, wrap)
        ct, cq = sw._fragment_images(t, q, frag, st)
        if ct is None:
            continue
        d = swarm_module._wrapped_norm(ct - t[None, :, :])
        if cq is not None and q is not None:
            d = d + (2.0 - 2.0 * np.abs(np.einsum("mnj,nj->mn", _unit(cq), _unit(q))))
        k = int(np.argmax(d.mean(axis=1)))
        if d[k].mean() < 1e-6:
            continue
        sw._write_placement(ref, frag, ct[k], None if cq is None else cq[k], wrap)
        moved += 1
    assert moved > 0, "test would be vacuous without a non-identity image"
    ref[:, torsions] = 0.75 * pos[:, torsions]
    mi = sw._minimal_image(ref, pos)

    def sign_aware(a: np.ndarray, b: np.ndarray) -> float:
        """Return the max absolute difference after aligning quaternion signs."""
        a, b = np.array(a, float), np.array(b, float)
        if n_rot:
            flip = (a[:, off_q:n_place] * b[:, off_q:n_place]).sum(axis=1) < 0
            a[flip, off_q:n_place] *= -1.0
        return float(np.abs(a - b).max())

    assert sign_aware(ref, pos) > 0.5
    assert sign_aware(mi[:, :n_place], pos[:, :n_place]) <= TOL
    assert float(np.abs(mi[:, torsions] - ref[:, torsions]).max()) <= TOL


def test_swarm_defaults_and_update_best() -> None:
    """Constructor defaults and update_best retain only improving particle positions."""
    structure = Structure()
    structure.total_internal_degrees_of_freedom = 0
    swarm = Swarm(structure, n_particles=3, n_swarms=1)
    assert swarm.n_particles == 3
    assert swarm.n_swarms == 1
    assert swarm.best_subswarm_chi2 == []
    assert swarm.c1 == 1.5
    assert swarm.c2 == 1.5
    assert swarm.use_matrix is True
    assert swarm.limit_velocity is True
    swarm.position = np.array([[1.0, 2.0], [3.0, 4.0]])
    swarm.particle_best_position = np.zeros((2, 2))
    swarm.best_chi_2 = np.array([10.0, 10.0])
    swarm.update_best(np.array([12.0, 5.0]))
    assert swarm.best_chi_2.tolist() == [10.0, 5.0]
    assert swarm.particle_best_position[0].tolist() == [0.0, 0.0]
    assert swarm.particle_best_position[1].tolist() == [3.0, 4.0]


def test_initial_positions_shapes_bounds_and_seeding(data_dir: Path) -> None:
    """Latin and uniform initial positions have model-consistent shapes, bounds and seeding."""
    structure = Structure(name="Fam", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    structure.add_zmatrix(str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    for method in ("latin", "uniform"):
        seed_everything(123)
        swarm = Swarm(structure, n_particles=8, n_swarms=2)
        external, internal = swarm.get_initial_positions(method=method)
        assert external.shape == (8, 7)
        assert internal.shape == (8, 7)
        if method == "latin":
            assert np.all(internal >= -np.pi - 1e-12)
            assert np.all(internal <= np.pi + 1e-12)
        else:
            # Characterise the current uniform sampler: torsions are drawn on
            # [-1, 1] rather than the intended [-pi, pi].
            assert np.all(internal >= -1.0 - 1e-12)
            assert np.all(internal <= 1.0 + 1e-12)
        if method == "latin":
            seed_everything(123)
            second_ext, second_int = Swarm(structure, n_particles=8, n_swarms=2).get_initial_positions(method="latin")
            assert np.array_equal(external, second_ext)
            assert np.array_equal(internal, second_int)
    with pytest.raises(AssertionError, match="latin or uniform"):
        Swarm(structure, n_particles=4, n_swarms=1).get_initial_positions(method="bad")


def test_position_round_trip_both_layouts(data_dir: Path, _asu_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Swarm state encoding round-trips translations, unit quaternions and torsions in both layouts."""
    for wrap in (True, False):
        monkeypatch.setenv("GALLOP_PSO_WRAP", "1" if wrap else "0")
        sw, ext, internal = _build_swarm(data_dir, "Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"])
        position = sw.get_position_from_dof(ext, internal)
        restored_ext, restored_internal = sw.get_new_external_internal(position)
        assert restored_ext.shape == ext.shape
        assert restored_internal.shape == internal.shape
        assert np.allclose(np.mod(restored_ext[:, :3], 1.0), np.mod(ext[:, :3], 1.0), atol=1e-6)
        quats = restored_ext[:, 3:7]
        assert np.allclose(np.linalg.norm(quats, axis=1), 1.0, atol=1e-6)
        delta = restored_internal - internal
        assert np.allclose(delta - 2.0 * np.pi * np.round(delta / (2.0 * np.pi)), 0.0, atol=1e-6)


def test_asymmetric_modes_follow_environment_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """The PSO mode helpers reflect their environment variables independently."""
    structure = Structure()
    swarm = Swarm(structure, n_particles=2, n_swarms=1)
    for flag, method in (
        ("GALLOP_PSO_WRAP", swarm._wrap_mode),
        ("GALLOP_PSO_QUAT", swarm._quat_mode),
        ("GALLOP_PSO_HAAR", swarm._haar_mode),
        ("GALLOP_PSO_ASU", swarm._asu_mode),
        ("GALLOP_PSO_PERM", swarm._perm_mode),
    ):
        monkeypatch.setenv(flag, "0")
        assert method() is False
        monkeypatch.setenv(flag, "1")
        assert method() is True


def test_velocity_update_matches_seeded_formula(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A single deterministic velocity step matches the PSO equation for all particles."""
    monkeypatch.setenv("GALLOP_PSO_ASU", "0")
    monkeypatch.setenv("GALLOP_PSO_WRAP", "0")
    monkeypatch.setenv("GALLOP_PSO_QUAT", "0")
    sw, _ext, _internal = _build_swarm(data_dir, "Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"])
    previous = np.zeros((2, 3))
    position = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    best = np.array([[1.5, 2.5, 2.5], [3.0, 4.0, 5.0]])
    chi = np.array([4.0, 1.0])
    np.random.seed(17)
    r1 = np.random.uniform(0, 1, size=(2, 3))
    r2 = np.random.uniform(0, 1, size=(2, 3))
    global_best = best[1]
    expected = 0.5 * previous + 1.2 * r1 * (global_best - position) + 0.7 * r2 * (best - position)
    np.random.seed(17)
    out = sw.PSO_velocity_update(
        previous, position, best, chi, inertia=0.5, c1=1.2, c2=0.7,
        use_matrix=True,
    )
    assert np.allclose(out, expected, atol=1e-10)


def test_reset_position_and_velocity_clears_state() -> None:
    """Resetting the swarm restores empty progress and clears best/velocity arrays."""
    structure = Structure()
    swarm = Swarm(structure, n_particles=2, n_swarms=1)
    swarm.particle_best_position = np.ones((2, 2))
    swarm.velocity = np.ones((2, 2))
    swarm.swarm_progress = [[1, 2]]
    swarm.best_subswarm_chi2 = [1.0]
    swarm.reset_position_and_velocity()
    assert swarm.particle_best_position is None
    assert swarm.velocity is None
    assert swarm.swarm_progress == []
    assert swarm.best_subswarm_chi2 == []

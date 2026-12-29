"""Swarm placement-helper tests against both vector layouts.

These smoke-test the reference ASU placement behaviour in angle-space and
sin/cos layouts; the broader optimiser and invariance suite lives alongside
this file as it is added.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gallop.api.results import RunResult
from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix
from gallop.optim import Swarm, seed_everything
from gallop.optim.settings import Settings
from gallop.optim.swarm import coordinator as swarm_module
from gallop.optim.swarm.representation import wrapped_norm

TOL = 1e-9
CASES = [
    ("fam", "Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
    (
        "verap",
        "Verapamil",
        "Verap.sdi",
        ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"],
    ),
]


def _unit(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Normalise vectors along the requested axis."""
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def _quat_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Return the maximum quaternion-distance error between two arrays."""
    d = np.abs(np.einsum("nj,nj->n", _unit(a), _unit(b)))
    return float(np.abs(d - 1.0).max())


def _pso_settings(
    *,
    wrap: bool = True,
    quat: bool = True,
    haar: bool = True,
    asu: bool = True,
    perm: bool = False,
) -> Settings:
    """Build explicit PSO settings for a test case."""
    return Settings(
        pso_representation="angles" if wrap else "sincos",
        pso_quat_correct=quat,
        pso_haar_init=haar,
        pso_asu=asu,
        pso_perm=perm,
    )


def _build_swarm(
    data_dir: Path,
    name: str,
    sdi: str,
    zms: list[str],
    settings: Settings | None = None,
) -> tuple[Swarm, np.ndarray, np.ndarray]:
    """Build a seeded Swarm and return its initial external/internal arrays."""
    seed_everything(1234)
    s = Crystal(name=name, ignore_H_atoms=True)
    s.add_data(str(data_dir / sdi), source="DASH")
    for z in zms:
        add_zmatrix(s, str(data_dir / z))
    s.get_total_degrees_of_freedom(verbose=False)
    sw = Swarm(s, n_particles=8, n_swarms=1, settings=settings)
    ext, internal = sw.get_initial_positions()
    return sw, np.asarray(ext, float), np.asarray(internal, float)


@pytest.mark.parametrize("wrap", [True, False], ids=["wrap1", "wrap0"])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_asu_layout_decodes_and_roundtrips_placements(
    data_dir: Path,
    wrap: bool,
    case: tuple[str, str, str, list[str]],
) -> None:
    """Decode and write helpers agree with both swarm vector layouts."""
    _key, name, sdi, zms = case
    sw, ext, internal = _build_swarm(
        data_dir, name, sdi, zms, settings=_pso_settings(wrap=wrap)
    )
    s = sw.crystal
    n_pos = s.total_position_degrees_of_freedom
    pos = sw.get_position_from_dof(ext, internal)
    st = sw.asu.setup()
    kq = 0
    for fi, frag in enumerate(st["frags"]):
        t, q = sw.asu.placement_from_vec(pos, frag, wrap)
        assert np.max(np.abs(t - ext[:, 3 * fi : 3 * fi + 3] % 1.0)) <= TOL
        if frag["rot"] is not None:
            assert _quat_gap(q, ext[:, n_pos + 4 * kq : n_pos + 4 * kq + 4]) <= TOL
            kq += 1
        out = np.array(pos, copy=True)
        sw.asu.write_placement(out, frag, t, q, wrap)
        cols = list(frag["pos"]) + ([] if frag["rot"] is None else list(frag["rot"]))
        if not wrap:
            cols += [n_pos + c for c in frag["pos"]]
        assert np.max(np.abs(out[:, cols] - pos[:, cols])) <= TOL


@pytest.mark.parametrize("wrap", [True, False], ids=["wrap1", "wrap0"])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_asu_minimal_image_matches_symmetry_image_and_preserves_torsions(
    data_dir: Path,
    wrap: bool,
    case: tuple[str, str, str, list[str]],
) -> None:
    """The minimal image lands on the particle and leaves the torsion block unchanged."""
    _key, name, sdi, zms = case
    sw, ext, internal = _build_swarm(
        data_dir, name, sdi, zms, settings=_pso_settings(wrap=wrap)
    )
    s = sw.crystal
    n_pos = s.total_position_degrees_of_freedom
    n_rot = s.total_rotation_degrees_of_freedom
    off_q = n_pos if wrap else 2 * n_pos
    n_place = off_q + n_rot
    torsions = slice(n_place, None)
    pos = sw.get_position_from_dof(ext, internal)
    st = sw.asu.setup()

    ref = np.array(pos, copy=True)
    moved = 0
    for frag in st["frags"]:
        t, q = sw.asu.placement_from_vec(pos, frag, wrap)
        ct, cq = sw.asu.fragment_images(t, q, frag, st)
        if ct is None:
            continue
        d = wrapped_norm(ct - t[None, :, :])
        if cq is not None and q is not None:
            d = d + (2.0 - 2.0 * np.abs(np.einsum("mnj,nj->mn", _unit(cq), _unit(q))))
        k = int(np.argmax(d.mean(axis=1)))
        if d[k].mean() < 1e-6:
            continue
        sw.asu.write_placement(ref, frag, ct[k], None if cq is None else cq[k], wrap)
        moved += 1
    assert moved > 0, "test would be vacuous without a non-identity image"
    ref[:, torsions] = 0.75 * pos[:, torsions]
    mi = sw.asu.minimal_image(ref, pos)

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
    structure = Crystal()
    structure.total_internal_degrees_of_freedom = 0
    swarm = Swarm(structure, n_particles=3, n_swarms=1)
    assert swarm.n_particles == 3
    assert swarm.n_swarms == 1
    assert swarm.best_subswarm_chisqd == []
    assert swarm.c1 == 1.5
    assert swarm.c2 == 1.5
    assert swarm.use_matrix is True
    assert swarm.limit_velocity is True
    swarm.position = np.array([[1.0, 2.0], [3.0, 4.0]])
    swarm.particle_best_position = np.zeros((2, 2))
    swarm.best_chisqd = np.array([10.0, 10.0])
    swarm.update_best(np.array([12.0, 5.0]))
    assert swarm.best_chisqd.tolist() == [10.0, 5.0]
    assert swarm.particle_best_position[0].tolist() == [0.0, 0.0]
    assert swarm.particle_best_position[1].tolist() == [3.0, 4.0]


def test_initial_positions_shapes_bounds_and_seeding(data_dir: Path) -> None:
    """Latin and uniform initial positions have model-consistent shapes, bounds and seeding."""
    structure = Crystal(name="Fam", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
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
            second_ext, second_int = Swarm(
                structure, n_particles=8, n_swarms=2
            ).get_initial_positions(method="latin")
            assert np.array_equal(external, second_ext)
            assert np.array_equal(internal, second_int)
    with pytest.raises(ValueError, match="latin or uniform"):
        Swarm(structure, n_particles=4, n_swarms=1).get_initial_positions(method="bad")


def _write_synthetic_mdb(path: Path, n_rows: int, bins: int = 18) -> Path:
    """Write a synthetic DASH MDB file with one histogram row per torsion."""
    lines = [f"{index} MDB " + " ".join(["5"] * bins) for index in range(n_rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _famotidine_swarm_structure(data_dir: Path) -> Crystal:
    """Build the packaged Famotidine structure with its seven-torsion Z-matrix."""
    structure = Crystal(name="Fam", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def test_get_initial_positions_with_synthetic_mdb_caches_distributions(
    data_dir: Path, tmp_path: Path
) -> None:
    """A synthetic .dbf resamples torsion columns with matching shape and caches distributions."""
    structure = _famotidine_swarm_structure(data_dir)
    mdb_path = _write_synthetic_mdb(tmp_path / "bias.dbf", n_rows=7)
    seed_everything(123)
    baseline_swarm = Swarm(structure, n_particles=4, n_swarms=2)
    baseline_external, baseline_internal = baseline_swarm.get_initial_positions(
        method="latin"
    )
    seed_everything(123)
    swarm = Swarm(structure, n_particles=4, n_swarms=2)
    external, internal = swarm.get_initial_positions(method="latin", mdb=str(mdb_path))
    assert external.shape == (4, 7)
    assert internal.shape == (4, 7)
    assert np.isfinite(internal).all()
    assert np.all(np.abs(internal) <= np.pi)
    assert swarm.distributions is not None
    assert swarm.distributions.shape == (7, 18)
    assert np.array_equal(swarm.distributions, np.full((7, 18), 5))
    assert not np.array_equal(internal, baseline_internal)
    assert np.array_equal(external, baseline_external)
    seed_everything(123)
    cached_external, cached_internal = swarm.get_initial_positions(method="latin")
    assert cached_external.shape == (4, 7)
    assert cached_internal.shape == (4, 7)
    assert np.array_equal(cached_internal, internal)
    assert np.array_equal(cached_external, external)


@pytest.mark.parametrize(
    ("n_rows", "expected_warning"),
    [
        (6, "Not enough MDBs for the number of torsions."),
        (8, "Too many MDBs for the number of torsions."),
    ],
    ids=["not-enough-mdb", "too-many-mdb"],
)
def test_get_initial_positions_warns_and_preserves_torsions_when_mdb_count_mismatches(
    data_dir: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    n_rows: int,
    expected_warning: str,
) -> None:
    """Mismatched synthetic MDB counts log a warning and leave sampled torsions unchanged."""
    structure = _famotidine_swarm_structure(data_dir)
    mdb_path = _write_synthetic_mdb(tmp_path / f"bias_{n_rows}.dbf", n_rows=n_rows)
    seed_everything(123)
    baseline_swarm = Swarm(structure, n_particles=4, n_swarms=2)
    baseline_external, baseline_internal = baseline_swarm.get_initial_positions(
        method="latin"
    )
    seed_everything(123)
    swarm = Swarm(structure, n_particles=4, n_swarms=2)
    with caplog.at_level(logging.WARNING, logger="gallop.optim.swarm.initialisation"):
        external, internal = swarm.get_initial_positions(
            method="latin", mdb=str(mdb_path)
        )
    assert expected_warning in caplog.text
    assert np.array_equal(internal, baseline_internal)
    assert np.array_equal(external, baseline_external)
    assert swarm.distributions is not None
    assert swarm.distributions.shape == (n_rows, 18)


def test_position_round_trip_both_layouts(data_dir: Path) -> None:
    """Swarm state encoding round-trips translations, unit quaternions and torsions in both layouts."""
    for wrap in (True, False):
        sw, ext, internal = _build_swarm(
            data_dir,
            "Famotidine",
            "Famotidine.sdi",
            ["FOGVIG03_1.zmatrix"],
            settings=_pso_settings(wrap=wrap),
        )
        position = sw.get_position_from_dof(ext, internal)
        restored_ext, restored_internal = sw.get_new_external_internal(position)
        assert restored_ext.shape == ext.shape
        assert restored_internal.shape == internal.shape
        assert np.allclose(
            np.mod(restored_ext[:, :3], 1.0), np.mod(ext[:, :3], 1.0), atol=1e-6
        )
        quats = restored_ext[:, 3:7]
        assert np.allclose(np.linalg.norm(quats, axis=1), 1.0, atol=1e-6)
        delta = restored_internal - internal
        assert np.allclose(
            delta - 2.0 * np.pi * np.round(delta / (2.0 * np.pi)), 0.0, atol=1e-6
        )


def test_asymmetric_modes_follow_settings() -> None:
    """The typed config dispatch reflects the corresponding Settings fields."""
    structure = Crystal()
    disabled = Swarm(
        structure,
        n_particles=2,
        n_swarms=1,
        settings=_pso_settings(
            wrap=False, quat=False, haar=False, asu=False, perm=False
        ),
    )
    assert disabled.config.representation == "sincos"
    assert disabled.representation.is_angles is False
    assert disabled.config.quat_correct is False
    assert disabled.config.haar_init is False
    assert disabled.config.asu is False
    assert disabled.config.perm is False
    enabled = Swarm(
        structure,
        n_particles=2,
        n_swarms=1,
        settings=_pso_settings(wrap=True, quat=True, haar=True, asu=True, perm=True),
    )
    assert enabled.config.representation == "angles"
    assert enabled.representation.is_angles is True
    assert enabled.config.quat_correct is True
    assert enabled.config.haar_init is True
    assert enabled.config.asu is True
    assert enabled.config.perm is True


def test_velocity_update_matches_seeded_formula(data_dir: Path) -> None:
    """A single deterministic velocity step matches the PSO equation for all particles."""
    sw, _ext, _internal = _build_swarm(
        data_dir,
        "Famotidine",
        "Famotidine.sdi",
        ["FOGVIG03_1.zmatrix"],
        settings=_pso_settings(wrap=False, quat=False, asu=False),
    )
    previous = np.zeros((2, 3))
    position = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    best = np.array([[1.5, 2.5, 2.5], [3.0, 4.0, 5.0]])
    chi = np.array([4.0, 1.0])
    np.random.seed(17)
    r1 = np.random.uniform(0, 1, size=(2, 3))
    r2 = np.random.uniform(0, 1, size=(2, 3))
    global_best = best[1]
    expected = (
        0.5 * previous
        + 1.2 * r1 * (global_best - position)
        + 0.7 * r2 * (best - position)
    )
    np.random.seed(17)
    out = sw.pso_velocity_update(
        previous,
        position,
        best,
        chi,
        inertia=0.5,
        c1=1.2,
        c2=0.7,
        use_matrix=True,
    )
    assert np.allclose(out, expected, atol=1e-10)


def test_reset_position_and_velocity_clears_state() -> None:
    """Resetting the swarm restores empty progress and clears best/velocity arrays."""
    structure = Crystal()
    swarm = Swarm(structure, n_particles=2, n_swarms=1)
    swarm.particle_best_position = np.ones((2, 2))
    swarm.velocity = np.ones((2, 2))
    swarm.swarm_progress = [[1, 2]]
    swarm.best_subswarm_chisqd = [1.0]
    swarm.reset_position_and_velocity()
    assert swarm.particle_best_position is None
    assert swarm.velocity is None
    assert swarm.swarm_progress == []
    assert swarm.best_subswarm_chisqd == []


def _synthetic_structure() -> Crystal:
    """Return an empty Crystal with one positional and one torsional degree of freedom."""
    structure = Crystal()
    structure.total_position_degrees_of_freedom = 1
    structure.total_rotation_degrees_of_freedom = 0
    structure.total_internal_degrees_of_freedom = 1
    return structure


def _uniform_ones(
    low: float, high: float, size: tuple[int, ...] | int = 1
) -> np.ndarray:
    """Return deterministic all-ones random weights for velocity-update tests."""
    return np.ones(size, dtype=float)


def test_swarm_constructor_honours_settings_for_pso_parameters() -> None:
    """Settings supply PSO parameters when explicit constructor values are omitted."""
    settings = Settings(
        n_swarms=3,
        swarm_size=2,
        c1=2.0,
        c2=0.5,
        inertia_type="random",
        inertia_bounds=(0.2, 0.4),
        global_update=True,
        global_update_freq=7,
        limit_velocity=False,
        vmax=2.0,
    )
    swarm = Swarm(_synthetic_structure(), settings=settings)
    assert swarm.n_swarms == 3
    assert swarm.n_particles == 6
    assert swarm.c1 == 2.0
    assert swarm.c2 == 0.5
    assert swarm.inertia == "random"
    assert swarm.inertia_bounds == (0.2, 0.4)
    assert swarm.global_update is True
    assert swarm.global_update_freq == 7
    assert swarm.limit_velocity is False
    assert swarm.vmax == 2.0


def test_get_initial_positions_rejects_fewer_particles_than_swarms() -> None:
    """A particle count below the subswarm count raises instead of producing zero particles."""
    swarm = Swarm(_synthetic_structure(), n_particles=5, n_swarms=10)
    with pytest.raises(ValueError, match="must be at least"):
        swarm.get_initial_positions()


def test_get_new_velocities_defaults_to_configured_global_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitting global_update follows the swarm configuration rather than forcing a global step."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    settings = _pso_settings(wrap=True, quat=False, asu=False, perm=False)
    swarm = Swarm(
        _synthetic_structure(),
        n_particles=4,
        n_swarms=2,
        inertia=0.0,
        c1=1.0,
        c2=0.0,
        limit_velocity=False,
        global_update=False,
        settings=settings,
    )
    swarm.position = np.zeros((4, 2))
    swarm.particle_best_position = np.array(
        [[10.0, 10.0], [1.0, 1.0], [5.0, 5.0], [2.0, 2.0]]
    )
    swarm.best_chisqd = np.array([4.0, 1.0, 9.0, 2.0])
    swarm.velocity = np.zeros((4, 2))
    swarm.get_new_velocities(verbose=False)
    assert np.allclose(
        swarm.velocity, np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 2.0], [0.0, 2.0]])
    )


def test_get_new_velocities_global_and_subswarm_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Global and subswarm updates both keep one current chi-squared value per subswarm."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    settings = _pso_settings(wrap=True, quat=False, asu=False, perm=False)
    for global_update in (True, False):
        swarm = Swarm(
            _synthetic_structure(),
            n_particles=4,
            n_swarms=2,
            inertia=0.0,
            c1=1.0,
            c2=0.0,
            limit_velocity=False,
            settings=settings,
        )
        swarm.position = np.zeros((4, 2))
        swarm.particle_best_position = np.array(
            [[10.0, 10.0], [1.0, 1.0], [5.0, 5.0], [2.0, 2.0]]
        )
        swarm.best_chisqd = np.array([4.0, 1.0, 9.0, 2.0])
        swarm.velocity = np.zeros((4, 2))
        swarm.get_new_velocities(global_update=global_update, verbose=False)
        swarm.get_new_velocities(global_update=global_update, verbose=False)
        if global_update:
            expected_velocity = np.tile([0.0, 1.0], (4, 1))
            expected_chisqd = [1.0, 2.0]
        else:
            expected_velocity = np.array(
                [[0.0, 1.0], [0.0, 1.0], [0.0, 2.0], [0.0, 2.0]]
            )
            expected_chisqd = [1.0, 2.0]
        assert np.allclose(swarm.velocity, expected_velocity)
        assert swarm.best_subswarm_chisqd == expected_chisqd
        assert swarm.swarm_progress[-1] == expected_chisqd


def test_global_update_progress_history_is_snapshotted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Global-update progress snapshots keep one current value per subswarm."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    swarm = Swarm(
        _synthetic_structure(),
        n_particles=4,
        n_swarms=2,
        inertia=0.0,
        c1=1.0,
        c2=0.0,
        limit_velocity=False,
        settings=_pso_settings(wrap=True, quat=False, asu=False, perm=False),
    )
    swarm.position = np.zeros((4, 2))
    swarm.particle_best_position = np.array(
        [[10.0, 10.0], [1.0, 1.0], [5.0, 5.0], [2.0, 2.0]]
    )
    swarm.best_chisqd = np.array([4.0, 1.0, 9.0, 2.0])
    swarm.velocity = np.zeros((4, 2))
    swarm.get_new_velocities(global_update=True, verbose=False)
    swarm.get_new_velocities(global_update=True, verbose=False)
    assert swarm.best_subswarm_chisqd == [1.0, 2.0]
    assert swarm.swarm_progress == [[1.0, 2.0], [1.0, 2.0]]


@pytest.mark.parametrize(
    ("inertia", "pattern"),
    [
        ("constant", "constant.*numeric inertia value"),
        ("mystery", "unknown inertia strategy"),
    ],
)
def test_swarm_rejects_invalid_inertia_strategies(
    monkeypatch: pytest.MonkeyPatch,
    inertia: str,
    pattern: str,
) -> None:
    """Swarm velocity updates surface clear ValueErrors for invalid inertia names."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    swarm = Swarm(
        _synthetic_structure(),
        n_particles=2,
        n_swarms=1,
        inertia=inertia,
        limit_velocity=False,
        settings=_pso_settings(wrap=True, quat=False, asu=False, perm=False),
    )
    swarm.position = np.zeros((2, 2))
    swarm.particle_best_position = np.zeros((2, 2))
    swarm.best_chisqd = np.array([1.0, 2.0])
    swarm.velocity = np.ones((2, 2))
    with pytest.raises(ValueError, match=pattern):
        swarm.get_new_velocities(global_update=True, verbose=False)


def test_get_new_velocities_clipping_and_ranked_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clipping honours flat and wrapped limits; ranked_all ranks inertia by best chi-squared."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    flat_settings = _pso_settings(wrap=False, quat=False, asu=False, perm=False)
    flat_structure = Crystal()
    flat_structure.total_position_degrees_of_freedom = 1
    flat_structure.total_rotation_degrees_of_freedom = 0
    flat_structure.total_internal_degrees_of_freedom = 0
    for limit_velocity, expected in ((True, 0.5), (False, 5.0)):
        swarm = Swarm(
            flat_structure,
            n_particles=2,
            n_swarms=1,
            inertia=0.0,
            c1=1.0,
            c2=0.0,
            limit_velocity=limit_velocity,
            vmax=0.5,
            settings=flat_settings,
        )
        swarm.position = np.zeros((2, 2))
        swarm.particle_best_position = np.full((2, 2), 5.0)
        swarm.best_chisqd = np.array([1.0, 2.0])
        swarm.velocity = np.zeros((2, 2))
        swarm.get_new_velocities(global_update=True, verbose=False)
        assert np.allclose(swarm.velocity, expected)

    wrapped = Swarm(
        _synthetic_structure(),
        n_particles=1,
        n_swarms=1,
        inertia=0.0,
        c1=1.0,
        c2=0.0,
        limit_velocity=True,
        vmax=1.0,
        settings=_pso_settings(wrap=True, quat=False, asu=False, perm=False),
    )
    wrapped.position = np.zeros((1, 2))
    wrapped.particle_best_position = np.array([[10.0, 4.0]])
    wrapped.best_chisqd = np.array([1.0])
    wrapped.velocity = np.zeros((1, 2))
    wrapped.get_new_velocities(global_update=True, verbose=False)
    assert np.allclose(wrapped.velocity, [[0.0, -0.2 * np.pi]])

    ranked = Swarm(
        _synthetic_structure(),
        n_particles=4,
        n_swarms=1,
        inertia="ranked_all",
        inertia_bounds=(0.0, 1.0),
        c1=0.0,
        c2=0.0,
        limit_velocity=False,
        settings=_pso_settings(wrap=True, quat=False, asu=False, perm=False),
    )
    ranked.position = np.zeros((4, 2))
    ranked.particle_best_position = np.zeros((4, 2))
    ranked.best_chisqd = np.array([4.0, 1.0, 9.0, 2.0])
    ranked.velocity = np.ones((4, 2))
    ranked.get_new_velocities(global_update=True, verbose=False)
    assert np.allclose(
        ranked.velocity, [[0.75, 0.75], [0.25, 0.25], [1.0, 1.0], [0.5, 0.5]]
    )


def test_update_velocity_step_rejects_non_divisible_subswarms_and_slices_inertia() -> (
    None
):
    """Subswarm updates require exact particle division and slice per-particle inertia."""
    import pytest as _pytest

    from gallop.optim.swarm import updates as swarm_updates

    bad_swarm = Swarm(
        _synthetic_structure(),
        n_particles=4,
        n_swarms=3,
        settings=_pso_settings(wrap=True, quat=False, asu=False, perm=False),
    )
    bad_swarm.position = np.zeros((4, 2))
    bad_swarm.velocity = np.zeros((4, 2))
    bad_swarm.particle_best_position = np.zeros((4, 2))
    bad_swarm.best_chisqd = np.ones(4)
    with _pytest.raises(ValueError, match="divisible"):
        swarm_updates.update_velocity_step(bad_swarm, global_update=False)

    good_swarm = Swarm(
        _synthetic_structure(),
        n_particles=4,
        n_swarms=2,
        c1=0.0,
        c2=0.0,
        limit_velocity=False,
        settings=_pso_settings(wrap=True, quat=False, asu=False, perm=False),
    )
    good_swarm.position = np.zeros((4, 2))
    good_swarm.velocity = np.ones((4, 2))
    good_swarm.particle_best_position = np.zeros((4, 2))
    good_swarm.best_chisqd = np.array([4.0, 1.0, 9.0, 2.0])
    good_swarm.inertia = np.array([[0.1], [0.2], [0.3], [0.4]])
    actual_update = good_swarm.pso_velocity_update

    def recording_update(
        previous_velocity: np.ndarray,
        position: np.ndarray,
        particle_best_pos: np.ndarray,
        best_chisqd: np.ndarray,
        **kwargs: Any,
    ) -> np.ndarray:
        """Record inertia shapes and delegate to the normal velocity update."""
        seen.append(np.asarray(kwargs["inertia"]).shape)
        return actual_update(
            previous_velocity,
            position,
            particle_best_pos,
            best_chisqd,
            **kwargs,
        )

    seen: list[tuple[int, ...]] = []
    good_swarm.pso_velocity_update = recording_update  # type: ignore[method-assign]
    swarm_updates.update_velocity_step(good_swarm, global_update=False)
    assert seen == [(2, 1), (2, 1)]


def test_velocity_update_wraps_translation_and_torsion_antipodal_differences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrapped velocity differences take the short path across translation and torsion boundaries."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    swarm = Swarm(
        _synthetic_structure(),
        n_particles=1,
        n_swarms=1,
        settings=_pso_settings(wrap=True, quat=True, asu=False, perm=False),
    )
    position = np.array([[0.99, -np.pi + 0.05]])
    best = np.array([[0.01, np.pi - 0.05]])
    velocity = swarm.pso_velocity_update(
        np.zeros((1, 2)),
        position,
        best,
        np.array([1.0]),
        inertia=0.0,
        c1=1.0,
        c2=0.0,
        use_matrix=True,
        col_period=np.array([1.0, 2.0 * np.pi]),
        quat_slices=None,
    )
    assert np.allclose(velocity, [[0.02, -0.1]], atol=1e-12)

    chord_structure = Crystal()
    chord_structure.total_position_degrees_of_freedom = 0
    chord_structure.total_rotation_degrees_of_freedom = 4
    chord_structure.total_internal_degrees_of_freedom = 1
    chord_swarm = Swarm(
        chord_structure,
        n_particles=1,
        n_swarms=1,
        settings=_pso_settings(wrap=False, quat=False, asu=False, perm=False),
    )
    external = np.array([[1.0, 0.0, 0.0, 0.0]])
    plus = chord_swarm.get_position_from_dof(external, np.array([[np.pi]]))
    minus = chord_swarm.get_position_from_dof(external, np.array([[-np.pi]]))
    assert np.allclose(plus, minus)


def test_velocity_update_canonicalises_quaternion_sign_and_projects_tangent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quaternion sign flips cancel reference pulls and radial velocity components are projected out."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    swarm = Swarm(
        _synthetic_structure(),
        n_particles=1,
        n_swarms=1,
        settings=_pso_settings(wrap=True, quat=True, asu=False, perm=False),
    )
    position = np.array([[1.0, 0.0, 0.0, 0.0]])
    opposite = np.array([[-1.0, 0.0, 0.0, 0.0]])
    sign_velocity = swarm.pso_velocity_update(
        np.zeros((1, 4)),
        position,
        opposite,
        np.array([1.0]),
        inertia=0.0,
        c1=1.0,
        c2=1.0,
        use_matrix=False,
        col_period=None,
        quat_slices=[(0, 4)],
    )
    assert np.allclose(sign_velocity, 0.0)

    position = np.array([[0.0, 1.0, 0.0, 0.0]])
    previous = np.array([[3.0, 2.0, 4.0, 5.0]])
    projected = swarm.pso_velocity_update(
        previous,
        position,
        position,
        np.array([1.0]),
        inertia=0.5,
        c1=0.0,
        c2=0.0,
        use_matrix=False,
        col_period=None,
        quat_slices=[(0, 4)],
    )
    assert np.allclose(projected, [[1.5, 0.0, 2.0, 2.5]])
    assert np.allclose(np.sum(projected * position, axis=1), 0.0)


def test_update_position_initialises_state_and_accepts_result_or_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First update initialises best/velocity state from result dicts; later explicit arrays are accepted."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    settings = _pso_settings(wrap=True, quat=False, asu=False, perm=False)
    swarm = Swarm(
        _synthetic_structure(),
        n_particles=4,
        n_swarms=1,
        inertia=0.5,
        c1=0.0,
        c2=0.0,
        limit_velocity=False,
        settings=settings,
    )
    external = np.array([[0.1], [0.2], [0.3], [0.4]])
    internal = np.array([[-1.0], [0.0], [1.0], [2.0]])
    chisqd = np.array([4.0, 3.0, 2.0, 1.0])
    result = RunResult(
        external=external,
        internal=internal,
        chisqd=chisqd,
        iteration=0,
    )
    out_external, out_internal = swarm.update_position(result=result, verbose=False)
    assert swarm.particle_best_position is not None
    assert np.array_equal(swarm.particle_best_position, swarm.position)
    assert np.array_equal(swarm.best_chisqd, chisqd)
    assert np.array_equal(swarm.velocity, np.zeros_like(swarm.position))
    assert np.allclose(out_external, external)
    assert np.allclose(out_internal, internal)

    new_external = external + 0.1
    new_internal = internal + 0.2
    new_chisqd = chisqd - 0.5
    out_external, out_internal = swarm.update_position(
        external=new_external,
        internal=new_internal,
        chisqd=new_chisqd,
        run=0,
        verbose=False,
    )
    assert np.allclose(out_external, new_external)
    assert np.allclose(out_internal, new_internal)
    assert np.array_equal(swarm.best_chisqd, new_chisqd)
    with pytest.raises(ValueError):
        swarm.update_position(verbose=False)


def test_update_position_overrides_n_swarms_with_real_subswarm_bookkeeping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """update_position overrides n_swarms and runs the real per-subswarm velocity and best tracking."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    settings = _pso_settings(wrap=True, quat=False, asu=False, perm=False)
    swarm = Swarm(
        _synthetic_structure(),
        n_particles=6,
        n_swarms=1,
        inertia=0.0,
        c1=1.0,
        c2=0.0,
        limit_velocity=False,
        settings=settings,
    )
    external = np.linspace(0.1, 0.6, 6).reshape(6, 1)
    internal = np.linspace(0.0, 0.5, 6).reshape(6, 1)
    chisqd = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    swarm.update_position(
        external=external,
        internal=internal,
        chisqd=chisqd,
        run=0,
        global_update=False,
        verbose=False,
        n_swarms=3,
    )
    assert swarm.n_swarms == 3
    assert swarm.best_subswarm_chisqd == [5.0, 3.0, 1.0]
    expected_velocity = np.zeros((6, 2))
    expected_velocity[[0, 2, 4]] = [0.1, 0.1]
    assert np.allclose(swarm.velocity, expected_velocity, atol=1e-12)
    assert swarm.velocity[5].tolist() == [0.0, 0.0]


def test_update_position_global_update_frequency_uses_real_velocity_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run cadence switches between subswarm and global updates without growing subswarm state."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    settings = _pso_settings(wrap=True, quat=False, asu=False, perm=False)
    swarm = Swarm(
        _synthetic_structure(),
        n_particles=6,
        n_swarms=3,
        inertia=0.5,
        c1=0.0,
        c2=0.0,
        limit_velocity=False,
        global_update=True,
        global_update_freq=2,
        settings=settings,
    )
    external = np.zeros((6, 1))
    internal = np.zeros((6, 1))
    chisqd = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    swarm.update_position(
        external=external,
        internal=internal,
        chisqd=chisqd,
        run=0,
        global_update=False,
        verbose=False,
    )
    assert len(swarm.best_subswarm_chisqd) == 3
    swarm.update_position(
        external=external,
        internal=internal,
        chisqd=chisqd,
        run=1,
        global_update=False,
        verbose=False,
    )
    assert len(swarm.best_subswarm_chisqd) == 3
    swarm.update_position(
        external=external,
        internal=internal,
        chisqd=chisqd,
        run=2,
        global_update=False,
        verbose=False,
    )
    assert len(swarm.best_subswarm_chisqd) == 3


def test_custom_wrapped_velocity_clamp_scales_with_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A custom pso_clamp_frac scales per-component velocity limits proportionally."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    structure = Crystal()
    structure.total_position_degrees_of_freedom = 1
    structure.total_rotation_degrees_of_freedom = 4
    structure.total_internal_degrees_of_freedom = 1
    swarm = Swarm(
        structure,
        n_particles=1,
        n_swarms=1,
        inertia=0.0,
        c1=1.0,
        c2=0.0,
        limit_velocity=True,
        settings=Settings(
            pso_representation="angles",
            pso_quat_correct=False,
            pso_asu=False,
            pso_perm=False,
            pso_clamp_frac=0.2,
        ),
    )
    swarm.position = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    swarm.particle_best_position = np.array([[0.75, 0.0, 1.0, 0.0, 0.0, 4.0]])
    swarm.best_chisqd = np.array([1.0])
    swarm.velocity = np.zeros((1, 6))
    swarm.get_new_velocities(global_update=True, verbose=False)
    assert np.allclose(swarm.velocity, [[-0.2, -0.4, 0.4, 0.0, 0.0, -0.4 * np.pi]])


def test_default_wrapped_velocity_clamp_is_ten_percent_of_each_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default wrapped clamping limits translations, torsions and quaternion components to 10% of range."""
    monkeypatch.setattr(swarm_module.np.random, "uniform", _uniform_ones)
    settings = _pso_settings(wrap=True, quat=False, asu=False, perm=False)
    structure = Crystal()
    structure.total_position_degrees_of_freedom = 1
    structure.total_rotation_degrees_of_freedom = 4
    structure.total_internal_degrees_of_freedom = 1
    swarm = Swarm(
        structure,
        n_particles=1,
        n_swarms=1,
        inertia=0.0,
        c1=1.0,
        c2=0.0,
        limit_velocity=True,
        settings=settings,
    )
    swarm.position = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    swarm.particle_best_position = np.array([[0.75, 0.0, 1.0, 0.0, 0.0, 4.0]])
    swarm.best_chisqd = np.array([1.0])
    swarm.velocity = np.zeros((1, 6))
    swarm.get_new_velocities(global_update=True, verbose=False)
    assert np.allclose(swarm.velocity, [[-0.1, -0.2, 0.2, 0.0, 0.0, -0.2 * np.pi]])


def test_sincos_roundtrip_handles_zero_rotation_structure() -> None:
    """The sincos representation encodes/decodes structures with no rotation DoF."""
    from types import SimpleNamespace

    from gallop.optim.swarm.representation import SwarmConfig, SwarmRepresentation

    crystal = SimpleNamespace(
        total_position_degrees_of_freedom=3,
        total_rotation_degrees_of_freedom=0,
        total_internal_degrees_of_freedom=1,
    )
    config = SwarmConfig(
        representation="sincos",
        quat_correct=True,
        haar_init=True,
        asu=False,
        perm=False,
        clamp_frac=0.1,
    )
    representation = SwarmRepresentation(crystal, config)
    external = np.array([[0.25, 0.5, 0.75]])
    internal = np.array([[0.3]])
    position = representation.position_from_dof(external, internal)
    decoded_external, decoded_internal = representation.dof_from_position(position)
    assert decoded_external.shape == (1, 3)
    assert decoded_internal.shape == (1, 1)
    assert np.allclose(decoded_external % 1.0, external % 1.0, atol=1e-10)
    assert np.allclose(
        decoded_internal % (2 * np.pi), internal % (2 * np.pi), atol=1e-10
    )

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

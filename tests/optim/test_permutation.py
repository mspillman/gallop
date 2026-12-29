"""Permutation tests for identical fragments — synthetic fragments, CPU only.

Detection accepts exactly-identical copies (same elements, connectivity,
refinable torsions and internal geometry) and rejects same-connectivity copies
with different geometry. The no-op and swap-invariance tests use repo-owned
Famotidine Z-matrices (single and duplicated) so they exercise the real swarm
layout without any external data.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gallop.core.crystal import Crystal
from gallop.io.zmatrix import add_zmatrix
from gallop.optim import Swarm, seed_everything
from gallop.optim import permutation as P
from gallop.optim.settings import Settings

CASES = [
    ("fam", "Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
    (
        "verap",
        "Verapamil",
        "Verap.sdi",
        ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"],
    ),
]


def _synthetic_fragment() -> SimpleNamespace:
    """Small synthetic 3-atom fragment with every attribute detector reads."""
    cart = np.array([[0.0, 0.0, 0.0], [1.50, 0.0, 0.0], [2.10, 0.90, 0.0]], dtype=float)
    zeros = np.zeros((3, 3), dtype=int)
    return SimpleNamespace(
        elements_no_H=np.array(["C", "N", "O"]),
        bond_connection_no_H=zeros.copy(),
        angle_connection_no_H=zeros.copy(),
        torsion_connection_no_H=zeros.copy(),
        torsion_refinable_indices_no_H=np.array([], dtype=int),
        initial_D2_no_H=np.zeros((3, 3), dtype=float),
        initial_cartesian_no_H=cart,
    )


def test_detect_groups_accepts_identical_and_rejects_geometry_variant() -> None:
    """Exact copies form an interchangeable pair; same topology with different geometry is rejected."""
    a = _synthetic_fragment()
    b = deepcopy(a)
    c = deepcopy(a)
    c.initial_cartesian_no_H[2, 0] += 0.05  # 0.05 A internal-geometry change

    assert P.detect_groups([a, b]) == [[0, 1]]
    ok, reason = P.identical(a, c)
    assert not ok
    assert "internal" in reason
    assert P.detect_groups([a, c]) == []
    assert P.detect_groups([a, b, c]) == [[0, 1]]


def test_detect_groups_rejects_element_or_connectivity_mismatch() -> None:
    """Element sequence and connectivity differences are never interchangeable."""
    a = _synthetic_fragment()
    other_element = deepcopy(a)
    other_element.elements_no_H[1] = "C"
    assert not P.identical(a, other_element)[0]

    other_bond = deepcopy(a)
    other_bond.bond_connection_no_H[1, 0] = 1
    assert not P.identical(a, other_bond)[0]


def _build_structure(
    data_dir: Path, name: str, sdi: str, zms: list[str], copies: int
) -> Crystal:
    """Build a Crystal from repository example data with optional duplicate Z-matrices."""
    s = Crystal(name=name, ignore_H_atoms=True)
    s.add_data(str(data_dir / sdi), source="DASH")
    for _ in range(copies):
        for z in zms:
            add_zmatrix(s, str(data_dir / z), verbose=False)
    s.get_total_degrees_of_freedom(verbose=False)
    return s


def _make_swarm(
    s: Crystal, seed: int = 1234, settings: Settings | None = None
) -> tuple[Swarm, np.ndarray]:
    """Seed RNG, build a small Swarm and return it with its initial position vector."""
    seed_everything(seed)
    sw = Swarm(s, n_particles=8, n_swarms=1, settings=settings)
    ext, internal = sw.get_initial_positions()
    vec = np.asarray(
        sw.get_position_from_dof(np.asarray(ext, float), np.asarray(internal, float)),
        dtype=float,
    )
    return sw, vec


@pytest.mark.parametrize("wrap", [True, False], ids=["wrap1", "wrap0"])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_permutation_minimal_image_noop_is_bit_identical(
    data_dir: Path,
    wrap: bool,
    case: tuple[str, str, str, list[str]],
) -> None:
    """With no identical copies the permutation path returns exactly AsuPlacement.minimal_image."""
    _key, name, sdi, zms = case
    s = _build_structure(data_dir, name, sdi, zms, copies=1)
    sw, vec = _make_swarm(
        s,
        settings=Settings(
            pso_representation="angles" if wrap else "sincos",
            pso_quat_correct=True,
            pso_asu=True,
            pso_perm=False,
        ),
    )
    a = sw.asu.minimal_image(vec[:1], vec)
    b = P.permutation_minimal_image(sw, vec[:1], vec)
    assert np.array_equal(a, b)


def _frag_blocks(
    st: dict, fi: int, wrap: bool, tcols_abs: list[np.ndarray]
) -> list[np.ndarray]:
    """Return column indices for one fragment's position, rotation and torsion blocks."""
    out = []
    pos = np.asarray(st["frags"][fi]["pos"])
    out.append(pos)
    if not wrap:
        out.append(st["n_pos"] + pos)
    rot = st["frags"][fi]["rot"]
    if rot is not None:
        out.append(np.asarray(rot))
    tc = np.asarray(tcols_abs[fi])
    if tc.size:
        out.append(tc)
    return out


@pytest.mark.parametrize("wrap", [True, False], ids=["wrap1", "wrap0"])
def test_permutation_swap_invariance_identical_copies(
    data_dir: Path, wrap: bool
) -> None:
    """Swapping whole blocks of exact copies is repaired to within 1e-6."""
    # Two exact copies of the repo-owned Famotidine fragment (repo-owned data).
    s = _build_structure(
        data_dir,
        "Synthetic duplicate Famotidine",
        "Famotidine.sdi",
        ["FOGVIG03_1.zmatrix"],
        copies=2,
    )
    sw, vec = _make_swarm(
        s,
        settings=Settings(
            pso_representation="angles" if wrap else "sincos",
            pso_quat_correct=True,
            pso_asu=True,
            pso_perm=False,
        ),
    )
    groups = P.groups_for(sw)
    assert groups == [[0, 1]]
    st = sw.asu.setup()
    tcols_abs = P.torsion_columns(s.zmatrices, st, wrap)
    c0 = _frag_blocks(st, 0, wrap, tcols_abs)
    c1 = _frag_blocks(st, 1, wrap, tcols_abs)
    assert len(c0) == len(c1)
    swapped = vec.copy()
    for cols0, cols1 in zip(c0, c1):
        assert len(cols0) == len(cols1) and len(cols0) > 0
        swapped[:, cols0] = vec[:, cols1]
        swapped[:, cols1] = vec[:, cols0]

    # The SG-only rule cannot repair a cross-copy swap; permutation must.
    d_sg = float(np.abs(sw.asu.minimal_image(swapped, vec) - vec).max())
    out = P.permutation_minimal_image(sw, swapped, vec)
    d_perm = float(np.abs(out - vec).max())
    assert d_sg > 1e-3, "swap test is vacuous if SG-only already repairs it"
    assert d_perm <= 1e-6


def test_permutation_dispatch_runs_when_asu_is_disabled(
    data_dir: Path,
) -> None:
    """Enabling permutation triggers the minimal-image dispatcher even with ASU off."""
    s = _build_structure(
        data_dir, "Famotidine", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"], copies=2
    )
    sw, vec = _make_swarm(
        s,
        settings=Settings(
            pso_representation="angles",
            pso_quat_correct=True,
            pso_asu=False,
            pso_perm=True,
        ),
    )
    update = sw.PSO_velocity_update(
        np.zeros_like(vec),
        vec,
        vec,
        np.ones(vec.shape[0]),
        inertia=0.5,
        c1=1.5,
        c2=1.5,
    )
    assert update.shape == vec.shape
    assert np.isfinite(update).all()
    assert sw.permutation_stats["calls"] >= 1


def test_identical_uses_full_fragment_arrays_when_hydrogens_are_included() -> None:
    """H-inclusive matching distinguishes fragments that differ only in hydrogen geometry."""
    from types import SimpleNamespace

    def fragment(h_shift: float) -> SimpleNamespace:
        """Build a minimal fragment carrying both full and no-H geometry arrays."""
        heavy_cart = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        full_cart = np.vstack([heavy_cart, [[0.0, 1.0 + h_shift, 0.0]]])
        d2 = np.ones((1, 3), dtype=float)
        return SimpleNamespace(
            elements=["C", "C", "H"],
            elements_no_H=["C", "C"],
            bond_connection=np.array([-1, 0, 1]),
            bond_connection_no_H=np.array([-1, 0]),
            angle_connection=np.array([-1, -1, 0]),
            angle_connection_no_H=np.array([-1, -1]),
            torsion_connection=np.array([-1, -1, -1]),
            torsion_connection_no_H=np.array([-1, -1]),
            torsion_refinable_indices=np.array([], dtype=int),
            torsion_refinable_indices_no_H=np.array([], dtype=int),
            initial_D2=d2,
            initial_D2_no_H=d2,
            initial_cartesian=full_cart,
            initial_cartesian_no_H=heavy_cart,
        )

    left, right = fragment(0.0), fragment(0.2)
    assert P.identical(left, right, ignore_hydrogens=True)[0] is True
    assert P.identical(left, right, ignore_hydrogens=False)[0] is False

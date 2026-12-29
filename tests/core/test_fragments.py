"""Z-matrix fragment parsing, hydrogen removal and degree-of-freedom tests."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import torch

from gallop.core import geometry
from gallop.core.fragments import Fragment
from gallop.io.zmatrix import read_fragment


def test_dash_zmatrix_reads_elements_coordinates_and_connections(
    data_dir: Path,
) -> None:
    """Reading the packaged DASH Z-matrix parses atoms, internal coordinates and zero-indexed links."""
    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    assert len(z.elements) == 35
    assert z.elements[:4] == ["S", "C", "C", "C"]
    assert z.coords.shape == (35, 3)
    assert z.coords[1, 0] == pytest.approx(1.8177016)
    assert z.coords_radians[0, 1] == pytest.approx(0.0)
    assert z.coords_radians[3, 1] == pytest.approx(np.deg2rad(109.911257))
    assert z.coords_radians[3, 2] == pytest.approx(np.deg2rad(-170.68429))
    assert z.bond_connection[:4].tolist() == [-1, 0, 0, 1]
    assert z.angle_connection[:4].tolist() == [-1, -1, 1, 0]
    assert z.torsion_refinable_indices.tolist() == [3, 6, 9, 12, 14, 23, 26]
    assert len(z.atom_names) == 35
    assert set(z.dw_factors).issuperset({"S", "C", "N"})
    assert len(z.occus) == 35


def test_degrees_of_freedom_for_single_atom_and_flexible_fragment() -> None:
    """Single atoms translate only; multi-atom fragments use seven external DoF plus refinable torsions."""
    single = Fragment()
    single.elements = ["C"]
    single.get_degrees_of_freedom()
    assert (
        single.degrees_of_freedom,
        single.external_degrees_of_freedom,
        single.position_degrees_of_freedom,
        single.rotation_degrees_of_freedom,
        single.internal_degrees_of_freedom,
    ) == (3, 3, 3, 0, 0)
    flexible = Fragment()
    flexible.elements = ["C", "C", "C"]
    flexible.torsion_refinable = np.array([0, 0, 1, 1])
    flexible.get_degrees_of_freedom()
    assert flexible.degrees_of_freedom == 9
    assert flexible.external_degrees_of_freedom == 7
    assert flexible.internal_degrees_of_freedom == 2
    assert flexible.position_degrees_of_freedom == 3
    assert flexible.rotation_degrees_of_freedom == 4


def test_remove_hydrogen_keeps_heavy_atoms_and_remaps_connections(
    data_dir: Path,
) -> None:
    """Removing hydrogens preserves heavy-atom order and remaps parent indices into the no-H array."""
    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    assert "H" not in z.elements_no_H
    assert len(z.elements_no_H) == 20
    assert z.elements_no_H[:4] == ["S", "C", "C", "C"]
    assert z.coords_no_H.shape == (20, 3)
    assert z.bond_connection_no_H[:6].tolist() == [-1, 0, 0, 1, 2, 3]
    assert z.angle_connection_no_H[:4].tolist() == [-1, -1, 1, 0]
    assert z.torsion_refinable_indices_no_H.tolist() == [3, 4, 5, 6, 8, 14, 17]
    for connection in (
        z.bond_connection_no_H,
        z.angle_connection_no_H,
        z.torsion_connection_no_H,
    ):
        assert connection.min() >= -1
        assert connection.max() < len(z.elements_no_H)
    assert len(z.occus_no_H) == 20
    assert z.torsion_refinable_no_H.tolist().count(1) == 7


@pytest.mark.parametrize(
    "filename",
    ["FOGVIG03_1.zmatrix", "CURHOM_2_13_tors.zmatrix"],
)
def test_remove_hydrogen_counts_hydrogens_per_heavy_atom(
    data_dir: Path, filename: str
) -> None:
    """Each heavy atom records the number of hydrogens bonded to it."""
    z = read_fragment(str(data_dir / filename))
    counts: dict[int, int] = {}
    for element, parent in zip(z.elements, z.bond_connection + 1):
        if element == "H":
            counts[int(parent)] = counts.get(int(parent), 0) + 1
    old_heavy_indices = [i + 1 for i, el in enumerate(z.elements) if el != "H"]
    expected = [counts.get(i, 0) for i in old_heavy_indices]
    assert z.n_H_connected.tolist() == expected
    assert len(z.n_H_connected) == len(z.elements_no_H)
    assert sum(expected) == z.elements.count("H")


def test_remove_hydrogen_counts_match_specific_famotidine_atoms(
    data_dir: Path,
) -> None:
    """The first Famotidine heavy atoms carry their expected attached-hydrogen counts."""
    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    assert z.elements_no_H[:4] == ["S", "C", "C", "C"]
    assert z.n_H_connected[:4].tolist() == [0, 2, 2, 2]
    assert int(z.n_H_connected.sum()) == int(z.elements.count("H"))


def test_remove_hydrogen_rejects_all_hydrogen_zmatrix() -> None:
    """A Z-matrix containing only hydrogen atoms raises a clear ValueError."""
    z = Fragment()
    z.elements = ["H", "H"]
    z.coords = np.zeros((2, 3))
    z.bond_connection = np.array([0, 1], dtype=int)
    z.angle_connection = np.array([0, 0], dtype=int)
    z.torsion_connection = np.array([0, 0], dtype=int)
    z.bond_refinable = np.array([1, 1], dtype=int)
    z.angle_refinable = np.array([0, 0], dtype=int)
    z.torsion_refinable = np.array([0, 0], dtype=int)
    z.atom_names = ["H1", "H2"]
    z.occus = np.ones(2)
    with pytest.raises(ValueError, match="no heavy atoms"):
        z.remove_H_from_zm()


def test_zm_angles_to_radians_does_not_mutate_input() -> None:
    """Only the angle and torsion columns are converted, leaving the original array unchanged."""
    z = Fragment()
    original = np.array([[1.5, 90.0, 180.0], [2.0, 60.0, -90.0]])
    converted = z.zm_angles_to_radians(original)
    assert converted[0, 0] == pytest.approx(1.5)
    assert converted[0, 1] == pytest.approx(np.pi / 2.0)
    assert converted[0, 2] == pytest.approx(np.pi)
    assert converted[1, 2] == pytest.approx(-np.pi / 2.0)
    assert original[0, 1] == pytest.approx(90.0)
    assert original[0, 2] == pytest.approx(180.0)


def test_zmatrix_dict_round_trip_preserves_arrays_and_scalars(data_dir: Path) -> None:
    """Dict-mode serialization round-trips arrays, integers, floats, strings and lists."""
    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    dump = z.to_json(return_json=False)
    restored = Fragment()
    restored.from_json(dump, is_json=False)
    assert restored.elements == z.elements
    assert restored.elements_no_H == z.elements_no_H
    assert np.array_equal(restored.coords, z.coords)
    assert np.array_equal(restored.bond_connection, z.bond_connection)
    assert np.array_equal(restored.initial_cartesian, z.initial_cartesian)
    assert restored.filename == z.filename
    assert restored.dw_factors == z.dw_factors
    assert restored.atom_names == z.atom_names


def test_zmatrix_json_string_round_trip(data_dir: Path) -> None:
    """The JSON string mode returns parseable JSON that restores the Z-matrix."""
    import json

    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    assert isinstance(z.degrees_of_freedom, np.integer)
    payload = z.to_json(return_json=True)
    assert isinstance(payload, str)
    parsed = json.loads(payload)
    assert isinstance(parsed["degrees_of_freedom"][0], int)
    restored = Fragment()
    restored.from_json(parsed, is_json=False)
    assert restored.elements == z.elements
    assert restored.elements_no_H == z.elements_no_H
    assert restored.degrees_of_freedom == z.degrees_of_freedom
    assert isinstance(restored.degrees_of_freedom, int)
    assert restored.internal_degrees_of_freedom == z.internal_degrees_of_freedom
    assert np.array_equal(restored.coords, z.coords)
    assert np.array_equal(restored.n_H_connected, z.n_H_connected)


def test_zmatrix_json_round_trip_preserves_numpy_integer_scalars(
    data_dir: Path,
) -> None:
    """Both serialization modes convert NumPy integer scalars of different widths."""
    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    z.degrees_of_freedom = np.int64(14)
    z.external_degrees_of_freedom = np.int32(7)
    for return_json in (False, True):
        payload = z.to_json(return_json=return_json)
        if return_json:
            assert isinstance(payload, str)
            restored = Fragment()
            restored.from_json(payload, is_json=True)
        else:
            assert isinstance(payload, dict)
            restored = Fragment()
            restored.from_json(payload, is_json=False)
        assert restored.degrees_of_freedom == 14
        assert isinstance(restored.degrees_of_freedom, int)
        assert restored.external_degrees_of_freedom == 7
        assert isinstance(restored.external_degrees_of_freedom, int)


def test_zmatrix_repr_contains_summary_fields(data_dir: Path) -> None:
    """Representation includes filename, heavy-atom count, refinable torsions and DoF."""
    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    text = repr(z)
    assert "FOGVIG03_1.zmatrix" in text
    assert "Non-H atoms: 20" in text
    assert "refinable torsions: 7" in text
    assert "Degrees of freedom: 14" in text


def test_numpy_zm_to_cart_reconstructs_internal_geometry(data_dir: Path) -> None:
    """NumPy NeRF Cartesian coordinates reproduce bond lengths, angles and torsions."""
    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    internal = z.coords_radians_no_H
    cart = z.zm_to_cart(
        internal,
        z.bond_connection_no_H,
        z.angle_connection_no_H,
        z.torsion_connection_no_H,
    )
    assert np.allclose(cart, z.initial_cartesian_no_H, atol=1e-12)
    r, theta, phi = internal[:3, 0], internal[:3, 1], internal[:3, 2]
    expected_first_three = r[:, None] * np.stack(
        [-np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta)],
        axis=1,
    )
    assert np.allclose(cart[:3], expected_first_three, atol=1e-12)
    for atom in range(3, len(cart)):
        parent = int(z.bond_connection_no_H[atom])
        angle_parent = int(z.angle_connection_no_H[atom])
        torsion_parent = int(z.torsion_connection_no_H[atom])
        point = cart[atom]
        c = cart[parent]
        b = cart[angle_parent]
        a = cart[torsion_parent]
        assert np.linalg.norm(point - c) == pytest.approx(internal[atom, 0], abs=1e-10)
        v1 = (b - c) / np.linalg.norm(b - c)
        v2 = (point - c) / np.linalg.norm(point - c)
        angle = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
        assert angle == pytest.approx(internal[atom, 1], abs=1e-10)
        b1, b2, b3 = b - a, c - b, point - c
        n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
        phi = np.arctan2(
            np.dot(np.cross(n1, n2), b2 / np.linalg.norm(b2)),
            np.dot(n1, n2),
        )
        delta = (phi - internal[atom, 2] + np.pi) % (2.0 * np.pi) - np.pi
        assert abs(delta) == pytest.approx(0.0, abs=1e-10)


def test_initial_d2_for_torch_reconstructs_original_d2_rows(data_dir: Path) -> None:
    """Stored Torch D2 rows divided by trig terms reconstruct the original D2 matrix."""
    z = read_fragment(str(data_dir / "FOGVIG03_1.zmatrix"))
    internal = z.coords_radians_no_H
    r, theta, phi = internal[:, 0], internal[:, 1], internal[:, 2]
    base_d2 = r[:, None] * np.stack(
        [-np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta)],
        axis=1,
    )
    refinable = z.torsion_refinable_indices_no_H
    stored = z.initial_D2_no_H
    assert stored.shape == (len(internal), 3)
    direct = z.get_initial_D2_for_torch(internal, refinable)
    assert np.allclose(direct, stored, atol=1e-12)
    reconstructed = stored.copy()
    reconstructed[refinable, 1] *= np.cos(phi[refinable])
    reconstructed[refinable, 2] *= np.sin(phi[refinable])
    assert np.allclose(reconstructed, base_d2, atol=1e-9)
    non_refinable = np.setdiff1d(np.arange(len(internal)), refinable)
    assert np.allclose(stored[non_refinable], base_d2[non_refinable], atol=1e-12)
    d2_tensor = torch.tensor(stored, dtype=torch.float64).unsqueeze(0)
    tors_tensor = torch.tensor(internal[refinable, 2], dtype=torch.float64).unsqueeze(0)
    modified = geometry.modify_D2(
        tors_tensor, d2_tensor, torch.tensor(refinable, dtype=torch.long)
    )
    assert np.allclose(modified.squeeze(0).numpy(), base_d2, atol=1e-9)


def test_initial_d2_for_torch_rejects_degenerate_refinable_torsion() -> None:
    """Refinable torsions at degenerate sine/cosine angles raise a clear error."""
    z = Fragment()
    internal = np.array(
        [[1.0, 90.0, 60.0], [1.0, 90.0, 0.0], [1.0, 90.0, 90.0]],
        dtype=float,
    )
    internal[:, 1:] = np.deg2rad(internal[:, 1:])
    with pytest.raises(ValueError, match="atom 2.*0 degrees"):
        z.get_initial_D2_for_torch(internal, np.array([1]))
    with pytest.raises(ValueError, match="atom 3.*90 degrees"):
        z.get_initial_D2_for_torch(internal, np.array([2]))


def test_fragment_with_hydrogen_torsion_definition_logs_and_constructs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A torsion connection through a removed hydrogen sets the error flag and still builds the fragment."""
    rows = [
        "C 1.0 0 90.0 0 0.0 0 0 0 0 0.0 1.0 1.0 C1",
        "C 1.5 0 90.0 0 0.0 0 1 0 0 0.0 1.0 1.0 C2",
        "C 1.5 0 90.0 0 0.0 0 2 1 0 0.0 1.0 1.0 C3",
        "C 1.5 0 90.0 0 0.0 0 3 2 0 0.0 1.0 1.0 C4",
        "C 1.5 0 90.0 0 30.0 1 4 3 6 0.0 1.0 1.0 C5",
        "H 1.0 0 90.0 0 0.0 0 5 4 1 0.0 1.0 1.0 H1",
    ]
    path = tmp_path / "hydrogen_torsion.zmatrix"
    path.write_text(
        "header_1\nheader_2\nheader_3\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.ERROR, logger="gallop.io.zmatrix"):
        fragment = read_fragment(str(path))
    assert fragment.H_atom_torsion_defs is True
    assert fragment.elements_no_H == ["C", "C", "C", "C", "C"]
    assert fragment.torsion_refinable_no_H.tolist() == [0, 0, 0, 0, 1]
    assert fragment.degrees_of_freedom == 8
    assert "defined in terms of hydrogen atoms" in caplog.text
    assert "All atoms refinable torsions = 1" in caplog.text
    assert "Non-H atoms refinable torsions = 1" in caplog.text

"""Structure preview contract tests for restraint picking."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from helpers import load_example

import gallop
from gallop.io.zmatrix import read_fragment
from gallop.ui import validation

pytestmark = pytest.mark.ui

FOGVIG_ZMATRIX = (
    Path(gallop.__file__).resolve().parent / "example_data" / "FOGVIG03_1.zmatrix"
)


def test_structure_preview_matches_packaged_famotidine_example(
    client: TestClient,
) -> None:
    """Validate returns initial coordinates, labels, bonds and H flags for picking."""
    load_example(client)
    result = client.post("/api/v1/workspaces/default/validate").json()
    structure = result["structure"]
    preview = structure["preview"]
    assert preview is not None
    assert preview["ignore_h"] is True
    assert preview["labels_unique"] is True
    assert [fragment["filename"] for fragment in preview["fragments"]] == [
        "FOGVIG03_1.zmatrix"
    ]

    fragment = preview["fragments"][0]
    assert fragment["fragment_index"] == 0
    assert fragment["file_id"]
    assert fragment["ring_bonds"] == [[17, 18]]
    atoms = fragment["atoms"]
    assert len(atoms) == structure["fragments"][0]["atoms"]
    assert [atom["serial"] for atom in atoms] == list(range(1, len(atoms) + 1))
    assert [atom["local_index"] for atom in atoms] == list(range(len(atoms)))
    assert len({atom["label"] for atom in atoms}) == len(atoms)
    for atom in atoms:
        assert atom["label"]
        assert atom["element"]
        assert atom["is_hydrogen"] == (atom["element"] == "H")
        assert atom["in_no_h_model"] == (not atom["is_hydrogen"])
        assert math.isfinite(atom["x"])
        assert math.isfinite(atom["y"])
        assert math.isfinite(atom["z"])
    heavy_atoms = [atom for atom in atoms if not atom["is_hydrogen"]]
    assert len(heavy_atoms) == structure["fragments"][0]["atoms_no_h"]

    bonds = fragment["bonds"]
    assert bonds
    assert [1, 2] in bonds
    assert all(len(pair) == 2 and pair[0] < pair[1] for pair in bonds)
    assert all(1 <= serial <= len(atoms) for pair in bonds for serial in pair)
    # Explicit Z-matrix bond-parent connections form a spanning tree (n - 1
    # bonds); the rigid thiazole ring closure (local indices 16-17) is inferred.
    assert [17, 18] in bonds
    assert len(bonds) == len(atoms)


def _preview_for_fragment(fragment: Any) -> Any:
    """Build the first structure preview fragment for one parsed fragment."""
    zm = SimpleNamespace(ref=SimpleNamespace(original_name=FOGVIG_ZMATRIX.name))
    preview = validation._build_structure_preview([(zm, fragment)], True)
    assert preview is not None
    return preview.fragments[0]


def test_structure_preview_infers_frozen_ring_closure() -> None:
    """An uncut ring (no refinable torsion in the cycle) gets its missing bond inferred."""
    fragment = read_fragment(str(FOGVIG_ZMATRIX))
    preview_fragment = _preview_for_fragment(fragment)
    bonds = [tuple(pair) for pair in preview_fragment.bonds]

    assert (17, 18) in bonds
    assert [list(pair) for pair in preview_fragment.ring_bonds] == [[17, 18]]
    assert (1, 2) in bonds
    assert len(bonds) == len(fragment.elements)


def test_structure_preview_does_not_close_ring_with_refinable_torsion() -> None:
    """A ring whose torsion axis is refinable is deliberately cut and stays open."""
    fragment = read_fragment(str(FOGVIG_ZMATRIX))
    # Atom index 16 has torsion axis (bond 6, angle 12), which is a thiazole
    # ring bond. Marking it refinable deliberately cuts the ring.
    assert int(fragment.torsion_refinable[16]) == 0
    fragment.torsion_refinable[16] = 1

    preview_fragment = _preview_for_fragment(fragment)
    bonds = [tuple(pair) for pair in preview_fragment.bonds]

    assert (17, 18) not in bonds
    assert preview_fragment.ring_bonds == []
    assert (1, 2) in bonds
    assert len(bonds) == len(fragment.elements) - 1


def test_data_preview_returns_full_famotidine_profile(client: TestClient) -> None:
    """Validation exposes observed data and stats with every profile point."""
    load_example(client)
    result = client.post("/api/v1/workspaces/default/validate").json()
    preview = result["data_preview"]
    assert preview is not None
    assert preview["program"] == "DASH"
    assert preview["x_label"] == "2θ (°)"
    assert preview["profile_available"] is True
    assert preview["wavelength"] == pytest.approx(1.54056)
    assert preview["reflections_available"] == 228
    assert preview["reflections_selected"] == 228
    assert preview["resolution"] is not None
    assert preview["pawley_chi_sq"] == pytest.approx(5.24)
    assert len(preview["x"]) == len(preview["observed"])
    assert preview["n_points"] == len(preview["x"])
    assert preview["n_points"] > 1200
    assert preview["x_min"] == pytest.approx(min(preview["x"]))
    assert preview["x_max"] == pytest.approx(max(preview["x"]))


def test_structure_preview_multiple_fragments_use_global_serials(
    client: TestClient,
) -> None:
    """Serial numbers continue across fragments and each fragment keeps its index."""
    load_example(client, "verapamil-hcl")
    result = client.post("/api/v1/workspaces/default/validate").json()
    preview = result["structure"]["preview"]
    assert preview is not None
    fragments = preview["fragments"]
    assert [fragment["fragment_index"] for fragment in fragments] == [0, 1]
    assert [fragment["filename"] for fragment in fragments] == [
        "CURHOM_1.zmatrix",
        "CURHOM_2_13_tors.zmatrix",
    ]
    serials = [atom["serial"] for fragment in fragments for atom in fragment["atoms"]]
    assert serials == list(range(1, len(serials) + 1))
    assert fragments[0]["atoms"][0]["local_index"] == 0
    assert fragments[1]["atoms"][0]["local_index"] == 0
    assert fragments[0]["bonds"] == []
    assert fragments[1]["bonds"]


def test_structure_preview_omitted_when_fragment_parse_fails(
    client: TestClient,
) -> None:
    """A broken Z-matrix still reports a validation issue but omits picking geometry."""
    envelope = load_example(client)
    draft = envelope["draft"]
    broken = client.post(
        "/api/v1/workspaces/default/files",
        data={"program": "DASH"},
        files={
            "file": (
                "broken.zmatrix",
                b"not a valid zmatrix\n",
                "application/octet-stream",
            )
        },
    )
    assert broken.status_code == 201, broken.text
    broken_ref = broken.json()["file"]

    patched = copy.deepcopy(draft)
    patched["files"] = [
        broken_ref if ref["role"] == "zmatrix" else ref for ref in patched["files"]
    ]
    response = client.post("/api/v1/workspaces/default/validate", json=patched)
    assert response.status_code == 200
    result = response.json()
    assert result["structure"] is not None
    assert result["structure"]["fragments"] == []
    assert result["structure"]["preview"] is None
    assert any(issue["code"] == "zmatrix_parse_error" for issue in result["issues"])

"""Structure preview contract tests for restraint picking."""

from __future__ import annotations

import copy
import math

import pytest

from helpers import load_example


def test_structure_preview_matches_packaged_famotidine_example(client) -> None:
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
    # Bonds come only from the Z-matrix's explicit bond connections (the
    # spanning tree); ring-closing bonds are not inferred.
    assert len(bonds) == len(atoms) - 1


def test_data_preview_returns_full_famotidine_profile(client) -> None:
    """Validation exposes observed data and stats with every profile point."""
    load_example(client)
    result = client.post("/api/v1/workspaces/default/validate").json()
    preview = result["data_preview"]
    assert preview is not None
    assert preview["programme"] == "DASH"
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


def test_structure_preview_multiple_fragments_use_global_serials(client) -> None:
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


def test_structure_preview_omitted_when_fragment_parse_fails(client) -> None:
    """A broken Z-matrix still reports a validation issue but omits picking geometry."""
    envelope = load_example(client)
    draft = envelope["draft"]
    broken = client.post(
        "/api/v1/workspaces/default/files",
        data={"programme": "DASH"},
        files={"file": ("broken.zmatrix", b"not a valid zmatrix\n", "application/octet-stream")},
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

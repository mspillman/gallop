"""Contract, validation, safety and real tiny-run tests for the browser UI API."""

from __future__ import annotations

import copy
import io
import json
import math
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from helpers import apply_tiny_draft, load_example, make_tiny_settings, poll_run

import gallop
from gallop.io.zmatrix import read_fragment
from gallop.ui import workspace

EXAMPLE_DIR = Path(gallop.__file__).resolve().parent / "example_data"


pytestmark = pytest.mark.ui


def test_system_metadata_defaults_and_examples(client: TestClient) -> None:
    """System, schema metadata, canonical defaults and example catalogue are complete."""
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    system = client.get("/api/v1/system")
    assert system.status_code == 200
    data = system.json()
    assert data["app"]["version"] == gallop.__version__
    assert data["app"]["gallop_version"] == gallop.__version__
    assert "ui_version" not in data["app"]
    assert data["runtime"]["torch"]
    assert isinstance(data["devices"], list)
    assert "default_backend" in data
    assert data["server"]["loopback"] is True
    assert data["ui_limits"]["local_progress_streaming"] is True
    assert data["ui_limits"]["lr_sweep_curve"] is True
    assert isinstance(data["workspace_notices"], list)

    resources = client.get("/api/v1/system/resources")
    assert resources.status_code == 200
    stats = resources.json()
    assert stats["timestamp"]
    assert isinstance(stats["gpus"], list)
    if stats["memory_total_bytes"] is not None:
        assert stats["memory_used_bytes"] is not None
        assert stats["memory_total_bytes"] > 0

    schema = client.get("/api/v1/meta/settings").json()
    assert [section["id"] for section in schema["sections"]] == [
        "run",
        "structure",
        "calculation",
        "optimiser",
        "pso",
        "backend",
    ]
    paths = {
        field["path"] for section in schema["sections"] for field in section["fields"]
    }
    from gallop.config import RunSettings

    expected_leaves: set[str] = set()
    for section_name, field in RunSettings.model_fields.items():
        section_type = field.annotation
        for key in section_type.model_fields:
            expected_leaves.add(f"{section_name}.{key}")
    assert paths == expected_leaves, f"schema metadata drift: {expected_leaves ^ paths}"
    all_fields = {
        field["path"]: field
        for section in schema["sections"]
        for field in section["fields"]
    }
    for path in (
        "optimiser.torsion_shadowing",
        "optimiser.shadow_iters",
        "optimiser.Z_prime",
    ):
        assert all_fields[path]["level"] == "expert"
        assert all_fields[path]["label"] and all_fields[path]["description"]
    assert all_fields["optimiser.learning_rate_schedule"]["options"] == [
        "1cycle",
        "sqrt",
        "constant",
    ]
    assert all_fields["pso.particle_count_mode"]["option_labels"] == {
        "manual": "Manual",
        "auto_throughput": "Auto",
    }
    assert all_fields["backend.triton_block_mode"]["option_labels"] == {
        "manual": "Manual",
        "auto": "Auto",
    }
    assert all_fields["backend.intensity_triton_blocks"]["option_labels"] == {
        "default": "Tested defaults",
        "auto": "Auto",
    }
    assert "CUDA kernel" in all_fields["backend.triton_block_mode"]["description"]
    assert "CUDA kernel" in all_fields["backend.intensity_triton_blocks"]["label"]
    assert all_fields["calculation.dw_annealing_enabled"]["level"] == "standard"
    assert all_fields["calculation.dw_annealing_schedule"]["level"] == "standard"
    assert all_fields["calculation.dw_annealing_schedule"]["options"] == [
        "linear",
        "cosine",
    ]
    assert all_fields["calculation.dw_annealing_schedule"]["option_labels"] == {
        "linear": "Linear",
        "cosine": "Cosine",
    }
    assert all_fields["calculation.dw_annealing_start_sigma"]["kind"] == "float"
    assert all_fields["calculation.dw_annealing_start_sigma"]["unit"] == "Å"
    assert all_fields["calculation.dw_annealing_end_sigma"]["unit"] == "Å"
    assert all_fields["calculation.dw_annealing_start_sigma"]["level"] == "standard"
    assert "8π²σ²" in all_fields["calculation.dw_annealing_start_sigma"]["description"]
    for path in (
        "optimiser.optim",
        "optimiser.learning_rate_schedule",
        "optimiser.loss",
        "optimiser.restraint_weight_type",
        "pso.inertia_type",
        "pso.pso_representation",
        "backend.backend",
        "backend.compile_mode",
    ):
        labels = all_fields[path]["option_labels"]
        assert isinstance(labels, dict) and labels
    for section in schema["sections"]:
        for field in section["fields"]:
            assert field["label"] and field["description"]
            assert field["level"] in {"standard", "advanced", "expert"}
            assert "option_labels" in field

    default_doc = json.loads(
        (
            Path(gallop.__file__).resolve().parent / "user_settings" / "Default.json"
        ).read_text(encoding="utf-8")
    )
    assert schema["defaults"] == default_doc["run_settings"]
    assert schema["defaults"]["pso"]["particle_count_mode"] == "auto_throughput"
    assert schema["defaults"]["backend"]["triton_block_mode"] == "auto"
    assert schema["defaults"]["backend"]["intensity_triton_blocks"] == "auto"
    assert schema["defaults"]["calculation"]["dw_annealing_enabled"] is False
    assert schema["defaults"]["calculation"]["dw_annealing_schedule"] == "linear"
    assert schema["defaults"]["calculation"]["dw_annealing_start_sigma"] == 0.5
    assert schema["defaults"]["calculation"]["dw_annealing_end_sigma"] == 0.0

    examples = client.get("/api/v1/examples").json()["examples"]
    names = {item["id"]: item for item in examples}
    assert set(names) == {"famotidine-form-b", "verapamil-hcl"}
    fam = names["famotidine-form-b"]
    assert fam["program"] == "DASH"
    assert fam["total_dof"] == 13
    assert {file["filename"] for file in fam["files"]} >= {
        "Famotidine.sdi",
        "Famotidine.hcv",
        "Famotidine.pik",
        "Famotidine.tic",
        "Famotidine.dsl",
        "FOGVIG03_1.zmatrix",
    }
    assert names["verapamil-hcl"]["total_dof"] == 22


def test_example_validation_builds_structure_preview(client: TestClient) -> None:
    """Loading the Famotidine example yields a ready draft with parsed structure facts."""
    envelope = load_example(client)
    draft = envelope["draft"]
    assert draft["program"] == "DASH"
    assert draft["source"] == "example"
    assert draft["settings"]["backend"]["triton_block_mode"] == "auto"
    assert draft["settings"]["backend"]["intensity_triton_blocks"] == "auto"
    assert {file["role"] for file in draft["files"]} == {
        "primary",
        "supporting",
        "zmatrix",
    }

    response = client.post("/api/v1/workspaces/default/validate")
    assert response.status_code == 200
    result = response.json()
    assert result["ready"] is True, result["issues"]
    assert all(issue["severity"] != "error" for issue in result["issues"])
    assert all(
        issue["code"] in {"triton_auto_fallback", "particle_tuning_unsupported"}
        for issue in result["issues"]
        if issue["severity"] == "warning"
    )
    structure = result["structure"]
    assert structure["space_group_symbol"] == "P 1 21/c 1"
    assert structure["space_group_number"] == 14
    assert structure["reflections_available"] == 228
    assert structure["reflections_selected"] == 228
    assert structure["profile_available"] is True
    assert structure["total_dof"] == 13
    assert structure["wavelength"] == pytest.approx(1.54056)
    assert structure["cell"]["a"] == pytest.approx(17.76619)
    assert structure["fragments"][0]["atoms"] == 35
    assert "C1" in structure["atom_labels"]
    planned = result["planned"]
    assert planned["total_particles"] == 10000
    assert planned["total_iterations"] == 100
    assert planned["resolved_backend"]


def test_duplicate_zmatrix_rewrites_labels_and_updates_draft(
    client: TestClient,
) -> None:
    """Duplicating a Z-matrix creates a copy with unique _1/_2 atom labels."""
    envelope = load_example(client)
    draft = envelope["draft"]
    zm = next(file for file in draft["files"] if file["role"] == "zmatrix")
    response = client.post(
        f"/api/v1/workspaces/default/files/{zm['file_id']}/duplicate-zmatrix"
    )
    assert response.status_code == 200, response.text
    updated = response.json()["draft"]
    zm_files = [file for file in updated["files"] if file["role"] == "zmatrix"]
    assert len(zm_files) == 2
    assert {file["original_name"] for file in zm_files} == {
        "FOGVIG03_1.zmatrix",
        "FOGVIG03_1_2.zmatrix",
    }
    validation = client.post("/api/v1/workspaces/default/validate", json=updated).json()
    assert validation["ready"] is True, validation["issues"]
    structure = validation["structure"]
    assert len(structure["fragments"]) == 2
    labels = set(structure["atom_labels"])
    assert "C1_1" in labels and "C1_2" in labels
    assert len(labels) == len(structure["atom_labels"])
    assert structure["preview"]["labels_unique"] is True


def test_upload_auto_renames_duplicate_zmatrix_atom_labels_with_warning(
    client: TestClient, workspace_root: Path
) -> None:
    """Uploading a Z-matrix with duplicate labels rewrites them uniquely and returns a warning."""
    payload = b"""header
1 1 1 90 90 90
4 0
C 1.5 0 0 0 0 0 0 0 0 3.0 1.0 1 C1
C 1.5 0 0 0 0 0 1 0 0 3.0 1.0 2 C1
C 1.5 0 0 0 0 0 2 1 0 3.0 1.0 3 C2
C 1.5 0 0 0 0 0 3 2 1 3.0 1.0 4 C2
"""
    response = client.post(
        "/api/v1/workspaces/default/files",
        data={"program": "DASH"},
        files={"file": ("duplicate.zmatrix", payload, "application/octet-stream")},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["warnings"]
    assert "Auto-renamed duplicate atom labels" in result["warnings"][0]
    stored = result["file"]
    stored_path = (
        workspace_root
        / "workspaces"
        / "default"
        / "uploads"
        / f"{stored['file_id']}__duplicate.zmatrix"
    )
    assert stored_path.is_file()
    atoms = read_fragment(str(stored_path))
    assert atoms.atom_names == ["C1", "C1_2", "C2", "C2_2"]


def test_break_ring_opens_famotidine_ring_and_optionally_adds_restraint(
    client: TestClient, workspace_root: Path
) -> None:
    """Breaking a detected ring bond marks a ring torsion refinable and preserves draft validity."""
    envelope = load_example(client)
    draft = envelope["draft"]
    zm = next(file for file in draft["files"] if file["role"] == "zmatrix")
    before = client.post("/api/v1/workspaces/default/validate", json=draft).json()
    before_preview = before["structure"]["preview"]["fragments"][0]
    assert before_preview["ring_bonds"] == [[17, 18]]
    before_dof = before["structure"]["total_internal_dof"]

    response = client.post(
        f"/api/v1/workspaces/default/files/{zm['file_id']}/break-ring",
        json={"atom1": 16, "atom2": 17, "add_restraint": True},
    )
    assert response.status_code == 200, response.text
    updated = response.json()["draft"]
    derived_zm = next(file for file in updated["files"] if file["role"] == "zmatrix")
    assert derived_zm["file_id"] != zm["file_id"]
    assert derived_zm["original_name"] == zm["original_name"]
    assert derived_zm["derived_from"] == zm["file_id"]
    original_path = (
        workspace_root
        / "workspaces"
        / "default"
        / "uploads"
        / f"{zm['file_id']}__{zm['original_name']}"
    )
    assert original_path.is_file()
    assert original_path.read_text(encoding="utf-8") != (
        workspace_root
        / "workspaces"
        / "default"
        / "uploads"
        / f"{derived_zm['file_id']}__{derived_zm['original_name']}"
    ).read_text(encoding="utf-8")
    restraints = updated["settings"]["optimiser"]["restraints"]
    assert len(restraints) == 1
    assert restraints[0]["type"] == "distance"
    assert restraints[0]["atom1"] == 17
    assert restraints[0]["atom2"] == 18
    assert restraints[0]["zm1"] == "FOGVIG03_1.zmatrix"
    assert restraints[0]["zm2"] == "FOGVIG03_1.zmatrix"
    fragment = read_fragment(str(EXAMPLE_DIR / "FOGVIG03_1.zmatrix"))
    expected_distance = math.dist(
        fragment.initial_cartesian[16], fragment.initial_cartesian[17]
    )
    assert float(restraints[0]["value"]) == pytest.approx(expected_distance, abs=0.001)
    validation = client.post("/api/v1/workspaces/default/validate", json=updated).json()
    assert validation["ready"] is True, validation["issues"]
    after_preview = validation["structure"]["preview"]["fragments"][0]
    assert after_preview["ring_bonds"] == []
    assert [17, 18] not in after_preview["bonds"]
    assert validation["structure"]["total_internal_dof"] == before_dof + 1

    bad = client.post(
        f"/api/v1/workspaces/default/files/{derived_zm['file_id']}/break-ring",
        json={"atom1": 0, "atom2": 1},
    )
    assert bad.status_code == 422

    restored = client.post(
        f"/api/v1/workspaces/default/files/{derived_zm['file_id']}/restore-zmatrix"
    )
    assert restored.status_code == 200, restored.text
    restored_files = restored.json()["draft"]["files"]
    restored_zm = next(file for file in restored_files if file["role"] == "zmatrix")
    assert restored_zm["file_id"] == zm["file_id"]
    assert restored_zm.get("derived_from") is None


def test_empty_draft_blockers_and_invalid_settings(client: TestClient) -> None:
    """Missing files, invalid settings and incapable explicit backends produce blocking issues."""
    envelope = client.get("/api/v1/workspaces/default/draft").json()
    draft = envelope["draft"]
    validation = client.post("/api/v1/workspaces/default/validate", json=draft).json()
    assert validation["ready"] is False
    codes = {issue["code"] for issue in validation["issues"]}
    assert "missing_primary" in codes
    assert "missing_zmatrix" in codes

    load_example(client)
    envelope = client.get("/api/v1/workspaces/default/draft").json()
    draft = envelope["draft"]

    # Invalid cross-section constraint: cooldown must be < n_LO_iters for 1cycle.
    invalid = copy.deepcopy(draft)
    invalid["settings"]["optimiser"]["n_cooldown"] = 500
    validation = client.post("/api/v1/workspaces/default/validate", json=invalid).json()
    assert validation["ready"] is False
    assert any(
        issue["path"] == "optimiser.n_cooldown" and issue["severity"] == "error"
        for issue in validation["issues"]
    )
    launch = client.post(
        "/api/v1/workspaces/default/runs",
        json={"draft": invalid},
    )
    assert launch.status_code == 422
    assert launch.json()["issues"]

    # Incapable explicit backend on CPU.
    invalid_backend = copy.deepcopy(draft)
    invalid_backend["settings"]["run"]["device"] = "cpu"
    invalid_backend["settings"]["backend"]["backend"] = "fused"
    validation = client.post(
        "/api/v1/workspaces/default/validate", json=invalid_backend
    ).json()
    assert validation["ready"] is False
    assert any(issue["code"] == "backend_unavailable" for issue in validation["issues"])

    # Multi-GPU requires at least two splits and percentages summing to 100.
    invalid_multi = copy.deepcopy(draft)
    invalid_multi["settings"]["run"]["device"] = "multi"
    invalid_multi["settings"]["run"]["particle_division"] = [[0, 100]]
    validation = client.post(
        "/api/v1/workspaces/default/validate", json=invalid_multi
    ).json()
    assert validation["ready"] is False
    assert any(
        issue["path"] in {"run.device", "run.particle_division"}
        and issue["severity"] == "error"
        for issue in validation["issues"]
    )

    # Non-DASH profile request is a non-blocking warning.
    topas = copy.deepcopy(draft)
    topas["program"] = "TOPAS"
    topas["launch"]["profile"] = True
    topas["files"] = []
    validation = client.post("/api/v1/workspaces/default/validate", json=topas).json()
    assert any(issue["code"] == "profile_unavailable" for issue in validation["issues"])


def test_uploads_presets_documents_import_and_safety(
    client: TestClient, workspace_root: Path
) -> None:
    """Uploads, presets, settings docs/import, overwrite guards and path safety behave correctly."""
    load_example(client)

    # Upload supporting DASH file under a traversal-like original filename.
    sdi = (EXAMPLE_DIR / "Famotidine.sdi").read_bytes()
    response = client.post(
        "/api/v1/workspaces/default/files",
        data={"program": "DASH"},
        files={
            "file": (
                "../../Famotidine.hcv",
                (EXAMPLE_DIR / "Famotidine.hcv").read_bytes(),
                "application/octet-stream",
            )
        },
    )
    assert response.status_code == 201, response.text
    stored = response.json()["file"]
    assert stored["original_name"] == "Famotidine.hcv"
    assert stored["role"] == "supporting"
    assert stored["sha256"]
    uploads_dir = workspace_root / "workspaces" / "default" / "uploads"
    assert (uploads_dir / f"{stored['file_id']}__Famotidine.hcv").is_file()
    assert not (workspace_root / "Famotidine.hcv").exists()

    # Unsupported extension is rejected with structured issue.
    bad = client.post(
        "/api/v1/workspaces/default/files",
        data={"program": "DASH"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad.status_code == 422
    assert bad.json()["issues"][0]["code"] == "unsupported_file"

    # GSAS trust notice blocks validation/launch until acknowledged.
    gpx = client.post(
        "/api/v1/workspaces/default/files",
        data={"program": "GSAS-II"},
        files={
            "file": ("project.gpx", b"not a real pickle", "application/octet-stream")
        },
    )
    assert gpx.status_code == 201
    gpx_ref = gpx.json()["file"]
    assert gpx_ref["kind"] == "gsas_gpx_pickle"
    draft_env = client.get("/api/v1/workspaces/default/draft").json()
    gsas_draft = copy.deepcopy(draft_env["draft"])
    gsas_draft["program"] = "GSAS-II"
    gsas_draft["files"] = [gpx_ref]
    gsas_draft["acknowledgements"] = []
    validation = client.post(
        "/api/v1/workspaces/default/validate", json=gsas_draft
    ).json()
    assert validation["ready"] is False
    ack_issues = [
        issue
        for issue in validation["issues"]
        if issue["code"] == "gsas_pickle" and issue["requires_ack"]
    ]
    assert ack_issues
    expected_token = f"gsas_pickle:{gpx_ref['sha256']}"
    assert ack_issues[0]["ack_token"] == expected_token
    assert ack_issues[0]["file_id"] == gpx_ref["file_id"]

    # A bare legacy acknowledgement token is not content-bound and is rejected.
    bare_draft = copy.deepcopy(gsas_draft)
    bare_draft["acknowledgements"] = ["gsas_pickle"]
    bare_validation = client.post(
        "/api/v1/workspaces/default/validate", json=bare_draft
    ).json()
    assert bare_validation["ready"] is False
    assert any(
        issue["code"] == "gsas_pickle" and issue["requires_ack"]
        for issue in bare_validation["issues"]
    )

    # The content-bound token satisfies the trust gate for the same gpx file.
    bound_draft = copy.deepcopy(gsas_draft)
    bound_draft["acknowledgements"] = [expected_token]
    bound_validation = client.post(
        "/api/v1/workspaces/default/validate", json=bound_draft
    ).json()
    assert not any(
        issue["code"] == "gsas_pickle" and issue["requires_ack"]
        for issue in bound_validation["issues"]
    )
    assert any(
        issue["code"] == "gsas_pickle_acknowledged"
        for issue in bound_validation["issues"]
    )

    # Presets: built-ins exist, user create, overwrite guard, delete, read-only guard.
    presets = client.get("/api/v1/presets").json()["presets"]
    assert any(item["id"] == "library-default" for item in presets)
    assert all(item["changed_count"] >= 0 for item in presets)
    payload = {
        "name": "Tiny CPU smoke",
        "description": "Test preset",
        "settings": make_tiny_settings(draft_env["draft"]["settings"]),
        "launch": draft_env["draft"]["launch"],
        "overwrite": False,
    }
    created = client.post("/api/v1/presets", json=payload)
    assert created.status_code == 201, created.text
    preset_id = created.json()["id"]
    assert created.json()["source"] == "user"
    duplicate = client.post("/api/v1/presets", json=payload)
    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "overwrite_required"
    payload["overwrite"] = True
    overwritten = client.post("/api/v1/presets", json=payload)
    assert overwritten.status_code == 201
    assert overwritten.json()["id"] == preset_id
    exported = client.get(f"/api/v1/presets/{preset_id}/export")
    assert exported.status_code == 200
    assert exported.json()["schema_version"] == 2
    assert "attachment" in exported.headers["content-disposition"]
    assert client.delete("/api/v1/presets/library-default").status_code == 409
    assert client.delete(f"/api/v1/presets/{preset_id}").status_code == 200

    # Settings documents save/list/export/delete.
    doc = client.post(
        "/api/v1/settings/documents",
        json={
            "name": "smoke-doc",
            "settings": make_tiny_settings(draft_env["draft"]["settings"]),
            "launch": draft_env["draft"]["launch"],
            "overwrite": False,
        },
    )
    assert doc.status_code == 201, doc.text
    doc_id = doc.json()["id"]
    docs = client.get("/api/v1/settings/documents").json()["documents"]
    assert any(item["id"] == doc_id for item in docs)
    assert (
        client.get(f"/api/v1/settings/documents/{doc_id}/export").json()[
            "schema_version"
        ]
        == 2
    )
    assert client.delete("/api/v1/settings/documents/default").status_code == 409
    assert client.delete(f"/api/v1/settings/documents/{doc_id}").status_code == 200

    # Legacy settings import migrates ui_state launch options and restraint strings.
    legacy_document = {
        "run_settings": make_tiny_settings(draft_env["draft"]["settings"]),
        "ui_state": {
            "animate_structure": True,
            "structure_name": "Legacy structure",
            "memory_opt": True,
            "use_distance_restraints": True,
            "distance_restraints": {"0": "C1, O2, 1.54, 0.5"},
        },
    }
    imported = client.post(
        "/api/v1/settings/import", json={"document": legacy_document}
    )
    assert imported.status_code == 200, imported.text
    result = imported.json()
    assert result["migrated_legacy"] is True
    assert result["launch"]["save_trajectories"] is True
    assert result["launch"]["memory_opt"] is True
    assert result["launch"]["structure_name"] == "Legacy structure"
    assert result["settings"]["optimiser"]["restraints"][0]["type"] == "distance"
    assert result["changed_fields"]
    assert any(
        issue["code"] == "legacy_settings_migrated" for issue in result["issues"]
    )

    invalid_legacy = copy.deepcopy(legacy_document)
    invalid_legacy["ui_state"]["distance_restraints"] = {"0": "C1, O2, 1.54"}
    bad_import = client.post(
        "/api/v1/settings/import", json={"document": invalid_legacy}
    )
    assert bad_import.status_code == 422
    assert "requires 4 fields" in bad_import.json()["message"]

    # Path traversal-ish ids are rejected.
    assert client.get("/api/v1/runs/..%2F..%2Fetc").status_code in {404, 307}
    assert client.get("/api/v1/workspaces/..%2Fdefault").status_code in {404, 307}
    assert (
        client.get("/api/v1/workspaces/default/files/zzzzzzzzzzzz").status_code == 404
    )
    assert client.delete("/api/v1/workspaces/default").status_code == 409
    assert sdi


def test_real_tiny_run_artifacts_compare_duplicate_delete_and_events(
    client: TestClient,
) -> None:
    """A tiny real CPU run completes through Runner, streams events and exposes results/downloads."""
    load_example(client)
    draft = apply_tiny_draft(client, iterations=2)
    validation = client.post("/api/v1/workspaces/default/validate", json=draft).json()
    assert validation["ready"] is True, validation["issues"]
    assert validation["planned"]["total_particles"] == 50

    launch = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert launch.status_code == 201, launch.text
    run_id = launch.json()["run_id"]

    snapshot = poll_run(client, run_id, timeout=60)
    assert snapshot["status"] == "completed", snapshot.get("error")
    assert snapshot["error"] is None
    assert snapshot["best_chisqd"] == pytest.approx(1748.2279, rel=1e-3)
    assert snapshot["best_chisqd_with_h"] is not None
    assert snapshot["profile_chisqd"] is not None
    assert snapshot["profile_ratio"] is not None
    assert snapshot["resolved_backend"] == "reference"
    assert snapshot["device"] == "cpu"
    assert snapshot["seed"] == 123
    assert snapshot["best_iteration_index"] == 1
    assert len(snapshot["series"]) == 2
    assert snapshot["iteration_seconds"] is not None
    assert snapshot["iteration_seconds"] >= 0
    assert all(point["iteration_seconds"] is not None for point in snapshot["series"])
    assert snapshot["progress_fraction"] == 1.0
    assert snapshot["provenance"]["structure"]["space_group_symbol"] == "P 1 21/c 1"
    assert snapshot["input_hashes"]["FOGVIG03_1.zmatrix"]

    artifact_keys = {item["key"] for item in snapshot["artifacts"]}
    assert {
        "cif-0",
        "cif-1",
        "best_cif",
        "archive",
        "settings",
        "request",
        "manifest",
        "log",
        "convergence_csv",
    } <= artifact_keys

    # Artifact downloads and archive contents.
    best = client.get(f"/api/v1/runs/{run_id}/artifacts/best_cif")
    assert best.status_code == 200
    assert "attachment" in best.headers["content-disposition"]
    best_text = best.text
    assert "_cell_length_a" in best_text
    archive = client.get(f"/api/v1/runs/{run_id}/artifacts/archive")
    assert archive.status_code == 200
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zipped:
        names = set(zipped.namelist())
    assert any(name.startswith("cifs/") and name.endswith(".cif") for name in names)
    assert any(name.endswith("_best.cif") for name in names)
    assert {"settings.json", "request.json", "manifest.json", "log.txt"} <= names
    assert any(name.startswith("series/") for name in names)
    manifest = client.get(f"/api/v1/runs/{run_id}/artifacts/manifest").json()
    assert manifest["status"] == "completed"
    assert manifest["input_files"]
    assert manifest["summary"]["best_chisqd"] == pytest.approx(1748.2279, rel=1e-3)
    assert "log" in manifest["artifacts"][0]["label"].lower() or manifest["artifacts"]

    convergence_csv = client.get(f"/api/v1/runs/{run_id}/artifacts/convergence_csv")
    assert convergence_csv.status_code == 200
    csv_lines = convergence_csv.text.strip().splitlines()
    csv_header = csv_lines[0].split(",")
    assert "iteration_seconds" in csv_header
    iteration_column = csv_header.index("iteration_seconds")
    assert csv_header[iteration_column - 1] == "elapsed_seconds"
    assert len(csv_lines) == 3
    assert float(csv_lines[1].split(",")[iteration_column]) >= 0

    # Series endpoints.
    convergence = client.get(f"/api/v1/runs/{run_id}/series/convergence").json()
    assert len(convergence["series"]) == 2
    assert all(
        point["iteration_seconds"] is not None for point in convergence["series"]
    )
    swarm = client.get(f"/api/v1/runs/{run_id}/series/swarm", params={"index": 0})
    assert swarm.status_code == 200
    swarm_data = swarm.json()
    assert swarm_data["total_particles"] == 50
    assert len(swarm_data["points"]) == 50
    assert swarm_data["n_swarms"] == 1
    assert "histogram" not in swarm_data
    density = swarm_data["density"]
    assert density["method"] == "kde"
    assert density["space"] == "log10"
    assert density["bandwidth"] is not None and density["bandwidth"] > 0
    assert len(density["x"]) == len(density["totals"]) > 10
    assert len(density["per_swarm"]) == swarm_data["n_swarms"]
    assert all(len(curve) == len(density["x"]) for curve in density["per_swarm"])
    assert sum(density["totals"]) > 0
    assert swarm_data["iteration_seconds"] is not None
    profile = client.get(f"/api/v1/runs/{run_id}/series/profile", params={"index": 0})
    assert profile.status_code == 200
    profile_data = profile.json()
    assert profile_data["program"] == "DASH"
    assert (
        len(profile_data["x"])
        == len(profile_data["observed"])
        == len(profile_data["calculated"])
    )
    assert profile_data["stats"]["profile_chisqd"] > 0
    structure = client.get(
        f"/api/v1/runs/{run_id}/structure", params={"hide_h": "true"}
    ).json()
    assert "_atom_site" in structure["cif"]
    assert (
        " H "
        not in structure["cif"].split("_atom_site_type_symbol")[-1].split("loop_")[0]
        if "_atom_site_type_symbol" in structure["cif"]
        else True
    )
    structure_with_h = client.get(
        f"/api/v1/runs/{run_id}/structure", params={"hide_h": "false"}
    ).json()
    assert len(structure_with_h["cif"]) >= len(structure["cif"])

    # Event replay includes lifecycle and terminal events in order.
    events_response = client.get(f"/api/v1/runs/{run_id}/events", params={"after": 0})
    assert events_response.status_code == 200
    payloads = []
    for line in events_response.text.splitlines():
        if line.startswith("data: "):
            payloads.append(json.loads(line[len("data: ") :]))
    types = [item["type"] for item in payloads]
    assert types[0] == "run.queued"
    assert "run.started" in types
    assert types.count("iteration.completed") == 2
    assert "run.completed" in types
    assert types[-1] == "run.completed"
    assert any(item["type"] == "log" for item in payloads)
    assert any(
        item["type"] == "iteration.completed" and item["data"]["artifacts"]
        for item in payloads
    )
    completed_events = [
        item for item in payloads if item["type"] == "iteration.completed"
    ]
    assert len(completed_events) == 2
    assert all(
        item["data"]["iteration_seconds"] is not None for item in completed_events
    )
    assert all(item["data"]["iteration_seconds"] >= 0 for item in completed_events)
    assert any(
        "iteration " in item["data"].get("message", "")
        for item in payloads
        if item["type"] == "log"
    )
    # Local-progress samples are transient: forwarded live, never persisted to events.jsonl.
    assert "local.progress" not in types
    assert snapshot["local_progress"] is not None
    assert snapshot["local_progress"]["phase"] == "optimise"
    assert snapshot["local_progress"]["run_index"] == 1
    assert snapshot["local_progress"]["local_iteration"] == 2
    assert snapshot["local_progress"]["local_total_iterations"] == 2
    assert snapshot["local_progress"]["min_chisqd"] is not None
    assert snapshot["local_progress"]["updated_at"]
    assert client.get(f"/api/v1/runs/{run_id}").json()["events_revision"] == len(
        payloads
    )

    # Compare with a rerun from the same snapshot (same inputs => compatible).
    rerun = client.post(f"/api/v1/runs/{run_id}/rerun", json={})
    assert rerun.status_code == 201, rerun.text
    run2_id = rerun.json()["run_id"]
    snapshot2 = poll_run(client, run2_id, timeout=60)
    assert snapshot2["status"] == "completed"
    compare = client.post("/api/v1/runs/compare", json={"run_ids": [run_id, run2_id]})
    assert compare.status_code == 200, compare.text
    comparison = compare.json()
    assert len(comparison["runs"]) == 2
    assert len(comparison["metrics"]) == 2
    assert comparison["compatible_inputs"] is True
    assert comparison["metrics"][0]["best_chisqd"] == pytest.approx(1748.2279, rel=1e-3)
    assert isinstance(comparison["settings_diff"], list)
    assert comparison["notice"] is None

    # Duplicate back to a draft, then delete a finished run.
    duplicate = client.post(f"/api/v1/runs/{run_id}/duplicate")
    assert duplicate.status_code == 200, duplicate.text
    duplicated = duplicate.json()
    assert duplicated["workspace_id"] == "default"
    assert duplicated["draft"]["draft"]["settings"]["run"]["n_GALLOP_iters"] == 2
    assert duplicated["draft"]["draft"]["files"]
    assert client.delete(f"/api/v1/runs/{run_id}").status_code == 200
    assert client.get(f"/api/v1/runs/{run_id}").status_code == 404
    assert any(
        item["id"] == run2_id for item in client.get("/api/v1/runs").json()["runs"]
    )


def test_queue_cancel_and_queued_delete_guard(client: TestClient) -> None:
    """Queued/active cancellation works through the supervisor and preserves artifacts."""
    load_example(client)
    draft = apply_tiny_draft(client, iterations=12)
    draft["settings"]["optimiser"]["n_LO_iters"] = 150
    draft["settings"]["optimiser"]["n_cooldown"] = 20
    draft["settings"]["optimiser"]["learning_rate_schedule"] = "1cycle"
    draft["settings"]["pso"]["swarm_size"] = 200
    envelope = client.get("/api/v1/workspaces/default/draft").json()
    saved = client.put(
        "/api/v1/workspaces/default/draft",
        json={"draft": draft, "expected_version": envelope["version"]},
    )
    assert saved.status_code == 200, saved.text

    first = client.post("/api/v1/workspaces/default/runs", json={})
    assert first.status_code == 201, first.text
    first_id = first.json()["run_id"]
    second = client.post("/api/v1/workspaces/default/runs", json={})
    assert second.status_code == 201, second.text
    second_id = second.json()["run_id"]
    assert second.json()["queued"] is True
    assert second.json()["position"] == 1

    # Cannot delete an active/queued run.
    assert client.delete(f"/api/v1/runs/{first_id}").status_code == 409

    # Cancel the queued run immediately.
    cancelled_queued = client.post(f"/api/v1/runs/{second_id}/cancel")
    assert cancelled_queued.status_code == 200
    queued_snapshot = cancelled_queued.json()
    assert queued_snapshot["status"] == "cancelled"
    queued_artifacts = {item["key"] for item in queued_snapshot["artifacts"]}
    assert {"settings", "request", "manifest", "log", "archive"} <= queued_artifacts

    # Cancel the active run; it either cancels cooperatively or after the grace period.
    cancel = client.post(f"/api/v1/runs/{first_id}/cancel")
    assert cancel.status_code == 200
    assert (
        cancel.json()["cancel_requested"] is True
        or cancel.json()["status"] == "cancelled"
    )
    final = poll_run(client, first_id, timeout=20)
    assert final["status"] == "cancelled", final
    assert final["error"] is None
    assert final["progress_fraction"] is None or final["progress_fraction"] <= 1.0
    artifact_keys = {item["key"] for item in final["artifacts"]}
    assert {"settings", "request", "manifest", "log", "archive"} <= artifact_keys
    # Idempotent cancel returns the terminal snapshot.
    again = client.post(f"/api/v1/runs/{first_id}/cancel")
    assert again.status_code == 200
    assert again.json()["status"] == "cancelled"
    # Finished run can be deleted.
    assert client.delete(f"/api/v1/runs/{first_id}").status_code == 200


def test_learning_rate_phase_is_running_and_bounded(client: TestClient) -> None:
    """A small run with learning-rate search exercises the distinct LR phase and real result."""
    load_example(client)
    draft = apply_tiny_draft(client, iterations=1)
    draft["settings"]["optimiser"].update(
        {
            "find_lr": True,
            "n_LO_iters": 4,
            "n_cooldown": 2,
            "learning_rate_schedule": "1cycle",
        }
    )
    draft["settings"]["pso"].update({"n_swarms": 1, "swarm_size": 40})
    launch = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert launch.status_code == 201, launch.text
    run_id = launch.json()["run_id"]
    snapshot = poll_run(client, run_id, timeout=90)
    assert snapshot["status"] == "completed", snapshot.get("error")
    assert snapshot["selected_lr"] is not None
    assert snapshot["selected_lr"] > 0
    assert snapshot["best_chisqd"] is not None
    sweep = snapshot["learning_rate"]
    assert sweep is not None
    assert len(sweep["trial_values"]) == len(sweep["losses"])
    assert len(sweep["trial_values"]) > 1
    assert sweep["multiplication_factor"] is not None
    assert sweep["learning_rate"] == snapshot["selected_lr"]
    events = client.get(f"/api/v1/runs/{run_id}/events").text
    assert "learning_rate" in events
    assert "learning_rate.completed" in events
    payloads = [
        json.loads(line[len("data: ") :])
        for line in events.splitlines()
        if line.startswith("data: ")
    ]
    lr_events = [item for item in payloads if item["type"] == "learning_rate.completed"]
    assert len(lr_events) == 1
    lr_data = lr_events[0]["data"]
    assert lr_data["trial_values"] == sweep["trial_values"]
    assert lr_data["losses"] == sweep["losses"]
    assert lr_data["multiplication_factor"] == sweep["multiplication_factor"]
    assert lr_data["learning_rate"] == sweep["learning_rate"]
    local_progress = [item for item in payloads if item["type"] == "local.progress"]
    assert local_progress == []


def test_local_progress_live_sse_and_snapshot_updates(client: TestClient) -> None:
    """Live SSE forwards throttled local progress and GET/runs exposes the latest sample."""
    load_example(client)
    draft = apply_tiny_draft(client, iterations=1)
    draft["settings"]["optimiser"].update(
        {"n_LO_iters": 30, "n_cooldown": 10, "learning_rate_schedule": "constant"}
    )
    draft["settings"]["pso"].update({"n_swarms": 1, "swarm_size": 120})
    launch = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert launch.status_code == 201, launch.text
    run_id = launch.json()["run_id"]
    response = client.get(f"/api/v1/runs/{run_id}/events", params={"after": 0})
    assert response.status_code == 200
    payloads = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    types = [item["type"] for item in payloads]
    assert types[-1] == "run.completed"
    local_events = [
        item["data"] for item in payloads if item["type"] == "local.progress"
    ]
    assert local_events, types
    assert all(item["phase"] == "optimise" for item in local_events)
    assert all(item["run_index"] == 1 for item in local_events)
    assert all(item["local_total_iterations"] == 30 for item in local_events)
    assert any(
        item["min_chisqd"] is not None and item["min_chisqd"] > 0
        for item in local_events
    )
    iterations = [item["local_iteration"] for item in local_events]
    assert iterations == sorted(iterations)
    assert 1 <= iterations[0] <= 30
    assert iterations[-1] <= 30
    # Throttled to roughly 5 Hz plus the final step, not one event per LO step.
    assert len(local_events) < 30
    final = poll_run(client, run_id, timeout=90)
    assert final["status"] == "completed", final.get("error")
    assert final["local_progress"]["local_iteration"] == 30
    assert final["local_progress"]["local_total_iterations"] == 30


def test_worker_kde_density_uses_full_particle_swarm() -> None:
    """KDE curves are computed in log space over every particle and normalise per curve."""
    import numpy as np

    from gallop.ui import job_worker

    values = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    density = job_worker._compute_swarm_density(values, n_swarms=2, swarm_size=3)
    assert density["method"] == "kde"
    assert density["space"] == "log10"
    assert density["bandwidth"] is not None and density["bandwidth"] > 0
    assert len(density["x"]) == job_worker.KDE_GRID_POINTS
    assert len(density["per_swarm"]) == 2
    assert all(len(curve) == len(density["x"]) for curve in density["per_swarm"])
    log_x = np.log10(np.asarray(density["x"]))

    def integrate(curve: list[float]) -> float:
        """Integrate one trapezoid curve over the log grid."""
        array = np.asarray(curve)
        return float(np.sum((array[:-1] + array[1:]) * np.diff(log_x) / 2.0))

    assert integrate(density["totals"]) == pytest.approx(1.0, abs=0.02)
    assert integrate(density["per_swarm"][0]) == pytest.approx(1.0, abs=0.02)
    assert integrate(density["per_swarm"][1]) == pytest.approx(1.0, abs=0.02)
    empty = job_worker._compute_swarm_density(np.array([0.0, -1.0]), 1, 2)
    assert empty["x"] == []
    assert empty["totals"] == []
    assert empty["per_swarm"] == []


def test_worker_local_progress_throttle_helper() -> None:
    """Throttle allows ~5 samples/s and always emits the final local step."""
    from gallop.ui import job_worker

    interval = job_worker.LOCAL_PROGRESS_MIN_INTERVAL_SECONDS
    assert interval == pytest.approx(0.2)
    last = -interval
    assert job_worker._should_emit_local_progress(last, 0.0, 1, 100) is True
    assert job_worker._should_emit_local_progress(0.0, 0.05, 2, 100) is False
    assert job_worker._should_emit_local_progress(0.0, 0.25, 3, 100) is True
    assert job_worker._should_emit_local_progress(99.95, 99.99, 100, 100) is True


def test_default_workspace_root_precedence_and_platform_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit root > env var > platform default; platform paths match OS conventions."""
    explicit = tmp_path / "explicit"
    env_root = tmp_path / "env-root"
    home = tmp_path / "home"
    home.mkdir()
    assert (
        workspace.default_workspace_root(
            explicit,
            env={"GALLOP_UI_WORKSPACE_ROOT": str(env_root)},
            home=home,
            system="Linux",
        )
        == explicit
    )
    assert (
        workspace.default_workspace_root(
            None,
            env={"GALLOP_UI_WORKSPACE_ROOT": str(env_root)},
            home=home,
            system="Linux",
        )
        == env_root
    )

    win_home = tmp_path / "win-home"
    assert (
        workspace.default_workspace_root(
            None, env={"USERPROFILE": str(win_home)}, home=home, system="Windows"
        )
        == win_home / "Documents" / "gallop"
    )
    assert (
        workspace.default_workspace_root(None, env={}, home=home, system="Windows")
        == home / "Documents" / "gallop"
    )
    assert (
        workspace.default_workspace_root(None, env={}, home=home, system="Darwin")
        == home / "Documents" / "gallop"
    )

    (home / "Documents").mkdir()
    assert (
        workspace.default_workspace_root(None, env={}, home=home, system="Linux")
        == home / "Documents" / "gallop"
    )
    xdg_documents = tmp_path / "xdg-documents"
    xdg_documents.mkdir()
    assert (
        workspace.default_workspace_root(
            None,
            env={"XDG_DOCUMENTS_DIR": str(xdg_documents)},
            home=home,
            system="Linux",
        )
        == xdg_documents / "gallop"
    )

    bare_home = tmp_path / "bare-home"
    bare_home.mkdir()
    assert (
        workspace.default_workspace_root(None, env={}, home=bare_home, system="Linux")
        == bare_home / "gallop"
    )

    # Defaults read platform.system()/Path.home() when not injected.
    monkeypatch.setattr(workspace.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("GALLOP_UI_WORKSPACE_ROOT", raising=False)
    assert workspace.default_workspace_root() == home / "Documents" / "gallop"


def test_legacy_workspace_detection_is_non_destructive(tmp_path: Path) -> None:
    """Legacy Streamlit settings data produce notices without moving files."""
    current_root = tmp_path / "fresh-root"
    home = tmp_path / "home"
    legacy_settings = home / ".local" / "share" / "gallop" / "user_settings"
    legacy_settings.mkdir(parents=True)
    (legacy_settings / "Saved.json").write_text("{}", encoding="utf-8")

    notices = workspace.detect_legacy_workspace_data(
        current_root, home=home, system="Linux"
    )
    by_kind = {notice["kind"]: notice for notice in notices}
    assert set(by_kind) == {"streamlit_user_settings"}
    assert by_kind["streamlit_user_settings"]["path"] == str(legacy_settings.resolve())
    assert by_kind["streamlit_user_settings"]["documents"] == 1
    assert "untouched" in by_kind["streamlit_user_settings"]["message"]
    assert (legacy_settings / "Saved.json").is_file()

    # No notice when the legacy location is the active root and no Streamlit dir exists.
    other_home = tmp_path / "other-home"
    other_home.mkdir()
    assert (
        workspace.detect_legacy_workspace_data(
            tmp_path / "legacy-var",
            home=other_home,
            system="Linux",
        )
        == []
    )
    store = workspace.WorkspaceStore(tmp_path / "store-root", legacy_notices=notices)
    assert store.legacy_notices == notices

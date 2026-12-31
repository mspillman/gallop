"""Security, concurrency, workspace and validation regression tests."""

from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from helpers import load_example

import gallop
from gallop.config import RunSettings
from gallop.ui import capabilities, models, runs, server, settings_schema, workspace

EXAMPLE_DIR = Path(gallop.__file__).resolve().parent / "example_data"

pytestmark = pytest.mark.ui


def _healthy_client(app: Any, base_url: str = "http://127.0.0.1:8765") -> TestClient:
    """Return a TestClient bound to an application with an allowed base URL."""
    return TestClient(app, base_url=base_url)


def _write_run_snapshot(
    workspace_root: Path,
    run_id: str,
    snapshot: dict[str, Any],
    *,
    workspace_id: str = "default",
    events: list[dict[str, Any]] | None = None,
) -> Path:
    """Create a run directory with a snapshot and optional event log for tests."""
    run_dir = workspace_root / "workspaces" / workspace_id / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "snapshot.json").write_text(
        json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"
    )
    if events is not None:
        (run_dir / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
        )
    return run_dir


def test_upload_size_cap_precheck_and_stream_limit(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized uploads return 413 via Content-Length precheck and bounded streaming read."""
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 1024)
    monkeypatch.setattr(workspace, "MAX_UPLOAD_BYTES", 1024)

    # Streaming limit: request overhead stays below the middleware allowance, so
    # the route's bounded read must reject before buffering the whole body.
    stream_reject = client.post(
        "/api/v1/workspaces/default/files",
        data={"program": "DASH"},
        files={"file": ("big.zmatrix", b"x" * 2048, "application/octet-stream")},
    )
    assert stream_reject.status_code == 413, stream_reject.text
    assert stream_reject.json()["issues"][0]["code"] == "payload_too_large"

    # Content-Length precheck: reject before multipart parsing for a clearly
    # oversized declared body.
    precheck_reject = client.post(
        "/api/v1/workspaces/default/files",
        data={"program": "DASH"},
        files={"file": ("huge.zmatrix", b"x" * 70_000, "application/octet-stream")},
    )
    assert precheck_reject.status_code == 413, precheck_reject.text
    assert "Upload request is larger" in precheck_reject.json()["message"]

    # A normal file under the limit still uploads.
    accepted = client.post(
        "/api/v1/workspaces/default/files",
        data={"program": "DASH"},
        files={"file": ("small.zmatrix", b"x" * 100, "application/octet-stream")},
    )
    assert accepted.status_code == 201, accepted.text


def test_host_and_origin_validation_and_nosniff(client: TestClient) -> None:
    """Spoofed Host headers and cross-origin POSTs are rejected; responses carry nosniff."""
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.headers["x-content-type-options"] == "nosniff"

    spoofed = client.get("/api/v1/health", headers={"Host": "evil.example:8765"})
    assert spoofed.status_code == 403
    assert spoofed.headers["x-content-type-options"] == "nosniff"
    assert "Host" in spoofed.json()["message"]

    cross_origin = client.post(
        "/api/v1/workspaces/default/validate",
        headers={"Origin": "http://evil.example"},
        json={},
    )
    assert cross_origin.status_code == 403
    assert "Cross-origin" in cross_origin.json()["message"]

    same_origin = client.post(
        "/api/v1/workspaces/default/validate",
        headers={"Origin": "http://127.0.0.1:8765"},
        json={},
    )
    assert same_origin.status_code == 200

    null_origin = client.post(
        "/api/v1/workspaces/default/validate",
        headers={"Origin": "null"},
        json={},
    )
    assert null_origin.status_code == 403


def test_non_loopback_host_binding_and_url_formatting(tmp_path: Path) -> None:
    """Non-loopback bind hosts allow that host/IP literal but reject other names."""
    assert server.format_server_url("127.0.0.1", 8765) == "http://localhost:8765/"
    assert server.format_server_url("0.0.0.0", 8765) == "http://localhost:8765/"
    assert server.format_server_url("::1", 8765) == "http://[::1]:8765/"
    assert server.format_server_url("::", 8765) == "http://localhost:8765/"
    assert server.format_server_url("192.168.1.20", 8765) == "http://192.168.1.20:8765/"

    app = server.create_app(workspace_root=tmp_path / "ws", host="192.168.1.50")
    with _healthy_client(app, base_url="http://192.168.1.50:8765") as client:
        system = client.get("/api/v1/system")
        assert system.status_code == 200
        assert system.json()["server"]["loopback"] is False
        assert system.json()["server"]["bind_host"] == "192.168.1.50"
        assert (
            client.get("/api/v1/health", headers={"Host": "evil.example"}).status_code
            == 403
        )
        allowed_origin = client.post(
            "/api/v1/workspaces/default/validate",
            headers={"Origin": "http://192.168.1.50:8765"},
            json={},
        )
        assert allowed_origin.status_code == 200

    wildcard_app = server.create_app(workspace_root=tmp_path / "ws2", host="0.0.0.0")
    with _healthy_client(wildcard_app, base_url="http://192.168.1.99:8765") as client:
        assert client.get("/api/v1/health").status_code == 200
        assert (
            client.get("/api/v1/health", headers={"Host": "evil.example"}).status_code
            == 403
        )


def test_draft_conflict_and_concurrent_writes(
    client: TestClient, workspace_root: Path
) -> None:
    """Stale expected versions return 409 and concurrent same-version writes allow one winner."""
    envelope = client.get("/api/v1/workspaces/default/draft").json()
    draft = envelope["draft"]
    saved = client.put(
        "/api/v1/workspaces/default/draft",
        json={"draft": draft, "expected_version": envelope["version"]},
    )
    assert saved.status_code == 200, saved.text
    stale = client.put(
        "/api/v1/workspaces/default/draft",
        json={"draft": draft, "expected_version": envelope["version"]},
    )
    assert stale.status_code == 409
    assert stale.json()["current"]["version"] == saved.json()["version"]

    store = workspace.WorkspaceStore(workspace_root)
    current = store.read_draft("default")

    def attempt(index: int) -> str:
        """Attempt one conditional write and return 'ok' or 'conflict'."""
        candidate = copy.deepcopy(current.draft)
        candidate.launch.structure_name = f"Writer {index}"
        try:
            store.write_draft("default", candidate, expected_version=current.version)
        except workspace.ConflictError:
            return "conflict"
        return "ok"

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(attempt, range(6)))
    assert results.count("ok") == 1
    assert results.count("conflict") == 5


def test_concurrent_uploads_preserve_index_entries(
    workspace_root: Path,
) -> None:
    """Concurrent uploads do not drop each other's records from the upload index."""
    store = workspace.WorkspaceStore(workspace_root)
    from concurrent.futures import ThreadPoolExecutor

    def upload(index: int) -> str:
        """Store one distinct z-matrix upload and return its file id."""
        record = store.add_file(
            "default",
            f"fragment_{index}.zmatrix",
            f"ATOM {index}\n".encode("utf-8"),
            "DASH",
            role_hint="zmatrix",
        )
        return record.file_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(upload, range(8)))
    records = store._read_uploads_index(workspace_root / "workspaces" / "default")
    assert set(ids) <= set(records)


def test_workspace_lifecycle_and_blank_name_validation(
    client: TestClient, workspace_root: Path
) -> None:
    """Workspace names strip whitespace, reject blanks, slug-collide and delete safely."""
    blank = client.post("/api/v1/workspaces", json={"name": "   "})
    assert blank.status_code == 422
    assert blank.json()["issues"][0]["path"] == "name"

    first = client.post("/api/v1/workspaces", json={"name": "  Alpha Study  "})
    assert first.status_code == 201, first.text
    assert first.json()["id"] == "alpha-study"
    assert first.json()["name"] == "Alpha Study"

    second = client.post("/api/v1/workspaces", json={"name": "Alpha Study"})
    assert second.status_code == 201, second.text
    assert second.json()["id"] == "alpha-study-2"
    assert second.json()["id"] != first.json()["id"]

    assert client.delete("/api/v1/workspaces/default").status_code == 409
    assert client.delete("/api/v1/workspaces/alpha-study").status_code == 200
    assert client.get("/api/v1/workspaces/alpha-study").status_code == 404

    # A workspace with a non-terminal run cannot be deleted.
    run_id = "20250101-000000-blocker-abcd"
    _write_run_snapshot(
        workspace_root,
        run_id,
        {
            "id": run_id,
            "workspace_id": "alpha-study-2",
            "name": "Active",
            "slug": "active",
            "status": "running",
            "phase": "running",
            "created_at": "2025-01-01T00:00:00+00:00",
        },
        workspace_id="alpha-study-2",
    )
    blocked = client.delete("/api/v1/workspaces/alpha-study-2")
    assert blocked.status_code == 409
    assert "active runs" in blocked.json()["message"]


def test_delete_file_updates_draft_and_index(client: TestClient) -> None:
    """Deleting an upload removes the record, stored bytes and draft reference."""
    envelope = load_example(client)
    draft = envelope["draft"]
    target = next(ref for ref in draft["files"] if ref["role"] == "supporting")
    deleted = client.delete(f"/api/v1/workspaces/default/files/{target['file_id']}")
    assert deleted.status_code == 200, deleted.text
    updated = deleted.json()
    assert updated["version"] > envelope["version"]
    assert target["file_id"] not in {
        ref["file_id"] for ref in updated["draft"]["files"]
    }
    assert (
        client.delete(
            f"/api/v1/workspaces/default/files/{target['file_id']}"
        ).status_code
        == 404
    )
    missing = client.delete("/api/v1/workspaces/default/files/ffffffffffff")
    assert missing.status_code == 404


def test_supplied_draft_validation_and_scratch_cleanup(
    client: TestClient, workspace_root: Path
) -> None:
    """Supplied drafts drive validation; validation scratch dirs are cleaned and swept."""
    envelope = load_example(client)
    draft = copy.deepcopy(envelope["draft"])
    supplied = copy.deepcopy(draft)
    supplied["launch"]["structure_name"] = "Supplied Name"
    result = client.post("/api/v1/workspaces/default/validate", json=supplied).json()
    assert result["ready"] is True, result["issues"]
    assert result["derived_name"] == "Supplied Name"
    # The persisted draft was not changed by validating a supplied draft.
    stored = client.get("/api/v1/workspaces/default/draft").json()
    assert stored["version"] == envelope["version"]

    assert not list(workspace_root.glob(".validate-*"))

    stale = workspace_root / ".validate-stale"
    stale.mkdir()
    (stale / "leftover").write_text("x", encoding="utf-8")
    store = workspace.WorkspaceStore(workspace_root)
    assert not stale.exists()
    assert store.root == workspace_root.resolve()


def test_get_draft_is_write_free_and_api_path_returns_json(
    client: TestClient, workspace_root: Path
) -> None:
    """GET draft does not create draft.json; /api returns JSON 404 with nosniff."""
    draft_path = workspace_root / "workspaces" / "default" / "draft.json"
    assert not draft_path.exists()
    first = client.get("/api/v1/workspaces/default/draft")
    assert first.status_code == 200
    assert first.json()["version"] == 1
    assert not draft_path.exists()
    second = client.get("/api/v1/workspaces/default/draft")
    assert second.json()["draft"] == first.json()["draft"]

    api_path = client.get("/api")
    assert api_path.status_code == 404
    assert api_path.headers["content-type"].startswith("application/json")
    assert api_path.json()["message"] == "Not found"
    assert api_path.headers["x-content-type-options"] == "nosniff"


def test_static_serving_traversal_and_missing_assets(tmp_path: Path) -> None:
    """Static hosting rejects traversal and symlink escapes and handles missing assets."""
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text(
        '<!doctype html><div id="root">ok</div>', encoding="utf-8"
    )
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET", encoding="utf-8")
    (static_dir / "escape.txt").symlink_to(secret)

    app = server.create_app(workspace_root=tmp_path / "ws", static_dir=static_dir)
    with _healthy_client(app) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert '<div id="root">ok</div>' in index.text
        assert client.get("/api/docs").status_code == 200
        assert client.get("/api/openapi.json").status_code == 200

        traversal = client.get("/..%2F..%2Fsecret.txt")
        assert "TOPSECRET" not in traversal.text
        symlink_escape = client.get("/escape.txt")
        assert "TOPSECRET" not in symlink_escape.text

    missing_app = server.create_app(
        workspace_root=tmp_path / "ws2", static_dir=tmp_path / "absent"
    )
    with _healthy_client(missing_app) as client:
        missing = client.get("/")
        assert missing.status_code == 200
        assert "frontend assets are missing" in missing.text


def test_schema_metadata_and_array_schedule_rejection(client: TestClient) -> None:
    """Expert torsion fields are schema-visible, diffable and array schedule is rejected."""
    schema = settings_schema.settings_schema()
    fields = {
        field["path"]: field
        for section in schema["sections"]
        for field in section["fields"]
    }
    assert fields["optimiser.torsion_shadowing"]["level"] == "expert"
    assert fields["optimiser.shadow_iters"]["level"] == "expert"
    assert fields["optimiser.Z_prime"]["level"] == "expert"

    changed = settings_schema.changed_from_default(
        {"optimiser": {"torsion_shadowing": True, "shadow_iters": 3, "Z_prime": 2}}
    )
    changed_paths = {item["path"] for item in changed}
    assert {
        "optimiser.torsion_shadowing",
        "optimiser.shadow_iters",
        "optimiser.Z_prime",
    } <= changed_paths

    diff_paths = {
        item["path"]
        for item in settings_schema.settings_diff(
            [
                {"optimiser": {"torsion_shadowing": False, "Z_prime": 1}},
                {"optimiser": {"torsion_shadowing": True, "Z_prime": 2}},
            ]
        )
    }
    assert {"optimiser.torsion_shadowing", "optimiser.Z_prime"} <= diff_paths

    with pytest.raises(ValueError, match="reserved for the internal"):
        RunSettings.model_validate({"optimiser": {"learning_rate_schedule": "array"}})

    load_example(client)
    draft = client.get("/api/v1/workspaces/default/draft").json()["draft"]
    draft["settings"]["optimiser"]["learning_rate_schedule"] = "array"
    response = client.post("/api/v1/workspaces/default/validate", json=draft)
    assert response.status_code == 200
    result = response.json()
    assert result["ready"] is False
    assert any(
        issue["path"] == "optimiser.learning_rate_schedule"
        and issue["severity"] == "error"
        for issue in result["issues"]
    )


def test_backend_issue_discriminator_and_preview() -> None:
    """Backend preview failures carry an explicit device/backend discriminator."""
    device_preview = capabilities.BackendPreview(
        requested="fused", error="GPU 0 is not available", error_kind="device"
    )
    device_issue = capabilities.backend_issues(device_preview)[0]
    assert device_issue.path == "run.device"
    assert device_issue.code == "device_unavailable"

    backend_preview = capabilities.BackendPreview(
        requested="fused",
        error="fused unavailable: no triton",
        error_kind="backend",
    )
    backend_issue = capabilities.backend_issues(backend_preview)[0]
    assert backend_issue.path == "backend.backend"
    assert backend_issue.code == "backend_unavailable"
    assert "Requested backend is unavailable" in backend_issue.message

    # New device errors that do not start with "GPU " stay device issues.
    other_device = capabilities.BackendPreview(
        requested="auto", error="device capacity exceeded", error_kind="device"
    )
    assert capabilities.backend_issues(other_device)[0].code == "device_unavailable"


def test_backend_preview_without_triton_uses_reference_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CUDA preview without Triton resolves to reference rather than compile."""
    monkeypatch.setattr(capabilities, "_triton_available", lambda: False)
    settings = RunSettings.model_validate({"run": {"device": "auto"}})
    devices = [
        {
            "index": 0,
            "name": "NVIDIA GPU",
            "available": True,
            "capability": "sm_75",
            "total_memory_bytes": 6_000_000_000,
        }
    ]
    preview = capabilities.preview_backend(settings, devices)
    assert preview.device == "cuda:0"
    assert preview.resolved == "reference"
    assert preview.geometry_backend == "reference"
    assert preview.intensities_backend == "reference"
    assert preview.compile_available is False
    assert any("Auto fell back to reference" in note for note in preview.notes)


def test_defaults_are_cached_but_detached_and_find_run_dir_scans_directly(
    tmp_path: Path,
) -> None:
    """load_defaults isolates mutations and find_run_dir does not build overviews."""
    first_settings, first_launch = settings_schema.load_defaults()
    first_settings.run.n_GALLOP_runs = 999
    first_launch.structure_name = "Mutated"
    second_settings, second_launch = settings_schema.load_defaults()
    assert second_settings.run.n_GALLOP_runs == 1
    assert second_launch.structure_name == ""

    store = workspace.WorkspaceStore(tmp_path / "store")
    run_id = "20250101-000000-direct-abcd"
    run_dir = _write_run_snapshot(
        store.root,
        run_id,
        {
            "id": run_id,
            "workspace_id": "default",
            "name": "Direct",
            "slug": "direct",
            "status": "completed",
            "phase": "completed",
            "created_at": "2025-01-01T00:00:00+00:00",
        },
    )

    def fail_list_workspaces() -> list[Any]:
        """Fail if find_run_dir falls back to scanning workspace overviews."""
        raise AssertionError("find_run_dir must not call list_workspaces")

    store.list_workspaces = fail_list_workspaces  # type: ignore[method-assign]
    found_workspace, found_dir = store.find_run_dir(run_id)
    assert found_workspace == "default"
    assert found_dir == run_dir.resolve()


def test_convergence_csv_preserves_zero_and_quotes_markers() -> None:
    """Convergence CSV uses csv quoting and keeps 0.0 values inside cells."""
    series = [
        {
            "index": 0,
            "run_index": 0,
            "iteration": 1,
            "best_chisqd": 1.25,
            "mean_chisqd": 2.5,
            "best_chisqd_with_h": 0.0,
            "profile_chisqd": 0.0,
            "profile_ratio": 0.0,
            "elapsed_seconds": 0.0,
            "iteration_seconds": 0.0,
            "best_so_far": 0.0,
            "markers": ["global_update,comma"],
        }
    ]
    text = runs._convergence_csv_text(series)
    assert '"global_update,comma"' in text
    rows = list(csv.reader(io.StringIO(text)))
    header = rows[0]
    row = dict(zip(header, rows[1]))
    assert row["best_chisqd_with_h"] == "0.0"
    assert row["profile_chisqd"] == "0.0"
    assert row["profile_ratio"] == "0.0"
    assert row["iteration_seconds"] == "0.0"
    assert row["best_so_far"] == "0.0"
    assert row["markers"] == "global_update,comma"


def test_version_is_single_source_and_dead_event_model_removed(
    client: TestClient,
) -> None:
    """Health, schema and system versions share the package version; EventMessage is gone."""
    health = client.get("/api/v1/health").json()
    schema = client.get("/api/v1/meta/settings").json()
    system = client.get("/api/v1/system").json()
    assert health["version"] == gallop.__version__
    assert schema["app"]["version"] == gallop.__version__
    assert system["app"]["version"] == gallop.__version__
    assert system["app"]["gallop_version"] == gallop.__version__
    assert not hasattr(models, "EventMessage")


def test_create_app_env_root_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """create_app resolves GALLOP_UI_WORKSPACE_ROOT when no explicit root is supplied."""
    env_root = tmp_path / "env-root"
    monkeypatch.setenv("GALLOP_UI_WORKSPACE_ROOT", str(env_root))
    app = server.create_app(workspace_root=None)
    assert app.state.store.root == env_root.resolve()

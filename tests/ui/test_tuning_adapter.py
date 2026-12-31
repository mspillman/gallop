"""Browser UI tuning adapter tests: validation, estimate endpoint and launch provenance."""

from __future__ import annotations

import copy
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from helpers import load_example, make_tiny_settings, poll_run

from gallop.api.particle_tuning import ParticleTuningValidationError
from gallop.config import RunRequest
from gallop.ui import job_worker, runs, settings_schema, tuning

pytestmark = pytest.mark.ui


def _tiny_draft(client: TestClient) -> tuple[dict[str, Any], int]:
    """Load the Famotidine example and return a tiny CPU draft and its version."""
    load_example(client)
    envelope = client.get("/api/v1/workspaces/default/draft").json()
    draft = copy.deepcopy(envelope["draft"])
    draft["settings"] = make_tiny_settings(draft["settings"])
    return draft, int(envelope["version"])


def _tuning_summary(
    *,
    n_swarms: int = 4,
    swarm_size: int = 50,
    total_particles: int = 200,
    triton_block_s: int = 64,
) -> dict[str, Any]:
    """Return a strict-JSON tuning provenance summary with effective resolved values."""
    return {
        "requested_modes": {
            "particle_count_mode": "auto_throughput",
            "triton_block_mode": "auto",
            "intensity_triton_blocks": "auto",
        },
        "cache_dir_present": True,
        "cache_dir": "/tmp/workspace/tuning_cache",
        "tuning_performed": True,
        "particle": {
            "requested_mode": "auto_throughput",
            "source": "probe",
            "n_swarms": n_swarms,
            "swarm_size": swarm_size,
            "total_particles": total_particles,
            "cache_key": None,
            "cache_age_seconds": None,
            "fallback_reason": None,
            "predicted_iteration_seconds": None,
            "predicted_iteration_scope": "local_optimisation_phase",
            "predicted_throughput": None,
            "peak_memory_bytes": None,
            "stop_reason": "completed",
            "probe_elapsed_seconds": None,
            "probe_triton": None,
            "run_triton": {
                "triton_block_s": triton_block_s,
                "intensity_blocks": [128, 16, 128, 8],
                "fast_trig": True,
            },
            "triton_config_matches_run": None,
            "selected_measurement": None,
            "measurements": {"count": 0, "succeeded": 0, "failed": 0, "candidates": []},
        },
        "triton": {
            "requested_modes": {
                "triton_block_mode": "auto",
                "intensity_triton_blocks": "auto",
            },
            "triton_block_s": triton_block_s,
            "intensity_blocks": [128, 16, 128, 8],
            "fast_trig": True,
            "families": {},
        },
        "warnings": ["tuning fallback warning"],
    }


def test_validation_tuning_modes_against_device_and_backend(
    client: TestClient,
) -> None:
    """Auto tuning modes are validated against resolved device/backend capabilities."""
    draft, _version = _tiny_draft(client)

    default_result = client.post(
        "/api/v1/workspaces/default/validate", json=draft
    ).json()
    assert default_result["ready"] is True
    assert {
        issue["path"]
        for issue in default_result["issues"]
        if issue["code"] == "triton_auto_fallback"
    } == {"backend.triton_block_mode", "backend.intensity_triton_blocks"}

    manual_draft = copy.deepcopy(draft)
    manual_draft["settings"]["backend"].update(
        {"triton_block_mode": "manual", "intensity_triton_blocks": "default"}
    )
    manual = client.post(
        "/api/v1/workspaces/default/validate", json=manual_draft
    ).json()
    assert manual["ready"] is True
    assert not any(
        issue["code"] in {"particle_tuning_unsupported", "triton_auto_fallback"}
        for issue in manual["issues"]
    )

    particle = copy.deepcopy(draft)
    particle["settings"]["pso"]["particle_count_mode"] = "auto_throughput"
    cpu_result = client.post(
        "/api/v1/workspaces/default/validate", json=particle
    ).json()
    assert cpu_result["ready"] is True
    cpu_issue = next(
        issue
        for issue in cpu_result["issues"]
        if issue["code"] == "particle_tuning_unsupported"
    )
    assert cpu_issue["path"] == "pso.particle_count_mode"
    assert cpu_issue["severity"] == "warning"
    assert "single CUDA device" in cpu_issue["message"]
    assert "configured particle counts" in cpu_issue["message"]
    assert "will be used" in cpu_issue["message"]
    assert "Manual" in cpu_issue["action"]

    multi = copy.deepcopy(particle)
    multi["settings"]["run"].update(
        {"device": "multi", "particle_division": [[0, 50], [1, 50]]}
    )
    multi_result = client.post("/api/v1/workspaces/default/validate", json=multi).json()
    multi_issue = next(
        issue
        for issue in multi_result["issues"]
        if issue["code"] == "particle_tuning_unsupported"
    )
    assert multi_issue["path"] == "pso.particle_count_mode"
    assert multi_issue["severity"] == "warning"
    assert "multi-GPU" in multi_issue["message"]
    assert "will be used" in multi_issue["message"]

    triton_auto = copy.deepcopy(draft)
    triton_auto["settings"]["backend"].update(
        {"triton_block_mode": "auto", "intensity_triton_blocks": "auto"}
    )
    triton_result = client.post(
        "/api/v1/workspaces/default/validate", json=triton_auto
    ).json()
    assert triton_result["ready"] is True
    fallback_issues = [
        issue
        for issue in triton_result["issues"]
        if issue["code"] == "triton_auto_fallback"
    ]
    assert {issue["path"] for issue in fallback_issues} == {
        "backend.triton_block_mode",
        "backend.intensity_triton_blocks",
    }
    assert all(issue["severity"] == "warning" for issue in fallback_issues)
    assert all("tested defaults" in issue["message"] for issue in fallback_issues)
    assert all("CUDA kernel" in issue["message"] for issue in fallback_issues)
    assert all("Triton" not in issue["message"] for issue in fallback_issues)

    capped = copy.deepcopy(particle)
    capped["settings"]["pso"].update(
        {
            "n_swarms": 10,
            "swarm_size": 50,
            "particle_count_mode": "auto_throughput",
            "auto_max_particles": 100,
        }
    )
    capped_result = client.post(
        "/api/v1/workspaces/default/validate", json=capped
    ).json()
    assert capped_result["ready"] is True
    cap_issue = next(
        issue
        for issue in capped_result["issues"]
        if issue["code"] == "particle_tuning_cap"
    )
    assert cap_issue["path"] == "pso.auto_max_particles"
    assert cap_issue["severity"] == "warning"
    assert "clamped" in cap_issue["message"]

    invalid_cap = copy.deepcopy(capped)
    invalid_cap["settings"]["pso"]["auto_max_particles"] = 25
    invalid_cap_result = client.post(
        "/api/v1/workspaces/default/validate", json=invalid_cap
    ).json()
    assert invalid_cap_result["ready"] is False
    assert any(
        issue["severity"] == "error" and issue["path"] == "pso.auto_max_particles"
        for issue in invalid_cap_result["issues"]
    )


def test_validation_capped_particle_fallback_reports_clamped_population(
    client: TestClient,
) -> None:
    """Capped unsupported-context warnings report the clamped fallback total."""
    base, _version = _tiny_draft(client)
    cpu = copy.deepcopy(base)
    cpu["settings"]["pso"].update(
        {
            "n_swarms": 10,
            "swarm_size": 50,
            "particle_count_mode": "auto_throughput",
            "auto_max_particles": 100,
        }
    )
    multi = copy.deepcopy(cpu)
    multi["settings"]["run"].update(
        {"device": "multi", "particle_division": [[0, 50.0], [1, 50.0]]}
    )

    for draft, context in ((cpu, "resolves to cpu"), (multi, "multi-GPU")):
        payload = client.post("/api/v1/workspaces/default/validate", json=draft).json()
        unsupported = [
            issue
            for issue in payload["issues"]
            if issue["code"] == "particle_tuning_unsupported"
        ]
        assert len(unsupported) == 1
        message = unsupported[0]["message"]
        assert context in message
        assert "cap-clamped population" in message
        assert "2 swarms x 50 particles per swarm = 100 particles" in message
        assert "configured particle counts (" not in message
        assert "will be used" not in message
        cap_issues = [
            issue
            for issue in payload["issues"]
            if issue["code"] == "particle_tuning_cap"
        ]
        assert cap_issues
        assert "100 particles" in cap_issues[0]["message"]


def test_estimate_endpoint_manual_shape_cache_forwarding_and_cleanup(
    client: TestClient,
    workspace_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Estimate returns typed resolution/summary, forwards cache flags and cleans staging."""
    draft, version = _tiny_draft(client)
    draft["settings"]["backend"].update(
        {"triton_block_mode": "manual", "intensity_triton_blocks": "default"}
    )
    captured: dict[str, Any] = {}
    original = tuning.prepare_tuning_for_request

    def spy(
        request: RunRequest,
        *,
        tuning_cache_dir: Path | str | None = None,
        force_refresh: bool = False,
        reporter: Any = None,
    ) -> Any:
        """Record endpoint forwarding arguments and delegate to the real helper."""
        captured["cache_dir"] = tuning_cache_dir
        captured["force_refresh"] = force_refresh
        captured["reporter"] = reporter
        return original(
            request,
            tuning_cache_dir=tuning_cache_dir,
            force_refresh=force_refresh,
            reporter=reporter,
        )

    monkeypatch.setattr(tuning, "prepare_tuning_for_request", spy)
    response = client.post(
        "/api/v1/workspaces/default/tuning/estimate",
        json={"draft": draft, "force_refresh": True},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert set(payload) == {"resolution", "warnings", "settings_summary"}
    resolution = payload["resolution"]
    assert resolution["requested_modes"] == {
        "particle_count_mode": "manual",
        "triton_block_mode": "manual",
        "intensity_triton_blocks": "default",
    }
    assert resolution["tuning_performed"] is False
    expected_cache = (
        workspace_root.resolve() / "workspaces" / "default" / "tuning_cache"
    )
    assert Path(resolution["cache_dir"]) == expected_cache
    assert captured["cache_dir"] == expected_cache
    assert captured["force_refresh"] is True
    assert captured["reporter"] is None
    assert payload["warnings"] == []

    summary = payload["settings_summary"]
    assert summary["n_GALLOP_runs"] == 1
    assert summary["n_GALLOP_iters"] == 2
    assert summary["swarms"] == 1
    assert summary["swarm_size"] == 50
    assert summary["total_particles"] == 50
    assert "requested_swarms" not in summary
    assert "requested_swarm_size" not in summary
    assert "requested_total_particles" not in summary
    assert "resolved_swarms" not in summary
    assert "resolved_swarm_size" not in summary
    assert "resolved_total_particles" not in summary
    assert summary["particle_source"] == "manual"
    assert summary["particle_count_mode"] == "manual"
    particle = resolution["particle"]
    assert particle["n_swarms"] == 1
    assert particle["swarm_size"] == 50
    assert particle["total_particles"] == 50
    assert "requested_n_swarms" not in particle
    assert "requested_particles" not in particle
    assert "selected_n_swarms" not in particle
    assert summary["triton_block_mode"] == "manual"
    assert summary["intensity_triton_blocks"] == "default"
    assert summary["triton_block_s"] == resolution["triton"]["triton_block_s"]
    assert summary["resolved_triton_block_s"] == resolution["triton"]["triton_block_s"]
    assert summary["intensity_blocks"] == resolution["triton"]["intensity_blocks"]

    assert client.get("/api/v1/runs").json()["runs"] == []
    stored = client.get("/api/v1/workspaces/default/draft").json()
    assert stored["version"] == version
    assert not list(workspace_root.glob(".validate-*"))


def test_estimate_endpoint_cpu_triton_auto_returns_fallback_warning(
    client: TestClient,
) -> None:
    """CPU/reference Triton auto estimates warn and use tested defaults without probing."""
    draft, _version = _tiny_draft(client)
    draft["settings"]["backend"].update(
        {"triton_block_mode": "auto", "intensity_triton_blocks": "auto"}
    )
    response = client.post(
        "/api/v1/workspaces/default/tuning/estimate", json={"draft": draft}
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["warnings"]
    assert any(
        "CUDA kernel block auto-tuning fell back to tested defaults" in warning
        for warning in payload["warnings"]
    )
    resolution = payload["resolution"]
    assert resolution["requested_modes"]["triton_block_mode"] == "auto"
    assert resolution["triton"]["triton_block_s"] == 128
    families = resolution["triton"]["families"]
    assert families
    assert all(family["source"] == "fallback" for family in families.values())
    summary = payload["settings_summary"]
    assert summary["triton_block_mode"] == "auto"
    assert summary["intensity_triton_blocks"] == "auto"
    assert summary["triton_block_s"] == 128
    assert summary["resolved_triton_block_s"] == 128
    assert summary["requested_triton_block_s"] == 128


def test_estimate_endpoint_blocks_invalid_draft_and_structured_tuning_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid drafts are blocked with 422 and tuning validation errors are structured."""
    blocked = client.post(
        "/api/v1/workspaces/default/tuning/estimate", json={"draft": {}}
    )
    assert blocked.status_code == 422
    blocked_payload = blocked.json()
    assert blocked_payload["issues"]
    assert any(
        issue["code"] in {"missing_primary", "missing_zmatrix"}
        for issue in blocked_payload["issues"]
    )
    assert client.get("/api/v1/runs").json()["runs"] == []

    draft, _version = _tiny_draft(client)

    def fail_tuning(*args: Any, **kwargs: Any) -> Any:
        """Raise the public particle tuning validation error."""
        del args, kwargs
        raise ParticleTuningValidationError(
            "automatic particle-count tuning requires a single CUDA device"
        )

    monkeypatch.setattr(tuning, "prepare_tuning_for_request", fail_tuning)
    response = client.post(
        "/api/v1/workspaces/default/tuning/estimate", json={"draft": draft}
    )
    assert response.status_code == 422
    body = response.json()
    assert body["message"]
    assert body["issues"][0]["path"] == "pso.particle_count_mode"
    assert body["issues"][0]["severity"] == "error"
    assert body["issues"][0]["code"] == "particle_tuning_unsupported"
    assert "CUDA" in body["issues"][0]["message"]


def test_create_run_payload_cache_and_tuning_phase_supervisor_mapping(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Launch payload carries the workspace tuning cache; supervisor maps tuning phases."""
    draft, _version = _tiny_draft(client)
    draft["settings"]["backend"]["triton_block_mode"] = "auto"
    store = client.app.state.store  # type: ignore[attr-defined]
    manager = client.app.state.manager  # type: ignore[attr-defined]
    started: list[runs.RunRecord] = []

    def fake_start(record: runs.RunRecord) -> None:
        """Capture the record without spawning a worker process."""
        started.append(record)

    monkeypatch.setattr(manager, "_start_run_locked", fake_start)
    launch = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert launch.status_code == 201, launch.text
    record = manager._records[launch.json()["run_id"]]
    assert started == [record]
    expected_cache = str(store.workspace_tuning_cache_dir("default"))
    assert record.payload["tuning_cache"] == expected_cache
    assert record.snapshot["settings_summary"]["triton_block_mode"] == "auto"
    assert record.snapshot["settings_summary"]["triton_block_s"] == 128

    now = "2025-01-02T00:00:00+00:00"
    with manager._lock:
        manager._apply_event_locked(record, "phase.changed", {"phase": "tuning"}, now)
    assert record.snapshot["phase"] == "tuning"
    assert record.snapshot["status"] == "preparing"

    summary = _tuning_summary()
    with manager._lock:
        manager._apply_event_locked(
            record,
            "tuning.resolved",
            {"tuning": summary, "warnings": ["tuning fallback warning"]},
            now,
        )
    assert record.snapshot["metadata"]["tuning"] == summary
    assert record.snapshot["provenance"]["metadata"]["tuning"] == summary
    settings_summary = record.snapshot["settings_summary"]
    assert settings_summary["swarms"] == 4
    assert settings_summary["swarm_size"] == 50
    assert settings_summary["total_particles"] == 200
    assert "requested_swarms" not in settings_summary
    assert "requested_swarm_size" not in settings_summary
    assert "requested_total_particles" not in settings_summary
    assert "resolved_swarms" not in settings_summary
    assert "resolved_swarm_size" not in settings_summary
    assert "resolved_total_particles" not in settings_summary
    assert settings_summary["particle_source"] == "probe"
    assert settings_summary["requested_triton_block_s"] == 128
    assert settings_summary["triton_block_s"] == 64
    assert settings_summary["resolved_triton_block_s"] == 64
    assert settings_summary["intensity_blocks"] == [128, 16, 128, 8]
    assert "tuning fallback warning" in record.snapshot["warnings"]
    assert "tuning fallback warning" in record.snapshot["provenance"]["warnings"]
    requested_settings = record.snapshot["provenance"]["settings"]
    assert requested_settings["pso"]["n_swarms"] == 1
    assert requested_settings["pso"]["swarm_size"] == 50
    assert requested_settings["pso"]["particle_count_mode"] == "manual"
    assert requested_settings["backend"]["triton_block_s"] == 128
    assert requested_settings["backend"]["triton_block_mode"] == "auto"


def _worker_payload(tmp_path: Path, *, tuning_cache: str | None) -> dict[str, Any]:
    """Return a valid worker payload with a tiny CPU request and optional tuning cache."""
    run_dir = tmp_path / "run"
    work_dir = run_dir / "work"
    outputs_dir = run_dir / "outputs"
    for directory in (run_dir / "inputs", work_dir, outputs_dir / "series"):
        directory.mkdir(parents=True, exist_ok=True)
    settings = make_tiny_settings(settings_schema.default_settings_dict())
    settings["pso"]["particle_count_mode"] = "auto_throughput"
    example_dir = (
        Path(__file__).resolve().parents[2] / "src" / "gallop" / "example_data"
    )
    payload: dict[str, Any] = {
        "run_dir": str(run_dir),
        "work_dir": str(work_dir),
        "outputs_dir": str(outputs_dir),
        "slug": "tuning-worker-test",
        "display_name": "Tuning worker test",
        "program": "DASH",
        "launch": {"memory_opt": False},
        "request": {
            "settings": settings,
            "data_file": str(example_dir / "Famotidine.sdi"),
            "source": "DASH",
            "zmatrices": [str(example_dir / "FOGVIG03_1.zmatrix")],
        },
    }
    if tuning_cache is not None:
        payload["tuning_cache"] = tuning_cache
    return payload


def test_worker_passes_cache_and_prepares_tuning_before_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Worker constructs Runner with cache dir and emits tuning provenance before metadata."""
    captured: dict[str, Any] = {}
    order: list[str] = []
    resolution_summary = _tuning_summary()

    class _FakeResolution:
        warnings = ("tuning fallback warning",)
        resolved_n_swarms = 4
        resolved_swarm_size = 50
        resolved_particles = 200
        particle_source = SimpleNamespace(value="probe")
        triton_selection = SimpleNamespace(
            triton_block_s=64, intensity_blocks=(128, 16, 128, 8)
        )

        def to_dict(self) -> dict[str, Any]:
            """Return the fake strict-JSON tuning summary."""
            return resolution_summary

    class _FakeRunner:
        def __init__(
            self,
            request: RunRequest,
            reporter: Any = None,
            tuning_cache_dir: Any = None,
        ) -> None:
            """Capture constructor arguments and expose worker-facing attributes."""
            captured["request"] = request
            captured["tuning_cache_dir"] = tuning_cache_dir
            self.reporter = reporter
            self.metadata = {
                "resolved_backend": "reference",
                "device": "cpu",
                "seed": 1,
            }
            self.n_reflections = 1
            self.use_multi_gpu = False
            self.settings = SimpleNamespace(find_lr=False, swarm_size=50, n_swarms=1)
            self.structure = SimpleNamespace(pawley_chisq=None)
            self.device = "cpu"

        def prepare_tuning(self) -> Any:
            """Report the tuning phase and return a fake resolution."""
            order.append("prepare_tuning")
            if self.reporter is not None:
                self.reporter.phase("tuning")
            self.settings.n_swarms = 4
            return _FakeResolution()

        def run(self) -> Any:
            """Fail immediately after preparation so the worker exits quickly."""
            order.append("run")
            raise RuntimeError("stop after preparation")

    class _CaptureQueue:
        def __init__(self) -> None:
            """Initialise an empty event list."""
            self.events: list[dict[str, Any]] = []

        def put(self, item: dict[str, Any]) -> None:
            """Capture one event."""
            self.events.append(item)

        def close(self) -> None:
            """No-op queue close."""

        def join_thread(self) -> None:
            """No-op queue feeder join."""

    cache_dir = str(tmp_path / "tuning_cache")
    payload = _worker_payload(tmp_path, tuning_cache=cache_dir)
    monkeypatch.setattr(job_worker, "Runner", _FakeRunner)
    events = _CaptureQueue()
    old_out, old_err, old_cwd = sys.stdout, sys.stderr, os.getcwd()
    try:
        job_worker.run_job(payload, events, threading.Event())
    finally:
        stream = sys.stdout
        sys.stdout, sys.stderr = old_out, old_err
        if stream is not old_out:
            try:
                stream.close()
            except Exception:
                pass
        os.chdir(old_cwd)
    assert captured["tuning_cache_dir"] == cache_dir
    event_types = [item["type"] for item in events.events]
    assert "tuning.resolved" in event_types
    assert "run.metadata" in event_types
    assert event_types.index("tuning.resolved") < event_types.index("run.metadata")
    phase_events = [
        item["data"]["phase"]
        for item in events.events
        if item["type"] == "phase.changed"
    ]
    assert "tuning" in phase_events
    assert phase_events.index("preparing") < phase_events.index("tuning")
    metadata_event = next(
        item for item in events.events if item["type"] == "run.metadata"
    )
    assert metadata_event["data"]["metadata"]["tuning"] == resolution_summary
    warning_events = [
        item["data"]["message"] for item in events.events if item["type"] == "warning"
    ]
    assert "tuning fallback warning" in warning_events


def test_cpu_triton_auto_launch_persists_tuning_snapshot_and_manifest(
    client: TestClient, workspace_root: Path
) -> None:
    """A CPU Triton-auto launch persists fallback provenance, summary and manifest."""
    draft, _version = _tiny_draft(client)
    draft["settings"]["pso"]["particle_count_mode"] = "auto_throughput"
    draft["settings"]["backend"].update(
        {
            "triton_block_s": 64,
            "triton_block_mode": "auto",
            "intensity_triton_blocks": "auto",
        }
    )
    validation_response = client.post(
        "/api/v1/workspaces/default/validate", json=draft
    ).json()
    assert validation_response["ready"] is True
    assert any(
        issue["code"] == "triton_auto_fallback"
        for issue in validation_response["issues"]
    )

    launch = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert launch.status_code == 201, launch.text
    run_id = launch.json()["run_id"]
    snapshot = poll_run(client, run_id)
    assert snapshot["status"] == "completed", snapshot.get("error")
    tuning_summary = snapshot["metadata"]["tuning"]
    assert tuning_summary["requested_modes"]["triton_block_mode"] == "auto"
    assert tuning_summary["tuning_performed"] is True
    assert tuning_summary["triton"]["triton_block_s"] == 128
    assert snapshot["provenance"]["metadata"]["tuning"] == tuning_summary
    assert snapshot["provenance"]["warnings"] == snapshot["warnings"]
    assert any(
        "CUDA kernel block auto-tuning fell back to tested defaults" in warning
        for warning in snapshot["warnings"]
    )
    summary = snapshot["settings_summary"]
    assert summary["triton_block_mode"] == "auto"
    assert summary["intensity_triton_blocks"] == "auto"
    assert summary["resolved_triton_block_s"] == 128
    assert summary["triton_block_s"] == 128
    assert summary["swarms"] == 1
    assert summary["swarm_size"] == 50
    assert summary["total_particles"] == 50
    assert "requested_total_particles" not in summary
    assert "resolved_total_particles" not in summary

    run_dir = workspace_root / "workspaces" / "default" / "runs" / run_id
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(
        event["type"] == "phase.changed" and event["data"].get("phase") == "tuning"
        for event in events
    )
    assert any(event["type"] == "tuning.resolved" for event in events)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["metadata"]["tuning"] == tuning_summary
    assert manifest["settings_summary"] == summary
    assert any(
        "CUDA kernel block auto-tuning fell back to tested defaults" in warning
        for warning in manifest["warnings"]
    )
    settings_json = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    requested_settings = snapshot["provenance"]["settings"]
    assert settings_json == requested_settings == manifest["settings"]
    assert settings_json["pso"]["n_swarms"] == 1
    assert settings_json["pso"]["swarm_size"] == 50
    assert settings_json["pso"]["particle_count_mode"] == "auto_throughput"
    assert settings_json["backend"]["triton_block_s"] == 64
    assert summary["requested_triton_block_s"] == 64
    assert summary["triton_block_s"] == 128
    assert summary["resolved_triton_block_s"] == 128
    assert snapshot["provenance"]["metadata"]["tuning"] == tuning_summary
    assert "probe_budgets" in tuning_summary
    assert not list(workspace_root.glob(".validate-*"))


def test_rerun_and_duplicate_preserve_tuning_modes_and_cache(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rerun creates a new payload with the tuning cache; duplicate keeps requested modes."""
    draft, _version = _tiny_draft(client)
    draft["settings"]["backend"].update(
        {"triton_block_mode": "auto", "intensity_triton_blocks": "auto"}
    )
    store = client.app.state.store  # type: ignore[attr-defined]
    manager = client.app.state.manager  # type: ignore[attr-defined]

    def fake_start(record: runs.RunRecord) -> None:
        """Do not spawn a worker for launch/rerun payload assertions."""
        del record

    monkeypatch.setattr(manager, "_start_run_locked", fake_start)
    launch = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert launch.status_code == 201, launch.text
    run_id = launch.json()["run_id"]
    expected_cache = str(store.workspace_tuning_cache_dir("default"))
    first_record = manager._records[run_id]
    assert first_record.payload["tuning_cache"] == expected_cache
    assert first_record.snapshot["settings_summary"]["triton_block_mode"] == "auto"

    rerun = client.post(f"/api/v1/runs/{run_id}/rerun", json={})
    assert rerun.status_code == 201, rerun.text
    rerun_id = rerun.json()["run_id"]
    rerun_record = manager._records[rerun_id]
    assert rerun_record.payload["tuning_cache"] == expected_cache
    rerun_summary = rerun_record.snapshot["settings_summary"]
    assert rerun_summary["triton_block_mode"] == "auto"
    assert rerun_summary["intensity_triton_blocks"] == "auto"

    duplicate = client.post(f"/api/v1/runs/{run_id}/duplicate")
    assert duplicate.status_code == 200, duplicate.text
    duplicated_settings = duplicate.json()["draft"]["draft"]["settings"]
    assert duplicated_settings["backend"]["triton_block_mode"] == "auto"
    assert duplicated_settings["backend"]["intensity_triton_blocks"] == "auto"


def test_estimate_endpoint_cpu_auto_returns_fallback_resolution(
    client: TestClient,
) -> None:
    """CPU particle-auto estimate returns a normal 200 fallback instead of 422."""
    draft, _version = _tiny_draft(client)
    draft["settings"]["pso"]["particle_count_mode"] = "auto_throughput"
    draft["settings"]["backend"].update(
        {"triton_block_mode": "manual", "intensity_triton_blocks": "default"}
    )
    response = client.post(
        "/api/v1/workspaces/default/tuning/estimate", json={"draft": draft}
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["warnings"]
    assert any(
        "configured population" in warning and "single CUDA device" in warning
        for warning in payload["warnings"]
    )
    resolution = payload["resolution"]
    assert resolution["requested_modes"]["particle_count_mode"] == "auto_throughput"
    particle = resolution["particle"]
    assert particle["n_swarms"] == 1
    assert particle["swarm_size"] == 50
    assert particle["total_particles"] == 50
    assert particle["source"] == "fallback"
    assert particle["fallback_reason"]
    assert "requested_n_swarms" not in particle
    assert "requested_particles" not in particle
    assert "selected_n_swarms" not in particle
    summary = payload["settings_summary"]
    assert summary["swarms"] == 1
    assert summary["swarm_size"] == 50
    assert summary["total_particles"] == 50
    assert summary["particle_count_mode"] == "auto_throughput"
    assert summary["particle_source"] == "fallback"
    assert "requested_swarms" not in summary
    assert not list(client.app.state.store.root.glob(".validate-*"))


def test_validation_default_particle_auto_on_cpu_is_non_blocking_warning(
    client: TestClient,
) -> None:
    """Packaged default particle-auto on a CPU run validates ready with a warning."""
    load_example(client)
    envelope = client.get("/api/v1/workspaces/default/draft").json()
    draft = copy.deepcopy(envelope["draft"])
    assert draft["settings"]["pso"]["particle_count_mode"] == "auto_throughput"
    draft["settings"]["run"]["device"] = "cpu"
    response = client.post("/api/v1/workspaces/default/validate", json=draft)
    assert response.status_code == 200
    payload = response.json()
    assert payload["ready"] is True, payload["issues"]
    particle_issues = [
        issue
        for issue in payload["issues"]
        if issue["path"] == "pso.particle_count_mode"
    ]
    assert particle_issues
    assert all(issue["severity"] == "warning" for issue in particle_issues)
    assert all("will be used" in issue["message"] for issue in particle_issues)


def test_estimate_endpoint_rejects_active_or_queued_gpu_run(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Estimate returns structured 409 while an active or queued GPU run exists."""
    draft, _version = _tiny_draft(client)
    manager = client.app.state.manager  # type: ignore[attr-defined]

    def fake_start(record: runs.RunRecord) -> None:
        """Do not spawn a worker process for the fake GPU run."""
        del record

    monkeypatch.setattr(manager, "_start_run_locked", fake_start)
    launch = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert launch.status_code == 201, launch.text
    run_id = launch.json()["run_id"]
    record = manager._records[run_id]
    for status in ("queued", "running"):
        record.snapshot["status"] = status
        record.snapshot["phase"] = status
        record.snapshot["device"] = "cuda:0"
        response = client.post(
            "/api/v1/workspaces/default/tuning/estimate", json={"draft": draft}
        )
        assert response.status_code == 409, response.text
        body = response.json()
        assert body["code"] == "gpu_run_active"
        assert body["active_run_id"] == run_id
        assert body["active_run_status"] == status
        assert body["message"]
        assert body["issues"][0]["code"] == "gpu_run_active"
        assert body["issues"][0]["path"] == "run.device"


def test_estimate_endpoint_allows_estimate_while_cpu_run_is_queued(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An active or queued CPU run does not block a GPU tuning estimate."""
    draft, _version = _tiny_draft(client)
    manager = client.app.state.manager  # type: ignore[attr-defined]

    def fake_start(record: runs.RunRecord) -> None:
        """Do not spawn a worker process for the fake CPU run."""
        del record

    monkeypatch.setattr(manager, "_start_run_locked", fake_start)
    launch = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert launch.status_code == 201, launch.text
    run_id = launch.json()["run_id"]
    record = manager._records[run_id]
    record.snapshot["status"] = "queued"
    record.snapshot["device"] = "cpu"
    response = client.post(
        "/api/v1/workspaces/default/tuning/estimate", json={"draft": draft}
    )
    assert response.status_code == 200, response.text


def test_estimate_endpoint_serializes_concurrent_requests(
    client: TestClient,
) -> None:
    """The estimate endpoint holds its single-flight lock across resolution work."""
    draft, _version = _tiny_draft(client)
    lock = client.app.state.estimate_lock  # type: ignore[attr-defined]
    captured: dict[str, Any] = {}

    def call_estimate() -> None:
        """Perform one estimate request and record its outcome."""
        response = client.post(
            "/api/v1/workspaces/default/tuning/estimate", json={"draft": draft}
        )
        captured["status"] = response.status_code
        captured["body"] = response.json()

    lock.acquire()
    thread = threading.Thread(target=call_estimate)
    thread.start()
    time.sleep(0.25)
    assert thread.is_alive()
    assert "status" not in captured
    lock.release()
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert captured["status"] == 200


def test_launch_endpoint_rejects_while_estimate_in_progress(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch while an estimate holds the lock returns structured 409 and leaks nothing."""
    draft, _version = _tiny_draft(client)
    manager = client.app.state.manager  # type: ignore[attr-defined]
    lock = client.app.state.estimate_lock  # type: ignore[attr-defined]

    def fake_start(record: runs.RunRecord) -> None:
        """Do not spawn a worker process for the fake launch."""
        del record

    monkeypatch.setattr(manager, "_start_run_locked", fake_start)
    lock.acquire()
    try:
        response = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
        assert response.status_code == 409, response.text
        body = response.json()
        assert body["code"] == "estimate_in_progress"
        assert body["message"]
        assert body["issues"][0]["code"] == "estimate_in_progress"
        assert body["issues"][0]["path"] == "run.device"
        assert lock.locked()
    finally:
        lock.release()
    assert not lock.locked()
    retried = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert retried.status_code == 201, retried.text
    assert not lock.locked()


def test_launch_endpoint_succeeds_after_estimate_completes(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A normal launch after a completed estimate succeeds and the lock is released."""
    draft, _version = _tiny_draft(client)
    draft["settings"]["backend"].update(
        {"triton_block_mode": "manual", "intensity_triton_blocks": "default"}
    )
    manager = client.app.state.manager  # type: ignore[attr-defined]
    lock = client.app.state.estimate_lock  # type: ignore[attr-defined]

    def fake_start(record: runs.RunRecord) -> None:
        """Do not spawn a worker process for the fake launch."""
        del record

    monkeypatch.setattr(manager, "_start_run_locked", fake_start)
    estimate = client.post(
        "/api/v1/workspaces/default/tuning/estimate", json={"draft": draft}
    )
    assert estimate.status_code == 200, estimate.text
    assert not lock.locked()
    launch = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert launch.status_code == 201, launch.text
    assert not lock.locked()


def test_rerun_endpoint_rejects_while_estimate_in_progress(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rerun launches share the estimate exclusion guard and release the lock."""
    draft, _version = _tiny_draft(client)
    manager = client.app.state.manager  # type: ignore[attr-defined]
    lock = client.app.state.estimate_lock  # type: ignore[attr-defined]

    def fake_start(record: runs.RunRecord) -> None:
        """Do not spawn a worker process for the fake runs."""
        del record

    monkeypatch.setattr(manager, "_start_run_locked", fake_start)
    launch = client.post("/api/v1/workspaces/default/runs", json={"draft": draft})
    assert launch.status_code == 201, launch.text
    run_id = launch.json()["run_id"]
    lock.acquire()
    try:
        response = client.post(f"/api/v1/runs/{run_id}/rerun", json={})
        assert response.status_code == 409, response.text
        assert response.json()["code"] == "estimate_in_progress"
        assert lock.locked()
    finally:
        lock.release()
    assert not lock.locked()
    rerun = client.post(f"/api/v1/runs/{run_id}/rerun", json={})
    assert rerun.status_code == 201, rerun.text
    assert not lock.locked()

"""Run lifecycle, recovery, monitoring, SSE and worker classification tests."""

from __future__ import annotations

import json
import os
import queue as queue_module
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from helpers import make_tiny_settings

import gallop
from gallop.config import RunRequest, RunSettings
from gallop.ui import job_worker, runs, settings_schema, workspace

EXAMPLE_DIR = Path(gallop.__file__).resolve().parent / "example_data"

pytestmark = pytest.mark.ui


def _snapshot(run_id: str, **overrides: Any) -> dict[str, Any]:
    """Return a minimal valid run snapshot dictionary for on-disk test fixtures."""
    payload: dict[str, Any] = {
        "id": run_id,
        "workspace_id": "default",
        "name": "Test run",
        "slug": "test-run",
        "status": "completed",
        "phase": "completed",
        "created_at": "2025-01-02T00:00:00+00:00",
    }
    payload.update(overrides)
    return payload


def _write_snapshot(
    root: Path,
    run_id: str,
    payload: dict[str, Any],
    *,
    workspace_id: str = "default",
    events: list[dict[str, Any]] | None = None,
) -> Path:
    """Write a snapshot and optional event log for one test run directory."""
    run_dir = root / "workspaces" / workspace_id / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "snapshot.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    if events is not None:
        (run_dir / "events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
        )
    return run_dir


class _FakeProcess:
    """Minimal process double for deterministic monitor tests."""

    def __init__(self, *, alive: bool = False, exitcode: int = 0) -> None:
        """Store process liveness and exit code."""
        self.alive = alive
        self.exitcode = exitcode
        self.terminated = False

    def is_alive(self) -> bool:
        """Return whether the fake process is still running."""
        return self.alive

    def terminate(self) -> None:
        """Mark the fake process terminated."""
        self.alive = False
        self.terminated = True

    def join(self, timeout: float | None = None) -> None:
        """No-op join for the fake process."""
        del timeout


class _FakeQueue:
    """Minimal event queue double yielding scripted events."""

    def __init__(self, events: list[dict[str, Any]] | None = None) -> None:
        """Initialize the queue with scripted events."""
        self.events = list(events or [])
        self.closed = False

    def get(self, timeout: float = 0.1) -> dict[str, Any]:
        """Return the next scripted event or raise queue.Empty."""
        del timeout
        if self.events:
            return self.events.pop(0)
        raise queue_module.Empty

    def close(self) -> None:
        """Record queue closure."""
        self.closed = True


class _CaptureQueue:
    """Worker event queue double capturing emitted events in memory."""

    def __init__(self) -> None:
        """Initialize an empty event list."""
        self.events: list[dict[str, Any]] = []
        self.closed = False

    def put(self, item: dict[str, Any]) -> None:
        """Capture one worker event."""
        self.events.append(item)

    def close(self) -> None:
        """Record queue closure."""
        self.closed = True

    def join_thread(self) -> None:
        """No-op queue feeder join."""


def _record_for_run(
    manager: runs.RunManager,
    root: Path,
    run_id: str,
    *,
    status: str = "running",
) -> runs.RunRecord:
    """Create and register an in-memory run record with a test snapshot."""
    run_dir = root / "workspaces" / "default" / "runs" / run_id
    for directory in (
        run_dir / "inputs",
        run_dir / "outputs" / "cifs",
        run_dir / "work",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    snapshot = runs.RunSnapshot.model_validate(
        _snapshot(run_id, status=status, phase=status)
    ).model_dump(mode="json")
    record = runs.RunRecord(
        run_dir=run_dir,
        workspace_id="default",
        run_id=run_id,
        snapshot=snapshot,
        next_event_id=1,
    )
    manager._records[run_id] = record
    manager.active_run_id = run_id
    return record


def test_restart_interrupts_stale_run_with_log_manifest_and_events(
    tmp_path: Path,
) -> None:
    """Startup recovery finalises interrupted runs with log, manifest and archive."""
    store = workspace.WorkspaceStore(tmp_path / "store")
    run_id = "20250102-000000-stale-abcd"
    run_dir = _write_snapshot(
        store.root,
        run_id,
        _snapshot(
            run_id,
            status="running",
            phase="running",
            best_iteration_index=0,
            series=[
                {
                    "index": 0,
                    "run_index": 1,
                    "iteration": 1,
                    "best_chisqd": 1.5,
                    "mean_chisqd": 2.0,
                    "elapsed_seconds": 1.0,
                    "iteration_seconds": 1.0,
                    "markers": [],
                    "marker_labels": [],
                    "best_so_far": 1.5,
                    "best_iteration_index": 0,
                    "cif_key": None,
                    "series": {},
                }
            ],
        ),
        events=[
            {
                "id": 1,
                "type": "run.queued",
                "data": {"position": None},
                "timestamp": "2025-01-02T00:00:00+00:00",
            },
            {
                "id": 2,
                "type": "log",
                "data": {"level": "info", "message": "Worker started."},
                "timestamp": "2025-01-02T00:00:01+00:00",
            },
        ],
    )
    manager = runs.RunManager(store)
    stored = json.loads((run_dir / "snapshot.json").read_text(encoding="utf-8"))
    assert stored["status"] == "interrupted"
    assert stored["error"]["code"] == "interrupted"
    artifact_keys = {item["key"] for item in stored["artifacts"]}
    assert {"log", "manifest", "archive", "convergence_csv"} <= artifact_keys
    assert (run_dir / "log.txt").is_file()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "outputs" / "series" / "convergence.csv").is_file()
    log_text = manager.read_log(run_id)
    assert "Worker started." in log_text
    assert "server restarted" in log_text
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "interrupted"
    lines = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert lines[-1]["type"] == "run.interrupted"
    assert manager.get_snapshot(run_id).status == "interrupted"


def test_cancel_unowned_nonterminal_run_returns_409(
    client: TestClient, workspace_root: Path
) -> None:
    """Cancelling a non-terminal run not owned by this process returns 409."""
    run_id = "20250102-000000-unowned-abcd"
    _write_snapshot(
        workspace_root,
        run_id,
        _snapshot(run_id, status="running", phase="running"),
    )
    response = client.post(f"/api/v1/runs/{run_id}/cancel")
    assert response.status_code == 409, response.text
    assert "not active" in response.json()["message"]


def test_corrupt_snapshots_are_graceful_in_list_and_get(
    client: TestClient, workspace_root: Path
) -> None:
    """Malformed or schema-invalid snapshots degrade to interrupted placeholders."""
    bad_schema_id = "20250102-000000-badschema-aaaa"
    bad_json_id = "20250102-000000-badjson-bbbb"
    _write_snapshot(workspace_root, bad_schema_id, {"id": bad_schema_id, "status": 7})
    bad_json_dir = workspace_root / "workspaces" / "default" / "runs" / bad_json_id
    bad_json_dir.mkdir(parents=True)
    (bad_json_dir / "snapshot.json").write_text("{not valid json", encoding="utf-8")

    listing = client.get("/api/v1/runs")
    assert listing.status_code == 200, listing.text
    by_id = {item["id"]: item for item in listing.json()["runs"]}
    assert bad_schema_id in by_id
    assert bad_json_id in by_id
    for run_id in (bad_schema_id, bad_json_id):
        snapshot = client.get(f"/api/v1/runs/{run_id}")
        assert snapshot.status_code == 200, snapshot.text
        data = snapshot.json()
        assert data["status"] == "interrupted"
        assert data["error"]["code"] == "corrupt_snapshot"


def test_compare_bounds_missing_and_incompatible(
    client: TestClient, workspace_root: Path
) -> None:
    """Compare accepts 2-4 runs, rejects 5, reports 404 and flags incompatible inputs."""
    too_many = client.post(
        "/api/v1/runs/compare",
        json={"run_ids": [f"20250102-000000-run{i}-aaaa" for i in range(5)]},
    )
    assert too_many.status_code == 422

    missing = client.post(
        "/api/v1/runs/compare",
        json={
            "run_ids": [
                "20250102-000000-missing-a",
                "20250102-000000-missing-b",
            ]
        },
    )
    assert missing.status_code == 404

    first_id = "20250102-000000-compare-a"
    second_id = "20250102-000000-compare-b"
    _write_snapshot(
        workspace_root,
        first_id,
        _snapshot(
            first_id,
            program="DASH",
            input_hashes={"a.sdi": "hash-a"},
            provenance={"settings": {}, "request": {}},
        ),
    )
    _write_snapshot(
        workspace_root,
        second_id,
        _snapshot(
            second_id,
            program="GSAS-II",
            input_hashes={"a.gpx": "hash-b"},
            provenance={"settings": {}, "request": {}},
        ),
    )
    comparison = client.post(
        "/api/v1/runs/compare", json={"run_ids": [first_id, second_id]}
    )
    assert comparison.status_code == 200, comparison.text
    data = comparison.json()
    assert data["compatible_inputs"] is False
    assert data["notice"] is not None
    assert len(data["metrics"]) == 2


def test_sse_replay_headers_and_last_event_id(
    client: TestClient, workspace_root: Path
) -> None:
    """SSE replay honours Last-Event-ID, sends headers and stops at terminal state."""
    run_id = "20250102-000000-sse-abcd"
    events = [
        {
            "id": 1,
            "type": "run.queued",
            "data": {"position": None},
            "timestamp": "2025-01-02T00:00:00+00:00",
        },
        {
            "id": 2,
            "type": "log",
            "data": {"level": "info", "message": "hello"},
            "timestamp": "2025-01-02T00:00:01+00:00",
        },
        {
            "id": 3,
            "type": "run.completed",
            "data": {"summary": {}},
            "timestamp": "2025-01-02T00:00:02+00:00",
        },
    ]
    _write_snapshot(workspace_root, run_id, _snapshot(run_id), events=events)

    replayed = client.get(
        f"/api/v1/runs/{run_id}/events", headers={"Last-Event-ID": "1"}
    )
    assert replayed.status_code == 200
    assert replayed.headers["content-type"].startswith("text/event-stream")
    assert replayed.headers["cache-control"] == "no-cache"
    assert replayed.headers["x-accel-buffering"] == "no"
    assert replayed.headers["x-content-type-options"] == "nosniff"
    payloads = [
        json.loads(line[len("data: ") :])
        for line in replayed.text.splitlines()
        if line.startswith("data: ")
    ]
    assert [item["id"] for item in payloads] == [2, 3]
    assert payloads[-1]["type"] == "run.completed"

    beyond = client.get(f"/api/v1/runs/{run_id}/events", params={"after": 99})
    assert beyond.status_code == 200
    assert "data: " not in beyond.text


def test_monitor_finalisation_failure_releases_slot_and_starts_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finalisation error cannot wedge the active slot or queued runs."""
    store = workspace.WorkspaceStore(tmp_path / "store")
    manager = runs.RunManager(store)
    first_id = "20250102-000000-first-aaaa"
    second_id = "20250102-000000-second-bbbb"
    first = _record_for_run(manager, store.root, first_id)
    second = _record_for_run(manager, store.root, second_id, status="queued")
    second.snapshot["status"] = "queued"
    manager.active_run_id = first_id
    manager._queue.append(second_id)
    first.process = _FakeProcess(alive=False, exitcode=1)
    first.event_queue = _FakeQueue()

    def fail_finalise(
        record: runs.RunRecord,
        snapshot: dict[str, Any] | None = None,
        events: list[dict[str, Any]] | None = None,
    ) -> None:
        """Raise to simulate a disk failure during finalisation."""
        del record, snapshot, events
        raise OSError("disk full")

    monkeypatch.setattr(manager, "_finalise_record", fail_finalise)
    started: list[str] = []

    def fake_start(record: runs.RunRecord) -> None:
        """Record the queued run promoted to the active slot."""
        started.append(record.run_id)
        manager.active_run_id = record.run_id

    monkeypatch.setattr(manager, "_start_run_locked", fake_start)
    manager._monitor(first)

    stored = json.loads((first.run_dir / "snapshot.json").read_text(encoding="utf-8"))
    assert stored["status"] == "failed"
    assert stored["error"]["code"] == "worker_crashed"
    assert any(
        "Finalisation encountered an error" in item for item in stored["warnings"]
    )
    assert started == [second_id]
    assert manager.active_run_id == second_id
    assert first_id not in manager._records


def test_monitor_bad_event_does_not_wedge_run(
    tmp_path: Path,
) -> None:
    """A malformed non-terminal event is logged and the run still reaches terminal state."""
    store = workspace.WorkspaceStore(tmp_path / "store")
    manager = runs.RunManager(store)
    run_id = "20250102-000000-badevent-aaaa"
    record = _record_for_run(manager, store.root, run_id)
    record.process = _FakeProcess(alive=False, exitcode=0)
    record.event_queue = _FakeQueue(
        [
            {
                "type": "iteration.completed",
                "data": {"artifacts": [{"index": 0}]},
                "timestamp": "2025-01-02T00:00:01+00:00",
            },
            {
                "type": "run.failed",
                "data": {
                    "error": {
                        "code": "runtime_error",
                        "message": "boom",
                        "phase": "running",
                        "recovery": [],
                    }
                },
                "timestamp": "2025-01-02T00:00:02+00:00",
            },
        ]
    )
    manager._monitor(record)
    stored = json.loads((record.run_dir / "snapshot.json").read_text(encoding="utf-8"))
    assert stored["status"] == "failed"
    assert stored["error"]["code"] == "runtime_error"
    assert manager.active_run_id is None
    assert run_id not in manager._records


def test_worker_spawn_failure_records_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process spawn failure is recorded as a terminal failed run."""

    class _FailingProcess:
        def start(self) -> None:
            """Simulate failure to spawn the worker child."""
            raise RuntimeError("spawn unavailable")

        def is_alive(self) -> bool:
            """Report the fake process as not running."""
            return False

        def terminate(self) -> None:
            """No-op terminate."""

        def join(self, timeout: float | None = None) -> None:
            """No-op join."""
            del timeout

    class _Context:
        def Queue(self) -> queue_module.Queue[Any]:
            """Return a local test queue."""
            return queue_module.Queue()

        def Event(self) -> threading.Event:
            """Return a local cancellation event."""
            return threading.Event()

        def Process(self, **kwargs: Any) -> _FailingProcess:
            """Return a process whose start method fails."""
            del kwargs
            return _FailingProcess()

    monkeypatch.setattr(runs.mp, "get_context", lambda name: _Context())
    store = workspace.WorkspaceStore(tmp_path / "store")
    manager = runs.RunManager(store)
    run_dir = (
        store.root / "workspaces" / "default" / "runs" / "20250102-000000-spawn-aaaa"
    )
    for directory in (run_dir / "inputs", run_dir / "outputs", run_dir / "work"):
        directory.mkdir(parents=True, exist_ok=True)
    snapshot = runs.RunSnapshot.model_validate(
        _snapshot("20250102-000000-spawn-aaaa")
    ).model_dump(mode="json")
    record = runs.RunRecord(
        run_dir=run_dir,
        workspace_id="default",
        run_id="20250102-000000-spawn-aaaa",
        snapshot=snapshot,
        next_event_id=1,
    )
    manager._records[record.run_id] = record
    with manager._lock:
        manager._start_run_locked(record)
    stored = json.loads((run_dir / "snapshot.json").read_text(encoding="utf-8"))
    assert stored["status"] == "failed"
    assert stored["error"]["code"] == "worker_spawn_failed"
    assert manager.active_run_id is None


def test_shutdown_marks_active_run_interrupted(tmp_path: Path) -> None:
    """Shutdown persists an interrupted snapshot for non-terminal in-memory runs."""
    store = workspace.WorkspaceStore(tmp_path / "store")
    manager = runs.RunManager(store)
    run_id = "20250102-000000-shutdown-aaaa"
    record = _record_for_run(manager, store.root, run_id)
    manager.shutdown()
    stored = json.loads((record.run_dir / "snapshot.json").read_text(encoding="utf-8"))
    assert stored["status"] == "interrupted"
    assert stored["error"]["code"] == "server_shutdown"


def _worker_payload(tmp_path: Path, *, memory_opt: bool = False) -> dict[str, Any]:
    """Return a valid worker payload pointing at isolated run directories."""
    run_dir = tmp_path / "run"
    work_dir = run_dir / "work"
    outputs_dir = run_dir / "outputs"
    for directory in (run_dir / "inputs", work_dir, outputs_dir / "series"):
        directory.mkdir(parents=True, exist_ok=True)
    settings = make_tiny_settings(settings_schema.default_settings_dict())
    return {
        "run_dir": str(run_dir),
        "work_dir": str(work_dir),
        "outputs_dir": str(outputs_dir),
        "slug": "worker-test",
        "display_name": "Worker test",
        "program": "DASH",
        "launch": {"memory_opt": memory_opt},
        "request": {
            "settings": settings,
            "data_file": str(EXAMPLE_DIR / "Famotidine.sdi"),
            "source": "DASH",
            "zmatrices": [str(EXAMPLE_DIR / "FOGVIG03_1.zmatrix")],
        },
    }


def _run_worker(
    payload: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    runner_cls: type[Any],
) -> list[dict[str, Any]]:
    """Run job_worker.run_job in-process with a fake Runner and restored stdio/cwd."""
    monkeypatch.setattr(job_worker, "Runner", runner_cls)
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
    return events.events


def test_worker_setup_failure_emits_prepare_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed worker payload fails structurally instead of crashing outside try."""
    payload = _worker_payload(tmp_path)
    del payload["request"]
    events = _run_worker(payload, monkeypatch, job_worker.Runner)
    terminal = [item for item in events if item["type"] == "run.failed"]
    assert terminal
    assert terminal[-1]["data"]["error"]["code"] == "prepare_failed"


@pytest.mark.parametrize(
    ("phases", "expected_code"),
    [
        ([], "prepare_failed"),
        (["learning_rate"], "learning_rate_failed"),
        (["running"], "runtime_error"),
    ],
)
def test_worker_phase_classification_uses_runner_signals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phases: list[str],
    expected_code: str,
) -> None:
    """Failures are classified from Runner phase signals, not set eagerly by the worker."""

    class _FakeRunner:
        def __init__(
            self,
            request: RunRequest,
            reporter: Any = None,
            tuning_cache_dir: Any = None,
        ) -> None:
            """Expose the attributes job_worker reads from Runner."""
            del request, tuning_cache_dir
            self.reporter = reporter
            self.metadata = {
                "resolved_backend": "reference",
                "device": "cpu",
                "seed": 1,
            }
            self.n_reflections = 1
            self.use_multi_gpu = False
            self.settings = SimpleNamespace(find_lr="learning_rate" in phases)
            self.structure = SimpleNamespace(pawley_chisq=None)
            self.device = "cpu"

        def prepare_tuning(self) -> None:
            """Skip automatic tuning for the phase-classification fake."""

        def warm_memory(self) -> None:
            """No-op warm-up for the fake runner."""

        def run(self) -> Any:
            """Report configured phases and then raise."""
            for phase_name in phases:
                self.reporter.phase(phase_name)
            raise RuntimeError("simulated preparation or runtime failure")

    payload = _worker_payload(tmp_path / expected_code)
    events = _run_worker(payload, monkeypatch, _FakeRunner)
    terminal = [item for item in events if item["type"] == "run.failed"]
    assert terminal
    assert terminal[-1]["data"]["error"]["code"] == expected_code


def test_pso_markers_match_runner_event_predicates() -> None:
    """Markers omit the first-iteration global update and zero-percentage randomise events."""
    settings: dict[str, Any] = {
        "pso": {
            "global_update": True,
            "global_update_freq": 1,
            "randomise_worst": True,
            "randomise_freq": 1,
            "randomise_percentage": 0.0,
        }
    }
    first = job_worker._markers_for(0, settings, 0, 1)
    assert first["kinds"] == []
    second = job_worker._markers_for(1, settings, 0, 1)
    assert second["kinds"] == ["global_update"]

    settings["pso"]["randomise_percentage"] = 10.0
    first_with_randomise = job_worker._markers_for(0, settings, 0, 1)
    assert first_with_randomise["kinds"] == ["randomise_worst"]
    second_with_randomise = job_worker._markers_for(1, settings, 0, 1)
    assert second_with_randomise["kinds"] == ["global_update", "randomise_worst"]


def test_worker_calls_runner_memory_warmup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """memory_opt delegates warm-up to Runner instead of computing in gallop.ui."""
    assert not hasattr(job_worker, "_warm_memory")
    calls: list[str] = []

    class _FakeRunner:
        def __init__(
            self,
            request: RunRequest,
            reporter: Any = None,
            tuning_cache_dir: Any = None,
        ) -> None:
            """Expose the attributes job_worker reads from Runner."""
            del request, reporter, tuning_cache_dir
            self.metadata = {
                "resolved_backend": "reference",
                "device": "cpu",
                "seed": 1,
            }
            self.n_reflections = 1
            self.use_multi_gpu = False
            self.settings = SimpleNamespace(find_lr=False)
            self.structure = SimpleNamespace(pawley_chisq=None)
            self.device = "cpu"

        def prepare_tuning(self) -> None:
            """Skip automatic tuning for the warm-up fake."""

        def warm_memory(self) -> None:
            """Record that Runner warm-up was invoked."""
            calls.append("warm_memory")

        def run(self) -> Any:
            """Fail after warm-up to finish the worker quickly."""
            raise RuntimeError("stop after warm-up")

    payload = _worker_payload(tmp_path, memory_opt=True)
    events = _run_worker(payload, monkeypatch, _FakeRunner)
    assert calls == ["warm_memory"]
    assert any(
        item["type"] == "log" and "warm-up" in item["data"]["message"].lower()
        for item in events
    )


def test_runner_warm_memory_executes_cpu_evaluation() -> None:
    """Runner.warm_memory performs one gradient-free particle evaluation on CPU."""
    from gallop.api import Runner

    settings = RunSettings.model_validate(
        make_tiny_settings(settings_schema.default_settings_dict())
    )
    request = RunRequest(
        settings=settings,
        data_file=str(EXAMPLE_DIR / "Famotidine.sdi"),
        source="DASH",
        zmatrices=[str(EXAMPLE_DIR / "FOGVIG03_1.zmatrix")],
        name="Warm-up check",
    )
    runner = Runner(request)
    runner.warm_memory()
    assert runner.structure is not None


def test_queue_contract_is_automatic_when_a_run_is_active(client: TestClient) -> None:
    """Launch has no queue preference; a run queues automatically behind an active slot."""
    from helpers import apply_tiny_draft, load_example

    load_example(client)
    draft = apply_tiny_draft(client, iterations=2)
    manager = client.app.state.manager  # type: ignore[attr-defined]
    manager.active_run_id = "20250102-000000-held-aaaa"
    try:
        queued_response = client.post(
            "/api/v1/workspaces/default/runs", json={"draft": draft}
        )
        assert queued_response.status_code == 201, queued_response.text
        queued = queued_response.json()
        assert queued["queued"] is True
        assert queued["status"] == "queued"
        assert queued["position"] == 1
        run_id = queued["run_id"]
        cancelled = client.post(f"/api/v1/runs/{run_id}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"
        artifact_keys = {item["key"] for item in cancelled.json()["artifacts"]}
        assert {"log", "manifest", "archive"} <= artifact_keys
    finally:
        manager.active_run_id = None

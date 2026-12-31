"""Run lifecycle manager: snapshots, supervised workers, SSE event replay and artifacts.

One active compute worker runs at a time by default; additional runs queue in
order. Each worker is a spawned child process that calls ``Runner`` unchanged.
The server never reimplements optimisation, learning-rate search or backend
selection; it owns lifecycle, provenance, cancellation and download endpoints.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import logging
import multiprocessing as mp
import os
import queue as queue_module
import shutil
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import gemmi

import gallop
from gallop.config import RunSettings

from . import job_worker
from .models import (
    ArtifactDescriptor,
    CompareRequest,
    CompareResponse,
    Draft,
    DraftEnvelope,
    FileRef,
    FileRole,
    LaunchOptions,
    Marker,
    Program,
    RunError,
    RunLaunchResponse,
    RunProvenance,
    RunSnapshot,
    ValidationResult,
)
from .settings_schema import settings_diff
from .tuning import apply_tuning_to_settings_summary, build_settings_summary
from .validation import ResolvedFile, RunPlan
from .workspace import (
    ConflictError,
    WorkspaceStore,
    migrate_legacy_dw_settings,
    utc_now,
)

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {"completed", "failed", "cancelled", "interrupted"}
TERMINAL_EVENT_TYPES = {
    "run.completed",
    "run.failed",
    "run.cancelled",
    "run.interrupted",
}
ACTIVE_STATUSES = {"queued", "preparing", "learning_rate", "running", "finalising"}
CANCEL_GRACE_SECONDS = 5.0


def _new_run_id(slug: str) -> str:
    """Create a readable, collision-resistant run identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{slug[:40]}-{uuid.uuid4().hex[:4]}"


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON atomically inside the run directory using a unique temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON object from disk, returning None when unavailable."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def filter_cif_hydrogens(cif_text: str) -> str:
    """Return CIF text with hydrogen atom-site rows removed for viewer clarity."""
    document = gemmi.cif.read_string(cif_text)
    for block in document:
        item = block.find_loop_item("_atom_site_type_symbol")
        if item is None:
            continue
        loop = item.loop
        if loop is None:
            continue
        width = loop.width()
        if width < 1:
            continue
        tags = list(loop.tags)
        symbol_column = next(
            (
                index
                for index, tag in enumerate(tags)
                if tag.lower() == "_atom_site_type_symbol"
            ),
            None,
        )
        if symbol_column is None:
            continue
        values = list(loop.values)
        rows = [values[index : index + width] for index in range(0, len(values), width)]
        kept = [
            row
            for row in rows
            if row and gemmi.cif.as_string(row[symbol_column]).strip() != "H"
        ]
        columns = [[row[column] for row in kept] for column in range(width)]
        loop.set_all_values(columns)
    return document.as_string()


def _convergence_csv_text(series: list[dict[str, Any]]) -> str:
    """Render the convergence series as quoted CSV, preserving zero values."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "index",
            "run",
            "iteration",
            "best_chisqd",
            "mean_chisqd",
            "best_chisqd_with_h",
            "profile_chisqd",
            "profile_ratio",
            "elapsed_seconds",
            "iteration_seconds",
            "best_so_far",
            "markers",
        ]
    )

    def cell(value: Any) -> str:
        """Render a CSV cell, preserving 0.0 and mapping only None to empty."""
        return "" if value is None else str(value)

    for item in series:
        writer.writerow(
            [
                cell(item.get("index")),
                cell(item.get("run_index")),
                cell(item.get("iteration")),
                cell(item.get("best_chisqd")),
                cell(item.get("mean_chisqd")),
                cell(item.get("best_chisqd_with_h")),
                cell(item.get("profile_chisqd")),
                cell(item.get("profile_ratio")),
                cell(item.get("elapsed_seconds")),
                cell(item.get("iteration_seconds")),
                cell(item.get("best_so_far")),
                "|".join(str(marker) for marker in item.get("markers") or []),
            ]
        )
    return buffer.getvalue()


def _corrupt_snapshot_model(
    run_id: str,
    workspace_id: str,
    raw: dict[str, Any] | None,
    reason: str,
) -> RunSnapshot:
    """Build an interrupted placeholder so corrupt snapshots do not fail listings."""
    data = raw if isinstance(raw, dict) else {}
    now = utc_now()
    created_at = str(data.get("created_at") or now)
    return RunSnapshot(
        id=run_id,
        workspace_id=workspace_id,
        name=str(data.get("name") or run_id),
        slug=str(data.get("slug") or "corrupt-snapshot"),
        status="interrupted",
        phase="interrupted",
        created_at=created_at,
        finished_at=now,
        error=RunError(
            code="corrupt_snapshot",
            message=(
                "The stored run snapshot could not be read; it may be truncated, "
                "partially written or edited."
            ),
            phase="unknown",
            recovery=[
                "Delete the run, or restore its inputs and launch a new run.",
                "Inspect the server log for the snapshot parse error.",
            ],
            raw=reason[:2000],
        ),
        warnings=[
            "Run snapshot was corrupt on disk; displaying an interrupted placeholder."
        ],
    )


@dataclass
class RunRecord:
    """In-memory supervisor state for a queued or active run."""

    run_dir: Path
    workspace_id: str
    run_id: str
    snapshot: dict[str, Any]
    events: list[dict[str, Any]] = field(default_factory=list)
    next_event_id: int = 1
    process: Any = None
    event_queue: Any = None
    cancel_event: Any = None
    terminal_received: bool = False
    cancel_requested: bool = False
    cancel_requested_at: float | None = None
    terminated: bool = False
    started_monotonic: float | None = None
    iteration_seconds: list[float] = field(default_factory=list)
    last_iteration_at: float | None = None
    iteration_started_at: float | None = None
    completed_steps: int = 0
    payload: dict[str, Any] = field(default_factory=dict)
    local_progress_seq: int = 0
    local_progress_event: dict[str, Any] | None = None


class RunManager:
    """Coordinate run snapshots, worker processes, queue, cancellation and artifacts."""

    def __init__(self, store: WorkspaceStore) -> None:
        """Initialise manager state and mark stale non-terminal runs interrupted."""
        self.store = store
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._records: dict[str, RunRecord] = {}
        self._queue: list[str] = []
        self.active_run_id: str | None = None
        self._shutting_down = False
        self.interrupt_stale_runs()

    # ------------------------------------------------------------------
    # Startup recovery
    # ------------------------------------------------------------------
    def interrupt_stale_runs(self) -> None:
        """Mark runs left non-terminal by a previous server process as interrupted."""
        for workspace in self.store.list_workspaces():
            runs_dir = self.store.workspaces_root / workspace.id / "runs"
            if not runs_dir.is_dir():
                continue
            for run_dir in sorted(runs_dir.iterdir()):
                snapshot_path = run_dir / "snapshot.json"
                if not snapshot_path.is_file():
                    continue
                snapshot = _read_json(snapshot_path)
                if snapshot is None:
                    continue
                if snapshot.get("status") in TERMINAL_STATUSES:
                    continue
                now = utc_now()
                error = {
                    "code": "interrupted",
                    "message": "The server restarted while this run was active; compute cannot be resumed in-process. Inputs and completed artifacts are preserved.",
                    "phase": snapshot.get("phase") or "running",
                    "recovery": [
                        "Duplicate the run to try again with the same settings and inputs.",
                        "Open the log and completed iteration downloads.",
                    ],
                    "raw": "Server restarted before the run reached a terminal state.",
                }
                snapshot["status"] = "interrupted"
                snapshot["phase"] = "interrupted"
                snapshot["finished_at"] = now
                snapshot["error"] = error
                snapshot.setdefault("warnings", []).append(
                    "Run marked interrupted after a server restart; completed iterations are preserved."
                )
                provenance = snapshot.get("provenance") or {}
                provenance["finished_at"] = now
                snapshot["provenance"] = provenance
                events_path = run_dir / "events.jsonl"
                existing: list[dict[str, Any]] = []
                if events_path.is_file():
                    for line in events_path.read_text(encoding="utf-8").splitlines():
                        try:
                            existing.append(json.loads(line))
                        except ValueError:
                            continue
                next_id = (
                    max((int(evt.get("id", 0)) for evt in existing), default=0) + 1
                )
                snapshot["events_revision"] = next_id
                event = {
                    "id": next_id,
                    "type": "run.interrupted",
                    "data": {"error": error, "message": error["message"]},
                    "timestamp": now,
                }
                existing.append(event)
                record = RunRecord(
                    run_dir=run_dir,
                    workspace_id=workspace.id,
                    run_id=run_dir.name,
                    snapshot=snapshot,
                    events=existing,
                )
                working = copy.deepcopy(snapshot)
                try:
                    self._finalise_record(record, working, existing)
                    snapshot["artifacts"] = working.get("artifacts", [])
                except Exception:
                    logger.exception(
                        "Could not finalise interrupted run %s", run_dir.name
                    )
                    snapshot.setdefault("warnings", []).append(
                        "Finalisation of the interrupted run encountered an error; some artifacts may be missing."
                    )
                _write_json_atomic(snapshot_path, snapshot)
                with events_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event) + "\n")

    # ------------------------------------------------------------------
    # Snapshot helpers
    # ------------------------------------------------------------------
    def _persist_snapshot(self, record: RunRecord) -> None:
        """Write a run record snapshot to its atomic snapshot file."""
        _write_json_atomic(record.run_dir / "snapshot.json", record.snapshot)

    def _append_event_file(self, run_dir: Path, event: dict[str, Any]) -> None:
        """Append one event record to a run's JSON-lines event log."""
        with (run_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")

    def _queue_position(self, run_id: str) -> int | None:
        """Return the one-based queue position for a queued run, if present."""
        if run_id in self._queue:
            return self._queue.index(run_id) + 1
        return None

    def _snapshot_copy(self, record: RunRecord) -> dict[str, Any]:
        """Return a detached snapshot with live queue position and elapsed time."""
        snapshot = copy.deepcopy(record.snapshot)
        status = snapshot.get("status")
        if status == "queued":
            snapshot["queue_position"] = self._queue_position(record.run_id)
        if record.started_monotonic is not None and status not in TERMINAL_STATUSES:
            snapshot["elapsed_seconds"] = round(
                time.monotonic() - record.started_monotonic, 3
            )
        return snapshot

    def get_snapshot(self, run_id: str) -> RunSnapshot:
        """Return the current snapshot for a run, live when active or from disk."""
        with self._lock:
            record = self._records.get(run_id)
            if record is not None:
                return RunSnapshot.model_validate(self._snapshot_copy(record))
        workspace_id, run_dir = self.store.find_run_dir(run_id)
        snapshot_path = run_dir / "snapshot.json"
        raw = _read_json(snapshot_path)
        if raw is None:
            logger.warning("Run %s snapshot is unreadable or invalid JSON", run_id)
            return _corrupt_snapshot_model(
                run_id, workspace_id, None, "snapshot.json is not valid JSON"
            )
        try:
            return RunSnapshot.model_validate(raw)
        except ValueError as exc:
            logger.warning("Run %s snapshot failed validation: %s", run_id, exc)
            return _corrupt_snapshot_model(run_id, workspace_id, raw, str(exc))

    def active_gpu_run(self) -> RunSnapshot | None:
        """Return one active or queued GPU run across workspaces, if present.

        Preflight tuning probes must not run concurrently with optimisation
        compute on a shared CUDA device. Runs resolving to CPU do not block
        estimates.
        """
        with self._lock:
            for record in self._records.values():
                snapshot = record.snapshot
                if snapshot.get("status") not in ACTIVE_STATUSES:
                    continue
                device = snapshot.get("device")
                uses_gpu = isinstance(device, str) and device.startswith("cuda")
                if not uses_gpu:
                    settings = (snapshot.get("provenance") or {}).get("settings") or {}
                    requested = (settings.get("run") or {}).get("device", "")
                    uses_gpu = isinstance(requested, str) and (
                        requested.startswith("cuda") or requested == "multi"
                    )
                if uses_gpu:
                    return RunSnapshot.model_validate(self._snapshot_copy(record))
        return None

    def list_runs(
        self,
        *,
        workspace_id: str | None = None,
        status: str | None = None,
        search: str | None = None,
    ) -> list[RunSnapshot]:
        """List run snapshots across workspaces with optional filters."""
        workspaces = self.store.list_workspaces()
        snapshots: list[RunSnapshot] = []
        with self._lock:
            for workspace in workspaces:
                if workspace_id is not None and workspace.id != workspace_id:
                    continue
                runs_dir = self.store.workspaces_root / workspace.id / "runs"
                if not runs_dir.is_dir():
                    continue
                for run_dir in runs_dir.iterdir():
                    if not run_dir.is_dir():
                        continue
                    run_id = run_dir.name
                    record = self._records.get(run_id)
                    if record is not None:
                        raw: dict[str, Any] | None = self._snapshot_copy(record)
                        snapshot = RunSnapshot.model_validate(raw)
                    else:
                        snapshot_path = run_dir / "snapshot.json"
                        raw = _read_json(snapshot_path)
                        if raw is None:
                            if not snapshot_path.is_file():
                                continue
                            logger.warning(
                                "Skipping corrupt run snapshot %s: invalid JSON",
                                run_id,
                            )
                            snapshots.append(
                                _corrupt_snapshot_model(
                                    run_id,
                                    workspace.id,
                                    None,
                                    "snapshot.json is not valid JSON",
                                )
                            )
                            continue
                        try:
                            snapshot = RunSnapshot.model_validate(raw)
                        except ValueError as exc:
                            logger.warning(
                                "Run %s snapshot failed validation: %s", run_id, exc
                            )
                            snapshots.append(
                                _corrupt_snapshot_model(
                                    run_id, workspace.id, raw, str(exc)
                                )
                            )
                            continue
                    snapshots.append(snapshot)
        if status:
            wanted = {part.strip() for part in status.split(",") if part.strip()}
            filtered: list[RunSnapshot] = []
            for snapshot in snapshots:
                current = snapshot.status
                if "active" in wanted and current in ACTIVE_STATUSES:
                    filtered.append(snapshot)
                elif current in wanted:
                    filtered.append(snapshot)
            snapshots = filtered
        if search:
            needle = search.strip().lower()
            snapshots = [
                snapshot
                for snapshot in snapshots
                if needle in snapshot.name.lower()
                or needle in snapshot.id.lower()
                or needle in snapshot.slug.lower()
                or needle in (snapshot.program or "").lower()
            ]
        snapshots.sort(key=lambda item: item.created_at, reverse=True)
        return snapshots

    def read_events_since(
        self, run_id: str, after_id: int = 0
    ) -> tuple[list[dict[str, Any]], bool]:
        """Return events after ``after_id`` and whether the run is terminal."""
        with self._lock:
            record = self._records.get(run_id)
            if record is not None:
                events = [
                    dict(evt) for evt in record.events if int(evt["id"]) > after_id
                ]
                terminal = bool(
                    record.terminal_received
                    or record.snapshot.get("status") in TERMINAL_STATUSES
                )
                return events, terminal
        _workspace_id, run_dir = self.store.find_run_dir(run_id)
        events_path = run_dir / "events.jsonl"
        disk_events: list[dict[str, Any]] = []
        if events_path.is_file():
            for line in events_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    evt = json.loads(line)
                except ValueError:
                    continue
                if int(evt.get("id", 0)) > after_id:
                    disk_events.append(evt)
        snapshot = _read_json(run_dir / "snapshot.json") or {}
        terminal = snapshot.get("status") in TERMINAL_STATUSES
        return disk_events, terminal

    def read_local_progress_since(
        self, run_id: str, after_seq: int = 0
    ) -> tuple[dict[str, Any] | None, int]:
        """Return the latest transient local-progress event newer than ``after_seq``."""
        with self._lock:
            record = self._records.get(run_id)
            if record is None:
                return None, after_seq
            event = record.local_progress_event
            if event is None or int(event["seq"]) <= after_seq:
                return None, after_seq
            return dict(event), int(event["seq"])

    # ------------------------------------------------------------------
    # Creating and launching runs
    # ------------------------------------------------------------------
    def _copy_input(
        self,
        item: ResolvedFile,
        role: str,
        inputs_dir: Path,
        used_names: set[str],
    ) -> tuple[dict[str, Any], str]:
        """Copy one resolved input into the run inputs folder and return its manifest entry."""
        from .workspace import sanitize_filename

        base_name = sanitize_filename(item.ref.original_name)
        name = base_name
        counter = 2
        while name in used_names:
            stem, dot, suffix = base_name.rpartition(".")
            name = f"{stem}_{counter}{dot}{suffix}" if dot else f"{base_name}_{counter}"
            counter += 1
        used_names.add(name)
        target = inputs_dir / name
        shutil.copyfile(item.path, target)
        entry = {
            "role": role,
            "original_name": item.ref.original_name,
            "snapshot_name": name,
            "sha256": item.ref.sha256,
            "size": target.stat().st_size,
            "file_id": item.ref.file_id,
            "source": item.ref.source,
        }
        return entry, f"inputs/{name}"

    def create_run(
        self,
        workspace_id: str,
        draft: Draft,
        plan: RunPlan,
    ) -> RunLaunchResponse:
        """Snapshot inputs/settings into a new run folder and start or queue it."""
        run_id = _new_run_id(plan.slug)
        run_dir = self.store.run_dir(workspace_id, run_id)
        while run_dir.exists():
            run_id = _new_run_id(plan.slug)
            run_dir = self.store.run_dir(workspace_id, run_id)
        inputs_dir = run_dir / "inputs"
        outputs_dir = run_dir / "outputs"
        work_dir = run_dir / "work"
        for directory in (
            inputs_dir,
            outputs_dir / "cifs",
            outputs_dir / "series",
            work_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        input_entries: list[dict[str, Any]] = []
        used_names: set[str] = set()
        primary_rel: str | None = None
        hkl_rel: str | None = None
        mdb_rel: str | None = None
        zmat_rels: list[str] = []
        if plan.primary is not None:
            entry, primary_rel = self._copy_input(
                plan.primary, str(plan.primary.role), inputs_dir, used_names
            )
            input_entries.append(entry)
        for support in plan.supporting:
            entry, _rel = self._copy_input(
                support, "supporting", inputs_dir, used_names
            )
            input_entries.append(entry)
        if plan.hkl is not None:
            entry, hkl_rel = self._copy_input(plan.hkl, "hkl", inputs_dir, used_names)
            input_entries.append(entry)
        for zm in plan.zmatrices:
            entry, rel = self._copy_input(zm, "zmatrix", inputs_dir, used_names)
            input_entries.append(entry)
            zmat_rels.append(rel)
        if plan.mdb is not None:
            entry, mdb_rel = self._copy_input(plan.mdb, "mdb", inputs_dir, used_names)
            input_entries.append(entry)
        if primary_rel is None:
            raise ValueError("Run plan has no primary data input")
        settings_dump = plan.effective_settings.model_dump(mode="json")
        logical_request = {
            "settings": settings_dump,
            "data_file": primary_rel,
            "source": plan.source,
            "zmatrices": zmat_rels,
            "hkl_file": hkl_rel,
            "name": plan.slug,
            "percentage_cutoff": None,
            "profile": plan.profile,
            "step": plan.step,
            "save_trajectories": plan.save_trajectories,
            "save_cif": True,
            "mdb_file": mdb_rel,
            "use_progress_bar": False,
            "verbose": False,
        }
        worker_request = dict(logical_request)
        worker_request["data_file"] = str(run_dir / primary_rel)
        worker_request["zmatrices"] = [str(run_dir / rel) for rel in zmat_rels]
        worker_request["hkl_file"] = str(run_dir / hkl_rel) if hkl_rel else None
        worker_request["mdb_file"] = str(run_dir / mdb_rel) if mdb_rel else None
        _write_json_atomic(run_dir / "request.json", logical_request)
        # settings.json and provenance.settings retain the requested settings
        # and tuning modes for rerun/duplicate provenance. Effective resolved
        # values are written to settings_summary and metadata.tuning when
        # tuning preparation publishes its resolution.
        _write_json_atomic(run_dir / "settings.json", settings_dump)
        now = utc_now()
        launch_payload = {
            "options": {
                "structure_name": draft.launch.structure_name,
                "profile": draft.launch.profile,
                "step": draft.launch.step,
                "save_trajectories": draft.launch.save_trajectories,
                "memory_opt": draft.launch.memory_opt,
            },
            "acknowledgements": list(draft.acknowledgements),
            "h_torsion_choice": draft.h_torsion_choice,
            "preset_id": draft.preset_id,
            "memory_opt": plan.memory_opt,
            "profile_effective": plan.profile,
        }
        total_runs = int(plan.effective_settings.run.n_GALLOP_runs)
        total_iterations = int(plan.effective_settings.run.n_GALLOP_iters)
        settings_summary = build_settings_summary(
            plan.effective_settings,
            profile=plan.profile,
            step=plan.step,
            memory_opt=plan.memory_opt,
            save_trajectories=plan.save_trajectories,
        )
        structure_snapshot = (
            plan.validation.structure.model_dump(mode="json")
            if plan.validation.structure is not None
            else {}
        )
        provenance = RunProvenance(
            program=plan.program,
            structure_name=plan.display_name,
            structure=structure_snapshot,
            slug=plan.slug,
            source=plan.source,
            input_files=input_entries,
            request=logical_request,
            settings=settings_dump,
            launch=launch_payload,
            metadata={},
            warnings=[],
            h_torsion_override=plan.h_torsion_override,
            created_at=now,
            started_at=None,
            finished_at=None,
        )
        preview = plan.validation.backend_preview
        snapshot = RunSnapshot(
            id=run_id,
            workspace_id=workspace_id,
            name=plan.display_name,
            slug=plan.slug,
            status="queued",
            phase="queued",
            created_at=now,
            total_runs=total_runs,
            total_iterations=total_iterations,
            metadata={},
            provenance=provenance,
            settings_summary=settings_summary,
            input_hashes={
                item["original_name"]: item["sha256"] for item in input_entries
            },
            program=plan.program,
            resolved_backend=preview.resolved if preview is not None else None,
            device=preview.device if preview is not None else None,
            seed=int(plan.effective_settings.run.seed),
            series=[],
        ).model_dump(mode="json")
        payload = {
            "run_dir": str(run_dir),
            "work_dir": str(work_dir),
            "outputs_dir": str(outputs_dir),
            "slug": plan.slug,
            "display_name": plan.display_name,
            "program": plan.program,
            "launch": {
                "memory_opt": bool(plan.memory_opt),
                "save_cif": True,
            },
            "request": worker_request,
            "tuning_cache": str(self.store.workspace_tuning_cache_dir(workspace_id)),
            "total_runs": total_runs,
            "total_iterations": total_iterations,
        }
        record = RunRecord(
            run_dir=run_dir,
            workspace_id=workspace_id,
            run_id=run_id,
            snapshot=snapshot,
            payload=payload,
        )
        with self._lock:
            self._records[run_id] = record
            _write_json_atomic(run_dir / "snapshot.json", snapshot)
            if self.active_run_id is None:
                self._apply_event_locked(record, "run.queued", {"position": None}, now)
                self._start_run_locked(record)
            else:
                self._queue.append(run_id)
                position = self._queue_position(run_id)
                self._apply_event_locked(
                    record, "run.queued", {"position": position}, now
                )
            current = RunSnapshot.model_validate(self._snapshot_copy(record))
        return RunLaunchResponse(
            run_id=run_id,
            status=current.status,
            queued=current.status == "queued",
            position=current.queue_position,
        )

    def _start_run_locked(self, record: RunRecord) -> None:
        """Spawn the worker process for a queued record and begin monitoring."""
        context = mp.get_context("spawn")
        event_queue = context.Queue()
        cancel_event = context.Event()
        process = context.Process(
            target=job_worker.run_job,
            args=(record.payload, event_queue, cancel_event),
            daemon=True,
            name=f"gallop-run-{record.run_id[:16]}",
        )
        record.process = process
        record.event_queue = event_queue
        record.cancel_event = cancel_event
        record.started_monotonic = time.monotonic()
        record.last_iteration_at = record.started_monotonic
        now = utc_now()
        record.snapshot["status"] = "preparing"
        record.snapshot["phase"] = "preparing"
        record.snapshot["queue_position"] = None
        record.snapshot["started_at"] = now
        record.snapshot["provenance"]["started_at"] = now
        self.active_run_id = record.run_id
        try:
            process.start()
        except Exception as exc:
            error = {
                "code": "worker_spawn_failed",
                "message": "Could not start the compute worker process.",
                "phase": "preparing",
                "recovery": ["Check server logs and retry the run."],
                "raw": f"{type(exc).__name__}: {exc}",
            }
            self._apply_event_locked(
                record,
                "run.failed",
                {"error": error, "completed_iterations": 0, "warnings": []},
                now,
            )
            self.active_run_id = None
            self._start_next_locked()
            return
        self._apply_event_locked(
            record,
            "run.started",
            {"phase": "preparing", "message": "Worker process started."},
            now,
        )
        thread = threading.Thread(
            target=self._monitor,
            args=(record,),
            daemon=True,
            name=f"monitor-{record.run_id[:16]}",
        )
        thread.start()

    def _start_next_locked(self) -> None:
        """Start the next queued run when the active slot is free."""
        if self.active_run_id is not None:
            return
        while self._queue:
            next_id = self._queue.pop(0)
            record = self._records.get(next_id)
            if record is None or record.terminal_received:
                continue
            try:
                self._start_run_locked(record)
            except Exception as exc:
                logger.exception("Could not start queued run %s", next_id)
                if self.active_run_id == next_id:
                    self.active_run_id = None
                try:
                    self._force_terminal_locked(
                        record,
                        "run.failed",
                        {
                            "error": {
                                "code": "supervisor_failed",
                                "message": "The supervisor could not start this queued run.",
                                "phase": "preparing",
                                "recovery": [
                                    "Open the server log for details.",
                                    "Duplicate the run to try again.",
                                ],
                                "raw": f"{type(exc).__name__}: {exc}",
                            }
                        },
                        utc_now(),
                    )
                except Exception:
                    logger.exception(
                        "Could not record start failure for run %s", next_id
                    )
                self._records.pop(next_id, None)
                continue
            for index, queued_id in enumerate(self._queue):
                queued = self._records.get(queued_id)
                if queued is None:
                    continue
                queued.snapshot["queue_position"] = index + 1
                self._apply_event_locked(
                    queued, "run.queued", {"position": index + 1}, utc_now()
                )
            return

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------
    def _apply_event_locked(
        self, record: RunRecord, event_type: str, data: dict[str, Any], timestamp: str
    ) -> dict[str, Any]:
        """Apply one event to the snapshot, finalising off-lock on terminal events."""
        if event_type == "local.progress":
            return self._apply_local_progress_locked(record, data, timestamp)
        if event_type in TERMINAL_EVENT_TYPES:
            return self._apply_terminal_event_locked(
                record, event_type, data, timestamp
            )
        event_id = record.next_event_id
        record.next_event_id += 1
        event = {
            "id": event_id,
            "type": event_type,
            "data": data,
            "timestamp": timestamp,
        }
        self._apply_nonterminal(record, event_type, data, timestamp)
        record.snapshot["events_revision"] = event_id
        record.events.append(event)
        self._append_event_file(record.run_dir, event)
        if event_type != "log":
            self._persist_snapshot(record)
        self._condition.notify_all()
        return event

    def _apply_terminal_event_locked(
        self, record: RunRecord, event_type: str, data: dict[str, Any], timestamp: str
    ) -> dict[str, Any]:
        """Apply and finalise a terminal event synchronously (used outside the worker monitor)."""
        event_id = record.next_event_id
        record.next_event_id += 1
        event = {
            "id": event_id,
            "type": event_type,
            "data": data,
            "timestamp": timestamp,
        }
        self._apply_terminal(record, event_type, data, timestamp)
        record.snapshot["events_revision"] = event_id
        record.terminal_received = True
        record.events.append(event)
        working = copy.deepcopy(record.snapshot)
        try:
            self._finalise_record(record, working, list(record.events))
            record.snapshot["artifacts"] = working.get("artifacts", [])
        except Exception:
            logger.exception("Finalisation failed for run %s", record.run_id)
            record.snapshot.setdefault("warnings", []).append(
                "Finalisation encountered an error; some artifacts may be missing."
            )
            record.snapshot.setdefault("provenance", {})["warnings"] = (
                record.snapshot.get("warnings", [])
            )
        self._append_event_file(record.run_dir, event)
        self._persist_snapshot(record)
        self._condition.notify_all()
        return event

    def _complete_terminal(
        self, record: RunRecord, event_type: str, data: dict[str, Any], timestamp: str
    ) -> dict[str, Any]:
        """Finalise a terminal event outside the hot lock, then commit it atomically."""
        with self._lock:
            if self._shutting_down:
                return {}
            working = copy.deepcopy(record.snapshot)
            events = [dict(item) for item in record.events]
        self._apply_terminal(record, event_type, data, timestamp, snapshot=working)
        original_artifacts = copy.deepcopy(working.get("artifacts", []))
        try:
            self._finalise_record(record, working, events)
        except Exception:
            logger.exception("Finalisation failed for run %s", record.run_id)
            working["artifacts"] = original_artifacts
            working.setdefault("warnings", []).append(
                "Finalisation encountered an error; some artifacts may be missing."
            )
            working.setdefault("provenance", {})["warnings"] = working.get(
                "warnings", []
            )
        with self._lock:
            if self._shutting_down:
                return {}
            event_id = record.next_event_id
            record.next_event_id += 1
            event = {
                "id": event_id,
                "type": event_type,
                "data": data,
                "timestamp": timestamp,
            }
            self._apply_terminal(record, event_type, data, timestamp)
            record.snapshot["artifacts"] = working.get(
                "artifacts", record.snapshot.get("artifacts", [])
            )
            record.snapshot["warnings"] = working.get(
                "warnings", record.snapshot.get("warnings", [])
            )
            record.snapshot.setdefault("provenance", {})["warnings"] = (
                record.snapshot.get("warnings", [])
            )
            record.snapshot["events_revision"] = event_id
            record.events.append(event)
            record.terminal_received = True
            self._append_event_file(record.run_dir, event)
            self._persist_snapshot(record)
            self._condition.notify_all()
            return event

    def _complete_terminal_guarded(
        self, record: RunRecord, event_type: str, data: dict[str, Any], timestamp: str
    ) -> dict[str, Any]:
        """Commit a terminal event, falling back to a minimal locked terminal state."""
        try:
            return self._complete_terminal(record, event_type, data, timestamp)
        except Exception:
            logger.exception("Terminal handling failed for run %s", record.run_id)
            with self._lock:
                if record.terminal_received:
                    return {}
                return self._force_terminal_locked(record, event_type, data, timestamp)

    def _force_terminal_locked(
        self, record: RunRecord, event_type: str, data: dict[str, Any], timestamp: str
    ) -> dict[str, Any]:
        """Write a minimal terminal state when normal finalisation cannot complete."""
        try:
            self._apply_terminal(record, event_type, data, timestamp)
        except Exception:
            logger.exception(
                "Could not apply terminal payload for run %s", record.run_id
            )
            record.snapshot["status"] = "failed"
            record.snapshot["phase"] = "failed"
            record.snapshot["finished_at"] = timestamp
            record.snapshot["error"] = {
                "code": "supervisor_failed",
                "message": "The supervisor failed while recording the run outcome.",
                "phase": "running",
                "recovery": ["Open the run log and server log for details."],
                "raw": str(data)[:2000],
            }
        event_id = record.next_event_id
        record.next_event_id += 1
        event = {
            "id": event_id,
            "type": event_type,
            "data": data,
            "timestamp": timestamp,
        }
        record.snapshot["events_revision"] = event_id
        record.terminal_received = True
        record.events.append(event)
        try:
            self._append_event_file(record.run_dir, event)
            self._persist_snapshot(record)
        except Exception:
            logger.exception(
                "Could not persist forced terminal state for %s", record.run_id
            )
        self._condition.notify_all()
        return event

    def _apply_local_progress_locked(
        self, record: RunRecord, data: dict[str, Any], timestamp: str
    ) -> dict[str, Any]:
        """Update the in-memory snapshot and live SSE slot without persisting an event."""
        event_data = {
            "phase": str(data.get("phase", "optimise")),
            "run_index": int(data.get("run_index", 0)),
            "local_iteration": int(data.get("local_iteration", 0)),
            "local_total_iterations": int(data.get("local_total_iterations", 0)),
            "min_chisqd": data.get("min_chisqd"),
            "elapsed_seconds": data.get("elapsed_seconds"),
        }
        record.snapshot["local_progress"] = {**event_data, "updated_at": timestamp}
        record.local_progress_seq += 1
        transient = {
            "seq": record.local_progress_seq,
            "type": "local.progress",
            "data": event_data,
            "timestamp": timestamp,
        }
        record.local_progress_event = transient
        self._condition.notify_all()
        return transient

    def _apply_nonterminal(
        self, record: RunRecord, event_type: str, data: dict[str, Any], timestamp: str
    ) -> None:
        """Apply a non-terminal event to a snapshot and update its cached state."""
        snapshot = record.snapshot
        if event_type == "run.queued":
            snapshot["queue_position"] = data.get("position")
            return
        if event_type == "run.started":
            snapshot["status"] = "preparing"
            snapshot["phase"] = "preparing"
            snapshot["queue_position"] = None
            return
        if event_type == "phase.changed":
            phase = str(data.get("phase", "running"))
            mapping = {
                "preparing": "preparing",
                "tuning": "preparing",
                "learning_rate": "learning_rate",
                "running": "running",
                "finalising": "finalising",
            }
            snapshot["phase"] = phase
            snapshot["status"] = mapping.get(phase, snapshot.get("status", "running"))
            return
        if event_type == "tuning.resolved":
            tuning = data.get("tuning")
            if isinstance(tuning, dict):
                metadata = dict(snapshot.get("metadata") or {})
                metadata["tuning"] = tuning
                snapshot["metadata"] = metadata
                snapshot.setdefault("provenance", {})["metadata"] = metadata
                apply_tuning_to_settings_summary(
                    snapshot.setdefault("settings_summary", {}), tuning
                )
            for message in data.get("warnings") or []:
                text = str(message).strip()
                if text and text not in snapshot.setdefault("warnings", []):
                    snapshot["warnings"].append(text)
            snapshot.setdefault("provenance", {})["warnings"] = snapshot.get(
                "warnings", []
            )
            return
        if event_type == "run.metadata":
            metadata = dict(data.get("metadata") or {})
            for extra_key in ("use_multi_gpu", "n_reflections"):
                if extra_key in data:
                    metadata[extra_key] = data.get(extra_key)
            snapshot["metadata"] = {**(snapshot.get("metadata") or {}), **metadata}
            tuning = metadata.get("tuning")
            if isinstance(tuning, dict):
                apply_tuning_to_settings_summary(
                    snapshot.setdefault("settings_summary", {}), tuning
                )
            snapshot["resolved_backend"] = metadata.get(
                "resolved_backend"
            ) or snapshot.get("resolved_backend")
            snapshot["device"] = metadata.get("device") or snapshot.get("device")
            snapshot["seed"] = metadata.get("seed", snapshot.get("seed"))
            snapshot.setdefault("provenance", {})["metadata"] = snapshot["metadata"]
            if data.get("total_runs"):
                snapshot["total_runs"] = int(data["total_runs"])
            if data.get("total_iterations"):
                snapshot["total_iterations"] = int(data["total_iterations"])
            return
        if event_type == "warning":
            message = str(data.get("message", "")).strip()
            if message and message not in snapshot.setdefault("warnings", []):
                snapshot["warnings"].append(message)
            snapshot.setdefault("provenance", {})["warnings"] = snapshot.get(
                "warnings", []
            )
            return
        if event_type == "learning_rate.completed":
            raw = data or {}
            try:
                trial_values = [float(value) for value in raw.get("trial_values", [])]
                losses = [float(value) for value in raw.get("losses", [])]
            except (TypeError, ValueError):
                trial_values, losses = [], []
            selected_lr = raw.get("learning_rate")
            if selected_lr is None:
                selected_lr = raw.get("selected_lr")
            snapshot["learning_rate"] = {
                "trial_values": trial_values,
                "losses": losses,
                "multiplication_factor": raw.get("multiplication_factor"),
                "learning_rate": selected_lr,
            }
            snapshot["selected_lr"] = selected_lr
            return
        if event_type == "iteration.started":
            record.iteration_started_at = time.monotonic()
            snapshot["status"] = "running"
            snapshot["phase"] = "running"
            snapshot["run_index"] = int(data.get("run_index", 0)) + 1
            snapshot["iteration"] = int(data.get("iteration", 1))
            snapshot["total_runs"] = int(
                data.get("total_runs", snapshot.get("total_runs", 1))
            )
            snapshot["total_iterations"] = int(
                data.get("total_iterations", snapshot.get("total_iterations", 1))
            )
            total_steps = snapshot["total_runs"] * snapshot["total_iterations"]
            if total_steps:
                snapshot["progress_fraction"] = round(
                    record.completed_steps / total_steps, 4
                )
            if record.started_monotonic is not None:
                snapshot["elapsed_seconds"] = round(
                    time.monotonic() - record.started_monotonic, 3
                )
            return
        if event_type == "iteration.completed":
            index = int(data.get("index", record.completed_steps))
            record.completed_steps = max(record.completed_steps, index + 1)
            now_monotonic = time.monotonic()
            if record.iteration_started_at is not None:
                record.iteration_seconds.append(
                    max(0.0, now_monotonic - record.iteration_started_at)
                )
                record.iteration_started_at = None
            record.last_iteration_at = now_monotonic
            raw_iteration_seconds = data.get("iteration_seconds")
            iteration_seconds: float | None = None
            if raw_iteration_seconds is not None:
                try:
                    iteration_seconds = round(max(0.0, float(raw_iteration_seconds)), 3)
                except (TypeError, ValueError):
                    iteration_seconds = None
            if iteration_seconds is None and record.iteration_seconds:
                iteration_seconds = round(record.iteration_seconds[-1], 3)
            snapshot["iteration_seconds"] = iteration_seconds
            snapshot["run_index"] = int(data.get("run_index", 0)) + 1
            snapshot["iteration"] = int(data.get("iteration", 1))
            snapshot["total_runs"] = int(
                data.get("total_runs", snapshot.get("total_runs", 1))
            )
            snapshot["total_iterations"] = int(
                data.get("total_iterations", snapshot.get("total_iterations", 1))
            )
            total_steps = snapshot["total_runs"] * snapshot["total_iterations"]
            snapshot["progress_fraction"] = (
                round(record.completed_steps / total_steps, 4) if total_steps else 0.0
            )
            if record.started_monotonic is not None:
                snapshot["elapsed_seconds"] = round(
                    time.monotonic() - record.started_monotonic, 3
                )
            remaining = max(0, total_steps - record.completed_steps)
            if remaining > 0 and record.iteration_seconds:
                # Use the first completed iteration's measured runtime as the
                # per-iteration baseline. It starts at iteration.started, so
                # preparation and learning-rate search overhead are excluded.
                per_iteration = record.iteration_seconds[0]
                snapshot["eta_seconds"] = round(per_iteration * remaining, 1)
            else:
                snapshot["eta_seconds"] = None
            best_so_far = data.get("best_so_far")
            if best_so_far is not None:
                snapshot["best_chisqd"] = float(best_so_far)
            if data.get("best_iteration_index") is not None:
                snapshot["best_iteration_index"] = int(data["best_iteration_index"])
            if snapshot.get("best_iteration_index") == index:
                snapshot["best_chisqd_with_h"] = data.get("best_chisqd_with_h")
                snapshot["profile_chisqd"] = data.get("profile_chisqd")
                snapshot["profile_ratio"] = data.get("profile_ratio")
            if data.get("resolved_backend"):
                snapshot["resolved_backend"] = data["resolved_backend"]
            markers = data.get("markers") or []
            labels = data.get("marker_labels") or []
            if markers:
                marker = Marker(
                    iteration_index=index,
                    run_index=int(data.get("run_index", 0)) + 1,
                    iteration=int(data.get("iteration", 1)),
                    kinds=[str(item) for item in markers],
                    labels=[str(item) for item in labels],
                )
                existing = {
                    (item.get("iteration_index"), tuple(item.get("kinds", [])))
                    for item in snapshot.setdefault("markers", [])
                    if isinstance(item, dict)
                }
                if (index, tuple(markers)) not in existing:
                    snapshot["markers"].append(marker.model_dump(mode="json"))
            artifacts = snapshot.setdefault("artifacts", [])
            cif_keys: list[str] = []
            for cif in data.get("artifacts") or []:
                cif_index = int(cif.get("index", index))
                key = f"cif-{cif_index}"
                cif_keys.append(key)
                if not any(item.get("key") == key for item in artifacts):
                    artifacts.append(
                        ArtifactDescriptor(
                            key=key,
                            label=f"CIF · iteration {cif_index + 1}",
                            filename=str(cif["filename"]),
                            kind="cif",
                            size=int(cif.get("size", 0)),
                            iteration_index=cif_index,
                            is_best=False,
                        ).model_dump(mode="json")
                    )
            series = snapshot.setdefault("series", [])
            series.append(
                {
                    "index": index,
                    "run_index": int(data.get("run_index", 0)) + 1,
                    "iteration": int(data.get("iteration", 1)),
                    "best_chisqd": data.get("best_chisqd"),
                    "mean_chisqd": data.get("mean_chisqd"),
                    "best_chisqd_with_h": data.get("best_chisqd_with_h"),
                    "profile_chisqd": data.get("profile_chisqd"),
                    "profile_ratio": data.get("profile_ratio"),
                    "elapsed_seconds": data.get("elapsed_seconds"),
                    "iteration_seconds": iteration_seconds,
                    "markers": markers,
                    "marker_labels": labels,
                    "best_so_far": best_so_far,
                    "best_iteration_index": snapshot.get("best_iteration_index"),
                    "cif_key": cif_keys[0] if cif_keys else None,
                    "series": data.get("series") or {},
                }
            )
            return
        if event_type == "log":
            return

    def _apply_terminal(
        self,
        record: RunRecord,
        event_type: str,
        data: dict[str, Any],
        timestamp: str,
        *,
        snapshot: dict[str, Any] | None = None,
    ) -> None:
        """Apply a terminal run event and freeze the snapshot outcome."""
        target = record.snapshot if snapshot is None else snapshot
        target["finished_at"] = timestamp
        target["queue_position"] = None
        target.setdefault("provenance", {})["finished_at"] = timestamp
        if event_type == "run.completed":
            summary = data.get("summary") or {}
            target["status"] = "completed"
            target["phase"] = "completed"
            target["error"] = None
            for key in (
                "best_chisqd",
                "best_chisqd_with_h",
                "profile_chisqd",
                "profile_ratio",
                "best_iteration_index",
                "selected_lr",
                "elapsed_seconds",
            ):
                if summary.get(key) is not None:
                    target[key] = summary[key]
            target["progress_fraction"] = 1.0
            target["eta_seconds"] = None
            metadata = data.get("metadata") or {}
            if metadata:
                target["metadata"] = {**(target.get("metadata") or {}), **metadata}
                target["provenance"]["metadata"] = target["metadata"]
                tuning = metadata.get("tuning")
                if isinstance(tuning, dict):
                    apply_tuning_to_settings_summary(
                        target.setdefault("settings_summary", {}), tuning
                    )
                target["resolved_backend"] = metadata.get(
                    "resolved_backend"
                ) or target.get("resolved_backend")
                target["device"] = metadata.get("device") or target.get("device")
                target["seed"] = metadata.get("seed", target.get("seed"))
            for message in data.get("warnings") or []:
                if message not in target.setdefault("warnings", []):
                    target["warnings"].append(message)
            target["provenance"]["warnings"] = target.get("warnings", [])
            return
        if event_type == "run.failed":
            error_payload = data.get("error") or {}
            try:
                error = RunError.model_validate(error_payload)
            except ValueError:
                error = RunError(
                    code="runtime_error",
                    message="The run failed with an unknown error.",
                    phase="running",
                    recovery=["Open the run log for raw details."],
                    raw=str(error_payload)[:2000],
                )
            target["status"] = "failed"
            target["phase"] = "failed"
            target["error"] = error.model_dump(mode="json")
            if data.get("best_chisqd") is not None:
                target["best_chisqd"] = data["best_chisqd"]
            if data.get("metadata"):
                target["metadata"] = {
                    **(target.get("metadata") or {}),
                    **data["metadata"],
                }
                target["provenance"]["metadata"] = target["metadata"]
            for message in data.get("warnings") or []:
                if message not in target.setdefault("warnings", []):
                    target["warnings"].append(message)
            target["provenance"]["warnings"] = target.get("warnings", [])
            target["eta_seconds"] = None
            return
        if event_type == "run.cancelled":
            target["status"] = "cancelled"
            target["phase"] = "cancelled"
            target["error"] = None
            if data.get("best_chisqd") is not None:
                target["best_chisqd"] = data["best_chisqd"]
            message = str(data.get("message", "Run cancelled."))
            warning = f"Run cancelled after {int(data.get('completed_iterations', record.completed_steps))} completed iteration(s). {message}"
            if warning not in target.setdefault("warnings", []):
                target["warnings"].append(warning)
            target["provenance"]["warnings"] = target.get("warnings", [])
            target["eta_seconds"] = None
            return
        if event_type == "run.interrupted":
            error_payload = data.get("error") or {}
            target["status"] = "interrupted"
            target["phase"] = "interrupted"
            target["error"] = (
                RunError.model_validate(error_payload).model_dump(mode="json")
                if error_payload
                else {
                    "code": "interrupted",
                    "message": "The server restarted while this run was active.",
                    "phase": "running",
                    "recovery": ["Duplicate the run to try again."],
                    "raw": None,
                }
            )
            target["eta_seconds"] = None

    # ------------------------------------------------------------------
    # Monitor thread and finalisation
    # ------------------------------------------------------------------
    def _monitor(self, record: RunRecord) -> None:
        """Drain worker events, enforce cancel grace and release the active slot."""
        process = record.process
        event_queue = record.event_queue
        terminal_processed = False
        try:
            while True:
                event = None
                try:
                    event = event_queue.get(timeout=0.1)
                except queue_module.Empty:
                    event = None
                if event is None:
                    if not process.is_alive():
                        # Give the queue feeder a short window to flush final events.
                        try:
                            event = event_queue.get(timeout=0.2)
                        except queue_module.Empty:
                            break
                    elif (
                        record.cancel_requested
                        and not record.terminated
                        and record.cancel_requested_at is not None
                        and (time.time() - record.cancel_requested_at)
                        > CANCEL_GRACE_SECONDS
                    ):
                        record.terminated = True
                        try:
                            process.terminate()
                        except Exception:
                            pass
                        continue
                    else:
                        continue
                event_type = str(event.get("type", "log"))
                data = event.get("data") or {}
                timestamp = str(event.get("timestamp") or utc_now())
                if event_type in TERMINAL_EVENT_TYPES:
                    self._complete_terminal_guarded(record, event_type, data, timestamp)
                    terminal_processed = True
                    break
                with self._lock:
                    if self._shutting_down:
                        return
                    try:
                        self._apply_event_locked(record, event_type, data, timestamp)
                    except Exception:
                        logger.exception(
                            "Could not apply %s event for run %s",
                            event_type,
                            record.run_id,
                        )
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
            if not terminal_processed:
                with self._lock:
                    if self._shutting_down:
                        return
                    already_terminal = record.terminal_received
                    cancel_requested = record.cancel_requested
                    exitcode = process.exitcode
                    completed_steps = record.completed_steps
                    best_chisqd = record.snapshot.get("best_chisqd")
                    warnings = list(record.snapshot.get("warnings", []))
                    phase = record.snapshot.get("phase") or "running"
                if not already_terminal:
                    if cancel_requested:
                        self._complete_terminal_guarded(
                            record,
                            "run.cancelled",
                            {
                                "message": "Cancelled after the grace period; completed iterations are preserved.",
                                "completed_iterations": completed_steps,
                                "best_chisqd": best_chisqd,
                                "warnings": warnings,
                            },
                            utc_now(),
                        )
                    else:
                        self._complete_terminal_guarded(
                            record,
                            "run.failed",
                            {
                                "error": {
                                    "code": "worker_crashed",
                                    "message": "The compute worker exited before reporting completion.",
                                    "phase": phase,
                                    "recovery": [
                                        "Open the run log for details and raw output.",
                                        "Duplicate the run to try again.",
                                    ],
                                    "raw": f"Worker exited with code {exitcode}",
                                },
                                "completed_iterations": completed_steps,
                                "best_chisqd": best_chisqd,
                                "warnings": warnings,
                            },
                            utc_now(),
                        )
        except Exception as exc:
            logger.exception("Monitor failed for run %s", record.run_id)
            try:
                with self._lock:
                    already_terminal = record.terminal_received or self._shutting_down
                    completed_steps = record.completed_steps
                    best_chisqd = record.snapshot.get("best_chisqd")
                    warnings = list(record.snapshot.get("warnings", []))
                if not already_terminal:
                    self._complete_terminal_guarded(
                        record,
                        "run.failed",
                        {
                            "error": {
                                "code": "supervisor_failed",
                                "message": "The run supervisor failed before recording a terminal outcome.",
                                "phase": "running",
                                "recovery": [
                                    "Open the run log and server log for details.",
                                    "Duplicate the run to try again.",
                                ],
                                "raw": f"{type(exc).__name__}: {exc}",
                            },
                            "completed_iterations": completed_steps,
                            "best_chisqd": best_chisqd,
                            "warnings": warnings,
                        },
                        utc_now(),
                    )
            except Exception:
                logger.exception("Could not record failure for run %s", record.run_id)
        finally:
            try:
                process.join(timeout=0.5)
            except Exception:
                pass
            with self._lock:
                if self.active_run_id == record.run_id:
                    self.active_run_id = None
                if self._records.get(record.run_id) is record:
                    self._records.pop(record.run_id, None)
                self._condition.notify_all()
                if not self._shutting_down:
                    try:
                        self._start_next_locked()
                    except Exception:
                        logger.exception("Could not start next queued run")
            try:
                event_queue.close()
            except Exception:
                pass

    def _finalise_record(
        self,
        record: RunRecord,
        snapshot: dict[str, Any] | None = None,
        events: list[dict[str, Any]] | None = None,
    ) -> None:
        """Write log, best CIF, manifest, convergence CSV and archive for a run."""
        if snapshot is None:
            snapshot = copy.deepcopy(record.snapshot)
        if events is None:
            events = list(record.events)
        run_dir = record.run_dir
        outputs_dir = run_dir / "outputs"
        (outputs_dir / "cifs").mkdir(parents=True, exist_ok=True)
        (outputs_dir / "series").mkdir(parents=True, exist_ok=True)
        slug = str(snapshot.get("slug") or "structure")
        status = str(snapshot.get("status") or "completed")

        log_lines: list[str] = []
        for event in events:
            if event.get("type") == "log":
                data = event.get("data") or {}
                log_lines.append(
                    f"[{event.get('timestamp', '')}] {str(data.get('level', 'info')).upper()} {data.get('message', '')}"
                )
        error = snapshot.get("error")
        if error:
            log_lines.append(
                f"[{snapshot.get('finished_at', '')}] ERROR {error.get('message', '')} {error.get('raw') or ''}".strip()
            )
        else:
            log_lines.append(f"[{snapshot.get('finished_at', '')}] INFO Run {status}.")
        (run_dir / "log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        artifacts: list[dict[str, Any]] = [
            dict(item) for item in snapshot.get("artifacts", [])
        ]
        artifacts = [
            item
            for item in artifacts
            if item.get("key")
            not in {
                "best_cif",
                "settings",
                "request",
                "log",
                "manifest",
                "archive",
                "convergence_csv",
            }
        ]
        best_index = snapshot.get("best_iteration_index")
        best_cif_source: Path | None = None
        for item in artifacts:
            if item.get("kind") == "cif" and item.get("iteration_index") == best_index:
                source = outputs_dir / "cifs" / str(item["filename"])
                if source.is_file():
                    best_cif_source = source
                    item["is_best"] = True
                else:
                    item["is_best"] = False
            elif item.get("kind") == "cif":
                item["is_best"] = False
        if best_cif_source is not None:
            best_name = f"{slug}_best.cif"
            best_target = outputs_dir / best_name
            shutil.copyfile(best_cif_source, best_target)
            artifacts.append(
                ArtifactDescriptor(
                    key="best_cif",
                    label="Best CIF",
                    filename=best_name,
                    kind="cif",
                    size=best_target.stat().st_size,
                    iteration_index=int(best_index) if best_index is not None else None,
                    is_best=True,
                ).model_dump(mode="json")
            )
        # Convergence CSV for export and table fallback.
        convergence_csv = outputs_dir / "series" / "convergence.csv"
        convergence_csv.write_text(
            _convergence_csv_text(list(snapshot.get("series", []))),
            encoding="utf-8",
        )
        artifacts.append(
            ArtifactDescriptor(
                key="convergence_csv",
                label="Convergence series (CSV)",
                filename="convergence.csv",
                kind="csv",
                size=convergence_csv.stat().st_size,
            ).model_dump(mode="json")
        )
        for key, label, filename, kind in (
            ("settings", "Settings snapshot (JSON)", "settings.json", "json"),
            ("request", "Request snapshot (JSON)", "request.json", "json"),
            ("log", "Run log", "log.txt", "log"),
        ):
            path = run_dir / filename
            if path.is_file():
                artifacts.append(
                    ArtifactDescriptor(
                        key=key,
                        label=label,
                        filename=filename,
                        kind=kind,
                        size=path.stat().st_size,
                    ).model_dump(mode="json")
                )
        snapshot["artifacts"] = artifacts
        manifest = {
            "schema_version": 1,
            "run_id": record.run_id,
            "workspace_id": record.workspace_id,
            "name": snapshot.get("name"),
            "slug": slug,
            "program": snapshot.get("program"),
            "status": status,
            "error": snapshot.get("error"),
            "timeline": {
                "created_at": snapshot.get("created_at"),
                "started_at": snapshot.get("started_at"),
                "finished_at": snapshot.get("finished_at"),
            },
            "input_files": snapshot.get("provenance", {}).get("input_files", []),
            "request": snapshot.get("provenance", {}).get("request", {}),
            "settings": snapshot.get("provenance", {}).get("settings", {}),
            "launch": snapshot.get("provenance", {}).get("launch", {}),
            "metadata": snapshot.get("metadata", {}),
            "settings_summary": snapshot.get("settings_summary", {}),
            "warnings": snapshot.get("warnings", []),
            "h_torsion_override": snapshot.get("provenance", {}).get(
                "h_torsion_override", False
            ),
            "selected_lr": snapshot.get("selected_lr"),
            "summary": {
                "best_chisqd": snapshot.get("best_chisqd"),
                "best_chisqd_with_h": snapshot.get("best_chisqd_with_h"),
                "profile_chisqd": snapshot.get("profile_chisqd"),
                "profile_ratio": snapshot.get("profile_ratio"),
                "best_iteration_index": snapshot.get("best_iteration_index"),
                "completed_iterations": len(snapshot.get("series", [])),
                "elapsed_seconds": snapshot.get("elapsed_seconds"),
                "resolved_backend": snapshot.get("resolved_backend"),
                "device": snapshot.get("device"),
                "seed": snapshot.get("seed"),
            },
            "artifacts": snapshot.get("artifacts", []),
            "series_files": sorted(
                path.name
                for path in (outputs_dir / "series").glob("*.json")
                if not path.name.startswith("swarm_full_")
            ),
            "versions": {
                "gallop": gallop.__version__,
                "torch": snapshot.get("metadata", {}).get("torch_version"),
                "triton": snapshot.get("metadata", {}).get("triton_version"),
                "cuda_arch": snapshot.get("metadata", {}).get("cuda_arch"),
            },
        }
        manifest_path = run_dir / "manifest.json"
        _write_json_atomic(manifest_path, manifest)
        manifest_descriptor = ArtifactDescriptor(
            key="manifest",
            label="Provenance manifest (JSON)",
            filename="manifest.json",
            kind="json",
            size=manifest_path.stat().st_size,
        ).model_dump(mode="json")
        snapshot["artifacts"].append(manifest_descriptor)
        archive_name = f"{slug}_results_{record.run_id}.zip"
        archive_path = outputs_dir / archive_name
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for item in snapshot["artifacts"]:
                if item["kind"] == "cif" and item["key"] != "best_cif":
                    path = outputs_dir / "cifs" / str(item["filename"])
                    if path.is_file():
                        archive.write(path, f"cifs/{item['filename']}")
                elif item["key"] == "best_cif":
                    path = outputs_dir / str(item["filename"])
                    if path.is_file():
                        archive.write(path, str(item["filename"]))
                elif item["key"] in {"settings", "request", "log"}:
                    path = run_dir / str(item["filename"])
                    if path.is_file():
                        archive.write(path, str(item["filename"]))
            archive.write(manifest_path, "manifest.json")
            for series_path in sorted((outputs_dir / "series").glob("*.json")):
                if series_path.name.startswith("swarm_full_"):
                    continue
                archive.write(series_path, f"series/{series_path.name}")
            if convergence_csv.is_file():
                archive.write(convergence_csv, f"series/{convergence_csv.name}")
            worker_output = run_dir / "worker_output.log"
            if worker_output.is_file() and worker_output.stat().st_size > 0:
                archive.write(worker_output, "worker_output.log")
        snapshot["artifacts"].append(
            ArtifactDescriptor(
                key="archive",
                label="Results archive (ZIP)",
                filename=archive_name,
                kind="zip",
                size=archive_path.stat().st_size,
            ).model_dump(mode="json")
        )
        manifest["manifest"] = "manifest.json"
        _write_json_atomic(manifest_path, manifest)

    # ------------------------------------------------------------------
    # Cancellation, deletion, duplication
    # ------------------------------------------------------------------
    def cancel_run(self, run_id: str) -> RunSnapshot:
        """Cancel a queued or active run; idempotent once terminal."""
        with self._lock:
            record = self._records.get(run_id)
            if record is not None:
                if record.terminal_received:
                    return RunSnapshot.model_validate(self._snapshot_copy(record))
                status = record.snapshot.get("status")
                if status == "queued":
                    if run_id in self._queue:
                        self._queue.remove(run_id)
                    self._apply_event_locked(
                        record,
                        "run.cancelled",
                        {
                            "message": "Cancelled while queued.",
                            "completed_iterations": 0,
                            "warnings": record.snapshot.get("warnings", []),
                        },
                        utc_now(),
                    )
                    self._records.pop(run_id, None)
                    for index, queued_id in enumerate(self._queue):
                        queued = self._records.get(queued_id)
                        if queued is not None:
                            queued.snapshot["queue_position"] = index + 1
                            self._apply_event_locked(
                                queued, "run.queued", {"position": index + 1}, utc_now()
                            )
                    self._condition.notify_all()
                    return RunSnapshot.model_validate(self._snapshot_copy(record))
                if not record.cancel_requested:
                    record.cancel_requested = True
                    record.cancel_requested_at = time.time()
                    record.snapshot["cancel_requested"] = True
                    if record.cancel_event is not None:
                        record.cancel_event.set()
                    self._apply_event_locked(
                        record,
                        "log",
                        {
                            "level": "warning",
                            "message": "Cancellation requested; waiting for the iteration boundary (up to 5s grace).",
                        },
                        utc_now(),
                    )
                return RunSnapshot.model_validate(self._snapshot_copy(record))
        workspace_id, run_dir = self.store.find_run_dir(run_id)
        raw = _read_json(run_dir / "snapshot.json")
        if raw is None:
            raise FileNotFoundError(f"Run {run_id!r} not found")
        snapshot = RunSnapshot.model_validate(raw)
        if snapshot.status in TERMINAL_STATUSES:
            return snapshot
        raise ConflictError("Run is not active in this server process")

    def shutdown(self) -> None:
        """Stop active workers cleanly when the server is shutting down."""
        with self._lock:
            self._shutting_down = True
            for record in list(self._records.values()):
                process = record.process
                if process is not None and process.is_alive():
                    try:
                        if record.cancel_event is not None:
                            record.cancel_event.set()
                        process.terminate()
                        process.join(timeout=1.0)
                    except Exception:
                        pass
                if not record.terminal_received:
                    now = utc_now()
                    record.snapshot["status"] = "interrupted"
                    record.snapshot["phase"] = "interrupted"
                    record.snapshot["finished_at"] = now
                    record.snapshot["error"] = {
                        "code": "server_shutdown",
                        "message": "Server shut down while this run was active; completed iterations are preserved.",
                        "phase": record.snapshot.get("phase") or "running",
                        "recovery": ["Duplicate the run to try again."],
                        "raw": None,
                    }
                    self._persist_snapshot(record)
            self._records.clear()
            self._queue.clear()
            self.active_run_id = None

    def delete_run(self, run_id: str) -> None:
        """Delete a finished run folder after explicit user confirmation."""
        deadline = time.time() + 3.0
        while True:
            with self._lock:
                record = self._records.get(run_id)
                if record is None:
                    break
                if not record.terminal_received:
                    raise RuntimeError("Cancel the run before deleting it")
            if time.time() > deadline:
                raise RuntimeError(
                    "The run is still finalising; try deleting again in a moment"
                )
            time.sleep(0.05)
        _workspace_id, run_dir = self.store.find_run_dir(run_id)
        snapshot = get_snapshot_from_disk(run_dir)
        if snapshot.get("status") not in TERMINAL_STATUSES:
            raise RuntimeError("Only finished runs can be deleted")
        shutil.rmtree(run_dir)

    def duplicate_to_draft(self, run_id: str) -> tuple[str, DraftEnvelope]:
        """Copy a run snapshot back into a new draft in its workspace for editing."""
        workspace_id, run_dir = self.store.find_run_dir(run_id)
        snapshot = get_snapshot_from_disk(run_dir)
        request = _read_json(run_dir / "request.json") or {}
        settings_dump = _read_json(run_dir / "settings.json") or request.get("settings")
        if not isinstance(settings_dump, dict):
            raise ValueError("Run snapshot has no settings document")
        migrate_legacy_dw_settings(settings_dump)
        settings = RunSettings.model_validate(settings_dump)
        provenance = snapshot.get("provenance") or {}
        launch_data = provenance.get("launch") or {}
        launch_options = LaunchOptions.model_validate(launch_data.get("options") or {})
        program = cast(Program, snapshot.get("program") or "DASH")
        files: list[FileRef] = []
        for entry in provenance.get("input_files") or []:
            snapshot_name = str(entry.get("snapshot_name", ""))
            source_path = run_dir / "inputs" / snapshot_name
            if not source_path.is_file():
                continue
            role = cast(FileRole, str(entry.get("role", "primary")))
            stored = self.store.add_file(
                workspace_id,
                str(entry.get("original_name", snapshot_name)),
                source_path.read_bytes(),
                program,
                role_hint=role,
                source="upload",
            )
            files.append(stored)
        draft = Draft(
            source="upload",
            example_id=None,
            program=program,
            files=files,
            settings=settings.model_dump(mode="json"),
            launch=launch_options,
            h_torsion_choice=launch_data.get("h_torsion_choice"),
            acknowledgements=list(launch_data.get("acknowledgements") or []),
            preset_id=None,
        )
        envelope = self.store.write_draft(workspace_id, draft)
        return workspace_id, envelope

    def rerun_from_snapshot(self, run_id: str) -> RunLaunchResponse:
        """Start a new run using the exact stored request, settings and inputs."""
        workspace_id, old_run_dir = self.store.find_run_dir(run_id)
        snapshot = get_snapshot_from_disk(old_run_dir)
        request = _read_json(old_run_dir / "request.json") or {}
        settings_dump = _read_json(old_run_dir / "settings.json") or request.get(
            "settings"
        )
        if not isinstance(settings_dump, dict):
            raise ValueError("Run snapshot has no settings document")
        migrate_legacy_dw_settings(settings_dump)
        settings = RunSettings.model_validate(settings_dump)
        provenance = snapshot.get("provenance") or {}
        launch_data = provenance.get("launch") or {}
        options = launch_data.get("options") or {}
        program = cast(Program, snapshot.get("program") or "DASH")
        inputs = provenance.get("input_files") or []
        source_by_role: dict[str, list[ResolvedFile]] = {}
        for entry in inputs:
            role = cast(FileRole, str(entry.get("role", "primary")))
            path = old_run_dir / "inputs" / str(entry.get("snapshot_name", ""))
            if not path.is_file():
                continue
            ref = FileRef(
                file_id=str(entry.get("file_id") or "snapshot"),
                original_name=str(entry.get("original_name", path.name)),
                role=role,
                size=int(entry.get("size", path.stat().st_size)),
                sha256=str(entry.get("sha256", "")),
                kind=str(entry.get("kind") or "snapshot"),
                source="upload",
            )
            source_by_role.setdefault(role, []).append(
                ResolvedFile(ref=ref, path=path, role=role)
            )
        primary_items = (
            source_by_role.get("cell" if program == "SHELX" else "primary") or []
        )
        if not primary_items:
            raise ValueError("Stored run snapshot is missing its primary input")
        hkl_items = source_by_role.get("hkl") or []
        cell_items = source_by_role.get("cell") or []
        mdb_items = source_by_role.get("mdb") or []
        plan = RunPlan(
            validation=ValidationResult(ready=True),
            effective_settings=settings,
            display_name=str(
                snapshot.get("name") or snapshot.get("slug") or "Structure"
            ),
            slug=str(snapshot.get("slug") or "structure"),
            program=program,
            source=str(request.get("source") or "DASH"),
            primary=primary_items[0],
            zmatrices=source_by_role.get("zmatrix", []),
            supporting=source_by_role.get("supporting", []),
            hkl=hkl_items[0] if hkl_items else None,
            cell=cell_items[0] if program == "SHELX" and cell_items else None,
            mdb=mdb_items[0] if mdb_items else None,
            profile=bool(request.get("profile", False)) and program == "DASH",
            step=int(request.get("step", 1) or 1),
            save_trajectories=bool(request.get("save_trajectories", False)),
            memory_opt=bool(
                options.get("memory_opt") or launch_data.get("memory_opt") or False
            ),
            h_torsion_override=bool(provenance.get("h_torsion_override", False)),
        )
        draft = Draft(
            source="upload",
            program=program,
            files=[],
            settings=settings.model_dump(mode="json"),
            launch=LaunchOptions(
                structure_name=str(options.get("structure_name", "") or ""),
                profile=bool(options.get("profile", False)),
                step=int(options.get("step", 1) or 1),
                save_trajectories=bool(options.get("save_trajectories", False)),
                memory_opt=bool(options.get("memory_opt", False)),
            ),
            acknowledgements=list(launch_data.get("acknowledgements") or []),
            h_torsion_choice=launch_data.get("h_torsion_choice"),
        )
        return self.create_run(workspace_id, draft, plan)

    # ------------------------------------------------------------------
    # Artifacts, series, structure, comparison
    # ------------------------------------------------------------------
    def get_artifact_path(
        self, run_id: str, key: str
    ) -> tuple[Path, ArtifactDescriptor]:
        """Resolve an artifact key from the snapshot allowlist to a file inside the run."""
        _workspace_id, run_dir = self.store.find_run_dir(run_id)
        snapshot = get_snapshot_from_disk(run_dir)
        artifacts = snapshot.get("artifacts") or []
        descriptor = next((item for item in artifacts if item.get("key") == key), None)
        if descriptor is None:
            raise FileNotFoundError(f"Unknown artifact {key!r}")
        filename = str(descriptor.get("filename", ""))
        if not filename or "/" in filename or "\\" in filename or ".." in filename:
            raise FileNotFoundError("Invalid artifact filename")
        run_root = run_dir.resolve()
        if key.startswith("cif-") and key != "best_cif":
            path = (run_root / "outputs" / "cifs" / filename).resolve()
        elif key == "best_cif":
            path = (run_root / "outputs" / filename).resolve()
        elif key == "archive":
            path = (run_root / "outputs" / filename).resolve()
        elif key == "convergence_csv":
            path = (run_root / "outputs" / "series" / filename).resolve()
        else:
            path = (run_root / filename).resolve()
        if not path.is_relative_to(run_root) or not path.is_file():
            raise FileNotFoundError(f"Artifact {key!r} is not available")
        return path, ArtifactDescriptor.model_validate(descriptor)

    def read_series(
        self, run_id: str, kind: str, index: int | None = None
    ) -> dict[str, Any]:
        """Return convergence, swarm or profile series data for a run."""
        _workspace_id, run_dir = self.store.find_run_dir(run_id)
        snapshot = get_snapshot_from_disk(run_dir)
        if kind == "convergence":
            return {"run_id": run_id, "series": snapshot.get("series", [])}
        if index is None or index < 0:
            raise ValueError("An iteration index is required for this series")
        if kind == "swarm_full":
            filename = f"swarm_full_{index}.json"
        else:
            filename = f"{'swarm' if kind == 'swarm' else 'profile'}_{index}.json"
        path = run_dir / "outputs" / "series" / filename
        if not path.is_file() and kind == "profile":
            fallback = run_dir / "outputs" / "series" / "profile_gpx.json"
            if fallback.is_file():
                path = fallback
            elif snapshot.get("program") == "GSAS-II":
                from .gpx_profile import build_gpx_profile_series

                inputs_dir = run_dir / "inputs"
                gpx_path = (
                    next(iter(sorted(inputs_dir.glob("*.gpx"))), None)
                    if inputs_dir.is_dir()
                    else None
                )
                if gpx_path is not None:
                    payload = build_gpx_profile_series(gpx_path)
                    if payload is not None:
                        fallback.parent.mkdir(parents=True, exist_ok=True)
                        fallback.write_text(json.dumps(payload), encoding="utf-8")
                        path = fallback
        if not path.is_file():
            raise FileNotFoundError(
                f"No {kind} series is available for iteration {index + 1}."
            )
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Series document {path.name} is not a JSON object")
        return raw

    def get_structure_cif(
        self, run_id: str, index: int | None, hide_hydrogens: bool
    ) -> dict[str, Any]:
        """Return CIF text for the best iteration or a selected iteration."""
        _workspace_id, run_dir = self.store.find_run_dir(run_id)
        snapshot = get_snapshot_from_disk(run_dir)
        artifacts = snapshot.get("artifacts") or []
        best_index = snapshot.get("best_iteration_index")
        target_index = best_index if index is None else index
        if target_index is None:
            raise FileNotFoundError("No completed iteration has a structure yet.")
        descriptor = None
        if target_index == best_index:
            descriptor = next(
                (item for item in artifacts if item.get("key") == "best_cif"), None
            )
        if descriptor is None:
            descriptor = next(
                (
                    item
                    for item in artifacts
                    if item.get("kind") == "cif"
                    and item.get("key") != "best_cif"
                    and item.get("iteration_index") == target_index
                ),
                None,
            )
        if descriptor is None:
            raise FileNotFoundError(
                f"No structure CIF is available for iteration {int(target_index) + 1}."
            )
        path, _descriptor = self.get_artifact_path(run_id, str(descriptor["key"]))
        cif_text = path.read_text(encoding="utf-8")
        if hide_hydrogens:
            try:
                cif_text = filter_cif_hydrogens(cif_text)
            except Exception:
                pass
        return {
            "run_id": run_id,
            "index": target_index,
            "best_iteration_index": best_index,
            "filename": descriptor.get("filename"),
            "is_best": bool(descriptor.get("is_best")) or target_index == best_index,
            "hide_hydrogens": hide_hydrogens,
            "cif": cif_text,
        }

    def read_log(self, run_id: str) -> str:
        """Return the text run log."""
        _workspace_id, run_dir = self.store.find_run_dir(run_id)
        path = run_dir / "log.txt"
        if not path.is_file():
            raise FileNotFoundError("Run log is not available yet")
        return path.read_text(encoding="utf-8")

    def compare_runs(self, payload: CompareRequest) -> CompareResponse:
        """Compare 2–4 run snapshots: metrics, settings diff and input compatibility."""
        snapshots = [self.get_snapshot(run_id) for run_id in payload.run_ids]
        metrics_rows: list[dict[str, Any]] = []
        settings_list: list[dict[str, Any]] = []
        input_signatures: list[tuple[Any, ...]] = []
        for snapshot in snapshots:
            workspace_id, run_dir = self.store.find_run_dir(snapshot.id)
            settings_dump = (
                _read_json(run_dir / "settings.json") or snapshot.provenance.settings
            )
            settings_list.append(settings_dump)
            metrics_rows.append(
                {
                    "run_id": snapshot.id,
                    "name": snapshot.name,
                    "status": snapshot.status,
                    "best_chisqd": snapshot.best_chisqd,
                    "best_chisqd_with_h": snapshot.best_chisqd_with_h,
                    "profile_chisqd": snapshot.profile_chisqd,
                    "profile_ratio": snapshot.profile_ratio,
                    "elapsed_seconds": snapshot.elapsed_seconds,
                    "iterations_completed": len(snapshot.series),
                    "total_particles": snapshot.settings_summary.get("total_particles"),
                    "resolved_backend": snapshot.resolved_backend,
                    "device": snapshot.device,
                    "seed": snapshot.seed,
                    "program": snapshot.program,
                    "selected_lr": snapshot.selected_lr,
                    "created_at": snapshot.created_at,
                }
            )
            input_signatures.append(
                (
                    snapshot.program,
                    tuple(sorted(snapshot.input_hashes.items())),
                )
            )
        compatible = all(
            signature == input_signatures[0] for signature in input_signatures[1:]
        )
        notice = None
        if not compatible:
            notice = (
                "These runs used different inputs or data programs. Settings and performance "
                "comparison is available, but profile overlays and structure identity comparisons are disabled."
            )
        diff_rows = settings_diff(settings_list)
        return CompareResponse(
            runs=snapshots,
            metrics=metrics_rows,
            settings_diff=diff_rows,
            compatible_inputs=compatible,
            notice=notice,
        )


def get_snapshot_from_disk(run_dir: Path) -> dict[str, Any]:
    """Read a snapshot JSON from a run directory."""
    raw = _read_json(run_dir / "snapshot.json")
    if raw is None:
        raise FileNotFoundError(f"Run snapshot missing in {run_dir.name}")
    return raw

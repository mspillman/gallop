#!/usr/bin/env python3
"""End-to-end smoke test: live server, SSE stream, real tiny run, artifacts and static assets.

Usage (from repository root):

    python tests/tools/ui_smoke.py
"""

from __future__ import annotations

# ruff: noqa: T201 - CLI smoke script intentionally prints a concise report.
import argparse
import io
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TINY_SETTINGS = {
    "run": {"n_GALLOP_runs": 1, "n_GALLOP_iters": 2, "device": "cpu", "seed": 123},
    "optimiser": {
        "find_lr": False,
        "n_LO_iters": 2,
        "n_cooldown": 1,
        "learning_rate_schedule": "constant",
        "lr": 0.01,
    },
    "pso": {"n_swarms": 1, "swarm_size": 50},
    "backend": {"backend": "reference", "allow_compile": False},
}


def free_port() -> int:
    """Return an available loopback TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def request_json(
    base: str, method: str, path: str, body: dict | None = None, timeout: float = 30.0
) -> tuple[int, dict]:
    """Send a JSON request and decode the JSON response."""
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        base + path, data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(payload)
        except ValueError:
            return exc.code, {"message": payload}


def fetch(base: str, path: str, timeout: float = 30.0) -> tuple[int, bytes, dict]:
    """Fetch raw bytes and response headers."""
    request = urllib.request.Request(base + path)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def wait_health(base: str, timeout: float = 30.0) -> None:
    """Wait for the server health endpoint."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            status, body = request_json(base, "GET", "/api/v1/health", timeout=2.0)
            if status == 200 and body.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError("Server did not become healthy in time")


def stream_events(base: str, run_id: str, timeout: float = 60.0) -> list[dict]:
    """Open the SSE stream and collect events until a terminal event arrives."""
    url = f"{base}/api/v1/runs/{urllib.parse.quote(run_id)}/events?after=0"
    events: list[dict] = []
    terminal = {"run.completed", "run.failed", "run.cancelled", "run.interrupted"}
    request = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").rstrip("\n")
            if not line.startswith("data: "):
                continue
            payload = json.loads(line[len("data: ") :])
            events.append(payload)
            if payload.get("type") in terminal:
                break
    return events


def main(argv: list[str] | None = None) -> int:
    """Run the full smoke flow and print a concise report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--keep-workspace", action="store_true")
    args = parser.parse_args(argv)
    port = args.port or free_port()
    base = f"http://127.0.0.1:{port}"
    temp_workspace = Path(tempfile.mkdtemp(prefix="gallop-ui-smoke-"))
    command = [
        sys.executable,
        "-m",
        "gallop.ui.server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-browser",
        "--workspace-root",
        str(temp_workspace),
    ]
    cwd_side_effect_paths = (
        REPO_ROOT / "GALLOP_results",
        REPO_ROOT / "Famotidine_GALLOP_Settings.json",
    )
    cwd_before = {
        path: (
            sorted(str(item.relative_to(path)) for item in path.rglob("*"))
            if path.is_dir()
            else path.exists()
        )
        for path in cwd_side_effect_paths
    }
    process = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    started = time.time()
    try:
        wait_health(base)
        print(f"[ok] server healthy in {time.time() - started:.2f}s on {base}")

        # Static frontend + vendored viewer are served offline from the same origin.
        index_status, index_body, _headers = fetch(base, "/")
        if index_status != 200 or b'<div id="root">' not in index_body:
            raise AssertionError("Built browser UI index was not served at /")
        vendor_status, vendor_body, _headers = fetch(base, "/vendor/3Dmol-min.js")
        if vendor_status != 200 or len(vendor_body) < 100_000:
            raise AssertionError("Vendored 3Dmol.js asset was not served")
        print(
            f"[ok] frontend dist served ({len(index_body)} B index, {len(vendor_body)} B 3Dmol asset)"
        )

        status, system = request_json(base, "GET", "/api/v1/system")
        assert status == 200
        assert system["ui_limits"]["local_progress_streaming"] is True
        assert system["ui_limits"]["lr_sweep_curve"] is True
        print(
            f"[ok] system: CUDA={system['cuda_available']} default backend={system['default_backend']['resolved']} "
            f"device={system['default_backend']['device']}"
        )

        status, envelope = request_json(
            base, "POST", "/api/v1/workspaces/default/examples/famotidine-form-b"
        )
        assert status == 200, envelope
        draft = envelope["draft"]
        for section, values in TINY_SETTINGS.items():
            for key, value in values.items():
                draft["settings"][section][key] = value
        status, saved = request_json(
            base,
            "PUT",
            "/api/v1/workspaces/default/draft",
            {"draft": draft, "expected_version": envelope["version"]},
        )
        assert status == 200, saved
        status, validation = request_json(
            base, "POST", "/api/v1/workspaces/default/validate"
        )
        assert status == 200 and validation["ready"] is True, validation
        structure = validation["structure"]
        print(
            f"[ok] validation: {structure['space_group_symbol']} · {structure['reflections_selected']} reflections · "
            f"{structure['total_dof']} DoF · profile={structure['profile_available']}"
        )

        status, launch = request_json(
            base,
            "POST",
            "/api/v1/workspaces/default/runs",
            {"queue": False, "draft": saved["draft"]},
        )
        assert status == 201, launch
        run_id = launch["run_id"]
        print(f"[ok] launched run {run_id}")

        events = stream_events(base, run_id)
        event_types = [event["type"] for event in events]
        assert "iteration.completed" in event_types, event_types
        assert event_types[-1] == "run.completed", event_types[-1]
        print(
            f"[ok] SSE stream: {len(events)} events, {event_types.count('iteration.completed')} iterations, "
            f"terminal={event_types[-1]}"
        )

        deadline = time.time() + 30
        snapshot: dict = {}
        while time.time() < deadline:
            status, snapshot = request_json(base, "GET", f"/api/v1/runs/{run_id}")
            assert status == 200
            if snapshot["status"] in {
                "completed",
                "failed",
                "cancelled",
                "interrupted",
            }:
                break
            time.sleep(0.2)
        assert snapshot["status"] == "completed", snapshot.get("error")
        assert snapshot["best_chisqd"] is not None and snapshot["best_chisqd"] < 1e6
        assert snapshot["local_progress"] is not None
        assert (
            snapshot["local_progress"]["local_total_iterations"]
            == TINY_SETTINGS["optimiser"]["n_LO_iters"]
        )
        print(
            f"[ok] completed: best χ²={snapshot['best_chisqd']:.3f} best_with_H={snapshot['best_chisqd_with_h']:.3f} "
            f"profile χ²={snapshot['profile_chisqd']:.2f} backend={snapshot['resolved_backend']} device={snapshot['device']}"
        )

        status, best_cif, headers = fetch(
            base, f"/api/v1/runs/{run_id}/artifacts/best_cif"
        )
        assert status == 200 and b"_cell_length_a" in best_cif
        assert "attachment" in headers.get("content-disposition", "")
        status, archive_bytes, _headers = fetch(
            base, f"/api/v1/runs/{run_id}/artifacts/archive"
        )
        assert status == 200
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            names = sorted(archive.namelist())
        assert any(name.endswith("_best.cif") for name in names)
        assert (
            "manifest.json" in names and "settings.json" in names and "log.txt" in names
        )
        print(
            f"[ok] downloads: best CIF {len(best_cif)} B, archive {len(archive_bytes)} B ({len(names)} entries)"
        )

        status, swarm = request_json(
            base, "GET", f"/api/v1/runs/{run_id}/series/swarm?index=0"
        )
        assert status == 200 and len(swarm["points"]) == 50
        status, profile = request_json(
            base, "GET", f"/api/v1/runs/{run_id}/series/profile?index=0"
        )
        assert status == 200 and len(profile["x"]) == len(profile["observed"])
        status, cif = request_json(
            base, "GET", f"/api/v1/runs/{run_id}/structure?index=1&hide_h=true"
        )
        assert status == 200 and "_atom_site" in cif["cif"]
        print(
            f"[ok] series/structure: swarm points={len(swarm['points'])}, profile points={len(profile['x'])}, "
            f"CIF={cif['filename']}"
        )

        # No new or changed CWD side effects in the repository root.
        for path in cwd_side_effect_paths:
            after = (
                sorted(str(item.relative_to(path)) for item in path.rglob("*"))
                if path.is_dir()
                else path.exists()
            )
            assert after == cwd_before[path], f"Unexpected CWD side effect: {path}"
        assert (
            temp_workspace
            / "workspaces"
            / "default"
            / "runs"
            / run_id
            / "manifest.json"
        ).is_file()
        print("[ok] workspace-only writes verified (no CWD side effects)")
        print(f"[ok] workspace root: {temp_workspace}")
        print("SMOKE PASSED")
        return 0
    finally:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        if not args.keep_workspace:
            import shutil

            shutil.rmtree(temp_workspace, ignore_errors=True)
        else:
            print(f"[kept] workspace: {temp_workspace}")
        # Surface server log on failure for debugging.
        if process.stdout is not None:
            try:
                output = process.stdout.read()
            except Exception:
                output = ""
            if output and "SMOKE PASSED" not in output and "--verbose" in sys.argv:
                print(output[-4000:])


if __name__ == "__main__":
    raise SystemExit(main())

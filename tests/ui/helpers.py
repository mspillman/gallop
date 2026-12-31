"""Shared helpers for browser UI API tests."""

from __future__ import annotations

import copy
import time
from typing import Any

from fastapi.testclient import TestClient


def load_example(
    client: TestClient, example_id: str = "famotidine-form-b"
) -> dict[str, Any]:
    """Load a packaged example into the default workspace and return the draft envelope."""
    response = client.post(f"/api/v1/workspaces/default/examples/{example_id}")
    assert response.status_code == 200, response.text
    return response.json()


def make_tiny_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of settings configured for a fast, deterministic CPU reference run."""
    tiny = copy.deepcopy(settings)
    tiny["run"].update(
        {"n_GALLOP_runs": 1, "n_GALLOP_iters": 2, "device": "cpu", "seed": 123}
    )
    tiny["optimiser"].update(
        {
            "find_lr": False,
            "n_LO_iters": 2,
            "n_cooldown": 1,
            "learning_rate_schedule": "constant",
            "lr": 0.01,
        }
    )
    tiny["pso"].update(
        {"n_swarms": 1, "swarm_size": 50, "particle_count_mode": "manual"}
    )
    tiny["backend"].update({"backend": "reference", "allow_compile": False})
    return tiny


def apply_tiny_draft(client: TestClient, iterations: int = 2) -> dict[str, Any]:
    """Persist a tiny CPU draft for the loaded Famotidine example and return the draft."""
    envelope = client.get("/api/v1/workspaces/default/draft").json()
    draft = envelope["draft"]
    draft["settings"] = make_tiny_settings(draft["settings"])
    draft["settings"]["run"]["n_GALLOP_iters"] = iterations
    response = client.put(
        "/api/v1/workspaces/default/draft",
        json={"draft": draft, "expected_version": envelope["version"]},
    )
    assert response.status_code == 200, response.text
    return response.json()["draft"]


def poll_run(client: TestClient, run_id: str, timeout: float = 60.0) -> dict[str, Any]:
    """Poll a run snapshot until it reaches a terminal status."""
    terminal = {"completed", "failed", "cancelled", "interrupted"}
    deadline = time.time() + timeout
    snapshot: dict[str, Any] = {}
    while time.time() < deadline:
        response = client.get(f"/api/v1/runs/{run_id}")
        assert response.status_code == 200, response.text
        snapshot = response.json()
        if snapshot["status"] in terminal:
            return snapshot
        time.sleep(0.2)
    raise AssertionError(
        f"Run {run_id} did not finish within {timeout}s: {snapshot.get('status')}"
    )

"""Regression tests for persisted workspace draft settings migrations."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from gallop.ui import workspace


def test_read_draft_migrates_legacy_dw_boost_settings(tmp_path: Path) -> None:
    """Old additive boost draft fields convert to positional-error sigma fields in memory."""
    store = workspace.WorkspaceStore(tmp_path)
    envelope = store.read_draft(workspace.DEFAULT_WORKSPACE_ID)
    draft = envelope.draft
    calculation = dict(draft.settings["calculation"])
    calculation.pop("dw_annealing_start_sigma", None)
    calculation.pop("dw_annealing_end_sigma", None)
    calculation["dw_annealing_start_boost"] = 20.0
    calculation["dw_annealing_end_boost"] = 0.0
    draft.settings = {**draft.settings, "calculation": calculation}
    draft_path = tmp_path / "workspaces" / workspace.DEFAULT_WORKSPACE_ID / "draft.json"
    draft_path.write_text(
        json.dumps(
            {
                "draft": draft.model_dump(mode="json"),
                "version": 3,
                "updated_at": "2026-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    restored = store.read_draft(workspace.DEFAULT_WORKSPACE_ID)
    restored_calc = restored.draft.settings["calculation"]
    assert "dw_annealing_start_boost" not in restored_calc
    assert "dw_annealing_end_boost" not in restored_calc
    assert restored_calc["dw_annealing_start_sigma"] == pytest.approx(
        math.sqrt(20.0 / (8.0 * math.pi**2))
    )
    assert restored_calc["dw_annealing_end_sigma"] == pytest.approx(0.0)
    assert restored.version == 3


def test_run_snapshot_settings_migrates_legacy_dw_boost_fields() -> None:
    """Run snapshot settings migrate in place and keep newer sigma values authoritative."""
    settings = {
        "calculation": {
            "dw_annealing_start_boost": 20.0,
            "dw_annealing_end_boost": 5.0,
            "dw_annealing_end_sigma": 0.25,
        }
    }
    workspace.migrate_legacy_dw_settings(settings)
    calculation = settings["calculation"]
    assert "dw_annealing_start_boost" not in calculation
    assert "dw_annealing_end_boost" not in calculation
    assert calculation["dw_annealing_start_sigma"] == pytest.approx(
        math.sqrt(20.0 / (8.0 * math.pi**2))
    )
    assert calculation["dw_annealing_end_sigma"] == pytest.approx(0.25)

"""Trajectory animation HTML writer tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("py3Dmol")

import py3Dmol  # noqa: E402

from gallop.report import save_animation_from_trajectory  # noqa: E402
from gallop.result import RunResult  # noqa: E402

pytestmark = pytest.mark.ui


def _trajectory_result() -> RunResult:
    """Build a minimal run result for animation filename tests."""
    return RunResult(
        external=np.zeros((1, 3), dtype=np.float32),
        internal=np.zeros((1, 1), dtype=np.float32),
        chisqd=np.array([1.0], dtype=np.float32),
        iteration=2,
    )


def _trajectory_cifs() -> list[str]:
    """Return two minimal CIF frame strings for animation rendering."""
    return [
        "data_frame_a\n_cell_length_a 5.000\n",
        "data_frame_b\n_cell_length_a 5.000\n",
    ]


def test_save_animation_writes_expected_html_for_each_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full-cell, asymmetric-unit and combined modes write suffixed HTML files with JS."""
    monkeypatch.chdir(tmp_path)
    result = _trajectory_result()
    cifs = _trajectory_cifs()
    modes = [
        ({"just_full_cell": True}, "traj_iter_3_cell_anim.html"),
        ({"just_asymmetric_unit": True}, "traj_iter_3_asym_anim.html"),
        ({}, "traj_iter_3_both_anim.html"),
    ]
    for kwargs, expected_name in modes:
        returned = save_animation_from_trajectory(
            result,
            None,
            cifs=cifs,
            filename_root="traj",
            **kwargs,
        )
        assert returned is None
        output = tmp_path / expected_name
        assert output.exists()
        text = output.read_text(encoding="utf-8")
        assert text.strip()
        assert "<script" in text
        assert "3Dmol" in text
        assert "animate" in text
        assert "data_frame_a" in text
        assert "data_frame_b" in text
        assert ".render();" in text
        assert ".js();" not in text
        assert "UNIQUEID" not in text


def test_save_animation_returns_py3dmol_view_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requesting the view returns a py3Dmol view while still writing the HTML file."""
    monkeypatch.chdir(tmp_path)
    result = _trajectory_result()
    view = save_animation_from_trajectory(
        result,
        None,
        cifs=_trajectory_cifs(),
        filename_root="plot",
        just_full_cell=True,
        return_view=True,
    )
    assert isinstance(view, py3Dmol.view)
    assert (tmp_path / "plot_iter_3_cell_anim.html").exists()


def test_save_animation_builds_frames_when_cifs_not_supplied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without explicit CIF frames the writer builds them from the crystal and result."""
    import gallop.report.viz as viz

    monkeypatch.chdir(tmp_path)
    result = _trajectory_result()
    calls: list[tuple[object, object]] = []
    frames = _trajectory_cifs()

    def fake_trajectory_cif_frames(crystal: object, run_result: object) -> list[str]:
        """Return fixture CIF frames and record the writer call arguments."""
        calls.append((crystal, run_result))
        return frames

    monkeypatch.setattr(viz, "trajectory_cif_frames", fake_trajectory_cif_frames)
    crystal = object()
    save_animation_from_trajectory(
        result, crystal, just_asymmetric_unit=True, filename_root="built"
    )
    assert calls == [(crystal, result)]
    text = (tmp_path / "built_iter_3_asym_anim.html").read_text(encoding="utf-8")
    assert "data_frame_a" in text
    assert "data_frame_b" in text


def test_save_animation_accepts_path_root_and_defaults_none_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path and None filename roots write suffixed HTML files in the expected locations."""
    monkeypatch.chdir(tmp_path)
    result = _trajectory_result()
    cifs = _trajectory_cifs()
    root = tmp_path / "nested" / "traj"
    root.parent.mkdir()
    save_animation_from_trajectory(
        result, None, cifs=cifs, filename_root=root, just_full_cell=True
    )
    assert (root.parent / "traj_iter_3_cell_anim.html").exists()
    save_animation_from_trajectory(
        result, None, cifs=cifs, filename_root=None, just_asymmetric_unit=True
    )
    assert (tmp_path / "animation_iter_3_asym_anim.html").exists()


def test_save_animation_requires_crystal_without_supplied_cifs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitting both CIF frames and the crystal raises a clear ValueError."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="crystal is required"):
        save_animation_from_trajectory(_trajectory_result(), None)

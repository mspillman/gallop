"""Result and trajectory CIF writer tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gallop.api.results import RunResult
from gallop.core.crystal import Crystal
from gallop.io.cif import read_cif_data
from gallop.io.results import trajectory_cif_frames, write_best_result_cif
from gallop.io.zmatrix import add_zmatrix


def _structure(data_dir: Path) -> Crystal:
    """Build a small Famotidine structure for result-writer tests."""
    structure = Crystal(name="Famotidine_results", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    return structure


def test_write_best_result_cif_returns_path_and_writes_parseable_cif(
    data_dir: Path, tmp_path: Path
) -> None:
    """The typed result writer returns its path and writes a gemmi-parseable CIF."""
    structure = _structure(data_dir)
    external = np.zeros(
        (2, structure.total_external_degrees_of_freedom), dtype=np.float32
    )
    external[:, structure.total_position_degrees_of_freedom :] = np.array(
        [1.0, 0.0, 0.0, 0.0]
    )
    result = RunResult(
        external=external,
        internal=np.zeros(
            (2, structure.total_internal_degrees_of_freedom), dtype=np.float32
        ),
        chisqd=np.array([4.0, 2.0], dtype=np.float32),
        iteration=0,
    )
    path = write_best_result_cif(
        structure, result, n_reflections=16, filename_root=str(tmp_path / "result")
    )
    assert path.exists()
    parsed = read_cif_data(str(path))
    assert parsed.space_group_number == structure.sg_number


def test_trajectory_cif_frames_returns_one_parseable_cif_per_frame(
    data_dir: Path, tmp_path: Path
) -> None:
    """Trajectory frames produce one rounded CIF document per saved iteration."""
    structure = _structure(data_dir)
    n_particles = 1
    external = np.zeros(
        (2, n_particles, structure.total_external_degrees_of_freedom), dtype=np.float32
    )
    external[:, :, structure.total_position_degrees_of_freedom :] = np.array(
        [1.0, 0.0, 0.0, 0.0]
    )
    internal = np.zeros(
        (2, n_particles, structure.total_internal_degrees_of_freedom), dtype=np.float32
    )
    chisqd = np.array([[4.0], [2.0]], dtype=np.float32)
    trajectory = [
        (external[0], internal[0], chisqd[0]),
        (external[1], internal[1], chisqd[1]),
    ]
    result = RunResult(
        external=external[-1, 0].reshape(1, -1),
        internal=internal[-1, 0].reshape(1, -1),
        chisqd=chisqd[-1].reshape(1),
        iteration=1,
        trajectories=trajectory,
    )
    frames = trajectory_cif_frames(
        structure,
        result,
        decimals=3,
        filename_root=str(tmp_path / "plot"),
    )
    assert len(frames) == 2
    for frame_index, text in enumerate(frames):
        path = tmp_path / f"frame_{frame_index}.cif"
        path.write_text(text)
        parsed = read_cif_data(str(path))
        assert parsed.space_group_number == structure.sg_number
        assert len(parsed.atom_sites) > 0


def test_trajectory_cif_frames_requires_saved_trajectories(data_dir: Path) -> None:
    """A result without trajectories raises ValueError from the trajectory writer."""
    structure = _structure(data_dir)
    result = RunResult(
        external=np.zeros(
            (1, structure.total_external_degrees_of_freedom), dtype=np.float32
        ),
        internal=np.zeros(
            (1, structure.total_internal_degrees_of_freedom), dtype=np.float32
        ),
        chisqd=np.array([1.0], dtype=np.float32),
        iteration=0,
    )
    with pytest.raises(ValueError, match="trajectories"):
        trajectory_cif_frames(structure, result)

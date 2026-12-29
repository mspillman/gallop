"""Result and trajectory CIF writer tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from gallop.api.results import RunResult
from gallop.core import geometry
from gallop.core.crystal import Crystal
from gallop.io.cif import read_cif_data
from gallop.io.models import CifData
from gallop.io.results import (
    trajectory_cif_frames,
    write_best_result_cif,
    write_swarm_best_cifs,
)
from gallop.io.zmatrix import add_zmatrix
from gallop.optim import Swarm


def read_cif_data_from_text(text: str) -> CifData:
    """Parse CIF text through gemmi into the validated IO model."""
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "frame.cif"
        path.write_text(text, encoding="utf-8")
        return read_cif_data(str(path))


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


def test_write_best_result_cif_passes_float64_geometry_dtype_for_float64_results(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Best-result coordinates use float64 geometry precision when results are float64."""
    structure = _structure(data_dir)
    external = np.zeros(
        (2, structure.total_external_degrees_of_freedom), dtype=np.float64
    )
    external[:, structure.total_position_degrees_of_freedom :] = np.array(
        [1.0, 0.0, 0.0, 0.0], dtype=np.float64
    )
    result = RunResult(
        external=external,
        internal=np.zeros(
            (2, structure.total_internal_degrees_of_freedom), dtype=np.float64
        ),
        chisqd=np.array([4.0, 2.0], dtype=np.float64),
        iteration=0,
    )
    real_coords = geometry.get_asymmetric_coords_from_numpy
    seen_dtypes: list[torch.dtype] = []

    def recording_coords(
        crystal: Any,
        external_coords: Any,
        internal_coords: Any,
        **kwargs: Any,
    ) -> np.ndarray:
        """Record the geometry dtype and delegate to the real NumPy wrapper."""
        seen_dtypes.append(kwargs["dtype"])
        return real_coords(crystal, external_coords, internal_coords, **kwargs)

    monkeypatch.setattr(
        "gallop.io.results.geometry.get_asymmetric_coords_from_numpy",
        recording_coords,
    )
    path = write_best_result_cif(
        structure, result, n_reflections=16, filename_root=str(tmp_path / "result64")
    )
    assert seen_dtypes == [torch.float64]
    assert path.exists()


def test_write_best_result_cif_handles_missing_crystal_source(
    data_dir: Path, tmp_path: Path
) -> None:
    """A crystal without a parsed data source still writes a result CIF."""
    structure = _structure(data_dir)
    structure.source = None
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
        profile_chisqd=1.5,
    )
    path = write_best_result_cif(
        structure, result, n_reflections=16, filename_root=str(tmp_path / "result")
    )
    assert path.exists()


def test_write_best_result_cif_selects_minimum_chisqd_state_for_metadata_and_po(
    data_dir: Path, tmp_path: Path
) -> None:
    """The CIF uses the minimum-chisqd row for comments, profile metadata and PO."""
    structure = _structure(data_dir)
    external = np.zeros(
        (2, structure.total_external_degrees_of_freedom), dtype=np.float32
    )
    external[0, structure.total_position_degrees_of_freedom :] = np.array(
        [1.0, 0.0, 0.0, 0.0]
    )
    external[1, structure.total_position_degrees_of_freedom :] = np.array(
        [0.5, 0.5, 0.0, 0.0]
    )
    external[1, 0] = 0.1
    internal = np.zeros(
        (2, structure.total_internal_degrees_of_freedom), dtype=np.float32
    )
    internal[1, 0] = 0.25
    result = RunResult(
        external=external,
        internal=internal,
        chisqd=np.array([4.0, 2.0], dtype=np.float32),
        iteration=0,
        profile_chisqd=1.23456,
        po_axis=(0, 0, 1),
        md_factor=np.array([[0.8], [0.4]], dtype=np.float32),
    )
    path = write_best_result_cif(
        structure, result, n_reflections=16, filename_root=str(tmp_path / "best_row")
    )
    assert path.name == "best_row_0001_2.000_chisqd_16_refs.cif"
    text = path.read_text(encoding="utf-8")
    expected_external = ",".join(list(external[1].astype(str)))
    expected_internal = ",".join(list(internal[1].astype(str)))
    assert f"# GALLOP External Coords = {expected_external}" in text
    assert f"# GALLOP Internal Coords = {expected_internal}" in text
    assert "# Profile chisqd = 1.235" in text
    assert "Magnitude = 0.4" in text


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


def test_trajectory_cif_frames_selects_best_final_particle(data_dir: Path) -> None:
    """Trajectory frames use the particle with the lowest final-frame chisqd."""
    structure = _structure(data_dir)
    external = np.zeros(
        (2, 2, structure.total_external_degrees_of_freedom), dtype=np.float32
    )
    external[:, :, structure.total_position_degrees_of_freedom :] = np.array(
        [1.0, 0.0, 0.0, 0.0]
    )
    external[0, 0, 0] = 0.1
    external[0, 1, 0] = 0.2
    external[1, 0, 0] = 0.3
    external[1, 1, 0] = 0.4
    internal = np.zeros(
        (2, 2, structure.total_internal_degrees_of_freedom), dtype=np.float32
    )
    internal[0, 0, 0] = 0.11
    internal[0, 1, 0] = 0.22
    internal[1, 0, 0] = 0.33
    internal[1, 1, 0] = 0.44
    chisqd = np.array([[1.0, 3.0], [2.0, 1.0]], dtype=np.float32)
    result = RunResult(
        external=external[-1, 1].reshape(1, -1),
        internal=internal[-1, 1].reshape(1, -1),
        chisqd=chisqd[-1, 1].reshape(1),
        iteration=1,
        trajectories=[
            (external[0], internal[0], chisqd[0]),
            (external[1], internal[1], chisqd[1]),
        ],
    )
    frames = trajectory_cif_frames(structure, result, filename_root="best_particle")
    assert len(frames) == 2
    for frame_index, frame in enumerate(frames):
        expected_external = ",".join(list(external[frame_index, 1].astype(str)))
        expected_internal = ",".join(list(internal[frame_index, 1].astype(str)))
        assert f"# GALLOP External Coords = {expected_external}" in frame
        assert f"# GALLOP Internal Coords = {expected_internal}" in frame


def _swarm_with_best_state(data_dir: Path) -> Swarm:
    """Build a Swarm with deterministic particle-best state for writer tests."""
    structure = _structure(data_dir)
    swarm = Swarm(structure, n_particles=4, n_swarms=2)
    external, internal = swarm.get_initial_positions()
    position = swarm.get_position_from_dof(
        np.asarray(external, float), np.asarray(internal, float)
    )
    swarm.position = position
    swarm.particle_best_position = position.copy()
    swarm.best_chisqd = np.array([4.0, 1.0, 3.0, 2.0])
    swarm.velocity = np.zeros_like(position)
    swarm.swarm_progress = [[1.0]]
    return swarm


def test_write_swarm_best_cifs_writes_one_cif_per_subswarm(
    data_dir: Path, tmp_path: Path
) -> None:
    """One CIF per subswarm is named for its subswarm and global-best chisqd."""
    swarm = _swarm_with_best_state(data_dir)
    paths = write_swarm_best_cifs(swarm, filename_root=str(tmp_path / "swarm"))
    assert len(paths) == 2
    assert all(path.exists() for path in paths)
    assert "_swarm_0_" in paths[0].name
    assert "_swarm_1_" in paths[1].name
    assert "0002_1.000_chisqd" in paths[0].name
    assert "0002_2.000_chisqd" in paths[1].name
    for path in paths:
        assert read_cif_data(str(path)).space_group_number == swarm.crystal.sg_number


def test_write_swarm_best_cifs_single_global_best_uses_run_and_reflections(
    data_dir: Path, tmp_path: Path
) -> None:
    """The single-best mode writes one CIF with explicit run and reflection count."""
    swarm = _swarm_with_best_state(data_dir)
    swarm.swarm_progress = [[1.0], [0.5]]
    paths = write_swarm_best_cifs(
        swarm,
        n_reflections=16,
        one_for_each_subswarm=False,
        filename_root=str(tmp_path / "best"),
        iteration=5,
    )
    assert len(paths) == 1
    assert paths[0].exists()
    assert "_swarm_0_" in paths[0].name
    assert "0006_1.000_chisqd_16_refs" in paths[0].name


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


def test_trajectory_frames_respect_ignore_h_atoms(data_dir: Path) -> None:
    """Trajectory frames filter hydrogen atoms when the crystal ignores them."""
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
    result = RunResult(
        external=external[-1, 0].reshape(1, -1),
        internal=internal[-1, 0].reshape(1, -1),
        chisqd=chisqd[-1].reshape(1),
        iteration=1,
        trajectories=[
            (external[0], internal[0], chisqd[0]),
            (external[1], internal[1], chisqd[1]),
        ],
    )
    ignore_h_frames = trajectory_cif_frames(structure, result, filename_root="ignore")
    h_ignored_site_types = [
        site.type_symbol
        for frame in ignore_h_frames
        for site in read_cif_data_from_text(frame).atom_sites
    ]
    assert "H" not in h_ignored_site_types
    structure.ignore_H_atoms = False
    keep_h_frames = trajectory_cif_frames(structure, result, filename_root="keep")
    h_kept_site_types = [
        site.type_symbol
        for frame in keep_h_frames
        for site in read_cif_data_from_text(frame).atom_sites
    ]
    assert len(h_kept_site_types) > len(h_ignored_site_types)

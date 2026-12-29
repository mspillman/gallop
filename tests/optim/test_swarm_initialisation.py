"""Unit tests for the swarm initial-sampling collaborator."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from gallop.optim.swarm.initialisation import (
    _mdb_bin_centres,
    haar_quaternions,
    read_mdb_distributions,
    sample_initial_positions,
)
from gallop.optim.swarm.representation import DofCounts


def test_haar_quaternions_unit_norm_and_seeded() -> None:
    """Haar draws are unit quaternions reproducible from a seeded generator."""
    first = haar_quaternions(np.random.default_rng(11), 16)
    second = haar_quaternions(np.random.default_rng(11), 16)
    other = haar_quaternions(np.random.default_rng(12), 16)
    assert first.shape == (16, 4)
    assert np.allclose(second, first)
    assert not np.allclose(other, first)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-12)


def test_latin_haar_sampling_shapes_bounds_and_seed_reproducibility() -> None:
    """Seeded LHC/Haar sampling is reproducible with physical bounds and widths."""
    counts = DofCounts(n_pos=2, n_rot=4, n_tors=3)
    np.random.seed(7)
    first = sample_initial_positions(
        counts, n_particles=6, n_swarms=2, method="latin", haar_init=True
    )
    np.random.seed(7)
    second = sample_initial_positions(
        counts, n_particles=6, n_swarms=2, method="latin", haar_init=True
    )
    assert first.external.shape == (6, 6)
    assert first.internal.shape == (6, 3)
    assert np.array_equal(first.external, second.external)
    assert np.array_equal(first.internal, second.internal)
    assert np.all(first.external[:, :2] >= 0.0)
    assert np.all(first.external[:, :2] < 1.0)
    assert np.all(first.internal >= -np.pi - 1e-12)
    assert np.all(first.internal <= np.pi + 1e-12)
    assert np.allclose(np.linalg.norm(first.external[:, 2:6], axis=1), 1.0, atol=1e-12)


def test_uniform_sampling_characterises_legacy_torsion_range() -> None:
    """Uniform torsions remain in [-1, 1], matching the characterised behaviour."""
    counts = DofCounts(n_pos=1, n_rot=0, n_tors=1)
    np.random.seed(9)
    samples = sample_initial_positions(
        counts, n_particles=4, n_swarms=2, method="uniform", haar_init=False
    )
    assert samples.external.shape == (4, 1)
    assert samples.internal.shape == (4, 1)
    assert np.all(samples.internal >= -1.0)
    assert np.all(samples.internal <= 1.0)


def test_sampling_rejects_unknown_method() -> None:
    """Invalid sampling methods raise ValueError."""
    with pytest.raises(ValueError, match="latin or uniform"):
        sample_initial_positions(
            DofCounts(1, 0, 0),
            n_particles=2,
            n_swarms=1,
            method="bad",
            haar_init=False,
        )


def test_read_mdb_distributions_parses_mdb_rows(tmp_path: Path) -> None:
    """DASH .dbf rows retain the final 18 MDB bin counts and expand valid LBUB rows."""
    mdb_file = tmp_path / "bias.dbf"
    mdb_values = ["99"] + [str(value) for value in range(1, 19)]
    mdb_file.write_text("X MDB " + " ".join(mdb_values) + "\n")
    distributions = read_mdb_distributions(mdb_file)
    assert distributions.shape == (1, 18)
    assert distributions[0].tolist() == list(range(1, 19))

    lbub_file = tmp_path / "lbub.dbf"
    lbub_file.write_text("X LBUB -180.00000 " + " ".join(["0"] * 17) + "\n")
    lbub = read_mdb_distributions(lbub_file)
    assert lbub.shape == (1, 18)
    assert np.all(lbub == 10)


def test_read_mdb_distributions_skips_malformed_and_empty_rows(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Short, blank and non-integer rows are skipped before returning a rectangular array."""
    mdb_file = tmp_path / "malformed.dbf"
    mdb_file.write_text(
        "\n"
        "X MDB 1 2 3\n"
        "X MDB " + " ".join(["4"] * 18) + "\n"
        "X LBUB\n"
        "X LBUB -170.00000 " + " ".join(["0"] * 17) + "\n"
        "X MDB " + " ".join(["5", "bad"] + ["6"] * 16) + "\n"
        "X LBUB -180.00000 " + " ".join(["0"] * 17) + "\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        distributions = read_mdb_distributions(mdb_file)
    assert distributions.shape == (2, 18)
    assert distributions[0].tolist() == [4] * 18
    assert distributions[1].tolist() == [10] * 18
    assert "Skipping short MDB row" in caplog.text
    assert "Skipping malformed LBUB row" in caplog.text
    assert "Skipping non-integer MDB row" in caplog.text


def test_read_mdb_distributions_returns_empty_rectangular_array(
    tmp_path: Path,
) -> None:
    """A file with no valid histogram rows returns an empty two-dimensional array."""
    empty_file = tmp_path / "empty.dbf"
    empty_file.write_text("\nnot-a-row\n", encoding="utf-8")
    distributions = read_mdb_distributions(empty_file)
    assert distributions.shape == (0, 0)


def test_mdb_bin_centres_span_half_circle_with_equal_width() -> None:
    """The 18-bin histogram convention places centres at half-bin offsets from 0 to pi."""
    centres = _mdb_bin_centres(18)
    expected = (np.arange(18, dtype=float) + 0.5) * (np.pi / 18)
    assert centres.shape == (18,)
    assert np.allclose(centres, expected)
    assert np.allclose(np.diff(centres), np.pi / 18)
    assert centres[0] == pytest.approx(np.pi / 36)
    assert centres[-1] == pytest.approx(np.pi - np.pi / 36)
    assert _mdb_bin_centres(0).shape == (0,)


def test_sampling_torsion_free_with_empty_mdb_distributions_returns_internal() -> None:
    """Empty distributions with no torsions return unchanged empty internal columns."""
    counts = DofCounts(n_pos=1, n_rot=0, n_tors=0)
    empty = np.empty((0, 0), dtype=int)
    samples = sample_initial_positions(
        counts,
        n_particles=4,
        n_swarms=1,
        method="uniform",
        haar_init=False,
        distributions=empty,
    )
    assert samples.internal.shape == (4, 0)
    assert samples.distributions is empty


def test_sampling_resamples_torsions_with_mdb_and_warns_on_mismatch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Matching MDB distributions resample torsion columns; mismatches leave them unchanged."""
    counts = DofCounts(n_pos=1, n_rot=0, n_tors=2)
    distributions = np.array([[4, 4], [4, 4]])
    np.random.seed(3)
    samples = sample_initial_positions(
        counts,
        n_particles=4,
        n_swarms=1,
        method="uniform",
        haar_init=False,
        distributions=distributions,
    )
    assert samples.internal.shape == (4, 2)
    assert np.all(np.abs(samples.internal) <= np.pi)
    assert samples.distributions is distributions

    mismatch = np.array([[4, 4]])
    np.random.seed(3)
    with caplog.at_level(logging.WARNING):
        unchanged = sample_initial_positions(
            counts,
            n_particles=4,
            n_swarms=1,
            method="uniform",
            haar_init=False,
            distributions=mismatch,
        )
    assert unchanged.internal.shape == (4, 2)
    assert "Not enough MDBs for the number of torsions." in caplog.text


def test_default_haar_sampling_supports_rotation_free_structures() -> None:
    """Default Haar sampling handles structures with no rotational degrees of freedom."""
    counts = DofCounts(n_pos=1, n_rot=0, n_tors=1)
    samples = sample_initial_positions(
        counts, n_particles=4, n_swarms=2, method="latin", haar_init=True
    )
    assert samples.external.shape == (4, 1)
    assert samples.internal.shape == (4, 1)
    empty = DofCounts(n_pos=0, n_rot=0, n_tors=0)
    zero_samples = sample_initial_positions(
        empty, n_particles=4, n_swarms=2, method="latin", haar_init=True
    )
    assert zero_samples.external.shape == (4, 0)
    assert zero_samples.internal.shape == (4, 0)


def test_sampling_skips_all_zero_mdb_row_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An all-zero MDB row is skipped rather than failing on an empty angle sample."""
    counts = DofCounts(n_pos=1, n_rot=0, n_tors=1)
    distributions = np.zeros((1, 18), dtype=int)
    np.random.seed(3)
    baseline = sample_initial_positions(
        counts, n_particles=4, n_swarms=1, method="uniform", haar_init=False
    )
    np.random.seed(3)
    with caplog.at_level(logging.WARNING, logger="gallop.optim.swarm.initialisation"):
        samples = sample_initial_positions(
            counts,
            n_particles=4,
            n_swarms=1,
            method="uniform",
            haar_init=False,
            distributions=distributions,
        )
    assert samples.internal.shape == (4, 1)
    assert np.array_equal(samples.internal, baseline.internal)
    assert "Skipping MDB row with no observations." in caplog.text
    assert "Not enough MDBs for the number of torsions." in caplog.text

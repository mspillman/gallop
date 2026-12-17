"""Shared pytest configuration and fixtures for GALLOP.

The package uses a `src/gallop/` layout; the loader ensures tests import the
checkout under test rather than an editable install from another checkout.
"""

from __future__ import annotations

from collections.abc import Iterator
import importlib.util
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TESTS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = TESTS_ROOT.parent
_SRC_ROOT = REPO_ROOT / "src"

# Make the checkout under test the first import location, then fail loudly if
# an editable install elsewhere shadows it. Prefer `src/` when present so a
# src-layout move needs no conftest edits.
_PACKAGE_PATHS = [_SRC_ROOT, REPO_ROOT] if _SRC_ROOT.is_dir() else [REPO_ROOT]
for _path in reversed(_PACKAGE_PATHS):
    _text = str(_path)
    if _text in sys.path:
        sys.path.remove(_text)
    sys.path.insert(0, _text)

import gallop  # noqa: E402

GALLOP_FILE = Path(gallop.__file__).resolve()
if not GALLOP_FILE.is_relative_to(REPO_ROOT):
    raise RuntimeError(
        "pytest imported gallop from outside this checkout: "
        f"{GALLOP_FILE} (expected under {REPO_ROOT}). "
        "Check the venv editable install / PYTHONPATH."
    )

# Resolved from the package (not the CWD) so tests can run from anywhere and
# survive the src-layout move.
DATA_DIR = GALLOP_FILE.parent / "example_data"  # shipped example data
TEST_DATA_DIR = TESTS_ROOT / "data"  # synthetic test inputs
FIXTURES_DIR = TESTS_ROOT / "fixtures"  # golden npz arrays
BASELINES_DIR = TESTS_ROOT / "baselines"  # golden metadata

# Shared harness/benchmark scripts are not pytest tests. The repro archive
# contains historical `test_*.py` scripts; keep the whole directory uncollected
# even when a path under tests/tools is passed explicitly to pytest.
TESTS_TOOLS = TESTS_ROOT / "tools"
collect_ignore = ["tools"]


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool:
    """Never collect scripts under tests/tools."""
    return Path(collection_path).resolve().is_relative_to(TESTS_TOOLS)


_TRITON_PRESENT = importlib.util.find_spec("triton") is not None
_STREAMLIT_PRESENT = importlib.util.find_spec("streamlit") is not None


def _cuda_available() -> bool:
    """Return whether PyTorch reports a usable CUDA device."""
    try:
        import torch
    except Exception:  # pragma: no cover - torch is a core dependency
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - driver errors count as unavailable
        return False


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Normalise marker aliases and auto-skip unavailable optional backends."""
    cuda_available = _cuda_available()
    skip_cuda = pytest.mark.skip(
        reason="requires CUDA device (torch.cuda.is_available() is False)"
    )
    skip_triton_missing = pytest.mark.skip(
        reason="requires triton package (importlib.util.find_spec('triton') is None)"
    )
    skip_triton_cuda = pytest.mark.skip(
        reason="requires CUDA device (Triton backend test)"
    )
    skip_ui_missing = pytest.mark.skip(
        reason="requires streamlit package (not installed)"
    )

    for item in items:
        names = {mark.name for mark in item.iter_markers()}

        # `triton` tests are also CUDA tests so `-m "not cuda"` excludes every
        # GPU-bound test on CPU runs.
        if "triton" in names and "cuda" not in names:
            item.add_marker(pytest.mark.cuda)
            names.add("cuda")

        if "triton" in names:
            if not _TRITON_PRESENT:
                item.add_marker(skip_triton_missing)
            elif not cuda_available:
                item.add_marker(skip_triton_cuda)
        elif "cuda" in names and not cuda_available:
            item.add_marker(skip_cuda)

        if "ui" in names and not _STREAMLIT_PRESENT:
            item.add_marker(skip_ui_missing)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root for tests that need repository files."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Shipped example data (`gallop/example_data/`)."""
    return DATA_DIR


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Synthetic test inputs under `tests/data/`."""
    return TEST_DATA_DIR


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Golden `.npz` fixtures under `tests/fixtures/`."""
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def baselines_dir() -> Path:
    """Golden metadata under `tests/baselines/`."""
    return BASELINES_DIR


@pytest.fixture(autouse=True)
def _restore_global_seeding_state() -> Iterator[None]:
    """Restore PYTHONHASHSEED and process RNG state after every test."""
    old_hash_seed = os.environ.get("PYTHONHASHSEED")
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = None
    if torch.cuda.is_initialized():
        cuda_states = torch.cuda.get_rng_state_all()
    try:
        yield
    finally:
        if old_hash_seed is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ["PYTHONHASHSEED"] = old_hash_seed
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


@pytest.fixture(autouse=True)
def _isolate_backend_dispatch_state() -> Iterator[None]:
    """Reset process-global backend state and fallback caches around every test."""
    from gallop.core.backends.state import isolated_backend_state

    with isolated_backend_state():
        yield


@pytest.fixture
def app_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run a test in an empty temporary CWD (uploads, zips, plots, settings)."""
    monkeypatch.chdir(tmp_path)
    return tmp_path

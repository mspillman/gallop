"""Pytest fixtures for the browser UI API tests."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from gallop.ui import server  # noqa: E402

_TESTS_DIR = Path(__file__).resolve().parent
_TESTS_DIR_TEXT = str(_TESTS_DIR)
if _TESTS_DIR_TEXT not in sys.path:
    sys.path.insert(0, _TESTS_DIR_TEXT)


@pytest.fixture
def workspace_root(tmp_path: Path) -> Path:
    """Isolated workspace root under the pytest tmp directory."""
    return tmp_path / "workspace"


@pytest.fixture
def client(workspace_root: Path) -> Iterator[TestClient]:
    """FastAPI TestClient bound to an isolated workspace root."""
    app = server.create_app(workspace_root=workspace_root)
    with TestClient(app, base_url="http://127.0.0.1:8765") as test_client:
        yield test_client

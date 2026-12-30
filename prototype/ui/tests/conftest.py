"""Pytest fixtures for the prototype API tests."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent / "backend"
_FRONTEND_DIR = _TESTS_DIR.parent / "frontend"
_REPO_ROOT = _TESTS_DIR.parents[2]
for _path in (_TESTS_DIR, _BACKEND_DIR, _REPO_ROOT / "src"):
    _text = str(_path)
    if _text not in sys.path:
        sys.path.insert(0, _text)

import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def workspace_root(tmp_path: Path) -> Path:
    """Isolated workspace root under the pytest tmp directory."""
    return tmp_path / "workspace"


@pytest.fixture
def client(workspace_root: Path) -> Iterator[TestClient]:
    """FastAPI TestClient bound to an isolated workspace root."""
    app = server.create_app(
        workspace_root=workspace_root, static_dir=_FRONTEND_DIR / "dist"
    )
    with TestClient(app) as test_client:
        yield test_client

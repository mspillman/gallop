"""Helpers for locating optional local-only datasets in validation tools."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_path(relative: str) -> Path:
    """Resolve a repository-relative path to an absolute path."""
    return REPO_ROOT / relative


def case_available(sdi: str, zms: list[str]) -> bool:
    """Return whether a case's SDI and Z-matrix files exist in this checkout."""
    return all(repo_path(path).is_file() for path in [sdi, *zms])

"""Streamlit application launcher tests using a fake subprocess runner."""

from __future__ import annotations

import importlib
import tomllib
from pathlib import Path

import pytest

from gallop.app.streamlit import launcher


def test_launcher_launches_streamlit_on_resolved_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launcher invokes streamlit for the packaged app script path."""
    calls: list[list[str]] = []

    def fake_run(command: list[str], check: bool = False) -> None:
        """Record the launched command."""
        calls.append(command)
        assert check is True

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    launcher.main()
    assert len(calls) == 1
    assert len(calls[0]) == 5
    assert calls[0][:4] == [launcher.sys.executable, "-m", "streamlit", "run"]
    assert calls[0][4].replace("\\", "/").endswith("app/streamlit/main.py")


def test_launcher_errors_when_streamlit_command_missing(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A missing streamlit executable logs an error and exits non-zero."""

    def fake_run(command: list[str], check: bool = False) -> None:
        """Simulate a missing streamlit executable."""
        raise FileNotFoundError("streamlit")

    caplog.set_level("ERROR", logger="gallop.app.streamlit.launcher")
    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        launcher.main()
    assert exc.value.code == 1
    assert "streamlit" in caplog.text


def test_gallop_ui_entry_point_resolves_to_launcher(repo_root: Path) -> None:
    """The console entry point names an importable launcher callable."""
    data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    spec = data["project"]["scripts"]["gallop-ui"]
    module_name, function_name = spec.split(":")
    module = importlib.import_module(module_name)
    assert module is launcher
    assert callable(getattr(module, function_name))


def test_legacy_cli_module_is_not_shipped(repo_root: Path) -> None:
    """The old misleading command-line module and entry point are removed."""
    assert not (repo_root / "src" / "gallop" / "cli.py").exists()
    data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = data["project"]["scripts"]
    assert all(not value.startswith("gallop.cli:") for value in scripts.values())


def test_packaged_app_main_is_available() -> None:
    """The launcher's script target exists inside the installed package."""
    package_file = Path(importlib.import_module("gallop").__file__)
    assert (package_file.parent / "app" / "streamlit" / "main.py").is_file()

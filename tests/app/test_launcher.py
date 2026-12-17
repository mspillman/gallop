"""Streamlit application launcher tests using a fake subprocess runner."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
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
    """A missing streamlit executable logs the install hint and exits non-zero."""

    def fake_run(command: list[str], check: bool = False) -> None:
        """Simulate a missing streamlit executable."""
        raise FileNotFoundError("streamlit")

    caplog.set_level("ERROR", logger="gallop.app.streamlit.launcher")
    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        launcher.main()
    assert exc.value.code == 1
    assert "streamlit" in caplog.text
    assert "pip install streamlit" in caplog.text


def test_launcher_errors_when_streamlit_process_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A nonzero streamlit process exit logs a launch failure with its return code."""
    calls: list[list[str]] = []

    def failing_run(command: list[str], check: bool = False) -> None:
        """Raise the subprocess error produced by a failed module launch."""
        calls.append(command)
        assert check is True
        raise subprocess.CalledProcessError(returncode=2, cmd=command)

    monkeypatch.setattr(launcher.subprocess, "run", failing_run)
    caplog.set_level("ERROR", logger="gallop.app.streamlit.launcher")
    with pytest.raises(SystemExit) as exc:
        launcher.main()
    assert exc.value.code == 1
    assert calls[0][:4] == [launcher.sys.executable, "-m", "streamlit", "run"]
    assert "launch failed" in caplog.text
    assert "return code 2" in caplog.text
    assert "pip install streamlit" not in caplog.text


def test_launcher_subprocess_reports_launch_failure(
    repo_root: Path, tmp_path: Path
) -> None:
    """The real subprocess launch failure path logs an error and exits non-zero."""
    (tmp_path / "streamlit.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(repo_root / "src")])
    script = "from gallop.app.streamlit.launcher import main\nmain()\n"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "launch failed" in result.stderr
    assert "return code 1" in result.stderr
    assert "pip install streamlit" not in result.stderr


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

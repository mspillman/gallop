"""CLI launcher tests using a fake subprocess runner."""
from __future__ import annotations

import subprocess
from typing import Any

import pytest

from gallop import cli


def test_cli_launches_streamlit_on_resolved_script(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI invokes streamlit for the packaged script path."""
    calls: list[list[str]] = []

    def fake_run(command: list[str], check: bool = False) -> None:
        """Record the launched command."""
        calls.append(command)
        assert check is True

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    cli.main()
    assert len(calls) == 1
    assert calls[0][:3] == [cli.sys.executable, "-m", "streamlit"]
    assert calls[0][3:5] == ["run", calls[0][4]]
    assert calls[0][4].endswith("gallop_streamlit.py")


def test_cli_errors_when_streamlit_command_missing(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A missing streamlit executable reports an error and exits non-zero."""
    def fake_run(command: list[str], check: bool = False) -> None:
        """Simulate a missing streamlit executable."""
        raise FileNotFoundError("streamlit")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert "streamlit" in capsys.readouterr().err

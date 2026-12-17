"""Sidebar reset control tests using stubbed Streamlit widgets."""

from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from gallop.config import RunSettings, UIState

sidebar = importlib.import_module("gallop.app.streamlit.sidebar")


pytestmark = pytest.mark.ui


def test_reset_app_state_clears_session_and_reruns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resetting clears all session state before requesting a rerun."""
    events: list[str] = []
    fake_state = Mock()
    fake_state.clear.side_effect = lambda: events.append("clear")
    monkeypatch.setattr(sidebar.st, "session_state", fake_state)
    monkeypatch.setattr(sidebar.st, "rerun", lambda: events.append("rerun"))

    sidebar.reset_app_state()

    assert events == ["clear", "rerun"]


def test_sidebar_reset_button_clears_state_without_shell_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pressing the reset button resets session state instead of spawning processes."""
    monkeypatch.setattr(
        sidebar.settings,
        "load_settings",
        lambda: (RunSettings(), UIState(), "Default.json"),
    )
    monkeypatch.setattr(
        sidebar.settings,
        "get_all_settings",
        lambda run, ui: (run, ui),
    )
    monkeypatch.setattr(sidebar.settings, "save_settings", lambda *args: None)
    monkeypatch.setattr(sidebar.st.sidebar, "write", lambda *args: None)
    monkeypatch.setattr(sidebar.st.sidebar, "button", lambda label: True)
    events: list[str] = []
    fake_state = Mock()
    fake_state.clear.side_effect = lambda: events.append("clear")
    monkeypatch.setattr(sidebar.st, "session_state", fake_state)
    monkeypatch.setattr(sidebar.st, "rerun", lambda: events.append("rerun"))

    run_settings, ui_state, filename = sidebar.sidebar()

    assert events == ["clear", "rerun"]
    assert isinstance(run_settings, RunSettings)
    assert isinstance(ui_state, UIState)
    assert filename == "Default.json"


def test_app_reset_clears_session_state(repo_root: Path, app_cwd: Path) -> None:
    """Clicking reset in the full app clears session keys and rerenders cleanly."""
    app_path = repo_root / "src" / "gallop" / "app" / "streamlit" / "main.py"
    app = AppTest.from_file(str(app_path), default_timeout=20)
    app.run()
    assert not app.exception
    app.session_state["custom_key"] = "value"
    reset_buttons = [
        button for button in app.sidebar.button if button.label == "Reset GALLOP"
    ]
    assert len(reset_buttons) == 1
    reset_buttons[0].click()
    app.run()
    assert not app.exception
    assert "custom_key" not in app.session_state
    assert app.sidebar.radio[0].value == "GALLOP"
    assert not (app_cwd / "reset.py").exists()
    assert not (app_cwd / "reset.bat").exists()

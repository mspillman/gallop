"""User settings directory resolution and load/save widget tests."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from gallop.config import (
    RunSettings,
    UIState,
    load_settings_document,
    save_settings_document,
)

pytest.importorskip("streamlit")

from gallop.app.streamlit import settings as ui_settings  # noqa: E402


pytestmark = pytest.mark.ui


@contextmanager
def _noop_context(*args: Any, **kwargs: Any) -> Iterator[None]:
    """Act as a Streamlit context manager without performing rendering."""
    yield


def test_platform_data_root_follows_platform_conventions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The user data root uses the standard location for each supported platform."""
    monkeypatch.setattr(ui_settings.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ui_settings.sys, "platform", "win32")
    assert ui_settings._platform_data_root() == tmp_path / "AppData" / "Local"
    monkeypatch.setattr(ui_settings.sys, "platform", "darwin")
    assert (
        ui_settings._platform_data_root()
        == tmp_path / "Library" / "Application Support"
    )
    monkeypatch.setattr(ui_settings.sys, "platform", "linux")
    assert ui_settings._platform_data_root() == tmp_path / ".local" / "share"


def test_settings_path_uses_user_settings_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Saved documents resolve inside the user directory rather than the package."""
    monkeypatch.setattr(ui_settings, "_platform_data_root", lambda: tmp_path)
    expected_dir = tmp_path / "gallop" / "user_settings"
    assert ui_settings.user_settings_dir() == expected_dir
    assert ui_settings.settings_path("Custom.json") == expected_dir / "Custom.json"
    assert ui_settings.settings_path("nested/Name.json") == expected_dir / "Name.json"
    assert ui_settings.settings_path("Default.json") == expected_dir / "Default.json"
    with pytest.raises(ValueError):
        ui_settings.settings_path("")


def test_save_settings_creates_user_directory_and_writes_document(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Saving writes the typed settings document into the user data directory."""
    monkeypatch.setattr(ui_settings, "_platform_data_root", lambda: tmp_path)
    saved: list[str] = []
    monkeypatch.setattr(ui_settings.st.sidebar, "expander", _noop_context)
    monkeypatch.setattr(
        ui_settings.st,
        "text_input",
        lambda *args, **kwargs: "Custom",
    )
    monkeypatch.setattr(ui_settings.st, "button", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        ui_settings.st, "success", lambda message: saved.append(message)
    )
    monkeypatch.setattr(ui_settings.st, "error", lambda message: saved.append(message))

    run_settings = RunSettings(run={"n_GALLOP_iters": 12})
    ui_state = UIState(animate_structure=True)
    ui_settings.save_settings(run_settings, ui_state, "Default.json")

    document_path = tmp_path / "gallop" / "user_settings" / "Custom.json"
    assert document_path.is_file()
    assert load_settings_document(document_path) == (run_settings, ui_state)
    assert saved == ["Saved"]


def test_load_settings_defaults_to_packaged_document(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The shipped default document loads when the user directory has no files."""
    monkeypatch.setattr(ui_settings, "_platform_data_root", lambda: tmp_path)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(ui_settings.st.sidebar, "expander", _noop_context)
    monkeypatch.setattr(ui_settings.st, "form", _noop_context)

    def choose_default(label: str, options: list[str], key: str) -> str:
        """Record the offered options and choose the shipped default document."""
        captured["options"] = options
        return options[0]

    monkeypatch.setattr(ui_settings.st, "selectbox", choose_default)
    monkeypatch.setattr(ui_settings.st, "form_submit_button", lambda *a, **k: False)
    messages: list[str] = []
    monkeypatch.setattr(ui_settings.st, "success", messages.append)
    monkeypatch.setattr(ui_settings.st, "error", messages.append)

    run_settings, ui_state, filename = ui_settings.load_settings()
    expected = load_settings_document(ui_settings.packaged_default_settings_path())
    assert (run_settings, ui_state) == expected
    assert filename == "Default.json"
    assert captured["options"] == ["Default.json"]
    assert messages == ["Loaded settings from Default.json"]


def test_load_settings_prefers_saved_user_document(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A saved user settings document is listed and loaded ahead of the default."""
    monkeypatch.setattr(ui_settings, "_platform_data_root", lambda: tmp_path)
    directory = ui_settings.user_settings_dir()
    directory.mkdir(parents=True)
    saved_run = RunSettings(run={"n_GALLOP_iters": 23})
    saved_ui = UIState(memory_opt=True)
    save_settings_document(directory / "Custom.json", saved_run, saved_ui)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(ui_settings.st.sidebar, "expander", _noop_context)
    monkeypatch.setattr(ui_settings.st, "form", _noop_context)

    def choose(label: str, options: list[str], key: str) -> str:
        """Record the offered options and choose the saved user document."""
        captured["options"] = options
        return "Custom.json"

    monkeypatch.setattr(ui_settings.st, "selectbox", choose)
    monkeypatch.setattr(ui_settings.st, "form_submit_button", lambda *a, **k: False)
    messages: list[str] = []
    monkeypatch.setattr(ui_settings.st, "success", messages.append)
    monkeypatch.setattr(ui_settings.st, "error", messages.append)

    run_settings, ui_state, filename = ui_settings.load_settings()
    assert (run_settings, ui_state) == (saved_run, saved_ui)
    assert filename == "Custom.json"
    assert captured["options"] == ["Default.json", "Custom.json"]
    assert messages == ["Loaded settings from Custom.json"]


def test_load_settings_reports_error_for_corrupt_document(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A malformed settings document reports an error and keeps default settings."""
    monkeypatch.setattr(ui_settings, "_platform_data_root", lambda: tmp_path)
    directory = ui_settings.user_settings_dir()
    directory.mkdir(parents=True)
    (directory / "Broken.json").write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(ui_settings.st.sidebar, "expander", _noop_context)
    monkeypatch.setattr(ui_settings.st, "form", _noop_context)
    monkeypatch.setattr(
        ui_settings.st,
        "selectbox",
        lambda label, options, key: "Broken.json",
    )
    monkeypatch.setattr(ui_settings.st, "form_submit_button", lambda *a, **k: False)
    messages: list[str] = []
    monkeypatch.setattr(ui_settings.st, "success", messages.append)
    monkeypatch.setattr(ui_settings.st, "error", messages.append)

    run_settings, ui_state, filename = ui_settings.load_settings()

    assert (run_settings, ui_state) == (RunSettings(), UIState())
    assert filename == "Broken.json"
    assert len(messages) == 1
    assert messages[0].startswith("Could not load settings from Broken.json:")


@pytest.mark.parametrize(
    ("run_settings", "expected_fragment"),
    [
        (
            {
                "run": {
                    "device": "multi",
                    "particle_division": [[0, 0.0], [1, 100.0]],
                }
            },
            "positive",
        ),
        (
            {
                "optimiser": {
                    "n_LO_iters": 1,
                    "n_cooldown": 1,
                    "learning_rate_schedule": "1cycle",
                }
            },
            "n_cooldown",
        ),
    ],
)
def test_load_settings_reports_out_of_contract_legacy_document(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    run_settings: dict[str, Any],
    expected_fragment: str,
) -> None:
    """A syntactically valid document violating current contracts reports an error."""
    monkeypatch.setattr(ui_settings, "_platform_data_root", lambda: tmp_path)
    directory = ui_settings.user_settings_dir()
    directory.mkdir(parents=True)
    document = {"run_settings": run_settings, "ui_state": {}}
    (directory / "Legacy.json").write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(ui_settings.st.sidebar, "expander", _noop_context)
    monkeypatch.setattr(ui_settings.st, "form", _noop_context)
    monkeypatch.setattr(
        ui_settings.st,
        "selectbox",
        lambda label, options, key: "Legacy.json",
    )
    monkeypatch.setattr(ui_settings.st, "form_submit_button", lambda *a, **k: False)
    messages: list[str] = []
    monkeypatch.setattr(ui_settings.st, "success", messages.append)
    monkeypatch.setattr(ui_settings.st, "error", messages.append)

    run_model, ui_state, filename = ui_settings.load_settings()

    assert (run_model, ui_state) == (RunSettings(), UIState())
    assert filename == "Legacy.json"
    assert len(messages) == 1
    assert messages[0].startswith("Could not load settings from Legacy.json:")
    assert expected_fragment in messages[0]


def test_save_settings_reports_error_when_write_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failing write reports an error instead of claiming the document saved."""
    monkeypatch.setattr(ui_settings, "_platform_data_root", lambda: tmp_path)
    user_directory = ui_settings.user_settings_dir()
    user_directory.parent.mkdir(parents=True)
    user_directory.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(ui_settings.st.sidebar, "expander", _noop_context)
    monkeypatch.setattr(ui_settings.st, "text_input", lambda *a, **k: "Custom")
    monkeypatch.setattr(ui_settings.st, "button", lambda *a, **k: True)
    messages: list[str] = []
    monkeypatch.setattr(ui_settings.st, "success", messages.append)
    monkeypatch.setattr(ui_settings.st, "error", messages.append)

    ui_settings.save_settings(RunSettings(), UIState(), "Default.json")

    assert len(messages) == 1
    assert messages[0].startswith("Could not save settings to Custom.json:")


def test_load_settings_prefers_user_saved_default_over_packaged_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A user-saved Default.json shadows the read-only packaged default document."""
    monkeypatch.setattr(ui_settings, "_platform_data_root", lambda: tmp_path)
    directory = ui_settings.user_settings_dir()
    directory.mkdir(parents=True)
    saved_run = RunSettings(run={"n_GALLOP_iters": 31})
    saved_ui = UIState(memory_opt=True)
    save_settings_document(directory / "Default.json", saved_run, saved_ui)
    captured: dict[str, Any] = {}
    monkeypatch.setattr(ui_settings.st.sidebar, "expander", _noop_context)
    monkeypatch.setattr(ui_settings.st, "form", _noop_context)

    def choose_default(label: str, options: list[str], key: str) -> str:
        """Record offered options and choose the first offered document."""
        del label, key
        captured["options"] = options
        return options[0]

    monkeypatch.setattr(ui_settings.st, "selectbox", choose_default)
    monkeypatch.setattr(ui_settings.st, "form_submit_button", lambda *a, **k: False)
    messages: list[str] = []
    monkeypatch.setattr(ui_settings.st, "success", messages.append)
    monkeypatch.setattr(ui_settings.st, "error", messages.append)

    run_settings, ui_state, filename = ui_settings.load_settings()
    assert (run_settings, ui_state) == (saved_run, saved_ui)
    assert filename == "Default.json"
    assert captured["options"] == ["Default.json"]
    assert messages == ["Loaded settings from Default.json"]

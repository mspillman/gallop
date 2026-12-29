"""Per-user settings document paths, loading and saving widgets."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

import gallop
from gallop.app.streamlit.settings.constants import DEFAULT_SETTINGS_FILENAME
from gallop.app.streamlit.settings.widgets import get_options
from gallop.config import (
    RunSettings,
    UIState,
    load_settings_document,
    save_settings_document,
)


def _platform_data_root() -> Path:
    """Return the platform-specific root for per-user application data.

    The root is derived from the home directory; environment overrides such as
    LOCALAPPDATA or XDG_DATA_HOME are not consulted.
    """
    home = Path.home()
    if sys.platform == "win32":
        return home / "AppData" / "Local"
    if sys.platform == "darwin":
        return home / "Library" / "Application Support"
    return home / ".local" / "share"


def user_settings_dir() -> Path:
    """Return the user-writable directory holding saved settings documents."""
    return _platform_data_root() / "gallop" / "user_settings"


def packaged_default_settings_path() -> Path:
    """Return the path of the read-only shipped default settings document."""
    package_dir = Path(gallop.__file__).resolve().parent
    return package_dir / "user_settings" / DEFAULT_SETTINGS_FILENAME


def settings_path(filename: str) -> Path:
    """Return the user-directory path for one settings document filename."""
    name = Path(filename).name
    if name in {"", ".", ".."}:
        raise ValueError(f"invalid settings filename: {filename!r}")
    return user_settings_dir() / name


def _load_settings_path(filename: str) -> Path:
    """Resolve a load path, falling back to the shipped default when absent."""
    candidate = settings_path(filename)
    if candidate.is_file() or filename != DEFAULT_SETTINGS_FILENAME:
        return candidate
    return packaged_default_settings_path()


def _available_settings_filenames() -> list[str]:
    """List the shipped default and user-saved settings filenames."""
    directory = user_settings_dir()
    user_files: list[str] = []
    if directory.is_dir():
        user_files = sorted(
            path.name for path in directory.glob("*.json") if path.is_file()
        )
    if DEFAULT_SETTINGS_FILENAME in user_files:
        user_files.remove(DEFAULT_SETTINGS_FILENAME)
    return [DEFAULT_SETTINGS_FILENAME, *user_files]


def load_settings() -> tuple[RunSettings, UIState, str]:
    """Render the load-settings sidebar form and return typed settings and filename."""
    all_settings = RunSettings()
    ui_state = UIState()
    filename = DEFAULT_SETTINGS_FILENAME
    with st.sidebar.expander(label="Load settings", expanded=False):
        with st.form(key="loadsettings"):
            settings_files = get_options(
                DEFAULT_SETTINGS_FILENAME, _available_settings_filenames()
            )
            filename = st.selectbox(
                "Choose settings file to load",
                settings_files,
                key="load_settings",
            )
            st.form_submit_button(label="Load")
            try:
                all_settings, ui_state = load_settings_document(
                    _load_settings_path(filename)
                )
                st.success(f"Loaded settings from {filename}")
            except (OSError, ValueError) as exc:
                st.error(f"Could not load settings from {filename}: {exc}")
    return all_settings, ui_state, filename


def save_settings(run_settings: RunSettings, ui_state: UIState, filename: str) -> None:
    """Render the save-settings sidebar form and write the JSON document."""
    with st.sidebar.expander(label="Save settings", expanded=False):
        settings_name = st.text_input(
            "Enter name to save",
            value=filename,
            max_chars=None,
            key=None,
            type="default",
        )
        if settings_name != "":
            if st.button("Save"):
                if not settings_name.endswith(".json"):
                    settings_name = settings_name + ".json"
                try:
                    document_path = settings_path(settings_name)
                    document_path.parent.mkdir(parents=True, exist_ok=True)
                    save_settings_document(document_path, run_settings, ui_state)
                except (OSError, ValueError) as exc:
                    st.error(f"Could not save settings to {settings_name}: {exc}")
                else:
                    st.success("Saved")

"""File-selection, upload, archive naming and download-link tests."""

from __future__ import annotations

import ast
import ntpath
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zipfile import ZipFile

import pytest

from gallop.config import RunSettings, UIState, save_settings_document

pytest.importorskip("streamlit")

from gallop.app.streamlit import files as ui_files  # noqa: E402

pytestmark = pytest.mark.ui

EXPECTED_FILES_ORDER = [
    "uploaded_files",
    "sdi",
    "gpx",
    "out",
    "hkl",
    "ins",
    "cif",
    "json_settings",
    "zms",
    "dbf",
    "load_settings_from_file",
    "pawley_program",
    "clear_files",
    "use_profile",
    "step",
]


@contextmanager
def _noop_context(*args: Any, **kwargs: Any) -> Iterator[None]:
    """Act as a Streamlit context manager without rendering."""
    del args, kwargs
    yield


class _FakeUpload:
    """Minimal uploaded-file stand-in exposing the name and read interface."""

    def __init__(self, name: str, data: bytes) -> None:
        """Store the uploaded filename and payload."""
        self.name = name
        self._data = data

    def read(self) -> bytes:
        """Return the uploaded payload bytes."""
        return self._data


class _NoopColumn:
    """Reusable column stand-in supporting repeated context entry."""

    def __enter__(self) -> _NoopColumn:
        """Enter the column context."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Exit the column context without suppressing exceptions."""
        del exc_type, exc, tb
        return None


def _install_files_widgets(
    monkeypatch: pytest.MonkeyPatch,
    *,
    file_source: str = "Upload files",
    program: str = "DASH",
    example: str = "Famotidine form B",
    uploads: list[_FakeUpload] | None = None,
    load_settings: bool = False,
    clear_files: bool = True,
    use_profile: bool = False,
    selection: list[str] | None = None,
    step: int = 1,
) -> dict[str, list[str]]:
    """Patch Streamlit widgets used by get_files and capture warnings/errors."""
    captured: dict[str, list[str]] = {"warnings": [], "errors": []}

    def fake_columns(*args: Any) -> tuple[_NoopColumn, _NoopColumn]:
        """Return two reusable inert columns."""
        del args
        return _NoopColumn(), _NoopColumn()

    def fake_radio(label: str, options: list[str], *args: Any, **kwargs: Any) -> str:
        """Return the configured file-source or Pawley program selection."""
        del args, kwargs
        if label == "Upload files or select from examples":
            return file_source
        if label == "Choose Pawley refinement program":
            return program
        return options[0]

    def fake_checkbox(
        label: str, value: bool = False, *args: Any, **kwargs: Any
    ) -> bool:
        """Return the configured file-panel checkbox state."""
        del args, kwargs
        if label == "Optimise using profile χ²":
            return use_profile
        if label == "Remove uploaded files once no longer needed":
            return clear_files
        if label == "Load GALLOP settings from json":
            return load_settings
        return value

    def fake_selectbox(
        label: str, options: list[str], *args: Any, **kwargs: Any
    ) -> str:
        """Return the configured example structure name."""
        del args, kwargs
        if label == "Select example structure":
            return example
        return options[0]

    def fake_file_uploader(*args: Any, **kwargs: Any) -> list[_FakeUpload]:
        """Return the configured uploaded files."""
        del args, kwargs
        return list(uploads or [])

    def fake_multiselect(
        label: str, options: list[str], *args: Any, **kwargs: Any
    ) -> list[str]:
        """Return the configured settings-field selection."""
        del label, args, kwargs
        if selection is not None:
            return list(selection)
        return list(options)

    def fake_number_input(*args: Any, **kwargs: Any) -> int:
        """Return the configured profile step size."""
        del args, kwargs
        return step

    def record_warning(message: str) -> None:
        """Capture a warning message."""
        captured["warnings"].append(message)

    def record_error(message: str) -> None:
        """Capture an error message."""
        captured["errors"].append(message)

    def record_write(*args: Any) -> None:
        """Discard Streamlit writes rendered by the file panel."""
        del args

    monkeypatch.setattr(ui_files.st, "columns", fake_columns)
    monkeypatch.setattr(ui_files.st, "radio", fake_radio)
    monkeypatch.setattr(ui_files.st, "checkbox", fake_checkbox)
    monkeypatch.setattr(ui_files.st, "selectbox", fake_selectbox)
    monkeypatch.setattr(ui_files.st, "file_uploader", fake_file_uploader)
    monkeypatch.setattr(ui_files.st, "multiselect", fake_multiselect)
    monkeypatch.setattr(ui_files.st, "number_input", fake_number_input)
    monkeypatch.setattr(ui_files.st, "expander", _noop_context)
    monkeypatch.setattr(ui_files.st, "warning", record_warning)
    monkeypatch.setattr(ui_files.st, "error", record_error)
    monkeypatch.setattr(ui_files.st, "write", record_write)
    return captured


@pytest.mark.parametrize(
    ("example", "sdi_name", "zm_names"),
    [
        ("Famotidine form B", "Famotidine.sdi", ["FOGVIG03_1.zmatrix"]),
        (
            "Verapamil hydrochloride",
            "Verap.sdi",
            ["CURHOM_1.zmatrix", "CURHOM_2_13_tors.zmatrix"],
        ),
    ],
)
def test_get_files_example_paths_return_expected_sdi_and_zmatrices(
    monkeypatch: pytest.MonkeyPatch,
    example: str,
    sdi_name: str,
    zm_names: list[str],
) -> None:
    """Selecting an example returns its packaged DASH file and Z-matrix paths."""
    _install_files_widgets(monkeypatch, file_source="Use examples", example=example)
    result = ui_files.get_files()
    assert len(result) == 15
    assert result[0] == []
    example_dir = Path(ui_files.gallop.__file__).resolve().parent / "example_data"
    assert Path(result[1]) == example_dir / sdi_name
    assert result[2:8] == (None, None, None, None, None, None)
    assert [Path(item) for item in result[8]] == [
        example_dir / name for name in zm_names
    ]
    assert result[9:15] == (None, False, "DASH", False, False, 1)


def test_get_files_upload_classifies_extensions_and_returns_fixed_tuple_order(
    monkeypatch: pytest.MonkeyPatch,
    app_cwd: Path,
) -> None:
    """Uploaded files are written to CWD, classified by extension and returned in fixed order."""
    uploaded_run = RunSettings(run={"n_GALLOP_iters": 5})
    uploaded_ui = UIState(animate_structure=True)
    settings_path = app_cwd / "source_settings.json"
    save_settings_document(settings_path, uploaded_run, uploaded_ui)
    uploads = [
        _FakeUpload("data.sdi", b"dash\r\ncontent"),
        _FakeUpload("model.gpx", b"\x80\x81binary"),
        _FakeUpload("topas.out", b"topas\n"),
        _FakeUpload("settings.json", settings_path.read_bytes()),
        _FakeUpload("bias.dbf", b"dbf\n"),
        _FakeUpload("data.hkl", b"hkl\n"),
        _FakeUpload("cell.ins", b"ins\n"),
        _FakeUpload("cell.cif", b"cif\n"),
        _FakeUpload("mol.zmatrix", b"zmatrix\n"),
    ]
    selection = ["n_GALLOP_iters", "animate_structure"]
    _install_files_widgets(
        monkeypatch,
        uploads=uploads,
        load_settings=True,
        clear_files=True,
        selection=selection,
    )
    result = ui_files.get_files()
    assert len(result) == 15
    assert result[0] == uploads
    assert result[1:7] == (
        "data.sdi",
        "model.gpx",
        "topas.out",
        "data.hkl",
        "cell.ins",
        "cell.cif",
    )
    assert result[7] == (uploaded_run, uploaded_ui, selection)
    assert result[8:15] == (
        ["mol.zmatrix"],
        "bias.dbf",
        True,
        "DASH",
        True,
        False,
        1,
    )
    assert (app_cwd / "data.sdi").read_text(encoding="utf-8") == "dash\ncontent"
    assert (app_cwd / "model.gpx").read_bytes() == b"\x80\x81binary"
    assert (app_cwd / "cell.cif").is_file()
    assert (app_cwd / "mol.zmatrix").is_file()


def test_get_files_characterises_non_utf8_upload_failure(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """A non-UTF-8 upload raises a decode error before any file is written."""
    _install_files_widgets(
        monkeypatch,
        uploads=[_FakeUpload("bad.sdi", b"\xff\xfe")],
        clear_files=True,
    )
    with pytest.raises(UnicodeDecodeError):
        ui_files.get_files()
    assert not (app_cwd / "bad.sdi").exists()


def test_get_files_warns_about_untrusted_gsas_pickle_projects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting GSAS-II uploads warns that .gpx files are executable pickle streams."""
    captured = _install_files_widgets(monkeypatch, program="GSAS-II", uploads=[])
    result = ui_files.get_files()
    assert result[11] == "GSAS-II"
    assert len(captured["warnings"]) == 1
    assert "Python pickle files" in captured["warnings"][0]
    assert "trusted source" in captured["warnings"][0]


def test_get_files_profile_option_returns_step_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabling profile chi-squared selection exposes and returns the configured step."""
    _install_files_widgets(
        monkeypatch,
        file_source="Use examples",
        use_profile=True,
        step=4,
    )
    result = ui_files.get_files()
    assert result[13] is True
    assert result[14] == 4


def test_app_reads_get_files_result_by_attribute(repo_root: Path) -> None:
    """The app reads every FileSelection field explicitly rather than positionally."""
    main_path = repo_root / "src" / "gallop" / "app" / "streamlit" / "main.py"
    tree = ast.parse(main_path.read_text(encoding="utf-8"))
    selection_name: str | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        function = node.value.func
        if not isinstance(function, ast.Attribute) or function.attr != "get_files":
            continue
        target = node.targets[0]
        assert isinstance(target, ast.Name)
        selection_name = target.id
    assert selection_name is not None
    attributes: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(
            node.value, ast.Attribute
        ):
            continue
        value = node.value
        if isinstance(value.value, ast.Name) and value.value.id == selection_name:
            attributes.append(value.attr)
    assert attributes == EXPECTED_FILES_ORDER
    assert len(EXPECTED_FILES_ORDER) == 15


def test_remove_uploaded_files_deletes_files_and_falls_back_to_underscored_name(
    app_cwd: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Cleanup removes uploaded names and retries space-to-underscore fallback names."""
    (app_cwd / "plain.sdi").write_text("data", encoding="utf-8")
    (app_cwd / "missing_name.sdi").write_text("data", encoding="utf-8")
    (app_cwd / "kept.sdi").write_text("data", encoding="utf-8")
    caplog.set_level("WARNING", logger="gallop.app.streamlit.files")
    uploads = [
        _FakeUpload("plain.sdi", b""),
        _FakeUpload("missing name.sdi", b""),
        _FakeUpload("gone.sdi", b""),
    ]
    ui_files.remove_uploaded_files(True, uploads)
    assert not (app_cwd / "plain.sdi").exists()
    assert not (app_cwd / "missing_name.sdi").exists()
    assert "Failed to remove file gone.sdi" in caplog.text
    ui_files.remove_uploaded_files(False, [_FakeUpload("kept.sdi", b"")])
    assert (app_cwd / "kept.sdi").exists()


def _install_fake_archive_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the files clock with fixed time and date values for archive names."""

    class _FakeDateTime:
        """Fake datetime class returning a fixed clock time."""

        @staticmethod
        def now() -> Any:
            """Return an object whose strftime produces the fixed time string."""
            return SimpleNamespace(strftime=lambda fmt: "14-05")

    class _FakeDate:
        """Fake date class returning a fixed calendar date."""

        @staticmethod
        def today() -> Any:
            """Return an object whose strftime produces the fixed date string."""
            return SimpleNamespace(strftime=lambda fmt: "2026-Jan-02")

    monkeypatch.setattr(
        ui_files,
        "datetime",
        SimpleNamespace(datetime=_FakeDateTime, date=_FakeDate),
    )


def test_get_zipname_creates_dated_directory_and_compact_filename(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """Archive names strip spaces, use run+1, swarms, particles and optimiser name."""
    _install_fake_archive_clock(monkeypatch)
    struct = SimpleNamespace(name="My Structure")
    run_settings = RunSettings(
        pso={"n_swarms": 2, "swarm_size": 50},
        optimiser={"optim": "Adam"},
    )
    zipname, filename = ui_files.get_zipname(struct, run_settings, run=0)
    expected_name = "MyStructure_run_1_14-05_2_swarms_50_particles_Adam.zip"
    assert Path(zipname).parent == Path("GALLOP_results") / "2026-Jan-02"
    assert Path(zipname).name == expected_name
    assert filename == expected_name
    assert not filename.startswith(("/", "\\"))
    assert " " not in filename
    assert Path(zipname).parent.is_dir()


def test_get_zipname_uses_basename_for_windows_style_archive_path(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """A Windows-style archive path yields only the basename as its filename."""
    del app_cwd
    _install_fake_archive_clock(monkeypatch)
    real_os = ui_files.os

    class _WindowsPath:
        """Path proxy applying Windows-style join and basename semantics."""

        def __init__(self, base: Any) -> None:
            """Store the wrapped path module."""
            self._base = base

        def __getattr__(self, name: str) -> Any:
            """Delegate other path attributes to the wrapped module."""
            return getattr(self._base, name)

        join = staticmethod(ntpath.join)
        basename = staticmethod(ntpath.basename)

    class _WindowsPathOS:
        """OS proxy whose path facade applies Windows-style archive names."""

        def __init__(self, base: Any) -> None:
            """Store the wrapped os module and build the path facade."""
            self._base = base
            self.path = _WindowsPath(base.path)

        def __getattr__(self, name: str) -> Any:
            """Delegate non-path attributes to the wrapped os module."""
            return getattr(self._base, name)

    monkeypatch.setattr(ui_files, "os", _WindowsPathOS(real_os))
    struct = SimpleNamespace(name="My Structure")
    run_settings = RunSettings(
        pso={"n_swarms": 2, "swarm_size": 50},
        optimiser={"optim": "Adam"},
    )
    zipname, filename = ui_files.get_zipname(struct, run_settings, run=0)
    expected_name = "MyStructure_run_1_14-05_2_swarms_50_particles_Adam.zip"
    assert zipname == ntpath.join("GALLOP_results", "2026-Jan-02", expected_name)
    assert filename == expected_name
    assert "\\" not in filename


def test_get_download_link_archives_first_result_and_appends_later_results(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """The first link consumes settings and explicit CIFs; later calls append new outputs."""
    anchors: list[str] = []
    monkeypatch.setattr(
        ui_files.st, "markdown", lambda message, **kwargs: anchors.append(message)
    )
    result_dir = app_cwd / "GALLOP_results" / "2026-Jan-02"
    result_dir.mkdir(parents=True)
    zipname = str(result_dir / "run.zip")
    (app_cwd / "Famotidine_GALLOP_Settings.json").write_text("{}", encoding="utf-8")
    first_cif = app_cwd / "first_chisqd_1.cif"
    second_cif = app_cwd / "second_chisqd_2.cif"
    unrelated_cif = app_cwd / "unrelated_chisqd_9.cif"
    first_cif.write_text("cif", encoding="utf-8")
    second_cif.write_text("cif", encoding="utf-8")
    unrelated_cif.write_text("cif", encoding="utf-8")
    (app_cwd / "keep.txt").write_text("keep", encoding="utf-8")
    struct = SimpleNamespace(name="Famotidine")
    result = SimpleNamespace(iteration=0)
    ui_files.get_download_link(
        0,
        0,
        zipname,
        result,
        UIState(),
        "run.zip",
        struct,
        [str(first_cif), str(second_cif)],
    )
    assert len(anchors) == 1
    assert "data:file/zip;base64," in anchors[0]
    assert "download='run.zip'" in anchors[0]
    with ZipFile(zipname) as archive:
        first_names = set(archive.namelist())
    assert first_names == {
        "Famotidine_GALLOP_Settings.json",
        "first_chisqd_1.cif",
        "second_chisqd_2.cif",
    }
    assert not (app_cwd / "Famotidine_GALLOP_Settings.json").exists()
    assert not first_cif.exists()
    assert not second_cif.exists()
    assert unrelated_cif.exists()
    assert (app_cwd / "keep.txt").exists()

    third_cif = app_cwd / "third_chisqd_3.cif"
    third_cif.write_text("cif", encoding="utf-8")
    ui_files.get_download_link(
        0,
        1,
        zipname,
        SimpleNamespace(iteration=1),
        UIState(),
        "run.zip",
        struct,
        [str(third_cif)],
    )
    with ZipFile(zipname) as archive:
        appended_names = set(archive.namelist())
    assert appended_names == first_names | {"third_chisqd_3.cif"}
    assert not third_cif.exists()
    assert unrelated_cif.exists()
    assert len(anchors) == 2


def test_get_download_link_includes_animation_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch, app_cwd: Path
) -> None:
    """Animation HTML is archived and consumed only when trajectory saving is enabled."""
    monkeypatch.setattr(ui_files.st, "markdown", lambda *args, **kwargs: None)
    result_dir = app_cwd / "GALLOP_results" / "2026-Jan-02"
    result_dir.mkdir(parents=True)
    zipname = str(result_dir / "run.zip")
    (app_cwd / "Famotidine_GALLOP_Settings.json").write_text("{}", encoding="utf-8")
    (app_cwd / "plot_iter_3_both_anim.html").write_text("anim", encoding="utf-8")
    ui_files.get_download_link(
        0,
        0,
        zipname,
        SimpleNamespace(iteration=2),
        UIState(animate_structure=True),
        "run.zip",
        SimpleNamespace(name="Famotidine"),
        [],
    )
    with ZipFile(zipname) as archive:
        names = set(archive.namelist())
    assert "plot_iter_3_both_anim.html" in names
    assert not (app_cwd / "plot_iter_3_both_anim.html").exists()

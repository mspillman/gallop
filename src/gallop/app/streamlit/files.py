"""
Provides functions for the web app focussed on files
"""

import base64
import datetime
import logging
import os
from collections.abc import Sequence
from io import StringIO
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, Protocol, cast
from zipfile import ZIP_DEFLATED, ZipFile

import streamlit as st

import gallop
from gallop.config import (
    BackendSettings,
    CalculationSettings,
    LocalOptimiserSettings,
    ParticleSwarmSettings,
    RunControlSettings,
    RunSettings,
    StructureSettings,
    UIState,
    load_settings_document,
)
from gallop.core.crystal import Crystal
from gallop.result import RunResult

logger = logging.getLogger(__name__)


class UploadedFileLike(Protocol):
    """Structural view of one Streamlit uploaded file used by the file panel."""

    name: str

    def read(self) -> bytes:
        """Return the uploaded payload bytes."""
        ...


class FileSelection(NamedTuple):
    """Typed file-panel result read by attribute in the main app."""

    uploaded_files: Sequence[UploadedFileLike]
    sdi: str | None
    gpx: str | None
    out: str | None
    hkl: str | None
    ins: str | None
    cif: str | None
    json_settings: tuple[RunSettings, UIState, list[str]] | None
    zms: list[str]
    dbf: str | None
    load_settings_from_file: bool
    pawley_program: str
    clear_files: bool
    use_profile: bool
    step: int


class _SectionModel(Protocol):
    """Structural view of a pydantic settings section class."""

    model_fields: ClassVar[dict[str, Any]]


_SECTION_MODELS: dict[str, _SectionModel] = {
    "run": cast(_SectionModel, RunControlSettings),
    "structure": cast(_SectionModel, StructureSettings),
    "calculation": cast(_SectionModel, CalculationSettings),
    "optimiser": cast(_SectionModel, LocalOptimiserSettings),
    "pso": cast(_SectionModel, ParticleSwarmSettings),
    "backend": cast(_SectionModel, BackendSettings),
}


def _derive_field_sections() -> dict[str, tuple[str, str]]:
    """Map every run-settings field to its owning section from the pydantic models."""
    mapping: dict[str, tuple[str, str]] = {}
    for section, model in _SECTION_MODELS.items():
        for field_name in model.model_fields:
            if field_name in mapping:
                raise ValueError(
                    f"settings field {field_name!r} appears in multiple sections"
                )
            mapping[field_name] = (section, field_name)
    return mapping


_FIELD_SECTIONS = _derive_field_sections()
_UI_FIELDS = set(UIState.model_fields)
settings_labels = list(_FIELD_SECTIONS) + sorted(_UI_FIELDS)


def apply_selected_settings(
    run_settings: RunSettings,
    ui_state: UIState,
    uploaded_run: RunSettings,
    uploaded_ui: UIState,
    selection: list[str],
) -> tuple[RunSettings, UIState]:
    """Merge selected fields from an uploaded settings document into current models."""
    merged_run = run_settings.model_copy(deep=True)
    merged_ui = ui_state.model_copy(deep=True)
    for label in selection:
        mapping = _FIELD_SECTIONS.get(label)
        if mapping is not None:
            section_name, field_name = mapping
            setattr(
                getattr(merged_run, section_name),
                field_name,
                getattr(getattr(uploaded_run, section_name), field_name),
            )
        elif label in _UI_FIELDS:
            setattr(merged_ui, label, getattr(uploaded_ui, label))
    return merged_run, merged_ui


def _multi_file_uploader(
    label: str, file_types: list[str]
) -> Sequence[UploadedFileLike]:
    """Render a multi-file uploader and return the selected uploads.

    Streamlit's overloaded return type includes ``None`` even when
    ``accept_multiple_files`` is true; the documented multi-file contract is a
    list, so this wrapper narrows the result at the third-party boundary.
    """
    return cast(
        Sequence[UploadedFileLike],
        st.file_uploader(
            label,
            accept_multiple_files=True,
            type=file_types,
            key=None,
        ),
    )


def _render_source_controls() -> tuple[
    str,
    str,
    str | None,
    Sequence[UploadedFileLike],
    bool,
    bool,
    bool,
    int,
]:
    """Render source/program/profile controls and return their selected values."""
    col1, col2 = st.columns(2)
    with col1:
        file_source = st.radio(
            "Upload files or select from examples", ["Upload files", "Use examples"]
        )
    uploaded_files: Sequence[UploadedFileLike] = []
    example: str | None = None
    if file_source == "Use examples":
        pawley_program = "DASH"
        example = st.selectbox(
            "Select example structure", ["Famotidine form B", "Verapamil hydrochloride"]
        )
        clear_files = False
        load_settings_from_file = False
    else:
        with col2:
            pawley_program = st.radio(
                "Choose Pawley refinement program",
                ["DASH", "GSAS-II", "TOPAS (experimental)", "SHELX (experimental)"],
            )
            st.write("")
            st.write("")
            st.write("")
            st.write("")
        clear_files = False
        load_settings_from_file = False
    if pawley_program.lower() == "dash":
        with col1:
            use_profile = st.checkbox("Optimise using profile χ²", False)
            step = (
                int(st.number_input("Profile step size", min_value=1, value=1))
                if use_profile
                else 1
            )
    else:
        use_profile = False
        step = 1
    if file_source == "Upload files":
        uploader_specs = {
            "DASH": (
                "Upload DASH Pawley files and Z-matrices",
                ["zmatrix", "sdi", "hcv", "tic", "dsl", "pik", "dbf", "json"],
            ),
            "GSAS-II": (
                "Upload GSAS-II project file and Z-matrices",
                ["zmatrix", "gpx", "json", "dbf"],
            ),
            "TOPAS (experimental)": (
                "Upload TOPAS .out file and Z-matrices",
                ["zmatrix", "out", "json", "dbf"],
            ),
            "SHELX (experimental)": (
                "Upload SHELX .hkl file in HKLF 4 format and Z-matrices, plus "
                "either .ins or .cif containing cell and space group info",
                ["zmatrix", "ins", "hkl", "cif", "json", "dbf"],
            ),
        }
        label, file_types = uploader_specs[pawley_program]
        if pawley_program == "GSAS-II":
            st.warning(
                "GSAS-II .gpx files are Python pickle files, not plain data: "
                "opening one can execute arbitrary code. Only upload .gpx files "
                "from a trusted source."
            )
        uploaded_files = _multi_file_uploader(label, file_types)
        col1, col2 = st.columns([2, 2])
        with col1:
            clear_files = st.checkbox(
                "Remove uploaded files once no longer needed", value=True, key=None
            )
        with col2:
            load_settings_from_file = st.checkbox(
                "Load GALLOP settings from json", value=False, key=None
            )
        example = None
    return (
        file_source,
        pawley_program,
        example,
        uploaded_files,
        clear_files,
        load_settings_from_file,
        use_profile,
        step,
    )


def _store_uploads(
    uploaded_files: Sequence[UploadedFileLike],
) -> dict[str, Any]:
    """Write uploaded files into the CWD and classify them by suffix."""
    roles: dict[str, Any] = {
        "sdi": None,
        "gpx": None,
        "out": None,
        "hkl": None,
        "ins": None,
        "cif": None,
        "json": None,
        "dbf": None,
        "zms": [],
    }
    role_by_suffix = {
        ".sdi": "sdi",
        ".gpx": "gpx",
        ".out": "out",
        ".hkl": "hkl",
        ".ins": "ins",
        ".cif": "cif",
        ".json": "json",
        ".dbf": "dbf",
    }
    for upload in uploaded_files:
        raw_bytes = upload.read()
        name = upload.name
        if name.lower().endswith(".gpx"):
            with open(name, "wb") as binary_output:
                binary_output.write(raw_bytes)
        else:
            lines = StringIO(raw_bytes.decode("utf-8")).read().split("\r")
            with open(name, "w") as text_output:
                text_output.writelines(lines)
        suffix = Path(name).suffix.lower()
        if suffix == ".zmatrix":
            roles["zms"].append(name)
        elif suffix in role_by_suffix:
            roles[role_by_suffix[suffix]] = name
    return roles


def _example_paths(example: str | None) -> tuple[str | None, list[str]]:
    """Return packaged SDI and Z-matrix paths for one example structure."""
    filedir = os.path.dirname(gallop.__file__)
    if example == "Verapamil hydrochloride":
        return (
            os.path.join(filedir, "example_data", "Verap.sdi"),
            [
                os.path.join(filedir, "example_data", "CURHOM_1.zmatrix"),
                os.path.join(filedir, "example_data", "CURHOM_2_13_tors.zmatrix"),
            ],
        )
    if example == "Famotidine form B":
        return (
            os.path.join(filedir, "example_data", "Famotidine.sdi"),
            [os.path.join(filedir, "example_data", "FOGVIG03_1.zmatrix")],
        )
    return None, []


def _load_selected_settings(
    load_settings_from_file: bool,
    json_settings_path: str | None,
    selection: list[str],
) -> tuple[RunSettings, UIState, list[str]] | None:
    """Load and filter an uploaded JSON settings document when requested."""
    if not load_settings_from_file or json_settings_path is None:
        return None
    try:
        uploaded_run, uploaded_ui = load_settings_document(json_settings_path)
    except (OSError, ValueError) as exc:
        st.error(f"Could not load settings document {json_settings_path}: {exc}")
        return None
    return uploaded_run, uploaded_ui, list(selection)


def get_files() -> FileSelection:
    """Render file-source controls and return uploaded files, settings and parser selection."""
    (
        file_source,
        pawley_program,
        example,
        uploaded_files,
        clear_files,
        load_settings_from_file,
        use_profile,
        step,
    ) = _render_source_controls()
    selection: list[str] = []
    if load_settings_from_file:
        with st.expander(label="Choose settings to load", expanded=False):
            selection = st.multiselect(
                "", settings_labels, default=settings_labels, key="upload"
            )
    if file_source == "Upload files":
        roles = _store_uploads(uploaded_files)
    else:
        sdi_path, zm_paths = _example_paths(example)
        roles = {"sdi": sdi_path, "zms": zm_paths}
    json_settings = _load_selected_settings(
        load_settings_from_file, roles.get("json"), selection
    )
    return FileSelection(
        uploaded_files=uploaded_files,
        sdi=roles.get("sdi"),
        gpx=roles.get("gpx"),
        out=roles.get("out"),
        hkl=roles.get("hkl"),
        ins=roles.get("ins"),
        cif=roles.get("cif"),
        json_settings=json_settings,
        zms=roles.get("zms", []),
        dbf=roles.get("dbf"),
        load_settings_from_file=load_settings_from_file,
        pawley_program=pawley_program,
        clear_files=clear_files,
        use_profile=use_profile,
        step=step,
    )


def remove_uploaded_files(
    clear_files: bool, uploaded_files: Sequence[UploadedFileLike]
) -> None:
    """Delete uploaded temporary files when requested."""
    if clear_files:
        for u in uploaded_files:
            u.read()
            try:
                os.remove(u.name)
            except FileNotFoundError:
                name = u.name.replace(" ", "_")
                try:
                    os.remove(name)
                except FileNotFoundError:
                    logger.warning("Failed to remove file %s", name)


def get_zipname(
    struct: Crystal, run_settings: RunSettings, run: int
) -> tuple[str, str]:
    """Create the dated results directory and return the archive path and display name."""
    now = datetime.datetime.now()
    current_time = str(now.strftime("%H-%M"))
    zipname = (
        f"{struct.name}_run_{run + 1}_{current_time}_"
        f"{run_settings.pso.n_swarms}_swarms_"
        f"{run_settings.pso.swarm_size}_particles_"
        f"{run_settings.optimiser.optim.value}.zip"
    )
    zipname = zipname.replace(" ", "")
    if not os.path.exists("GALLOP_results"):
        os.mkdir("GALLOP_results")

    date = datetime.date.today().strftime("%Y-%b-%d")
    if not os.path.exists(os.path.join("GALLOP_results", date)):
        os.mkdir(os.path.join("GALLOP_results", date))
    zipname = os.path.join("GALLOP_results", date, zipname)
    filename = os.path.basename(zipname)
    return zipname, filename


def _append_archive_paths(archive: ZipFile, archive_paths: Sequence[str]) -> None:
    """Append existing result files to an archive and remove the originals."""
    for path in archive_paths:
        if os.path.exists(path):
            archive.write(path, arcname=os.path.basename(path))
            os.remove(path)


def get_download_link(
    run: int,
    i: int,
    zipname: str,
    result: RunResult,
    ui_state: UIState,
    filename: str,
    struct: Crystal,
    cif_paths: Sequence[str],
) -> None:
    """Append explicit result files to the run archive and render a download link."""
    archive_paths = list(cif_paths)
    if ui_state.animate_structure:
        archive_paths.insert(0, f"plot_iter_{result.iteration + 1}_both_anim.html")
    if i == 0 and run == 0:
        with ZipFile(zipname, "w") as archive:
            settings_file = struct.name + "_GALLOP_Settings.json"
            archive.write(settings_file, arcname=os.path.basename(settings_file))
            os.remove(settings_file)
            _append_archive_paths(archive, archive_paths)
    else:
        with ZipFile(zipname, "a", ZIP_DEFLATED) as archive:
            _append_archive_paths(archive, archive_paths)
    with open(os.path.join(os.getcwd(), zipname), "rb") as handle:
        file_bytes = handle.read()
    b64 = base64.b64encode(file_bytes).decode()
    href = (
        f'<a href="data:file/zip;base64,{b64}" '
        f"download='{filename}'>CIFs for run {run + 1}</a>"
    )
    st.markdown(href, unsafe_allow_html=True)

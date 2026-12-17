# coding: utf-8
"""
Provides functions for the web app focussed on files
"""

from collections.abc import Sequence
from io import StringIO
from typing import NamedTuple, Protocol, cast
import base64
import datetime
import logging
import os
from zipfile import ZipFile, ZIP_DEFLATED
import streamlit as st

import gallop
from gallop.config import RunSettings, UIState, load_settings_document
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
    """Typed file-panel result unpacked by the main app in fixed order."""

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


_FIELD_SECTIONS: dict[str, tuple[str, str]] = {
    "n_GALLOP_runs": ("run", "n_GALLOP_runs"),
    "n_GALLOP_iters": ("run", "n_GALLOP_iters"),
    "seed": ("run", "seed"),
    "device": ("run", "device"),
    "particle_division": ("run", "particle_division"),
    "temperature": ("structure", "temperature"),
    "ignore_H_atoms": ("structure", "ignore_H_atoms"),
    "include_PO": ("calculation", "include_PO"),
    "PO_axis": ("calculation", "PO_axis"),
    "reflection_percentage": ("calculation", "reflection_percentage"),
    "include_dw_factors": ("calculation", "include_dw_factors"),
    "percentage_cutoff": ("calculation", "percentage_cutoff"),
    "optim": ("optimiser", "optim"),
    "n_LO_iters": ("optimiser", "n_LO_iters"),
    "find_lr": ("optimiser", "find_lr"),
    "find_lr_auto_mult": ("optimiser", "find_lr_auto_mult"),
    "mult": ("optimiser", "mult"),
    "lr": ("optimiser", "lr"),
    "learning_rate_schedule": ("optimiser", "learning_rate_schedule"),
    "n_cooldown": ("optimiser", "n_cooldown"),
    "loss": ("optimiser", "loss"),
    "torsion_shadowing": ("optimiser", "torsion_shadowing"),
    "Z_prime": ("optimiser", "Z_prime"),
    "shadow_iters": ("optimiser", "shadow_iters"),
    "restraint_weight_type": ("optimiser", "restraint_weight_type"),
    "restraints": ("optimiser", "restraints"),
    "n_swarms": ("pso", "n_swarms"),
    "swarm_size": ("pso", "swarm_size"),
    "global_update": ("pso", "global_update"),
    "global_update_freq": ("pso", "global_update_freq"),
    "randomise_worst": ("pso", "randomise_worst"),
    "randomise_percentage": ("pso", "randomise_percentage"),
    "randomise_freq": ("pso", "randomise_freq"),
    "c1": ("pso", "c1"),
    "c2": ("pso", "c2"),
    "inertia": ("pso", "inertia"),
    "inertia_bounds": ("pso", "inertia_bounds"),
    "limit_velocity": ("pso", "limit_velocity"),
    "vmax": ("pso", "vmax"),
    "inertia_type": ("pso", "inertia_type"),
    "pso_representation": ("pso", "pso_representation"),
    "pso_quat_correct": ("pso", "pso_quat_correct"),
    "pso_haar_init": ("pso", "pso_haar_init"),
    "pso_asu": ("pso", "pso_asu"),
    "pso_perm": ("pso", "pso_perm"),
    "pso_clamp_frac": ("pso", "pso_clamp_frac"),
    "backend": ("backend", "backend"),
    "geometry_backend": ("backend", "geometry_backend"),
    "intensities_backend": ("backend", "intensities_backend"),
    "triton_block_s": ("backend", "triton_block_s"),
    "allow_compile": ("backend", "allow_compile"),
    "compile_mode": ("backend", "compile_mode"),
}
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


def get_files() -> FileSelection:
    """Render file-source controls and return uploaded files, settings and parser selection."""
    # Upload files using uploader or select from examples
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
    if pawley_program.lower() == "dash":
        with col1:
            use_profile = st.checkbox("Optimise using profile χ²", False)
            if use_profile:
                step = st.number_input("Profile step size", min_value=1, value=1)
            else:
                step = 1
    else:
        use_profile = False
        step = 1
    if file_source == "Upload files":
        if pawley_program == "DASH":
            uploaded_files = _multi_file_uploader(
                "Upload DASH Pawley files and \
                                    Z-matrices",
                ["zmatrix", "sdi", "hcv", "tic", "dsl", "pik", "dbf", "json"],
            )
        elif pawley_program == "GSAS-II":
            st.warning(
                "GSAS-II .gpx files are Python pickle files, not plain data: "
                "opening one can execute arbitrary code. Only upload .gpx files "
                "from a trusted source."
            )
            uploaded_files = _multi_file_uploader(
                "Upload GSAS-II project file and\
                                    Z-matrices",
                ["zmatrix", "gpx", "json", "dbf"],
            )
        elif pawley_program == "TOPAS (experimental)":
            uploaded_files = _multi_file_uploader(
                "Upload TOPAS .out file and\
                                    Z-matrices",
                ["zmatrix", "out", "json", "dbf"],
            )
        else:
            uploaded_files = _multi_file_uploader(
                "Upload SHELX .hkl file in HKLF 4\
                                    format and Z-matrices, plus either .ins or \
                                    .cif containing cell and space group info",
                ["zmatrix", "ins", "hkl", "cif", "json", "dbf"],
            )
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

    selection: list[str] = []
    if load_settings_from_file:
        with st.expander(label="Choose settings to load", expanded=False):
            selection = st.multiselect(
                "", settings_labels, default=settings_labels, key="upload"
            )

    sdi: str | None = None
    gpx: str | None = None
    out: str | None = None
    dbf: str | None = None
    hkl: str | None = None
    ins: str | None = None
    cif: str | None = None
    json_settings_path: str | None = None
    zms: list[str] = []
    if file_source == "Upload files":
        if len(uploaded_files) > 0:
            for u in uploaded_files:
                raw_bytes = u.read()
                name = u.name
                if ".gpx" in name:
                    with open(name, "wb") as binary_output:
                        binary_output.write(raw_bytes)
                else:
                    lines = StringIO(raw_bytes.decode("utf-8")).read().split("\r")
                    with open(name, "w") as text_output:
                        text_output.writelines(lines)
                if ".sdi" in name:
                    sdi = name
                if ".zmatrix" in name:
                    zms.append(name)
                if ".gpx" in name:
                    gpx = name
                if ".out" in name:
                    out = name
                if ".json" in name:
                    json_settings_path = name
                if ".dbf" in name:
                    dbf = name
                if ".hkl" in name:
                    hkl = name
                if ".ins" in name:
                    ins = name
                if ".cif" in name:
                    cif = name

    else:
        filedir = os.path.dirname(gallop.__file__)
        if example == "Verapamil hydrochloride":
            sdi = os.path.join(filedir, "example_data", "Verap.sdi")
            zms = [
                os.path.join(filedir, "example_data", "CURHOM_1.zmatrix"),
                os.path.join(filedir, "example_data", "CURHOM_2_13_tors.zmatrix"),
            ]
        elif example == "Famotidine form B":
            sdi = os.path.join(filedir, "example_data", "Famotidine.sdi")
            zms = [os.path.join(filedir, "example_data", "FOGVIG03_1.zmatrix")]

    typed_json_settings: tuple[RunSettings, UIState, list[str]] | None = None
    if load_settings_from_file and json_settings_path is not None:
        try:
            uploaded_run, uploaded_ui = load_settings_document(json_settings_path)
            typed_json_settings = (uploaded_run, uploaded_ui, list(selection))
        except (OSError, ValueError) as exc:
            st.error(f"Could not load settings document {json_settings_path}: {exc}")

    return FileSelection(
        uploaded_files=uploaded_files,
        sdi=sdi,
        gpx=gpx,
        out=out,
        hkl=hkl,
        ins=ins,
        cif=cif,
        json_settings=typed_json_settings,
        zms=zms,
        dbf=dbf,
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
    zipname = f"{struct.name}_run_{run + 1}_{current_time}_\
            {run_settings.pso.n_swarms}_swarms_\
            {run_settings.pso.swarm_size}_particles_\
            {run_settings.optimiser.optim.value}.zip"
    zipname = zipname.replace(" ", "")
    if not os.path.exists("GALLOP_results"):
        os.mkdir("GALLOP_results")

    date = datetime.date.today().strftime("%Y-%b-%d")
    if not os.path.exists(os.path.join("GALLOP_results", date)):
        os.mkdir(os.path.join("GALLOP_results", date))
    zipname = os.path.join("GALLOP_results", date, zipname)
    filename = os.path.basename(zipname)
    return zipname, filename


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
    if i == 0 and run == 0:
        zipObj = ZipFile(zipname, "w")
        settings_file = struct.name + "_GALLOP_Settings.json"
        zipObj.write(settings_file, arcname=os.path.basename(settings_file))
        os.remove(settings_file)
    else:
        zipObj = ZipFile(zipname, "a", ZIP_DEFLATED)
    archive_paths = list(cif_paths)
    if ui_state.animate_structure:
        archive_paths.insert(0, f"plot_iter_{result.iteration + 1}_both_anim.html")
    for path in archive_paths:
        if os.path.exists(path):
            zipObj.write(path, arcname=os.path.basename(path))
            os.remove(path)
    zipObj.close()

    with open(os.path.join(os.getcwd(), zipname), "rb") as handle:
        file_bytes = handle.read()
        b64 = base64.b64encode(file_bytes).decode()
        href = f"<a href=\"data:file/zip;base64,{b64}\
                \" download='{filename}'>\
                CIFs for run {run + 1}</a>"
        st.markdown(href, unsafe_allow_html=True)

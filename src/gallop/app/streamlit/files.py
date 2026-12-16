# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""
Provides functions for the web app focussed on files
"""

from typing import Any
import logging
import streamlit as st

from gallop.api.results import RunResult
from gallop.config import RunSettings, UIState, load_settings_document
from io import StringIO
import os
import gallop
import datetime
from zipfile import ZipFile, ZIP_DEFLATED
import base64
import glob

logger = logging.getLogger(__name__)

settings_labels = [
    "structure_name",
    "n_GALLOP_iters",
    "seed",
    "optim",
    "n_LO_iters",
    "ignore_H_atoms",
    "device",
    "particle_division",
    "include_PO",
    "PO_axis",
    "find_lr",
    "find_lr_auto_mult",
    "mult",
    "learning_rate_schedule",
    "n_cooldown",
    "loss",
    "reflection_percentage",
    "include_dw_factors",
    "memory_opt",
    "percentage_cutoff",
    "torsion_shadowing",
    "Z_prime",
    "shadow_iters",
    "n_swarms",
    "swarm_size",
    "global_update",
    "global_update_freq",
    "randomise_worst",
    "randomise_percentage",
    "randomise_freq",
    "c1",
    "c2",
    "inertia",
    "inertia_bounds",
    "limit_velocity",
    "vmax",
    "lr",
]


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


def get_files() -> list[Any]:
    """Render file-source controls and return uploaded files, settings and parser selection."""
    # Upload files using uploader or select from examples
    col1, col2 = st.columns(2)
    with col1:
        file_source = st.radio(
            "Upload files or select from examples", ["Upload files", "Use examples"]
        )
    if file_source == "Use examples":
        pawley_program = "DASH"
        example = st.selectbox(
            "Select example structure", ["Famotidine form B", "Verapamil hydrochloride"]
        )
        uploaded_files = []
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
            uploaded_files = st.file_uploader(
                "Upload DASH Pawley files and \
                                    Z-matrices",
                accept_multiple_files=True,
                type=["zmatrix", "sdi", "hcv", "tic", "dsl", "pik", "dbf", "json"],
                key=None,
            )
        elif pawley_program == "GSAS-II":
            st.warning(
                "GSAS-II .gpx files are Python pickle files, not plain data: "
                "opening one can execute arbitrary code. Only upload .gpx files "
                "from a trusted source."
            )
            uploaded_files = st.file_uploader(
                "Upload GSAS-II project file and\
                                    Z-matrices",
                accept_multiple_files=True,
                type=["zmatrix", "gpx", "json", "dbf"],
                key=None,
            )
        elif pawley_program == "TOPAS (experimental)":
            uploaded_files = st.file_uploader(
                "Upload TOPAS .out file and\
                                    Z-matrices",
                accept_multiple_files=True,
                type=["zmatrix", "out", "json", "dbf"],
                key=None,
            )
        else:
            uploaded_files = st.file_uploader(
                "Upload SHELX .hkl file in HKLF 4\
                                    format and Z-matrices, plus either .ins or \
                                    .cif containing cell and space group info",
                accept_multiple_files=True,
                type=["zmatrix", "ins", "hkl", "cif", "json", "dbf"],
                key=None,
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

    if load_settings_from_file:
        with st.expander(label="Choose settings to load", expanded=False):
            selection = st.multiselect(
                "", settings_labels, default=settings_labels, key="upload"
            )

    sdi = None
    gpx = None
    out = None
    dbf = None
    hkl = None
    ins = None
    cif = None
    json_settings = None
    zms = []
    if file_source == "Upload files":
        if len(uploaded_files) > 0:
            for u in uploaded_files:
                data = u.read()
                name = u.name
                if ".gpx" in name:
                    data = bytearray(data)
                    with open(name, "wb") as output:
                        output.write(data)
                else:
                    data = StringIO(data.decode("utf-8")).read().split("\r")
                    with open(name, "w") as output:
                        output.writelines(data)
                    output.close()
                if ".sdi" in name:
                    sdi = name
                if ".zmatrix" in name:
                    zms.append(name)
                if ".gpx" in name:
                    gpx = name
                if ".out" in name:
                    out = name
                if ".json" in name:
                    json_settings = name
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
    if load_settings_from_file and json_settings is not None:
        try:
            uploaded_run, uploaded_ui = load_settings_document(json_settings)
            typed_json_settings = (uploaded_run, uploaded_ui, list(selection))
        except (OSError, ValueError) as exc:
            st.error(f"Could not load settings document {json_settings}: {exc}")
    json_settings = typed_json_settings

    return [
        uploaded_files,
        sdi,
        gpx,
        out,
        hkl,
        ins,
        cif,
        json_settings,
        zms,
        dbf,
        load_settings_from_file,
        pawley_program,
        clear_files,
        use_profile,
        step,
    ]


def remove_uploaded_files(clear_files: Any, uploaded_files: Any) -> None:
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


def get_zipname(struct: Any, run_settings: RunSettings, run: int) -> tuple[str, str]:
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
    filename = zipname.split(date)[1].strip("\\").strip("_")
    return zipname, filename


def get_download_link(
    run: int,
    i: int,
    zipname: str,
    result: RunResult,
    run_settings: RunSettings,
    ui_state: UIState,
    filename: str,
    struct: Any,
) -> str:
    """Append result files to the run archive and render a download link."""
    if i == 0 and run == 0:
        zipObj = ZipFile(zipname, "w")
        settings_file = struct.name + "_GALLOP_Settings.json"
        zipObj.write(settings_file)
        os.remove(settings_file)
    else:
        zipObj = ZipFile(zipname, "a", ZIP_DEFLATED)
    del run_settings
    if ui_state.animate_structure:
        html = f"plot_iter_{result.iteration + 1}_both_anim.html"
        zipObj.write(html)
        os.remove(html)

    for fn in glob.iglob("*_chisqd_*"):
        zipObj.write(fn)
        os.remove(fn)
    zipObj.close()

    with open(os.path.join(os.getcwd(), zipname), "rb") as f:
        file_bytes = f.read()
        b64 = base64.b64encode(file_bytes).decode()
        href = f"<a href=\"data:file/zip;base64,{b64}\
                \" download='{filename}'>\
                CIFs for run {run + 1}</a>"
        st.markdown(href, unsafe_allow_html=True)
    f.close()

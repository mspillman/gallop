"""
Provides functions for the web app for working with gallop structures
"""

import os

from gallop.config import RunRequest, RunSettings, UIState
from gallop.core.crystal import Crystal
from gallop.core.restraints import RESTRAINT_ATOM_COUNTS


def get_name(
    ui_state: UIState,
    pawley_program: str,
    sdi: str | None,
    gpx: str | None,
    out: str | None,
    cif: str | None,
    ins: str | None,
) -> str:
    """Derive the structure name from UI state or the input filename."""
    name = ui_state.structure_name
    if name == "Enter_structure_name" or len(name) == 0:
        if pawley_program == "DASH":
            structure_name = os.path.split(sdi or "")[-1].split(".sdi")[0]
        elif pawley_program == "GSAS-II":
            structure_name = os.path.split(gpx or "")[-1].split(".gpx")[0]
        elif pawley_program == "TOPAS (experimental)":
            structure_name = os.path.split(out or "")[-1].split(".out")[0]
        else:
            if cif is None and ins is None:
                raise ValueError(
                    "You must supply cell and space group info via a cif or ins file"
                )
            if cif is not None:
                structure_name = os.path.split(cif)[-1].split(".cif")[0]
            else:
                structure_name = os.path.split(ins or "")[-1].split(".ins")[0]
        name = structure_name
    return name


def build_run_request(
    run_settings: RunSettings,
    ui_state: UIState,
    pawley_program: str,
    sdi: str | None,
    gpx: str | None,
    out: str | None,
    cif: str | None,
    ins: str | None,
    hkl: str | None,
    zms: list[str],
    *,
    use_profile: bool,
    step: int,
    dbf: str | None,
) -> RunRequest:
    """Translate selected UI inputs and typed settings into one Runner request.

    GSAS-II ``.gpx`` inputs are Python pickle streams, so opening an untrusted
    ``.gpx`` file can execute arbitrary code; only trusted files should be used.
    The UI writes result CIFs explicitly for archiving, so automatic CIF saving
    inside the minimiser is disabled.
    """
    name = get_name(ui_state, pawley_program, sdi, gpx, out, cif, ins)
    percentage_cutoff: float | None = run_settings.calculation.percentage_cutoff
    if pawley_program == "DASH":
        if sdi is None:
            raise ValueError("DASH input requires a .sdi file")
        data_file, source, hkl_file = sdi, "DASH", None
    elif pawley_program == "GSAS-II":
        if gpx is None:
            raise ValueError("GSAS-II input requires a .gpx file")
        data_file, source, hkl_file = gpx, "GSAS", None
    elif pawley_program == "TOPAS (experimental)":
        if out is None:
            raise ValueError("TOPAS input requires an .out file")
        data_file, source, hkl_file = out, "TOPAS", None
    else:
        if cif is not None:
            data_file = cif
        elif ins is not None:
            data_file = ins
        else:
            raise ValueError("SHELX input requires a .cif or .ins file")
        source, hkl_file, percentage_cutoff = "SHELX", hkl, None
    return RunRequest(
        settings=run_settings,
        data_file=data_file,
        source=source,
        zmatrices=list(zms),
        hkl_file=hkl_file,
        name=name,
        percentage_cutoff=percentage_cutoff,
        profile=use_profile,
        step=step,
        save_trajectories=ui_state.animate_structure,
        save_cif=False,
        mdb_file=dbf,
        use_progress_bar=False,
        verbose=False,
    )


_RESTRAINT_FIELD_COUNTS = {
    restraint_type: count + 2 for restraint_type, count in RESTRAINT_ATOM_COUNTS.items()
}


def _parse_ui_restraint(
    fields: list[str], restraint_type: str
) -> dict[str, str | float]:
    """Validate one comma-separated UI restraint row and return its specification."""
    expected = _RESTRAINT_FIELD_COUNTS[restraint_type]
    if len(fields) != expected:
        raise ValueError(
            f"{restraint_type} restraint requires {expected} fields "
            f"(atom labels, value, weight); got {len(fields)}: {', '.join(fields)}"
        )
    if any(not field for field in fields):
        raise ValueError(
            f"{restraint_type} restraint fields must not be empty: {', '.join(fields)}"
        )
    try:
        value = float(fields[-2])
        weight = float(fields[-1])
    except ValueError as exc:
        raise ValueError(
            f"{restraint_type} restraint value and weight must be numbers: "
            f"{', '.join(fields)}"
        ) from exc
    restraint: dict[str, str | float] = {"type": restraint_type}
    for index in range(expected - 2):
        restraint[f"atom{index + 1}"] = fields[index]
    restraint["value"] = value
    restraint["weight"] = weight
    return restraint


def _add_ui_restraint(struct: Crystal, fields: list[str], restraint_type: str) -> None:
    """Parse one comma-separated UI restraint string and add it to the structure."""
    struct.add_restraint(_parse_ui_restraint(fields, restraint_type))


def apply_ui_restraints(struct: Crystal, ui_state: UIState) -> None:
    """Apply validated UI restraint rows to the Crystal before minimisation."""
    groups = (
        (ui_state.use_distance_restraints, ui_state.distance_restraints, "distance"),
        (ui_state.use_angle_restraints, ui_state.angle_restraints, "angle"),
        (ui_state.use_torsion_restraints, ui_state.torsion_restraints, "torsion"),
    )
    for enabled, rows, restraint_type in groups:
        if not enabled or rows is None:
            continue
        for raw in rows.values():
            fields = [part.strip() for part in raw.replace(" ", "").split(",")]
            if fields and fields != [""]:
                _add_ui_restraint(struct, fields, restraint_type)

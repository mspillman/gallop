"""CIF reading and writing helpers backed by gemmi and pydantic IO records."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, cast

import gemmi
import numpy as np
from pymatgen.core.lattice import Lattice

from gallop.core.space_group import (
    ResolvedSpaceGroup,
    space_group_from_cif_metadata,
)
from gallop.io.cif_writer import (
    DASHCifWriter,
    append_cif_loop,
    attach_cif_comments,
)
from gallop.io.models import CifAtomSite, CifData

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal

__all__ = [
    "CifAtomSite",
    "CifData",
    "DASHCifWriter",
    "get_cif_atomic_coords_and_species",
    "read_cif_data",
    "render_cif_data",
    "resolve_cif_space_group",
    "write_cif_data",
]

logger = logging.getLogger(__name__)

_NUMBER_PATTERN = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:\((\d+)\))?(?:[eE]([+-]?\d+))?(?:\((\d+)\))?$"
)


def _clean_cif_value(raw: str) -> str:
    """Strip CIF quoting and whitespace from a raw gemmi value."""
    return gemmi.cif.as_string(raw).strip()


def _is_missing(raw: str | None) -> bool:
    """Return whether a CIF token is missing, null or an empty string."""
    if raw is None:
        return True
    cleaned = _clean_cif_value(raw)
    return cleaned in {"", ".", "?"}


def _parse_number(
    raw: str | None,
    *,
    filename: str,
    tag: str,
    required: bool = True,
) -> tuple[float, float | None] | None:
    """Parse a CIF numeric token with optional parenthesised ESD."""
    if _is_missing(raw):
        if required:
            raise ValueError(f"{filename}: missing required CIF value {tag}")
        return None
    assert raw is not None
    text = _clean_cif_value(raw)
    match = _NUMBER_PATTERN.match(text)
    if match is None:
        raise ValueError(f"{filename}: malformed numeric CIF value {tag}={text!r}")
    mantissa = match.group(1)
    exponent_text = match.group(3) or "0"
    exponent = int(exponent_text)
    value = float(mantissa) * (10.0**exponent)
    if not np.isfinite(value):
        raise ValueError(f"{filename}: non-finite numeric CIF value {tag}={text!r}")
    esd_digits = match.group(2) or match.group(4)
    if match.group(2) is not None and match.group(4) is not None:
        raise ValueError(f"{filename}: malformed numeric CIF value {tag}={text!r}")
    esd: float | None = None
    if esd_digits is not None:
        decimal_places = len(mantissa.split(".", 1)[1]) if "." in mantissa else 0
        esd = int(esd_digits) * (10.0 ** (exponent - decimal_places))
    return value, esd


def _scalar(block: gemmi.cif.Block, tag: str) -> str | None:
    """Return a scalar CIF item value or None when the tag is absent."""
    item = block.find_pair_item(tag)
    if item is None:
        return None
    pair = cast(tuple[str, str], item.pair)
    return pair[1]


def _loop_column(block: gemmi.cif.Block, tag: str) -> list[str] | None:
    """Return all raw values for one loop column or None when absent."""
    column = block.find_values(tag)
    if column is None:
        return None
    values = list(column)
    if not values:
        return None
    return [str(value) for value in values]


def _first_scalar(block: gemmi.cif.Block, tags: tuple[str, ...]) -> str | None:
    """Return the first present scalar tag from a list of aliases."""
    for tag in tags:
        value = _scalar(block, tag)
        if value is not None and not _is_missing(value):
            return value
    return None


def read_cif_data(filename: str) -> CifData:
    """Read one CIF block into a validated pydantic CIF data record."""
    try:
        document = gemmi.cif.read_file(filename)
    except Exception as exc:  # gemmi raises ValueError/RuntimeError variants
        raise ValueError(f"{filename}: could not parse CIF: {exc}") from exc
    if len(document) == 0:
        raise ValueError(f"{filename}: CIF contains no data blocks")
    block = document[0]
    cell_values: list[float] = []
    cell_esds: list[float | None] = []
    for tag in (
        "_cell_length_a",
        "_cell_length_b",
        "_cell_length_c",
        "_cell_angle_alpha",
        "_cell_angle_beta",
        "_cell_angle_gamma",
    ):
        parsed = _parse_number(_scalar(block, tag), filename=filename, tag=tag)
        assert parsed is not None
        cell_values.append(parsed[0])
        cell_esds.append(parsed[1])
    space_group_name_raw = _first_scalar(
        block,
        (
            "_symmetry_space_group_name_H-M",
            "_space_group_name_H-M_alt",
            "_space_group_name_H-M",
        ),
    )
    space_group_name = (
        _clean_cif_value(space_group_name_raw)
        if space_group_name_raw is not None
        else None
    )
    sg_number_raw = _first_scalar(
        block,
        (
            "_symmetry_Int_Tables_number",
            "_space_group_IT_number",
        ),
    )
    space_group_number: int | None = None
    if sg_number_raw is not None:
        parsed_number = _parse_number(
            sg_number_raw,
            filename=filename,
            tag="_symmetry_Int_Tables_number",
        )
        assert parsed_number is not None
        space_group_number = int(round(parsed_number[0]))
        if abs(parsed_number[0] - space_group_number) > 1e-9:
            raise ValueError(f"{filename}: space-group number must be an integer")
    hall_symbol_raw = _first_scalar(
        block,
        (
            "_symmetry_space_group_name_Hall",
            "_space_group_name_Hall",
            "_symmetry_space_group_name_hall",
        ),
    )
    space_group_hall_symbol = (
        _clean_cif_value(hall_symbol_raw) if hall_symbol_raw is not None else None
    )
    setting_raw = _first_scalar(
        block,
        ("_space_group.IT_coordinate_system_code",),
    )
    space_group_setting_raw = (
        _clean_cif_value(setting_raw) if setting_raw is not None else None
    )
    symmetry_ops_raw = None
    for tag in (
        "_symmetry_equiv_pos_as_xyz",
        "_space_group_symop_operation_xyz",
    ):
        symmetry_ops_raw = _loop_column(block, tag)
        if symmetry_ops_raw is not None:
            break
    symmetry_ops = (
        tuple(_clean_cif_value(value) for value in symmetry_ops_raw)
        if symmetry_ops_raw is not None
        else ()
    )
    wavelength_parsed = _parse_number(
        _first_scalar(
            block,
            (
                "_diffrn_radiation_wavelength",
                "_wavelength_wavelength",
            ),
        ),
        filename=filename,
        tag="_diffrn_radiation_wavelength",
        required=False,
    )
    temperature_parsed = _parse_number(
        _first_scalar(block, ("_diffrn_ambient_temperature",)),
        filename=filename,
        tag="_diffrn_ambient_temperature",
        required=False,
    )
    atom_sites = _read_atom_sites(block, filename=filename)
    cell_tuple = cast(
        tuple[float, float, float, float, float, float], tuple(cell_values)
    )
    space_group_setting = space_group_setting_raw
    if (
        space_group_number is not None
        or space_group_name is not None
        or space_group_hall_symbol is not None
        or space_group_setting is not None
        or symmetry_ops
    ):
        lattice = Lattice.from_parameters(*cell_tuple)
        try:
            resolved_space_group = space_group_from_cif_metadata(
                it_number=space_group_number,
                hermann_mauguin=space_group_name,
                hall_symbol=space_group_hall_symbol,
                setting=space_group_setting,
                symmetry_operations=symmetry_ops,
                lattice=lattice,
            )
        except ValueError as exc:
            raise ValueError(f"{filename}: {exc}") from exc
        if space_group_setting is None and resolved_space_group.choice:
            space_group_setting = resolved_space_group.choice
    return CifData(
        block_name=block.name,
        cell=cell_tuple,
        cell_esds=tuple(cell_esds),
        space_group_name=space_group_name,
        space_group_number=space_group_number,
        space_group_hall_symbol=space_group_hall_symbol,
        space_group_setting=space_group_setting,
        symmetry_operations=symmetry_ops,
        atom_sites=atom_sites,
        wavelength=None if wavelength_parsed is None else wavelength_parsed[0],
        temperature=None if temperature_parsed is None else temperature_parsed[0],
    )


def _read_atom_sites(
    block: gemmi.cif.Block, *, filename: str
) -> tuple[CifAtomSite, ...]:
    """Read atom-site loops from a gemmi block into validated pydantic sites."""
    type_symbols = _loop_column(block, "_atom_site_type_symbol")
    x_column = _loop_column(block, "_atom_site_fract_x")
    y_column = _loop_column(block, "_atom_site_fract_y")
    z_column = _loop_column(block, "_atom_site_fract_z")
    if (
        x_column is None
        and y_column is None
        and z_column is None
        and type_symbols is None
    ):
        return ()
    for name, column in (
        ("_atom_site_type_symbol", type_symbols),
        ("_atom_site_fract_x", x_column),
        ("_atom_site_fract_y", y_column),
        ("_atom_site_fract_z", z_column),
    ):
        if column is None:
            raise ValueError(f"{filename}: atom-site loop is missing {name}")
    assert type_symbols is not None
    assert x_column is not None and y_column is not None and z_column is not None
    n_sites = len(type_symbols)
    for name, column in (
        ("_atom_site_fract_x", x_column),
        ("_atom_site_fract_y", y_column),
        ("_atom_site_fract_z", z_column),
    ):
        if len(column) != n_sites:
            raise ValueError(
                f"{filename}: atom-site column {name} length {len(column)} "
                f"does not match {n_sites} sites"
            )
    labels = _loop_column(block, "_atom_site_label")
    occupancies = _loop_column(block, "_atom_site_occupancy")
    b_iso = _loop_column(block, "_atom_site_B_iso_or_equiv")
    u_iso = _loop_column(block, "_atom_site_U_iso_or_equiv")
    optional_columns = {
        "_atom_site_label": labels,
        "_atom_site_occupancy": occupancies,
        "_atom_site_B_iso_or_equiv": b_iso,
        "_atom_site_U_iso_or_equiv": u_iso,
    }
    for name, column in optional_columns.items():
        if column is not None and len(column) != n_sites:
            raise ValueError(
                f"{filename}: atom-site column {name} length {len(column)} "
                f"does not match {n_sites} sites"
            )
    sites: list[CifAtomSite] = []
    for index in range(n_sites):
        type_symbol = _clean_cif_value(type_symbols[index])
        if _is_missing(type_symbol):
            raise ValueError(f"{filename}: atom site {index + 1} has no type symbol")
        parsed_x = _parse_number(
            x_column[index],
            filename=filename,
            tag="_atom_site_fract_x",
        )
        parsed_y = _parse_number(
            y_column[index],
            filename=filename,
            tag="_atom_site_fract_y",
        )
        parsed_z = _parse_number(
            z_column[index],
            filename=filename,
            tag="_atom_site_fract_z",
        )
        assert parsed_x is not None and parsed_y is not None and parsed_z is not None
        occupancy_value = 1.0
        occupancy_esd: float | None = None
        if occupancies is not None:
            parsed_occ = _parse_number(
                occupancies[index],
                filename=filename,
                tag="_atom_site_occupancy",
                required=False,
            )
            if parsed_occ is not None:
                occupancy_value, occupancy_esd = parsed_occ
        b_value: float | None = None
        b_esd: float | None = None
        if b_iso is not None:
            parsed_b = _parse_number(
                b_iso[index],
                filename=filename,
                tag="_atom_site_B_iso_or_equiv",
                required=False,
            )
            if parsed_b is not None:
                b_value, b_esd = parsed_b
        u_value: float | None = None
        u_esd: float | None = None
        if u_iso is not None:
            parsed_u = _parse_number(
                u_iso[index],
                filename=filename,
                tag="_atom_site_U_iso_or_equiv",
                required=False,
            )
            if parsed_u is not None:
                u_value, u_esd = parsed_u
        label = None
        if labels is not None and not _is_missing(labels[index]):
            label = _clean_cif_value(labels[index])
        sites.append(
            CifAtomSite(
                label=label,
                type_symbol=type_symbol,
                fract_x=parsed_x[0],
                fract_y=parsed_y[0],
                fract_z=parsed_z[0],
                fract_x_esd=parsed_x[1],
                fract_y_esd=parsed_y[1],
                fract_z_esd=parsed_z[1],
                occupancy=occupancy_value,
                occupancy_esd=occupancy_esd,
                b_iso=b_value,
                b_iso_esd=b_esd,
                u_iso=u_value,
                u_iso_esd=u_esd,
            )
        )
    return tuple(sites)


def resolve_cif_space_group(cif: CifData) -> ResolvedSpaceGroup:
    """Resolve the space-group setting stored in a parsed CIF record.

    Args:
        cif: Validated CIF record carrying cell, number, H-M name, Hall symbol
            and/or explicit symmetry operations.

    Returns:
        The setting-aware :class:`ResolvedSpaceGroup` in the CIF cell basis.

    Raises:
        ValueError: If the CIF space-group metadata are unknown or inconsistent.
    """
    lattice = Lattice.from_parameters(*cif.cell)
    return space_group_from_cif_metadata(
        it_number=cif.space_group_number,
        hermann_mauguin=cif.space_group_name,
        hall_symbol=cif.space_group_hall_symbol,
        setting=cif.space_group_setting,
        symmetry_operations=cif.symmetry_operations,
        lattice=lattice,
    )


def get_cif_atomic_coords_and_species(
    crystal: Crystal, filename: str, add_cif_dw_factors: bool = True
) -> None:
    """Read a CIF and add fractional atomic coordinates and species to a crystal."""
    logger.warning("Ensure that CIF and structure fit files are in the same setting")
    cif = read_cif_data(filename)
    if not cif.atom_sites:
        raise ValueError(f"{filename}: CIF contains no atom sites")
    sites = cif.atom_sites
    crystal.cif_species = [site.type_symbol for site in sites]
    crystal.cif_frac_coords = np.asarray(
        [[site.fract_x, site.fract_y, site.fract_z] for site in sites],
        dtype=np.float64,
    )
    crystal.cif_occus = np.asarray([site.occupancy for site in sites], dtype=np.float64)
    if add_cif_dw_factors:
        crystal.cif_dw_factors = {}
        for site in sites:
            if site.type_symbol not in crystal.cif_dw_factors:
                crystal.cif_dw_factors[site.type_symbol] = (
                    6.0 if site.type_symbol == "H" else 3.0
                )
    if crystal.ignore_H_atoms:
        no_h_coords: list[list[float]] = []
        no_h_species: list[str] = []
        no_h_occus: list[float] = []
        for site in sites:
            if site.type_symbol != "H":
                no_h_species.append(site.type_symbol)
                no_h_coords.append([site.fract_x, site.fract_y, site.fract_z])
                no_h_occus.append(site.occupancy)
        if not no_h_coords:
            raise ValueError(f"{filename}: CIF contains no non-hydrogen atoms")
        crystal.cif_species_no_H = no_h_species
        crystal.cif_frac_coords_no_H = np.asarray(no_h_coords, dtype=np.float64)
        crystal.cif_occus_no_H = np.asarray(no_h_occus, dtype=np.float64)


def _format_esd_number(value: float, esd: float | None) -> str:
    """Format a number with an optional parenthesised standard uncertainty."""
    if esd is None or esd <= 0.0:
        return f"{value:.12g}"
    decimals = max(0, -int(np.floor(np.log10(esd))))
    digits = int(round(esd * (10.0**decimals)))
    if digits <= 0:
        return f"{value:.{decimals}f}"
    return f"{value:.{decimals}f}({digits})"


def render_cif_data(data: CifData, comments: str | None = None) -> str:
    """Render a validated CifData record into CIF text using a gemmi document."""
    document = gemmi.cif.Document()
    block = document.add_new_block(data.block_name)
    cell_tags = (
        "_cell_length_a",
        "_cell_length_b",
        "_cell_length_c",
        "_cell_angle_alpha",
        "_cell_angle_beta",
        "_cell_angle_gamma",
    )
    for index, (tag, value) in enumerate(zip(cell_tags, data.cell)):
        block.set_pair(tag, _format_esd_number(value, data.cell_esds[index]))
    if data.space_group_name is not None:
        block.set_pair(
            "_symmetry_space_group_name_H-M",
            gemmi.cif.quote(data.space_group_name),
        )
    if data.space_group_number is not None:
        block.set_pair("_symmetry_Int_Tables_number", str(data.space_group_number))
    if data.space_group_hall_symbol is not None:
        block.set_pair(
            "_space_group_name_Hall", gemmi.cif.quote(data.space_group_hall_symbol)
        )
    if data.space_group_setting is not None:
        block.set_pair(
            "_space_group.IT_coordinate_system_code",
            gemmi.cif.quote(data.space_group_setting),
        )
    if data.wavelength is not None:
        block.set_pair("_diffrn_radiation_wavelength", f"{data.wavelength}")
    if data.temperature is not None:
        block.set_pair("_diffrn_ambient_temperature", f"{data.temperature}")
    if data.symmetry_operations:
        append_cif_loop(
            block,
            "_symmetry_equiv_pos_",
            ["site_id", "as_xyz"],
            [
                [str(index + 1), operation]
                for index, operation in enumerate(data.symmetry_operations)
            ],
        )
    if data.atom_sites:
        has_label = any(site.label is not None for site in data.atom_sites)
        has_occupancy = any(
            site.occupancy != 1.0 or site.occupancy_esd is not None
            for site in data.atom_sites
        )
        has_b = any(site.b_iso is not None for site in data.atom_sites)
        has_u = any(site.u_iso is not None for site in data.atom_sites)
        atom_tags = ["type_symbol"]
        if has_label:
            atom_tags.append("label")
        atom_tags.extend(["fract_x", "fract_y", "fract_z"])
        if has_occupancy:
            atom_tags.append("occupancy")
        if has_b:
            atom_tags.append("B_iso_or_equiv")
        if has_u:
            atom_tags.append("U_iso_or_equiv")
        atom_rows: list[list[str]] = []
        for site in data.atom_sites:
            row = [site.type_symbol]
            if has_label:
                row.append(site.label or "")
            row.extend(
                [
                    _format_esd_number(site.fract_x, site.fract_x_esd),
                    _format_esd_number(site.fract_y, site.fract_y_esd),
                    _format_esd_number(site.fract_z, site.fract_z_esd),
                ]
            )
            if has_occupancy:
                row.append(_format_esd_number(site.occupancy, site.occupancy_esd))
            if has_b:
                row.append(
                    ""
                    if site.b_iso is None
                    else _format_esd_number(site.b_iso, site.b_iso_esd)
                )
            if has_u:
                row.append(
                    ""
                    if site.u_iso is None
                    else _format_esd_number(site.u_iso, site.u_iso_esd)
                )
            atom_rows.append(row)
        append_cif_loop(block, "_atom_site_", atom_tags, atom_rows)
    return attach_cif_comments(document.as_string(), comments)


def write_cif_data(
    data: CifData, filename: str, *, comments: str | None = None
) -> None:
    """Write a validated CifData record to a CIF file."""
    with open(filename, "w", encoding="utf-8") as handle:
        handle.write(render_cif_data(data, comments=comments))

"""Gemmi-backed CIF writer for pymatgen structures without pydantic IO dependencies."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from pymatgen.core.composition import Composition
from pymatgen.core.structure import Structure

from gallop.core.space_group import ResolvedSpaceGroup, resolve_space_group

__all__ = ["DASHCifWriter", "append_cif_loop", "attach_cif_comments"]


def _format_decimal(value: float, decimal_places: int) -> str:
    """Format a float with a fixed number of decimal places."""
    return f"{value:.{decimal_places}f}"


def append_cif_loop(
    block: gemmi.cif.Block,
    prefix: str,
    tags: list[str],
    rows: list[list[str]],
) -> None:
    """Initialise a gemmi CIF loop and append rows with quoted string values."""
    loop = block.init_loop(prefix, tags)
    for row in rows:
        loop.add_row([gemmi.cif.quote(value) for value in row])


def attach_cif_comments(text: str, comments: str | None) -> str:
    """Prepend optional comment lines to rendered CIF text."""
    if comments is None or not comments.strip():
        return text
    comment_block = comments.rstrip("\n") + "\n"
    return comment_block + text


def _block_name(structure: Structure, data_name: str | None) -> str:
    """Return the CIF data-block name for a structure."""
    if data_name is not None:
        return data_name
    return structure.composition.element_composition.reduced_formula


def _set_cell_and_symmetry_pairs(
    block: gemmi.cif.Block,
    structure: Structure,
    space_group: ResolvedSpaceGroup,
    decimal_places: int,
) -> None:
    """Write the H-M symbol, cell parameters and space-group setting metadata."""
    block.set_pair(
        "_symmetry_space_group_name_H-M",
        gemmi.cif.quote(space_group.symbol),
    )
    lattice = structure.lattice
    for cell_attr in ("a", "b", "c"):
        block.set_pair(
            "_cell_length_" + cell_attr,
            _format_decimal(getattr(lattice, cell_attr), decimal_places),
        )
    for cell_attr in ("alpha", "beta", "gamma"):
        block.set_pair(
            "_cell_angle_" + cell_attr,
            _format_decimal(getattr(lattice, cell_attr), decimal_places),
        )
    block.set_pair("_symmetry_Int_Tables_number", str(space_group.int_number))
    if space_group.hall_symbol is not None:
        block.set_pair(
            "_space_group_name_Hall",
            gemmi.cif.quote(space_group.hall_symbol),
        )
    if space_group.choice:
        block.set_pair(
            "_space_group.IT_coordinate_system_code",
            gemmi.cif.quote(space_group.choice),
        )


def _set_composition_pairs(
    block: gemmi.cif.Block,
    structure: Structure,
    space_group: ResolvedSpaceGroup,
    decimal_places: int,
    z_prime: int | None,
) -> None:
    """Write chemical formula, cell volume and formula-units metadata."""
    no_oxi_comp = structure.composition.element_composition
    block.set_pair(
        "_chemical_formula_structural",
        gemmi.cif.quote(no_oxi_comp.reduced_formula),
    )
    block.set_pair("_chemical_formula_sum", gemmi.cif.quote(no_oxi_comp.formula))
    block.set_pair(
        "_cell_volume", _format_decimal(structure.lattice.volume, decimal_places)
    )
    if z_prime is None:
        _, formula_units = no_oxi_comp.get_reduced_composition_and_factor()
    else:
        formula_units = z_prime
    block.set_pair(
        "_cell_formula_units_Z",
        str(formula_units * len(space_group.symmetry_ops)),
    )


def _set_experimental_pairs(
    block: gemmi.cif.Block,
    wavelength: float | None,
    temperature: float | None,
) -> None:
    """Write optional radiation wavelength and ambient temperature metadata."""
    if wavelength is not None:
        block.set_pair("_diffrn_radiation_wavelength", str(wavelength))
        if np.around(wavelength, 5) == 1.54056:
            block.set_pair("_diffrn_radiation_type", gemmi.cif.quote("Cu K\\a"))
        else:
            block.set_pair("_diffrn_radiation_type", gemmi.cif.quote("synchrotron"))
    if temperature is not None:
        block.set_pair("_diffrn_ambient_temperature", str(temperature))


def _set_preferred_orientation_pair(
    block: gemmi.cif.Block, preferred_orientation: dict[str, Any]
) -> None:
    """Write the March-Dollase preferred-orientation descriptor.

    ``preferred_orientation`` carries the ``axis`` three-vector and the
    ``magnitude`` array used by :func:`gallop.io.results.write_best_result_cif`.
    """
    head = "  March-Dollase:"
    orientation = "   ".join(str(x) for x in preferred_orientation["axis"])
    orientation = f"  Orientation = {orientation}"
    magnitude = str(preferred_orientation["magnitude"][0])
    magnitude = f"  Magnitude = {magnitude}"
    block.set_pair(
        "_pd_proc_ls_pref_orient_corr",
        gemmi.cif.quote(head + orientation + magnitude),
    )


def _append_symmetry_loop(
    block: gemmi.cif.Block, space_group: ResolvedSpaceGroup
) -> None:
    """Append the resolved symmetry-operation loop to a CIF block."""
    symmetry_ops = [op.as_xyz_str() for op in space_group.symmetry_ops]
    append_cif_loop(
        block,
        "_symmetry_equiv_pos_",
        ["site_id", "as_xyz"],
        [[str(index + 1), operation] for index, operation in enumerate(symmetry_ops)],
    )


def _oxidation_state_rows(composition: Composition) -> list[list[str]] | None:
    """Return atom-type rows when every composition element has an oxidation state.

    Pymatgen compositions built from plain elements have no oxidation state on
    their ``Element`` members; such compositions intentionally omit the
    ``_atom_type_`` loop. A composition whose members are all oxidised species
    with a numeric oxidation state yields one symbol/oxidation-number row per
    distinct species symbol, preserving sorted symbol order.
    """
    rows: OrderedDict[str, str] = OrderedDict()
    for element in sorted(composition.elements):
        oxidation_state = getattr(element, "oxi_state", None)
        if isinstance(oxidation_state, bool) or not isinstance(
            oxidation_state, (int, float)
        ):
            return None
        rows[str(element)] = str(float(oxidation_state))
    return [[symbol, oxidation] for symbol, oxidation in rows.items()]


def _atom_site_rows(
    structure: Structure,
    decimal_places: int,
    site_labels: list[str] | None,
) -> list[list[str]]:
    """Build the CIF atom-site rows for a structure and optional labels."""
    atom_site_type_symbol: list[str] = []
    atom_site_fract_x: list[str] = []
    atom_site_fract_y: list[str] = []
    atom_site_fract_z: list[str] = []
    atom_site_label: list[str] = []
    atom_site_occupancy: list[str] = []
    count = 0
    for site in structure:
        for species, occupancy in sorted(site.species.items()):
            atom_site_type_symbol.append(str(species))
            atom_site_fract_x.append(_format_decimal(site.a, decimal_places))
            atom_site_fract_y.append(_format_decimal(site.b, decimal_places))
            atom_site_fract_z.append(_format_decimal(site.c, decimal_places))
            atom_site_label.append(f"{species.symbol}{count}")
            atom_site_occupancy.append(str(occupancy))
            count += 1
    label_values = site_labels if site_labels is not None else atom_site_label
    return [
        [
            atom_site_type_symbol[index],
            label_values[index],
            "1",
            atom_site_fract_x[index],
            atom_site_fract_y[index],
            atom_site_fract_z[index],
            atom_site_occupancy[index],
        ]
        for index in range(len(atom_site_type_symbol))
    ]


class DASHCifWriter:
    """Gemmi-backed CIF writer for a pymatgen Structure without standardising its setting."""

    def __init__(
        self,
        struct: Structure,
        space_group: ResolvedSpaceGroup | None = None,
        decimal_places: int = 8,
        comment: str | None = None,
        site_labels: list[str] | None = None,
        preferred_orientation: dict[str, Any] | None = None,
        wavelength: float | None = None,
        Z_prime: int | None = None,
        temperature: float | None = None,
        data_name: str | None = None,
    ) -> None:
        """Build a gemmi CIF document for a pymatgen Structure in its supplied setting.

        Args:
            struct: Structure whose lattice, sites and composition are written.
            space_group: Pre-resolved space group and setting; defaults to P 1.
            decimal_places: Fixed number of decimal places for cell and coordinate
                values.
            comment: Optional additional comment text appended to the generated
                header.
            site_labels: Optional atom labels overriding the generated labels.
            preferred_orientation: Optional March-Dollase mapping with
                ``axis`` and ``magnitude`` entries.
            wavelength: Optional radiation wavelength written to the CIF.
            Z_prime: Optional formula units in the asymmetric unit; derived from
                the reduced composition when omitted.
            temperature: Optional ambient temperature written to the CIF.
            data_name: Optional data-block name; defaults to the reduced formula.
        """
        self._document = gemmi.cif.Document()
        resolved_space_group = (
            resolve_space_group(it_number=1) if space_group is None else space_group
        )
        block = self._document.add_new_block(_block_name(struct, data_name))
        _set_cell_and_symmetry_pairs(
            block, struct, resolved_space_group, decimal_places
        )
        _set_composition_pairs(
            block, struct, resolved_space_group, decimal_places, Z_prime
        )
        _set_experimental_pairs(block, wavelength, temperature)
        if preferred_orientation is not None:
            _set_preferred_orientation_pair(block, preferred_orientation)
        _append_symmetry_loop(block, resolved_space_group)
        oxidation_rows = _oxidation_state_rows(struct.composition)
        if oxidation_rows is not None:
            append_cif_loop(
                block,
                "_atom_type_",
                ["symbol", "oxidation_number"],
                oxidation_rows,
            )
        append_cif_loop(
            block,
            "_atom_site_",
            [
                "type_symbol",
                "label",
                "symmetry_multiplicity",
                "fract_x",
                "fract_y",
                "fract_z",
                "occupancy",
            ],
            _atom_site_rows(struct, decimal_places, site_labels),
        )
        comment_for_file = "# Generated using gemmi and GALLOP"
        if comment is not None:
            comment_for_file += "\n" + comment
        self._comment = comment_for_file

    @property
    def document(self) -> gemmi.cif.Document:
        """Return the underlying gemmi CIF document."""
        return self._document

    def __str__(self) -> str:
        """Render the CIF document with its header comments."""
        return attach_cif_comments(self._document.as_string(), self._comment)

    def write_file(self, filename: str | Path) -> None:
        """Write the rendered CIF to filename."""
        with open(filename, "w", encoding="utf-8") as handle:
            handle.write(self.__str__())

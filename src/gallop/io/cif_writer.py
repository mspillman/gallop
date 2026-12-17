"""Gemmi-backed CIF writer for pymatgen structures without pydantic IO dependencies."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import gemmi
import numpy as np
from pymatgen.core.structure import Structure

from gallop.core.space_group import ResolvedSpaceGroup, resolve_space_group


def _format_fixed(value: float, significant_figures: int) -> str:
    """Format a float with a fixed number of decimal places."""
    return f"{value:.{significant_figures}f}"


def _append_loop(
    block: gemmi.cif.Block,
    prefix: str,
    tags: list[str],
    rows: list[list[str]],
) -> None:
    """Initialise a gemmi CIF loop and append rows with quoted string values."""
    loop = block.init_loop(prefix, tags)
    for row in rows:
        loop.add_row([gemmi.cif.quote(value) for value in row])


def _attach_comments(text: str, comments: str | None) -> str:
    """Prepend optional comment lines to rendered CIF text."""
    if comments is None or not comments.strip():
        return text
    comment_block = comments.rstrip("\n") + "\n"
    return comment_block + text


class DASHCifWriter:
    """Gemmi-backed CIF writer for a pymatgen Structure without standardising its setting."""

    def __init__(
        self,
        struct: Structure,
        space_group: ResolvedSpaceGroup | None = None,
        significant_figures: int = 8,
        comment: str | None = None,
        site_labels: list[str] | None = None,
        PO: dict[str, Any] | None = None,
        wavelength: float | None = None,
        Z_prime: int | None = None,
        temperature: float | None = None,
        data_name: str | None = None,
    ) -> None:
        """Build a gemmi CIF document for a pymatgen Structure in its supplied setting."""
        self._significant_figures = significant_figures
        self._document = gemmi.cif.Document()
        resolved_space_group = (
            resolve_space_group(it_number=1) if space_group is None else space_group
        )

        def format_number(value: float) -> str:
            """Format a lattice or site coordinate with the requested precision."""
            return _format_fixed(value, significant_figures)

        composition = struct.composition
        no_oxi_comp = composition.element_composition
        block_name = data_name if data_name is not None else no_oxi_comp.reduced_formula
        block = self._document.add_new_block(block_name)
        block.set_pair(
            "_symmetry_space_group_name_H-M",
            gemmi.cif.quote(resolved_space_group.symbol),
        )
        lattice = struct.lattice
        for cell_attr in ("a", "b", "c"):
            block.set_pair(
                "_cell_length_" + cell_attr,
                format_number(getattr(lattice, cell_attr)),
            )
        for cell_attr in ("alpha", "beta", "gamma"):
            block.set_pair(
                "_cell_angle_" + cell_attr,
                format_number(getattr(lattice, cell_attr)),
            )
        block.set_pair(
            "_symmetry_Int_Tables_number", str(resolved_space_group.int_number)
        )
        if resolved_space_group.hall_symbol is not None:
            block.set_pair(
                "_space_group_name_Hall",
                gemmi.cif.quote(resolved_space_group.hall_symbol),
            )
        if resolved_space_group.choice:
            block.set_pair(
                "_space_group.IT_coordinate_system_code",
                gemmi.cif.quote(resolved_space_group.choice),
            )
        block.set_pair(
            "_chemical_formula_structural",
            gemmi.cif.quote(no_oxi_comp.reduced_formula),
        )
        block.set_pair("_chemical_formula_sum", gemmi.cif.quote(no_oxi_comp.formula))
        block.set_pair("_cell_volume", format_number(lattice.volume))
        if Z_prime is None:
            _, formula_units = no_oxi_comp.get_reduced_composition_and_factor()
        else:
            formula_units = Z_prime
        block.set_pair(
            "_cell_formula_units_Z",
            str(formula_units * len(resolved_space_group.symmetry_ops)),
        )
        if wavelength is not None:
            block.set_pair("_diffrn_radiation_wavelength", str(wavelength))
            if np.around(wavelength, 5) == 1.54056:
                block.set_pair("_diffrn_radiation_type", gemmi.cif.quote("Cu K\\a"))
            else:
                block.set_pair("_diffrn_radiation_type", gemmi.cif.quote("synchrotron"))
        if temperature is not None:
            block.set_pair("_diffrn_ambient_temperature", str(temperature))
        if PO is not None:
            head = "  March-Dollase:"
            orientation = "   ".join([str(x) for x in PO["axis"]])
            orientation = f"  Orientation = {orientation}"
            magnitude = str(PO["magnitude"][0])
            magnitude = f"  Magnitude = {magnitude}"
            block.set_pair(
                "_pd_proc_ls_pref_orient_corr",
                gemmi.cif.quote(head + orientation + magnitude),
            )
        symmetry_ops = [op.as_xyz_str() for op in resolved_space_group.symmetry_ops]
        _append_loop(
            block,
            "_symmetry_equiv_pos_",
            ["site_id", "as_xyz"],
            [
                [str(index + 1), operation]
                for index, operation in enumerate(symmetry_ops)
            ],
        )
        symbol_to_oxinum: OrderedDict[str, float] | None
        try:
            oxidized: list[tuple[str, float]] = []
            for element in sorted(composition.elements):
                oxidation_state = element.oxi_state
                if oxidation_state is None:
                    raise TypeError("element has no oxidation state")
                oxidized.append((element.__str__(), float(oxidation_state)))
            symbol_to_oxinum = OrderedDict(oxidized)
        except (TypeError, AttributeError):
            symbol_to_oxinum = None
        if symbol_to_oxinum is not None:
            _append_loop(
                block,
                "_atom_type_",
                ["symbol", "oxidation_number"],
                [
                    [symbol, str(oxidation)]
                    for symbol, oxidation in symbol_to_oxinum.items()
                ],
            )
        atom_site_type_symbol: list[str] = []
        atom_site_symmetry_multiplicity: list[str] = []
        atom_site_fract_x: list[str] = []
        atom_site_fract_y: list[str] = []
        atom_site_fract_z: list[str] = []
        atom_site_label: list[str] = []
        atom_site_occupancy: list[str] = []
        count = 0
        for site in struct:
            for species, occupancy in sorted(site.species.items()):
                atom_site_type_symbol.append(species.__str__())
                atom_site_symmetry_multiplicity.append("1")
                atom_site_fract_x.append(format_number(site.a))
                atom_site_fract_y.append(format_number(site.b))
                atom_site_fract_z.append(format_number(site.c))
                atom_site_label.append(f"{species.symbol}{count}")
                atom_site_occupancy.append(occupancy.__str__())
                count += 1
        label_values = site_labels if site_labels is not None else atom_site_label
        atom_rows = [
            [
                atom_site_type_symbol[index],
                label_values[index],
                atom_site_symmetry_multiplicity[index],
                atom_site_fract_x[index],
                atom_site_fract_y[index],
                atom_site_fract_z[index],
                atom_site_occupancy[index],
            ]
            for index in range(len(atom_site_type_symbol))
        ]
        _append_loop(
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
            atom_rows,
        )
        comment_for_file = "# Generated using gemmi and GALLOP"
        if comment is not None:
            comment_for_file += "\n" + comment
        self._comment = comment_for_file

    @property
    def document(self) -> gemmi.cif.Document:
        """Return the underlying gemmi CIF document."""
        return self._document

    @property
    def ciffile(self) -> gemmi.cif.Document:
        """Return the underlying gemmi CIF document."""
        return self._document

    def __str__(self) -> str:
        """Render the CIF document with its header comments."""
        return _attach_comments(self._document.as_string(), self._comment)

    def write_file(self, filename: str) -> None:
        """Write the rendered CIF to filename."""
        with open(filename, "w", encoding="utf-8") as handle:
            handle.write(self.__str__())

"""Atomic scattering factors and intensity-prefix construction.

The functions in this module extract the scattering-factor work previously
embedded in :class:`gallop.core.crystal.Crystal`.  They operate on a crystal
object (providing lattice, symmetry and atom/fragment state) and return the
computed arrays without storing transient scattering intermediates on the
crystal. Scattering tables are loaded once per radiation class and cached, and
the intensity prefix is assembled with vectorised NumPy operations.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from functools import lru_cache
from types import MappingProxyType
from typing import Any, cast

import numpy as np
from pymatgen.core.structure import Structure

logger = logging.getLogger(__name__)

_PACKAGE_DIR = os.path.dirname(os.path.dirname(__file__))
_XRAY_SCATTERING_FILE = "atomic_scattering_params.json"
_NEUTRON_SCATTERING_FILE = "neutron_scattering_length.json"
_REFLECTION_CHUNK_SIZE = 1024
_SCATTERING_S2_FACTOR = 41.78214
_ELECTRON_SCATTERING_PREFACTOR = 0.023934


atomic_numbers = {
    1: "H",
    2: "He",
    3: "Li",
    4: "Be",
    5: "B",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    10: "Ne",
    11: "Na",
    12: "Mg",
    13: "Al",
    14: "Si",
    15: "P",
    16: "S",
    17: "Cl",
    18: "Ar",
    19: "K",
    20: "Ca",
    21: "Sc",
    22: "Ti",
    23: "V",
    24: "Cr",
    25: "Mn",
    26: "Fe",
    27: "Co",
    28: "Ni",
    29: "Cu",
    30: "Zn",
    31: "Ga",
    32: "Ge",
    33: "As",
    34: "Se",
    35: "Br",
    36: "Kr",
    37: "Rb",
    38: "Sr",
    39: "Y",
    40: "Zr",
    41: "Nb",
    42: "Mo",
    43: "Tc",
    44: "Ru",
    45: "Rh",
    46: "Pd",
    47: "Ag",
    48: "Cd",
    49: "In",
    50: "Sn",
    51: "Sb",
    52: "Te",
    53: "I",
    54: "Xe",
    55: "Cs",
    56: "Ba",
    57: "La",
    58: "Ce",
    59: "Pr",
    60: "Nd",
    61: "Pm",
    62: "Sm",
    63: "Eu",
    64: "Gd",
    65: "Tb",
    66: "Dy",
    67: "Ho",
    68: "Er",
    69: "Tm",
    70: "Yb",
    71: "Lu",
    72: "Hf",
    73: "Ta",
    74: "W",
    75: "Re",
    76: "Os",
    77: "Ir",
    78: "Pt",
    79: "Au",
    80: "Hg",
    81: "Tl",
    82: "Pb",
    83: "Bi",
    84: "Po",
    85: "At",
    86: "Rn",
    87: "Fr",
    88: "Ra",
    89: "Ac",
    90: "Th",
    91: "Pa",
    92: "U",
    93: "Np",
    94: "Pu",
    95: "Am",
    96: "Cm",
    97: "Bk",
    98: "Cf",
    99: "Es",
    100: "Fm",
    101: "Md",
    102: "No",
    103: "Lr",
    104: "Rf",
    105: "Db",
    106: "Sg",
    107: "Bh",
    108: "Hs",
    109: "Mt",
    110: "Ds",
    111: "Rg",
    112: "Cn",
    113: "Nh",
    114: "Fl",
    115: "Mc",
    116: "Lv",
    117: "Ts",
    118: "Og",
}


def get_expanded(
    crystal: Any,
    just_asymmetric: bool,
    fractional_coords: np.ndarray,
    all_atoms_elements: list[str] | np.ndarray,
    all_occus: np.ndarray,
    all_atoms_n_H_connected: np.ndarray | None,
    from_cif: bool,
) -> tuple[np.ndarray, np.ndarray | None, list[dict[str, float]]]:
    """Expand asymmetric-unit atoms into the unit cell for prefix construction.

    Args:
        crystal: Crystal carrying the symmetry affine matrices.
        just_asymmetric: Whether to keep only asymmetric-unit atoms.
        fractional_coords: Asymmetric-unit fractional coordinates.
        all_atoms_elements: Element symbols for the asymmetric-unit atoms.
        all_occus: Occupancies for the asymmetric-unit atoms.
        all_atoms_n_H_connected: Attached hydrogen counts, or ``None``.
        from_cif: Whether the atoms originate from CIF coordinates.

    Returns:
        Tuple of expanded fractional coordinates, expanded attached-hydrogen
        counts (or ``None``) and site species/occupancy dictionaries.
    """
    fractional_expanded: np.ndarray
    n_H_connected_expanded: np.ndarray | None
    species_expanded: Any
    occus_expanded: np.ndarray
    if not just_asymmetric:
        fractional_parts: list[np.ndarray] = []
        species_parts: list[Any] = []
        n_h_parts: list[Any] = []
        occus_parts: list[np.ndarray] = []
        xyzw = np.vstack(
            (fractional_coords.T, np.ones((1, fractional_coords.shape[0])))
        )
        for am in crystal.affine_matrices:
            expanded = np.array(np.dot(am, xyzw).T)
            fractional_parts.append(expanded[:, :3])
            species_parts.append(all_atoms_elements)
            occus_parts.append(all_occus)
            n_h_parts.append(all_atoms_n_H_connected)
        species_expanded = np.array(species_parts).ravel()
        fractional_expanded = np.vstack(fractional_parts)
        n_H_connected_expanded = np.hstack(n_h_parts)
        occus_expanded = np.hstack(occus_parts)
    else:
        species_expanded = all_atoms_elements
        fractional_expanded = fractional_coords
        occus_expanded = all_occus
        if not from_cif:
            n_H_connected_expanded = all_atoms_n_H_connected
        else:
            n_H_connected_expanded = None

    species_occus_expanded: list[dict[str, float]] = []
    for sp_oc in zip(species_expanded, occus_expanded):
        species_occus_expanded.append({str(sp_oc[0]): float(sp_oc[1])})

    return fractional_expanded, n_H_connected_expanded, species_occus_expanded


def get_coords_occus_elements(
    crystal: Any, from_cif: bool, just_asymmetric: bool
) -> tuple[
    np.ndarray,
    list[str] | np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    bool,
]:
    """Gather asymmetric-unit coordinates, elements, occupancies and H counts.

    Args:
        crystal: Crystal carrying Z-matrices or CIF coordinate arrays.
        from_cif: Whether to read CIF coordinates instead of Z-matrices.
        just_asymmetric: Whether asymmetric-only coordinates were requested.

    Returns:
        Tuple ``(all_atoms_coords, all_atoms_elements, all_atoms_n_H_connected,
        all_occus, fractional_coords, just_asymmetric)``.
    """
    if not from_cif:
        coord_parts: list[np.ndarray] = []
        element_parts: list[Any] = []
        nh_parts: list[np.ndarray] = []
        occus_parts: list[np.ndarray] = []
        for zmat in crystal.zmatrices:
            if crystal.ignore_H_atoms:
                coord_parts.append(zmat.initial_cartesian_no_H)
                element_parts.append(zmat.elements_no_H)
                nh_parts.append(zmat.n_H_connected)
                occus_parts.append(zmat.occus_no_H)
            else:
                coord_parts.append(zmat.initial_cartesian)
                element_parts.append(zmat.elements)
                occus_parts.append(zmat.occus)
        all_atoms_coords_arr = np.vstack(coord_parts)
        all_atoms_elements_arr: list[str] | np.ndarray = np.hstack(element_parts)
        all_occus_arr = np.hstack(occus_parts)
        if crystal.ignore_H_atoms:
            all_atoms_n_h: np.ndarray | None = np.hstack(nh_parts)
        else:
            all_atoms_n_h = np.array(nh_parts)
        fractional_coords = np.dot(all_atoms_coords_arr, crystal.lattice.inv_matrix)
        return (
            all_atoms_coords_arr,
            all_atoms_elements_arr,
            all_atoms_n_h,
            all_occus_arr,
            fractional_coords,
            just_asymmetric,
        )
    if crystal.ignore_H_atoms:
        fractional_coords = crystal.cif_frac_coords_no_H
        all_atoms_elements_cif: list[str] | np.ndarray = crystal.cif_species_no_H
    else:
        fractional_coords = crystal.cif_frac_coords
        all_atoms_elements_cif = crystal.cif_species
    all_atoms_coords_cif = fractional_coords
    all_occus_cif = np.ones(all_atoms_coords_cif.shape[0])
    return (
        all_atoms_coords_cif,
        all_atoms_elements_cif,
        None,
        all_occus_cif,
        fractional_coords,
        True,
    )


@lru_cache(maxsize=2)
def _load_scattering_table(is_neutron: bool) -> Mapping[str, Any]:
    """Load and cache a read-only scattering-parameter table.

    The returned mapping is shared by all callers through the cache and must
    not be mutated.

    Args:
        is_neutron: Whether to load neutron scattering lengths rather than the
            X-ray/electron atomic scattering parameter coefficients.

    Returns:
        Read-only mapping from element symbol to its scattering parameters.
    """
    file_name = _NEUTRON_SCATTERING_FILE if is_neutron else _XRAY_SCATTERING_FILE
    with open(os.path.join(_PACKAGE_DIR, file_name), encoding="utf-8") as handle:
        table: dict[str, Any] = json.load(handle)
    return MappingProxyType(table)


def get_coeffs_dwfactors_occus(
    crystal: Any,
    dummy_structure: Any,
    debye_waller_factors: dict[str, float],
    n_H_connected_expanded: np.ndarray | None,
    from_cif: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Look up atomic scattering coefficients, occupancies and Debye-Waller factors.

    The selected scattering table is loaded once per radiation class and
    cached for subsequent calls.

    Args:
        crystal: Crystal carrying radiation type and hydrogen-absorption flags.
        dummy_structure: pymatgen Structure whose sites supply atomic numbers
            and occupancies.
        debye_waller_factors: Per-element isotropic displacement parameters.
        n_H_connected_expanded: Attached hydrogen counts per expanded atom.
        from_cif: Whether coordinates came from a CIF rather than Z-matrices.

    Returns:
        Tuple ``(atomic_numbers, scattering_coefficients, occupancies,
        debye_waller_factors)`` for the expanded structure.

    Raises:
        ValueError: If an element has no scattering coefficients in the
            selected JSON table.
    """
    is_neutron = "neutron" in crystal.radiation
    scattering_params = _load_scattering_table(is_neutron)

    if (
        not from_cif
        and crystal.ignore_H_atoms
        and crystal.absorb_H_Z_increase
        and n_H_connected_expanded is None
    ):
        raise ValueError("attached hydrogen counts are required for Z absorption")
    zs: list[Any] = []
    coeffs: list[Any] = []
    occus: list[Any] = []
    dwfactors: list[Any] = []
    absorb_H_Z = (
        not from_cif
        and crystal.ignore_H_atoms
        and crystal.absorb_H_Z_increase
        and not is_neutron
    )

    for i, site in enumerate(dummy_structure):
        for sp in site.species:
            new_Z: Any = None
            if absorb_H_Z:
                assert n_H_connected_expanded is not None
                new_Z = sp.Z + n_H_connected_expanded[i]
                zs.append(new_Z)
            else:
                zs.append(sp.Z)
            scattering_symbol = sp.symbol
            try:
                if new_Z is not None:
                    scattering_symbol = atomic_numbers.get(
                        new_Z, f"atomic number {new_Z} (from {sp.symbol})"
                    )
                    c = scattering_params[scattering_symbol]
                else:
                    c = scattering_params[sp.symbol]
            except KeyError as no_key:
                raise ValueError(
                    "Unable to calculate intensity calculation prefix arrays; "
                    f"there are no scattering coefficients for: {scattering_symbol}."
                ) from no_key
            if is_neutron:
                coeffs.append([c])
            else:
                coeffs.append(c)
            dwfactors.append(debye_waller_factors.get(sp.symbol, 0))
        occus.append(site.species.get(site.species.elements[0]))
    return (
        np.array(zs),
        np.array(coeffs),
        np.array(occus),
        np.array(dwfactors),
    )


def generate_intensity_calculation_prefix(
    crystal: Any,
    debye_waller_factors: dict[str, float] | None = None,
    just_asymmetric: bool = False,
    from_cif: bool = False,
) -> np.ndarray | None:
    """Generate the atomic scattering prefix used by intensity calculations.

    Adapted from pymatgen PXRD pattern generation, with GALLOP additions for
    hydrogen absorption and electron/neutron radiation.

    Args:
        crystal: Crystal carrying data, lattice, Z-matrices and scattering flags.
        debye_waller_factors: Optional per-element isotropic displacement
            parameters. Defaults to no Debye-Waller correction.
        just_asymmetric: Whether to build the asymmetric-unit prefix only.
        from_cif: Whether coordinates come from a CIF.

    Returns:
        Array of shape ``(n_reflections, n_atoms)`` or ``None`` when no
        Z-matrices are present on the non-CIF path.
    """
    if debye_waller_factors is None:
        debye_waller_factors = {}
    if len(crystal.zmatrices) == 0 and not from_cif:
        logger.warning("No Z-matrices have been added!")
        return None
    (
        all_atoms_coords,
        all_atoms_elements,
        all_atoms_n_H_connected,
        all_occus,
        fractional_coords,
        just_asymmetric,
    ) = get_coords_occus_elements(crystal, from_cif, just_asymmetric)

    fractional_expanded, n_H_connected_expanded, species_occus_expanded = get_expanded(
        crystal,
        just_asymmetric,
        fractional_coords,
        all_atoms_elements,
        all_occus,
        all_atoms_n_H_connected,
        from_cif,
    )
    dummy_structure = Structure(
        lattice=crystal.lattice,
        species=species_occus_expanded,
        coords=fractional_expanded,
    )
    zs, coeffs, occus, dwfactors = get_coeffs_dwfactors_occus(
        crystal,
        dummy_structure,
        debye_waller_factors,
        n_H_connected_expanded,
        from_cif,
    )
    g_hkl = np.sqrt(
        np.sum(
            np.dot(
                crystal.hkl,
                crystal.lattice.reciprocal_lattice_crystallographic.matrix,
            )
            ** 2,
            axis=1,
        )
    )
    s2 = (g_hkl / 2) ** 2
    dw_array = np.exp(-1 * dwfactors[None, :] * s2[:, None]).astype(float)
    if "neutron" in crystal.radiation:
        fs_arr = np.tile(coeffs, (1, s2.shape[0])).T
    else:
        fs_arr = np.empty((s2.shape[0], zs.shape[0]), dtype=np.float64)
        is_electron = "electron" in crystal.radiation
        for start in range(0, s2.shape[0], _REFLECTION_CHUNK_SIZE):
            stop = min(start + _REFLECTION_CHUNK_SIZE, s2.shape[0])
            s2_chunk = s2[start:stop]
            fs_chunk = zs[None, :] - _SCATTERING_S2_FACTOR * s2_chunk[:, None] * np.sum(
                coeffs[None, :, :, 0]
                * np.exp(-coeffs[None, :, :, 1] * s2_chunk[:, None, None]),
                axis=2,
            )
            if is_electron:
                prefactor = _ELECTRON_SCATTERING_PREFACTOR
                fs_chunk = (
                    prefactor * (zs.reshape(1, -1) - fs_chunk) / s2_chunk.reshape(-1, 1)
                )
            fs_arr[start:stop] = fs_chunk
    if (
        crystal.ignore_H_atoms
        and crystal.absorb_H_occu_increase
        and n_H_connected_expanded is None
    ):
        raise ValueError(
            "attached hydrogen counts are required for occupancy absorption"
        )
    prefix = (fs_arr * occus[None, :]) * dw_array
    if crystal.ignore_H_atoms and crystal.absorb_H_occu_increase:
        assert n_H_connected_expanded is not None
        new_occu = (1 + n_H_connected_expanded) / zs
        prefix = prefix * new_occu[None, :]
    return cast(np.ndarray, prefix)

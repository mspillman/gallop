"""Atomic scattering factors and intensity-prefix construction.

The functions in this module extract the scattering-factor work formerly
embedded in :class:`gallop.core.crystal.Crystal`.  They operate on a crystal
object (providing lattice, symmetry and atom/fragment state) and return the
computed arrays without storing transient scattering intermediates on the
crystal. Scattering tables are loaded once per radiation class and cached, and
the intensity prefix is assembled with vectorised NumPy operations.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from functools import lru_cache
from importlib.resources import files
from types import MappingProxyType
from typing import Any, cast

import numpy as np
from pymatgen.core.structure import Structure

logger = logging.getLogger(__name__)

_XRAY_SCATTERING_FILE = "atomic_scattering_params.json"
_NEUTRON_SCATTERING_FILE = "neutron_scattering_length.json"
_ATOMIC_NUMBERS_FILE = "atomic_numbers.json"
_REFLECTION_CHUNK_SIZE = 1024
_SCATTERING_S2_FACTOR = 41.78214
_ELECTRON_SCATTERING_PREFACTOR = 0.023934
DW_ANNEALING_MAX_BOOST = 500.0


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
        cif_occus = crystal.cif_occus_no_H
    else:
        fractional_coords = crystal.cif_frac_coords
        all_atoms_elements_cif = crystal.cif_species
        cif_occus = crystal.cif_occus
    all_atoms_coords_cif = fractional_coords
    if cif_occus is None:
        all_occus_cif = np.ones(all_atoms_coords_cif.shape[0])
    else:
        all_occus_cif = np.asarray(cif_occus, dtype=np.float64)
    return (
        all_atoms_coords_cif,
        all_atoms_elements_cif,
        None,
        all_occus_cif,
        fractional_coords,
        True,
    )


@lru_cache(maxsize=1)
def _load_atomic_numbers() -> Mapping[int, str]:
    """Load and cache the validated atomic-number to element-symbol table.

    Returns:
        Read-only mapping from atomic number (1-118) to element symbol.
    """
    with (
        files("gallop.data")
        .joinpath(_ATOMIC_NUMBERS_FILE)
        .open("r", encoding="utf-8") as handle
    ):
        raw: Any = json.load(handle)
    if not isinstance(raw, dict) or len(raw) != 118:
        raise ValueError("atomic_numbers data must contain exactly 118 entries")
    table: dict[int, str] = {}
    for key, value in raw.items():
        try:
            number = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid atomic number key {key!r}") from exc
        if not isinstance(value, str) or not value:
            raise ValueError(f"invalid element symbol for atomic number {number}")
        table[number] = value
    if sorted(table) != list(range(1, 119)):
        raise ValueError("atomic_numbers data must cover atomic numbers 1..118")
    return MappingProxyType(table)


def _validate_scattering_table(table: Any, *, is_neutron: bool) -> None:
    """Validate the shape and numeric values of one scattering data table.

    Args:
        table: Parsed JSON object from the packaged data file.
        is_neutron: Whether this is the neutron scattering-length table.

    Raises:
        ValueError: If the table is not a non-empty mapping with valid entries.
    """
    if not isinstance(table, dict) or not table:
        raise ValueError("scattering table must be a non-empty object")
    for key, value in table.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"invalid scattering-table element key {key!r}")
        if is_neutron:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(
                    f"neutron scattering length for {key!r} must be finite"
                )
        else:
            if not isinstance(value, list) or len(value) != 4:
                raise ValueError(
                    f"X-ray scattering coefficients for {key!r} must have 4 pairs"
                )
            for pair in value:
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or any(
                        isinstance(item, bool)
                        or not isinstance(item, (int, float))
                        or not math.isfinite(float(item))
                        for item in pair
                    )
                ):
                    raise ValueError(
                        f"X-ray scattering coefficients for {key!r} contain invalid values"
                    )


@lru_cache(maxsize=2)
def _load_scattering_table(is_neutron: bool) -> Mapping[str, Any]:
    """Load, validate and cache a read-only scattering-parameter table.

    The returned mapping is shared by all callers through the cache and must
    not be mutated.

    Args:
        is_neutron: Whether to load neutron scattering lengths rather than the
            X-ray/electron atomic scattering parameter coefficients.

    Returns:
        Read-only mapping from element symbol to its scattering parameters.
    """
    file_name = _NEUTRON_SCATTERING_FILE if is_neutron else _XRAY_SCATTERING_FILE
    with files("gallop.data").joinpath(file_name).open("r", encoding="utf-8") as handle:
        table: Any = json.load(handle)
    _validate_scattering_table(table, is_neutron=is_neutron)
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
    atomic_number_symbols = (
        _load_atomic_numbers() if absorb_H_Z else MappingProxyType({})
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
                    scattering_symbol = atomic_number_symbols.get(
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


def reflection_s2(hkl: Any, lattice: Any) -> np.ndarray:
    """Return squared reciprocal-space magnitudes ``s²`` for reflection rows.

    This helper is shared by scattering-prefix construction and additive
    Debye-Waller boosting so both apply the same reciprocal-space definition.

    Args:
        hkl: Reflection Miller indices with shape ``(n_reflections, 3)``.
        lattice: Lattice object exposing
            ``reciprocal_lattice_crystallographic.matrix``.

    Returns:
        Float64 array of squared scattering-vector magnitudes with shape
        ``(n_reflections,)``.

    Raises:
        ValueError: If ``hkl`` is not a two-dimensional array with three
            Miller-index columns.
    """
    hkl_array = np.asarray(hkl, dtype=float)
    if hkl_array.ndim != 2 or hkl_array.shape[1] != 3:
        raise ValueError("hkl must have shape (n_reflections, 3)")
    reciprocal_matrix = np.asarray(
        lattice.reciprocal_lattice_crystallographic.matrix, dtype=float
    )
    g_hkl = np.sqrt(np.sum(np.dot(hkl_array, reciprocal_matrix) ** 2, axis=1))
    return cast(np.ndarray, (g_hkl / 2) ** 2)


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
    s2 = reflection_s2(crystal.hkl, crystal.lattice)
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

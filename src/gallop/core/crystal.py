"""
GALLOP Crystal class, used to hold all of the information need for GALLOP SDPD
attempts.
"""

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from pymatgen.core.lattice import Lattice

import gallop.core.fragments as fragments
from gallop.core.space_group import ResolvedSpaceGroup, validate_space_group_operations

logger = logging.getLogger(__name__)

_RESTRAINT_ATOM_COUNTS = {"distance": 2, "angle": 4, "torsion": 4}


class _RestraintConfig(Protocol):
    """Structural protocol for validated restraint models from the config boundary."""

    def model_dump(self, *, exclude_none: bool = ...) -> dict[str, Any]:
        """Return the restraint fields as a dictionary, optionally omitting unset fields."""
        ...


def _restraint_to_dict(
    restraint: Mapping[str, Any] | _RestraintConfig,
) -> dict[str, Any]:
    """Convert a restraint mapping or validated model into a plain specification dict."""
    if isinstance(restraint, Mapping):
        return dict(restraint)
    return restraint.model_dump(exclude_none=True)


def _validate_restraint_spec(
    specification: Mapping[str, Any],
) -> tuple[str, Any, Any, int]:
    """Validate required restraint keys and return type, value, weight and atom count."""
    if "type" not in specification:
        raise ValueError("You must supply a restraint type")
    restraint_type = specification["type"]
    if restraint_type not in ("distance", "angle", "torsion"):
        raise ValueError('Restraint type must be "distance", "angle" or "torsion"')
    if "value" not in specification:
        raise ValueError("You must supply a restraint value")
    if "weight" not in specification:
        raise ValueError("You must supply a restraint weight")
    n_atoms = _RESTRAINT_ATOM_COUNTS[str(restraint_type)]
    missing_atoms = [
        f"atom{index + 1}"
        for index in range(n_atoms)
        if f"atom{index + 1}" not in specification
    ]
    if missing_atoms:
        article = "An" if restraint_type == "angle" else "A"
        raise ValueError(
            f"{article} {restraint_type} restraint requires {', '.join(missing_atoms)}"
        )
    return (
        str(restraint_type),
        specification["value"],
        specification["weight"],
        n_atoms,
    )


def _uses_zmatrix_selectors(specification: Mapping[str, Any], n_atoms: int) -> bool:
    """Return whether all atoms specify a Z-matrix selector, rejecting partial use."""
    specified: list[bool] = []
    for index in range(1, n_atoms + 1):
        selector = specification.get(f"zm{index}")
        specified.append(
            selector is not None and not (isinstance(selector, str) and selector == "")
        )
    if any(specified) and not all(specified):
        raise ValueError(
            "You must either specify a Z-matrix for all atoms or no atoms."
        )
    return all(specified)


def _resolve_zmatrix_index(
    zmatrices: list[fragments.Fragment], selector: int | str, indexing: int
) -> int:
    """Resolve an integer index or filename selector to a zero-based Z-matrix index."""
    if isinstance(selector, bool):
        raise ValueError("Z-matrix selector must be an integer or string")
    if isinstance(selector, (int, np.integer)):
        index = int(selector) - indexing
        if not 0 <= index < len(zmatrices):
            raise ValueError(
                f"Z-matrix selector {selector!r} is out of range for "
                f"{len(zmatrices)} loaded Z-matrix(ies) with indexing={indexing}"
            )
        return index
    if not isinstance(selector, str):
        raise ValueError("Z-matrix selector must be an integer or string")
    match_groups = (
        [index for index, zmat in enumerate(zmatrices) if selector == zmat.filename],
        [
            index
            for index, zmat in enumerate(zmatrices)
            if Path(zmat.filename).name == selector
        ],
        [index for index, zmat in enumerate(zmatrices) if selector in zmat.filename],
    )
    for matches in match_groups:
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Z-matrix selector {selector!r} is ambiguous; it matches "
                f"{len(matches)} loaded Z-matrices"
            )
    raise ValueError(
        f"Z-matrix selector {selector!r} did not match any loaded Z-matrix"
    )


def _resolve_zmatrix_atom_index(
    zmat: fragments.Fragment, selector: int | str, indexing: int
) -> int:
    """Resolve an atom index or label within one Z-matrix to a zero-based local index."""
    if isinstance(selector, bool):
        raise ValueError("Atom selector must be an integer index or string label")
    if isinstance(selector, (int, np.integer)):
        index = int(selector) - indexing
        if not 0 <= index < len(zmat.elements):
            raise ValueError(
                f"Atom selector {selector!r} is out of range for Z-matrix "
                f"{zmat.filename!r} with {len(zmat.elements)} atoms"
            )
        return index
    if not isinstance(selector, str):
        raise ValueError("Atom selector must be an integer index or string label")
    try:
        return zmat.atom_names.index(selector)
    except ValueError as exc:
        raise ValueError(
            f"Atom label {selector!r} was not found in Z-matrix {zmat.filename!r}"
        ) from exc


def _resolve_atom_label_indices(
    zmatrices: list[fragments.Fragment],
    specification: Mapping[str, Any],
    n_atoms: int,
) -> tuple[list[int], list[int]]:
    """Resolve unique global atom labels to full and no-H atom indices."""
    all_atom_names: list[str] = []
    all_atom_names_no_H: list[str] = []
    for zmat in zmatrices:
        all_atom_names += zmat.atom_names
        all_atom_names_no_H += zmat.atom_names_no_H
    if len(set(all_atom_names)) != len(all_atom_names):
        raise ValueError(
            "Not all atoms have unique names! Rename atom labels in "
            "Z-matrices to use atom-name-only indexing"
        )
    atom_idx: list[int] = []
    atom_idx_no_H: list[int] = []
    for index in range(n_atoms):
        selector = specification[f"atom{index + 1}"]
        if not isinstance(selector, str):
            raise ValueError(
                "Atom labels must be strings when no Z-matrix selector is supplied"
            )
        try:
            atom_idx.append(all_atom_names.index(selector))
        except ValueError as exc:
            raise ValueError(f"Atom label {selector!r} was not found") from exc
        try:
            atom_idx_no_H.append(all_atom_names_no_H.index(selector))
        except ValueError as exc:
            raise ValueError(
                f"Atom label {selector!r} has no non-hydrogen counterpart"
            ) from exc
    return atom_idx, atom_idx_no_H


def _resolve_zmatrix_indices(
    zmatrices: list[fragments.Fragment],
    specification: Mapping[str, Any],
    n_atoms: int,
    indexing: int,
) -> tuple[list[int], list[int]]:
    """Resolve per-atom Z-matrix selectors and local atoms to global indices."""
    zm_indices = [
        _resolve_zmatrix_index(zmatrices, specification[f"zm{index + 1}"], indexing)
        for index in range(n_atoms)
    ]
    full_offsets: list[int] = []
    no_h_offsets: list[int] = []
    full_total = 0
    no_h_total = 0
    for zmat in zmatrices:
        full_offsets.append(full_total)
        no_h_offsets.append(no_h_total)
        full_total += len(zmat.elements)
        no_h_total += len(zmat.elements_no_H)
    atom_idx: list[int] = []
    atom_idx_no_H: list[int] = []
    for index, zm_index in enumerate(zm_indices):
        zmat = zmatrices[zm_index]
        local_index = _resolve_zmatrix_atom_index(
            zmat, specification[f"atom{index + 1}"], indexing
        )
        if zmat.elements[local_index] == "H":
            raise ValueError(
                f"Atom {specification[f'atom{index + 1}']!r} in Z-matrix "
                f"{zmat.filename!r} is hydrogen and has no non-hydrogen counterpart"
            )
        local_no_h = local_index - zmat.elements[:local_index].count("H")
        atom_idx.append(full_offsets[zm_index] + local_index)
        atom_idx_no_H.append(no_h_offsets[zm_index] + local_no_h)
    return atom_idx, atom_idx_no_H


class Crystal(object):
    """
    The main class used in GALLOP to hold all of the information
    about a crystal structure that is needed for SDPD attempts.

    Before SDPD can be attempted, the following numpy arrays are
    needed:
        - hkl = Crystal.hkl
        - intensities = Crystal.intensities
        - inverse_covariance_matrix = structure.inverse_covariance_matrix
    As well as:
        - zmatrices populated with GALLOP Fragment objects all of
            the ZMs in the asymmetric unit
            Stored in Crystal.zmatrices (list of Z-matrix objects)
        - Crystal.lattice = pymatgen lattice
        - Crystal.space_group = setting-aware ResolvedSpaceGroup
        - Crystal.sg_number = sg_number (integer)
        - Crystal.centrosymmetric = centrosymmetric (bool)

    If using files generated by Pawley fitting the data with DASH, GSAS-II or
    TOPAS, helper functions are available to automate the population of
    the required arrays and parameters.

    """

    intensities: np.ndarray
    inverse_covariance_matrix: np.ndarray

    def __init__(
        self,
        name: str = "Gallop_structure",
        ignore_H_atoms: bool = True,
        absorb_H_Z_increase: bool = False,
        absorb_H_occu_increase: bool = False,
        radiation: str = "X-ray",
    ) -> None:
        """
        Args:
            name (str, optional): The root name to be used for
                writing CIFs during SDPD attempts. Defaults to
                "Gallop_structure".
            ignore_H_atoms (bool, optional): Ignore H-atoms during
                SDPD. Setting this to True, and
                absorb_H_occu_increase and absorb_H_Z_increase to
                False will simply ignore the presence of H atoms.
                Defaults to True.
            absorb_H_Z_increase (bool, optional): If ignore_H_atoms,
                offset the loss of electrons in unit cell by
                increasing the atomic number of the non-H atoms by
                the number of connected H atoms. Defaults to False.
            absorb_H_occu_increase (bool, optional): If ignore_H_atoms,
                offset the loss of electrons in the unit cell by
                increasing the occupancy of the non-H atoms by
                a factor of (1 + n_H_connected_expanded)/non_H(Z).
                Defaults to False.
            radiation (string, optional): The type of radiation used to collect
                the diffraction data. Can be one of X-ray, electron or neutron.
                Defaults to X-ray
        """
        self.name: str = name
        self.ignore_H_atoms: bool = ignore_H_atoms
        self.output_filename_root: str = name
        self.zmatrices: list[fragments.Fragment] = []
        self.absorb_H_Z_increase: bool = absorb_H_Z_increase
        self.absorb_H_occu_increase: bool = absorb_H_occu_increase
        self.radiation: str = radiation.lower()
        self.temperature: float | None = None
        self.original_sg_number: int | None = None
        self.total_dof_calculated: bool = False
        self.sg_number: int | None = None
        self.wavelength: float | None = None
        self.hkl: np.ndarray | None = None
        self.twotheta: list[float] | np.ndarray = []
        self.space_group: ResolvedSpaceGroup | None = None
        self.lattice: Lattice | None = None
        self.cif_frac_coords_no_H: np.ndarray | None = None
        self.cif_species_no_H: list[str] | np.ndarray | None = None
        self.cif_frac_coords: np.ndarray | None = None
        self.cif_species: list[str] | np.ndarray | None = None
        self.data_file: str | None = None
        self.dspacing: np.ndarray | None = None
        self.data_resolution: float | None = None
        self.source: str | None = None
        self.sg_setting: str | None = None
        self.unit_cell: np.ndarray | None = None
        self.profile: list[float] | np.ndarray = []
        self.baseline_peaks: list[float] | np.ndarray = []
        self.n_contributing_peaks: list[float] | np.ndarray = []
        self.PawleyChiSq: str | float | None = None
        self.centrosymmetric: bool | None = None
        self.affine_matrices: np.ndarray | None = None
        self.CIF_dw_factors: dict[str, float] | None = None
        self.total_degrees_of_freedom: int | None = None
        self.total_external_degrees_of_freedom: int | None = None
        self.total_internal_degrees_of_freedom: int | None = None
        self.total_position_degrees_of_freedom: int | None = None
        self.total_rotation_degrees_of_freedom: int | None = None
        self.zm_torsions: np.ndarray | None = None
        self.distance_restraints: list[list[Any]] = []
        self.distance_restraints_no_H: list[list[Any]] = []
        self.angle_restraints: list[list[Any]] = []
        self.angle_restraints_no_H: list[list[Any]] = []
        self.torsion_restraints: list[list[Any]] = []
        self.torsion_restraints_no_H: list[list[Any]] = []

    def __repr__(self) -> str:
        """Return the structure name for display."""
        return self.name

    def __getstate__(self) -> dict[str, Any]:
        """Return picklable state without the transient profile tensor cache."""
        state = dict(self.__dict__)
        state.pop("_profile_tensor_cache", None)
        return state

    def to_json(self, return_json: bool = True) -> str | dict[str, Any]:
        """
        Save a structure object to a JSON formatted string or dictionary that can
        be used to instantiate a structure object from a string (or file).
        Private transient attributes such as the profile tensor cache are
        omitted, and NumPy integer scalars are converted to Python ``int``.

        Args:
            return_json (bool, optional): If True, return a JSON formatted
                string, else return a dictionary. Default is True.

        Returns:
            dict or str: JSON-compatible dict or JSON formatted string
        """
        dumpable: dict[str, Any] = {}
        for k, v in self.__dict__.items():
            if k.startswith("_"):
                continue
            if k in ["zmatrices", "lattice", "space_group"]:
                if k == "zmatrices":
                    dumpable[k] = [zm.to_json(return_json=return_json) for zm in v]
                elif k == "lattice":
                    dumpable[k] = v.as_dict()
                elif k == "space_group":
                    dumpable[k] = None if v is None else v.as_dict()
            else:
                if isinstance(v, np.ndarray):
                    dumpable[k] = [v.tolist(), True]
                elif isinstance(v, np.integer):
                    dumpable[k] = [int(v), False]
                else:
                    dumpable[k] = [v, False]
        if return_json:
            return json.dumps(dumpable)
        else:
            return dumpable

    def from_json(self, attributes: str | dict[str, Any], is_json: bool = True) -> None:
        """
        Load a structure object from JSON formatted string

        Args:
            attributes (str or dict): JSON formatted string of a structure
                                    produced by the to_json method
            is_json (bool, optional): Toggles reading dict directly or using a
                JSON formatted string. Default is True
        """
        attributes_dict: dict[str, Any]
        if is_json:
            attributes_dict = json.loads(cast(str, attributes))
        else:
            attributes_dict = cast(dict[str, Any], attributes)
        for k, v in attributes_dict.items():
            if k in ["zmatrices", "lattice", "space_group"]:
                if k == "zmatrices":
                    zmatrices = []
                    for zmstring in v:
                        zmat = fragments.Fragment()
                        zmat.from_json(zmstring, is_json=is_json)
                        zmatrices.append(zmat)
                    setattr(self, k, zmatrices)
                elif k == "lattice":
                    lattice = Lattice.from_dict(v)
                    setattr(self, k, lattice)
                elif k == "space_group":
                    setattr(
                        self,
                        k,
                        None if v is None else ResolvedSpaceGroup.from_dict(v),
                    )
            else:
                if v[1]:
                    setattr(self, k, np.array(v[0]))
                else:
                    setattr(self, k, v[0])

    def get_resolution(self, twotheta: Any, decimal_places: int = 3) -> Any:
        """
        Calculate the d-spacing of a given twotheta value using Bragg's law

        Args:
            twotheta (float): The twotheta value of interest
            decimal_places (int, optional): Number of decimal_places to restrict
                the result to. Defaults to 3.

        Returns:
            float: the d-spacing of a twotheta value
        """
        d = cast(float, self.wavelength) / (2 * np.sin(np.deg2rad(twotheta / 2)))
        return np.around(d, decimal_places)

    def add_data(
        self,
        filename: str,
        hklfile: str | None = None,
        source: str = "DASH",
        percentage_cutoff: float = 20,
    ) -> None:
        """
        Add PXRD data to the Crystal object using the registered source parser.

        Args:
            filename (str): File to read the diffraction data from.
            hklfile (str | None, optional): Reflection file for single-crystal
                SHELX inputs; derived from filename when omitted.
            source (str, optional): Registered source label (DASH, GSAS-II,
                TOPAS or SHELX). Unknown labels raise UnknownSourceError.
            percentage_cutoff (float, optional): Minimum percentage correlation
                retained in the inverse covariance matrix.

        Security note: GSAS-II ``.gpx`` files are Python pickle streams; loading
        a ``.gpx`` file can execute arbitrary code, so only use trusted files.
        """
        from gallop.io.registry import parse_pxrd_data

        data = parse_pxrd_data(
            filename,
            source,
            hklfile=hklfile,
            percentage_cutoff=percentage_cutoff,
        )
        self.data_file = filename
        self.sg_number = data.sg_number
        self.original_sg_number = (
            data.sg_number
            if data.original_sg_number is None
            else data.original_sg_number
        )
        self.space_group = data.space_group
        self.lattice = data.lattice
        self.hkl = data.hkl
        self.intensities = data.intensities
        self.inverse_covariance_matrix = data.inverse_covariance_matrix
        self.wavelength = data.wavelength
        self.profile = [] if data.profile is None else data.profile
        self.baseline_peaks = [] if data.baseline_peaks is None else data.baseline_peaks
        self.n_contributing_peaks = (
            [] if data.n_contributing_peaks is None else data.n_contributing_peaks
        )
        self.twotheta = [] if data.twotheta is None else data.twotheta
        self.dspacing = data.dspacing
        self.sg_setting = data.sg_setting
        self.unit_cell = data.unit_cell
        if data.single_crystal:
            self.PawleyChiSq = "Single Crystal"
            self.source = "dash single crystal"
        else:
            self.PawleyChiSq = data.pawley_chi_sq
            self.source = data.source.value
        if data.twotheta is not None and data.twotheta.size:
            self.dspacing = self.get_resolution(data.twotheta)
            self.data_resolution = self.get_resolution(data.twotheta[-1])
        elif data.dspacing is not None and data.dspacing.size:
            self.data_resolution = data.dspacing[-1]
        self.centrosymmetric = self.check_centre_of_symmetry()
        self.affine_matrices = self.get_affine_matrices()

    def check_centre_of_symmetry(self) -> bool:
        """
        Check if a structure is centrosymmetric from its resolved symmetry operations.

        The resolved setting operations are authoritative, so non-standard settings
        of centrosymmetric groups are recognised without coercing the cell or origin.

        Returns:
            bool: True if the resolved symmetric operations contain inversion.
        """
        if self.space_group is None:
            raise ValueError("space_group must be set before checking centrosymmetry")
        return self.space_group.is_centrosymmetric

    def get_affine_matrices(self) -> np.ndarray:
        """
        Get the setting-specific affine matrices of the space group.

        Used as the generic symmetry-expansion method for structure-factor
        calculation.  The operations are validated for group closure and cell
        compatibility before being returned.

        Returns:
            numpy array: affine matrices for the space group setting of shape
            (n, 4, 4), where n is the number of equivalent positions.

        Raises:
            ValueError: If no space group is assigned or the operations are
                invalid for the assigned lattice.
        """
        if self.space_group is None:
            raise ValueError("space_group must be set before computing affines")
        validate_space_group_operations(
            self.space_group.symmetry_ops, lattice=self.lattice
        )
        return self.space_group.affine_matrices

    def get_total_degrees_of_freedom(self, verbose: bool = True) -> None:
        """
        Once all ZMs have been added to the structure object, interrogate them
        to determine the total number of degrees of freedom.
        This is automatically called by the tensor preparation code, but can
        also be called directly to print out the information.

        Args:
            verbose (bool, optional): Print out the degrees of freedom.
                Defaults to True.
        """
        total_dof = 0
        total_external = 0
        total_internal = 0
        total_position = 0
        total_rotation = 0
        for zmat in self.zmatrices:
            total_dof += zmat.degrees_of_freedom
            total_external += zmat.external_degrees_of_freedom
            total_internal += zmat.internal_degrees_of_freedom
            total_position += zmat.position_degrees_of_freedom
            total_rotation += zmat.rotation_degrees_of_freedom
        self.total_degrees_of_freedom = total_dof
        self.total_external_degrees_of_freedom = total_external
        self.total_internal_degrees_of_freedom = total_internal
        self.total_position_degrees_of_freedom = total_position
        self.total_rotation_degrees_of_freedom = total_rotation
        if verbose:
            logger.info("Total degrees of freedom: %s", total_dof)
            logger.info(
                "Total external degrees of freedom: %s (pos: %s rot: %s)",
                total_external,
                total_position,
                total_rotation,
            )
            logger.info("Total internal degrees of freedom: %s", total_internal)
        zm_torsions = []
        for zmat in self.zmatrices:
            if self.ignore_H_atoms:
                if zmat.internal_degrees_of_freedom > 0:
                    idx = zmat.torsion_refinable_indices_no_H
                    zm_torsions.append(zmat.coords_radians_no_H[:, 2][idx])
            else:
                if zmat.internal_degrees_of_freedom > 0:
                    idx = zmat.torsion_refinable_indices
                    zm_torsions.append(zmat.coords_radians[:, 2][idx])
        if len(zm_torsions) > 0:
            self.zm_torsions = np.hstack(zm_torsions)
        else:
            self.zm_torsions = np.array([])
        self.total_dof_calculated = True

    def add_restraint(
        self,
        restraint: Mapping[str, Any] | _RestraintConfig,
        indexing: int = 1,
    ) -> None:
        """
        Add a restraint to use during the local optimisation that adds a penalty
        when distances, angles or torsions deviate from a specified value.

        Atoms can be addressed in two ways:

        * **Unique atom labels** (no ``zm`` keys): ``atom1`` to ``atom4`` are
          unique labels across all Z-matrices and are mapped to global indices in
          both the full and hydrogen-filtered atom tables.
        * **Z-matrix selectors** (all ``zmN`` for the restraint's atoms
          supplied: ``zm1``–``zm2`` for distances and ``zm1``–``zm4`` for
          angles/torsions): each ``zmN`` is either the integer position of a
          Z-matrix in :attr:`zmatrices` (one-based by default; see ``indexing``)
          or a selector string resolved in the order exact path -> basename ->
          unique substring (ambiguity raises ``ValueError``). Atoms are then
          addressed within that Z-matrix by non-hydrogen integer index
          (respecting ``indexing``) or by atom label. Mixing selector and label
          addressing across the atoms of one restraint is not allowed, and
          atom labels must be unique across all Z-matrices when using the
          label path.

        The atom indices are appended with ``value`` and ``weight`` and stored
        in the matching full and no-H restraint list for the restraint type.

        e.g. assuming atom1 = N1 and atom2 = Cl1, then the following is
        sufficient:
            Crystal.add_restraint({"type": "distance", "atom1": "N1",
                                    "atom2": "Cl1", "value": 3.0,
                                    "weight": 0.5})

        Args:
            restraint (Mapping or restraint model): Restraint specification or
                validated configuration model. Required keys are ``type``
                (``"distance"``, ``"angle"`` or ``"torsion"``), ``value``
                (Angstroms for distances, degrees for angles and torsions),
                ``weight`` and ``atom1``/``atom2`` (plus ``atom3``/``atom4`` for
                angles and torsions). Optional selector keys are ``zm1`` to
                ``zm4``.
            indexing (int, optional): Interpret integer Z-matrix and atom
                selectors as one-based (``1``, the default Z-matrix convention)
                or zero-based (``0``). Must be ``0`` or ``1``.

        Raises:
            ValueError: If required keys are missing, the restraint type is
                unknown, selectors are partially or ambiguously specified, or an
                atom or Z-matrix selector cannot be resolved.
        """
        if indexing not in (0, 1):
            raise ValueError("indexing must be 0 or 1")
        specification = _restraint_to_dict(restraint)
        restraint_type, restraint_value, restraint_weight, n_atoms = (
            _validate_restraint_spec(specification)
        )
        if _uses_zmatrix_selectors(specification, n_atoms):
            atom_idx, atom_idx_no_H = _resolve_zmatrix_indices(
                self.zmatrices, specification, n_atoms, indexing
            )
        else:
            atom_idx, atom_idx_no_H = _resolve_atom_label_indices(
                self.zmatrices, specification, n_atoms
            )
        row: list[Any] = [*atom_idx, restraint_value, restraint_weight]
        row_no_H: list[Any] = [*atom_idx_no_H, restraint_value, restraint_weight]
        if restraint_type == "distance":
            self.distance_restraints.append(row)
            self.distance_restraints_no_H.append(row_no_H)
        elif restraint_type == "angle":
            self.angle_restraints.append(row)
            self.angle_restraints_no_H.append(row_no_H)
        else:
            self.torsion_restraints.append(row)
            self.torsion_restraints_no_H.append(row_no_H)

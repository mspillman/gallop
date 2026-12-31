"""Restraint selector validation and atom-index resolution helpers."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np

import gallop.core.fragments as fragments
from gallop.core.restraints import RESTRAINT_ATOM_COUNTS


class RestraintConfig(Protocol):
    """Structural protocol for validated restraint models from the config boundary."""

    def model_dump(self, *, exclude_none: bool = ...) -> dict[str, Any]:
        """Return the restraint fields as a dictionary, optionally omitting unset fields."""
        ...


def restraint_to_dict(
    restraint: Mapping[str, Any] | RestraintConfig,
) -> dict[str, Any]:
    """Convert a restraint mapping or validated model into a plain specification dict."""
    if isinstance(restraint, Mapping):
        return dict(restraint)
    return restraint.model_dump(exclude_none=True)


def validate_restraint_spec(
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
    raw_value = specification["value"]
    raw_weight = specification["weight"]
    if isinstance(raw_value, bool) or not isinstance(raw_value, numbers.Real):
        raise ValueError("Restraint value must be a finite real number")
    if isinstance(raw_weight, bool) or not isinstance(raw_weight, numbers.Real):
        raise ValueError("Restraint weight must be a finite positive real number")
    if not math.isfinite(float(raw_value)):
        raise ValueError("Restraint value must be finite")
    if not math.isfinite(float(raw_weight)) or float(raw_weight) <= 0.0:
        raise ValueError("Restraint weight must be finite and greater than zero")
    n_atoms = RESTRAINT_ATOM_COUNTS[str(restraint_type)]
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


def uses_zmatrix_selectors(specification: Mapping[str, Any], n_atoms: int) -> bool:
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


def resolve_zmatrix_atom_index(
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
    matches = [
        index for index, label in enumerate(zmat.atom_names) if label == selector
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Atom label {selector!r} is ambiguous in Z-matrix {zmat.filename!r}; "
            "use an integer atom index instead"
        )
    raise ValueError(
        f"Atom label {selector!r} was not found in Z-matrix {zmat.filename!r}"
    )


def resolve_atom_label_indices(
    zmatrices: list[fragments.Fragment],
    specification: Mapping[str, Any],
    n_atoms: int,
    ignore_H_atoms: bool = True,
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
        if not ignore_H_atoms:
            atom_idx_no_H.append(atom_idx[-1])
            continue
        try:
            atom_idx_no_H.append(all_atom_names_no_H.index(selector))
        except ValueError as exc:
            raise ValueError(
                f"Atom label {selector!r} has no non-hydrogen counterpart"
            ) from exc
    return atom_idx, atom_idx_no_H


def resolve_zmatrix_indices(
    zmatrices: list[fragments.Fragment],
    specification: Mapping[str, Any],
    n_atoms: int,
    indexing: int,
    ignore_H_atoms: bool = True,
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
        local_index = resolve_zmatrix_atom_index(
            zmat, specification[f"atom{index + 1}"], indexing
        )
        if zmat.elements[local_index] == "H" and ignore_H_atoms:
            raise ValueError(
                f"Atom {specification[f'atom{index + 1}']!r} in Z-matrix "
                f"{zmat.filename!r} is hydrogen and has no non-hydrogen counterpart"
            )
        atom_idx.append(full_offsets[zm_index] + local_index)
        if not ignore_H_atoms:
            atom_idx_no_H.append(full_offsets[zm_index] + local_index)
            continue
        local_no_h = local_index - zmat.elements[:local_index].count("H")
        atom_idx_no_H.append(no_h_offsets[zm_index] + local_no_h)
    return atom_idx, atom_idx_no_H

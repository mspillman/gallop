"""Symmetry-operation parsing, comparison and validation helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pymatgen.core.lattice import Lattice
from pymatgen.core.operations import SymmOp


def format_hermann_mauguin(symbol: str) -> str:
    """Normalise a Hermann-Mauguin symbol for display in CIF/UI output."""
    return re.sub(r"\s+", " ", symbol.replace("_", "")).strip()


def _normalise_symbol(symbol: str) -> str:
    """Normalise a Hermann-Mauguin symbol for registry lookup."""
    return re.sub(r"[\s_]", "", symbol).casefold()


def _normalise_hall_symbol(symbol: str) -> str:
    """Normalise a Hall symbol by removing insignificant whitespace."""
    return re.sub(r"\s+", "", symbol)


def parse_symmetry_operation(xyz: str) -> SymmOp:
    """Parse one CIF-style symmetry-operation string into a pymatgen SymmOp."""
    text = xyz.strip()
    if not text:
        raise ValueError("symmetry operation must not be empty")
    try:
        operation = SymmOp.from_xyz_str(text)
    except Exception as exc:  # pymatgen raises ValueError/TypeError variants
        raise ValueError(f"malformed symmetry operation {xyz!r}") from exc
    _validate_operation_matrix(operation, xyz)
    return operation


def _validate_operation_matrix(operation: SymmOp, label: str | None = None) -> None:
    """Validate that an affine operation has an integral unimodular rotation part."""
    label = operation.as_xyz_str() if label is None else label
    matrix = np.asarray(operation.affine_matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"invalid affine matrix for symmetry operation {label!r}")
    rotation = matrix[:3, :3]
    rounded = np.round(rotation)
    if not np.allclose(rotation, rounded, atol=1e-5):
        raise ValueError(
            f"symmetry operation {label!r} has a non-integer rotation matrix"
        )
    determinant = float(np.linalg.det(rounded))
    if not np.isclose(abs(determinant), 1.0, atol=1e-6):
        raise ValueError(
            f"symmetry operation {label!r} has a non-unimodular rotation matrix"
        )
    translation = matrix[:3, 3]
    if not np.all(np.isfinite(translation)):
        raise ValueError(
            f"symmetry operation {label!r} has a non-finite translation vector"
        )


def _operation_key_from_matrix(
    matrix: NDArray[np.float64],
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Return a hashable key for an affine matrix with translation modulo 1."""
    rotation = tuple(int(round(value)) for value in matrix[:3, :3].ravel())
    translation = np.mod(matrix[:3, 3], 1.0)
    translation = np.where(
        np.isclose(translation, 1.0, atol=1e-6)
        | np.isclose(translation, 0.0, atol=1e-6),
        0.0,
        translation,
    )
    translation_key = tuple(round(float(value), 6) for value in translation)
    return rotation, translation_key


def _operation_key(operation: SymmOp) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Return a hashable key for an operation with translation reduced modulo 1."""
    return _operation_key_from_matrix(
        np.asarray(operation.affine_matrix, dtype=np.float64)
    )


def operation_keys(
    operations: Sequence[SymmOp],
) -> frozenset[tuple[tuple[int, ...], tuple[float, ...]]]:
    """Return the reduced operation keys for a sequence of operations."""
    return frozenset(_operation_key(operation) for operation in operations)


def same_symmetry_operations(left: Sequence[SymmOp], right: Sequence[SymmOp]) -> bool:
    """Return whether two operation sequences describe the same group.

    Operations are compared by their integral rotation part and by translation
    components modulo the unit lattice, so alternative equivalent translation
    representations (for example ``-1/2`` and ``+1/2``) compare equal.

    Args:
        left: First sequence of symmetry operations.
        right: Second sequence of symmetry operations.

    Returns:
        ``True`` when the two operation sets are equivalent modulo translations.
    """
    if len(left) != len(right):
        return False
    return operation_keys(left) == operation_keys(right)


def _cell_metric(lattice: Lattice) -> NDArray[np.float64]:
    """Return the direct-space metric tensor for a pymatgen lattice."""
    matrix = np.asarray(lattice.matrix, dtype=np.float64)
    return np.asarray(matrix @ matrix.T, dtype=np.float64)


def validate_cell_compatibility(
    symmetry_ops: Sequence[SymmOp],
    lattice: Lattice,
    *,
    relative_tolerance: float = 1e-4,
) -> None:
    """Validate that supplied symmetry rotations preserve the unit-cell metric.

    The metric tensor is normalised by its largest absolute element before
    comparison, so the tolerance is independent of cell size.  The default
    bound of ``1e-4`` of the largest metric element allows experimental cell
    parameters rounded to about a few thousandths of a degree while still
    rejecting genuine setting/cell mismatches.

    Args:
        symmetry_ops: Symmetry operations whose rotational parts are checked.
        lattice: Unit cell in which the operations must act.
        relative_tolerance: Scale-normalised tolerance for metric preservation.

    Raises:
        ValueError: If any rotational operation does not preserve the metric.
    """
    metric = _cell_metric(lattice)
    scale = float(np.max(np.abs(metric)))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("unit cell metric must be finite and positive")
    normalised_metric = metric / scale
    for operation in symmetry_ops:
        rotation = np.round(
            np.asarray(operation.affine_matrix, dtype=np.float64)[:3, :3]
        )
        transformed = rotation.T @ normalised_metric @ rotation
        if not np.allclose(
            transformed, normalised_metric, rtol=1e-5, atol=relative_tolerance
        ):
            raise ValueError(
                "space-group operations are incompatible with the supplied unit cell"
            )


def _encode_operation_codes(
    rotations: NDArray[np.int64], translations: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Encode rounded rotation/translation keys as fixed-width integer rows.

    The encoding matches :func:`_operation_key_from_matrix` (integer rotation
    part and translation modulo 1 rounded to six decimal places) so closure
    checking can compare every group product against the operation set without
    constructing temporary operations.
    """
    translation_mod = np.mod(translations, 1.0)
    near_integer = np.isclose(translation_mod, 0.0, atol=1e-6) | np.isclose(
        translation_mod, 1.0, atol=1e-6
    )
    translation_mod = np.where(near_integer, 0.0, translation_mod)
    rounded_translation = np.round(translation_mod, 6)
    translation_codes = np.rint(rounded_translation * 1_000_000.0).astype(np.int64)
    rotation_codes = rotations.reshape(rotations.shape[:-2] + (9,))
    return np.concatenate((rotation_codes, translation_codes), axis=-1)


def validate_space_group_operations(
    symmetry_ops: Sequence[SymmOp], *, lattice: Lattice | None = None
) -> None:
    """Validate symmetry-operation closure and optional unit-cell compatibility.

    Args:
        symmetry_ops: Symmetry operations of one space-group setting.
        lattice: Optional unit cell used to validate metric compatibility.

    Raises:
        ValueError: If the operations are empty, duplicated, not closed under
            composition, or incompatible with ``lattice``.
    """
    if len(symmetry_ops) == 0:
        raise ValueError("at least one symmetry operation is required")
    matrices: list[NDArray[np.float64]] = []
    for operation in symmetry_ops:
        _validate_operation_matrix(operation)
        matrices.append(np.asarray(operation.affine_matrix, dtype=np.float64))
    keys = [_operation_key_from_matrix(matrix) for matrix in matrices]
    if len(set(keys)) != len(keys):
        raise ValueError("symmetry operations contain duplicates modulo the lattice")
    identity_key = _operation_key(
        SymmOp.from_rotation_and_translation(np.eye(3), np.zeros(3))
    )
    key_set = set(keys)
    if identity_key not in key_set:
        raise ValueError("symmetry operations do not contain the identity operation")
    rotations = np.rint(np.asarray([matrix[:3, :3] for matrix in matrices])).astype(
        np.int64
    )
    translations = np.asarray([matrix[:3, 3] for matrix in matrices], dtype=np.float64)
    expected_codes = _encode_operation_codes(rotations, translations)
    expected_bytes = {
        row.tobytes()
        for row in expected_codes.reshape(len(keys), expected_codes.shape[-1])
    }
    product_rotations = np.einsum("iab,jbc->ijac", rotations, rotations)
    product_translations = (
        np.einsum("iab,jb->ija", rotations, translations) + translations[:, None, :]
    )
    product_codes = _encode_operation_codes(
        product_rotations, product_translations
    ).reshape(-1, expected_codes.shape[-1])
    if any(row.tobytes() not in expected_bytes for row in product_codes):
        raise ValueError("symmetry operations are not closed under affine composition")
    if lattice is not None:
        validate_cell_compatibility(symmetry_ops, lattice)

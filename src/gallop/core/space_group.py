"""Setting-aware space-group resolution, symmetry operations and validation.

The module resolves an International Tables space-group number together with a
setting token, a Hall symbol, a Hermann-Mauguin symbol or explicit symmetry
operations into a :class:`ResolvedSpaceGroup`.  Resolution uses spglib's
Hall-number database so non-standard settings (axis permutations, cell choices
and origin choices) produce symmetry operations in the supplied cell basis
instead of being coerced to the default International Tables setting.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import spglib
from numpy.typing import NDArray
from pymatgen.core import Lattice
from pymatgen.core.operations import SymmOp
from pymatgen.symmetry.groups import SpaceGroup

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ResolvedSpaceGroup:
    """Space-group setting resolved to symmetry operations in the cell basis.

    Args:
        int_number: International Tables space-group number (1-230).
        symbol: Hermann-Mauguin symbol for the resolved setting.
        point_group: Hermann-Mauguin point-group symbol.
        symmetry_ops: Symmetry operations of the resolved setting.
        hall_number: spglib Hall number (1-530) when the setting was resolved
            from the Hall database; ``None`` for unmatched explicit operations.
        hall_symbol: Hall symbol of the resolved setting, when available.
        choice: Canonical spglib setting choice (for example ``"b1"``,
            ``"b3"``, ``"H"``, ``"R"`` or an origin-choice number), or the raw
            setting token when it was supplied explicitly.  Empty when the
            space group has a single setting.
        is_standard: Whether the resolved setting is the default International
            Tables setting for ``int_number``.
    """

    int_number: int
    symbol: str
    point_group: str
    symmetry_ops: tuple[SymmOp, ...]
    hall_number: int | None
    hall_symbol: str | None
    choice: str
    is_standard: bool

    def __eq__(self, other: object) -> bool:
        """Compare metadata and symmetry operations modulo lattice translations."""
        if not isinstance(other, ResolvedSpaceGroup):
            return NotImplemented
        return (
            self.int_number == other.int_number
            and self.symbol == other.symbol
            and self.point_group == other.point_group
            and self.hall_number == other.hall_number
            and self.hall_symbol == other.hall_symbol
            and self.choice == other.choice
            and self.is_standard == other.is_standard
            and same_symmetry_operations(self.symmetry_ops, other.symmetry_ops)
        )

    @property
    def affine_matrices(self) -> NDArray[np.float64]:
        """Return symmetry operations as affine matrices of shape ``(n_ops, 4, 4)``."""
        return np.asarray(
            [operation.affine_matrix for operation in self.symmetry_ops],
            dtype=np.float64,
        )

    @property
    def is_centrosymmetric(self) -> bool:
        """Return whether the resolved operations contain a spatial inversion."""
        inversion = -np.eye(3)
        return any(
            np.allclose(operation.affine_matrix[:3, :3], inversion, atol=1e-6)
            for operation in self.symmetry_ops
        )

    @property
    def crystal_system(self) -> str:
        """Return the crystal system derived from the point group."""
        if self.point_group in {"1", "-1"}:
            return "triclinic"
        if self.point_group in {"2", "m", "2/m"}:
            return "monoclinic"
        if self.point_group in {"222", "mm2", "mmm"}:
            return "orthorhombic"
        if self.point_group in {
            "4",
            "-4",
            "4/m",
            "422",
            "4mm",
            "-42m",
            "-4m2",
            "4/mmm",
        }:
            return "tetragonal"
        if self.point_group in {"3", "-3", "32", "3m", "-3m"}:
            return "trigonal"
        if self.point_group in {
            "6",
            "-6",
            "6/m",
            "622",
            "6mm",
            "-6m2",
            "-62m",
            "6/mmm",
        }:
            return "hexagonal"
        return "cubic"

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description preserving setting and operations."""
        return {
            "int_number": self.int_number,
            "symbol": self.symbol,
            "point_group": self.point_group,
            "hall_number": self.hall_number,
            "hall_symbol": self.hall_symbol,
            "choice": self.choice,
            "is_standard": self.is_standard,
            "symmetry_operations": [
                operation.as_xyz_str() for operation in self.symmetry_ops
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResolvedSpaceGroup:
        """Reconstruct and validate a resolved space group from :meth:`as_dict` output."""
        raw_operations = data.get("symmetry_operations")
        if not isinstance(raw_operations, (list, tuple)) or len(raw_operations) == 0:
            raise ValueError("resolved space group requires symmetry operations")
        operations = tuple(
            _parse_symmetry_operation(str(raw)) for raw in raw_operations
        )
        validate_space_group_operations(operations)
        hall_number = data.get("hall_number")
        hall_symbol = data.get("hall_symbol")
        return cls(
            int_number=int(data["int_number"]),
            symbol=str(data["symbol"]),
            point_group=str(data["point_group"]),
            symmetry_ops=operations,
            hall_number=None if hall_number is None else int(hall_number),
            hall_symbol=None if hall_symbol is None else str(hall_symbol),
            choice=str(data.get("choice", "")),
            is_standard=bool(data.get("is_standard", False)),
        )


@dataclass(frozen=True, slots=True)
class _HallType:
    """Cached metadata for one spglib Hall-number entry."""

    hall_number: int
    number: int
    short_symbol: str
    full_symbol: str
    hall_symbol: str
    choice: str
    point_group: str


@lru_cache(maxsize=1)
def _hall_types() -> tuple[_HallType, ...]:
    """Return cached metadata for all 530 spglib Hall-number settings."""
    entries: list[_HallType] = []
    for hall_number in range(1, 531):
        raw: Any = spglib.get_spacegroup_type(hall_number)
        entries.append(
            _HallType(
                hall_number=hall_number,
                number=int(raw.number),
                short_symbol=str(raw.international_short),
                full_symbol=str(raw.international_full),
                hall_symbol=str(raw.hall_symbol),
                choice=str(raw.choice),
                point_group=str(raw.pointgroup_international),
            )
        )
    return tuple(entries)


def _hall_type(hall_number: int) -> _HallType:
    """Return the validated metadata record for a Hall number."""
    if not 1 <= hall_number <= 530:
        raise ValueError(f"Hall number {hall_number} must lie between 1 and 530")
    return _hall_types()[hall_number - 1]


def _halls_for_number(int_number: int) -> list[_HallType]:
    """Return all Hall settings for an International Tables space-group number."""
    if not 1 <= int_number <= 230:
        raise ValueError(f"space-group number {int_number} must lie between 1 and 230")
    return [entry for entry in _hall_types() if entry.number == int_number]


def _standard_hall_number(int_number: int) -> int:
    """Return the first (default International Tables) Hall number for a group."""
    halls = _halls_for_number(int_number)
    return halls[0].hall_number


def _format_hermann_mauguin(symbol: str) -> str:
    """Normalise a Hermann-Mauguin symbol for display in CIF/UI output."""
    return re.sub(r"\s+", " ", symbol.replace("_", "")).strip()


def _normalise_symbol(symbol: str) -> str:
    """Normalise a Hermann-Mauguin symbol for registry lookup."""
    return re.sub(r"[\s_]", "", symbol).casefold()


def _normalise_hall_symbol(symbol: str) -> str:
    """Normalise a Hall symbol by removing insignificant whitespace."""
    return re.sub(r"\s+", "", symbol)


def _parse_symmetry_operation(xyz: str) -> SymmOp:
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


def _operation_key(operation: SymmOp) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Return a hashable key for an operation with translation reduced modulo 1."""
    matrix = np.asarray(operation.affine_matrix, dtype=np.float64)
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


def _operation_keys(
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
    return _operation_keys(left) == _operation_keys(right)


def _cell_metric(lattice: Lattice) -> NDArray[np.float64]:
    """Return the direct-space metric tensor for a pymatgen lattice."""
    matrix = np.asarray(lattice.matrix, dtype=np.float64)
    return matrix @ matrix.T


def validate_cell_compatibility(
    symmetry_ops: Sequence[SymmOp],
    lattice: Lattice,
    *,
    relative_tolerance: float = 1e-3,
) -> None:
    """Validate that supplied symmetry rotations preserve the unit-cell metric.

    Args:
        symmetry_ops: Symmetry operations whose rotational parts are checked.
        lattice: Unit cell in which the operations must act.
        relative_tolerance: Tolerance relative to the largest metric-tensor
            element, allowing rounding in experimental cell parameters.

    Raises:
        ValueError: If any rotational operation does not preserve the metric.
    """
    metric = _cell_metric(lattice)
    scale = max(float(np.max(np.abs(metric))), 1.0)
    tolerance = relative_tolerance * scale
    for operation in symmetry_ops:
        rotation = np.round(
            np.asarray(operation.affine_matrix, dtype=np.float64)[:3, :3]
        )
        transformed = rotation.T @ metric @ rotation
        if not np.allclose(transformed, metric, rtol=1e-5, atol=tolerance):
            raise ValueError(
                "space-group operations are incompatible with the supplied unit cell"
            )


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
    for operation in symmetry_ops:
        _validate_operation_matrix(operation)
    keys = [_operation_key(operation) for operation in symmetry_ops]
    if len(set(keys)) != len(keys):
        raise ValueError("symmetry operations contain duplicates modulo the lattice")
    identity_key = _operation_key(
        SymmOp.from_rotation_and_translation(np.eye(3), np.zeros(3))
    )
    key_set = set(keys)
    if identity_key not in key_set:
        raise ValueError("symmetry operations do not contain the identity operation")
    for left in symmetry_ops:
        left_matrix = np.asarray(left.affine_matrix, dtype=np.float64)
        for right in symmetry_ops:
            right_matrix = np.asarray(right.affine_matrix, dtype=np.float64)
            product = left_matrix @ right_matrix
            product_op = SymmOp.from_rotation_and_translation(
                np.round(product[:3, :3]), product[:3, 3]
            )
            if _operation_key(product_op) not in key_set:
                raise ValueError(
                    "symmetry operations are not closed under affine composition"
                )
    if lattice is not None:
        validate_cell_compatibility(symmetry_ops, lattice)


def _operations_from_database(
    hall_number: int,
) -> tuple[SymmOp, ...]:
    """Return symmetry operations for one spglib Hall number in its setting basis."""
    data: Any = spglib.get_symmetry_from_database(hall_number)
    operations: list[SymmOp] = []
    for rotation, translation in zip(data["rotations"], data["translations"]):
        operation = SymmOp.from_rotation_and_translation(
            np.asarray(rotation, dtype=np.float64),
            np.asarray(translation, dtype=np.float64),
        )
        _validate_operation_matrix(operation)
        operations.append(operation)
    if not operations:
        raise ValueError(f"spglib returned no operations for Hall number {hall_number}")
    return tuple(operations)


def _operations_for_entry(entry: _HallType) -> tuple[SymmOp, ...]:
    """Return setting operations for a resolved Hall entry.

    The spglib Hall database defines each setting basis.  For the default
    International Tables setting pymatgen's canonical operation ordering and
    fractional-translation representation is used when it matches the database
    group, preserving historical numerical output; non-standard settings use
    the Hall-database operations directly.
    """
    database_ops = _operations_from_database(entry.hall_number)
    if entry.hall_number != _standard_hall_number(entry.number):
        return database_ops
    try:
        pymatgen_ops = tuple(SpaceGroup(entry.full_symbol).symmetry_ops)
    except (ValueError, KeyError):
        return database_ops
    if len(pymatgen_ops) == len(database_ops) and _operation_keys(
        pymatgen_ops
    ) == _operation_keys(database_ops):
        return pymatgen_ops
    return database_ops


def _candidate_halls_for_setting(it_number: int, setting: str) -> int:
    """Resolve an IT number plus setting token to a single Hall number.

    Setting tokens may be spglib choice labels (for example ``"b1"``, ``"H"``,
    ``"R"`` or origin choices ``"1"``/``"2"``) or 1-based numeric indices in
    the ordered setting list for the space-group number (for example ``3``
    selects the third setting, ``b3`` for SG 14).
    """
    halls = _halls_for_number(it_number)
    token = setting.strip()
    if not token:
        return halls[0].hall_number
    for entry in halls:
        if entry.choice == token:
            return entry.hall_number
    folded = token.casefold()
    for entry in halls:
        if entry.choice.casefold() == folded and entry.choice:
            return entry.hall_number
    if token.isdigit():
        index = int(token)
        if 1 <= index <= len(halls):
            return halls[index - 1].hall_number
        raise ValueError(
            f"unknown setting {setting!r} for space-group number {it_number}: "
            f"numeric settings must be between 1 and {len(halls)}"
        )
    available = [entry.choice for entry in halls if entry.choice]
    available_text = ", ".join(available) if available else "none"
    raise ValueError(
        f"unknown setting {setting!r} for space-group number {it_number}; "
        f"available choices: {available_text}"
    )


def _candidate_halls_for_hall_symbol(hall_symbol: str) -> list[int]:
    """Return all Hall numbers whose Hall symbol matches the normalised input."""
    target = _normalise_hall_symbol(hall_symbol)
    matches = [
        entry.hall_number
        for entry in _hall_types()
        if _normalise_hall_symbol(entry.hall_symbol) == target
    ]
    if not matches:
        raise ValueError(f"unknown Hall symbol {hall_symbol!r}")
    return matches


def _hall_symbols(entry: _HallType) -> set[str]:
    """Return all normalised Hermann-Mauguin spellings for one Hall entry."""
    spellings = {entry.short_symbol, entry.full_symbol}
    spellings.update(part.strip() for part in entry.short_symbol.split("="))
    return {_normalise_symbol(spelling) for spelling in spellings if spelling}


def _candidate_halls_for_hermann_mauguin(symbol: str) -> list[int]:
    """Return all Hall numbers matching a Hermann-Mauguin symbol."""
    target = _normalise_symbol(symbol)
    if not target:
        raise ValueError("Hermann-Mauguin space-group symbol must not be empty")
    matches = [
        entry.hall_number for entry in _hall_types() if target in _hall_symbols(entry)
    ]
    if not matches:
        raise ValueError(f"unknown Hermann-Mauguin space-group symbol {symbol!r}")
    return matches


def _resolve_hall_candidates(
    *,
    it_number: int | None,
    setting: str | None,
    hall_number: int | None,
    hall_symbol: str | None,
    hermann_mauguin: str | None,
) -> list[int]:
    """Narrow all Hall settings using the supplied metadata constraints."""
    if (
        it_number is None
        and setting is None
        and hall_number is None
        and hall_symbol is None
        and hermann_mauguin is None
    ):
        return [entry.hall_number for entry in _hall_types()]
    candidates: set[int] | None = None

    def narrow(values: set[int]) -> None:
        """Intersect the current candidate set with another constraint."""
        nonlocal candidates
        candidates = values if candidates is None else candidates & values

    if hall_number is not None:
        _hall_type(hall_number)
        narrow({hall_number})
    if hall_symbol is not None:
        narrow(set(_candidate_halls_for_hall_symbol(hall_symbol)))
    if setting is not None:
        if it_number is None:
            raise ValueError(
                "a space-group setting token requires an International Tables number"
            )
        narrow({_candidate_halls_for_setting(it_number, setting)})
    if hermann_mauguin is not None:
        narrow(set(_candidate_halls_for_hermann_mauguin(hermann_mauguin)))
    if it_number is not None:
        narrow({entry.hall_number for entry in _halls_for_number(it_number)})
    if not candidates:
        raise ValueError(
            "space-group identifiers are inconsistent: "
            f"number={it_number!r}, setting={setting!r}, hall_number={hall_number!r}, "
            f"hall_symbol={hall_symbol!r}, hermann_mauguin={hermann_mauguin!r}"
        )
    return sorted(candidates)


def resolve_space_group(
    *,
    it_number: int | None = None,
    setting: str | None = None,
    hall_number: int | None = None,
    hall_symbol: str | None = None,
    hermann_mauguin: str | None = None,
    symmetry_operations: Sequence[str] | None = None,
    lattice: Lattice | None = None,
) -> ResolvedSpaceGroup:
    """Resolve a space-group setting into symmetry operations and affine matrices.

    The resolver accepts any consistent combination of an International Tables
    number, a setting token, a Hall number or symbol, a Hermann-Mauguin symbol
    and explicit symmetry operations.  Consistency is validated rather than
    silently coercing conflicting metadata to the default setting.

    Args:
        it_number: International Tables space-group number (1-230).
        setting: Setting token such as ``"b1"``, ``"b3"``, ``"H"``, ``"R"``
            or a 1-based numeric setting index for the space-group number.
        hall_number: spglib Hall number (1-530).
        hall_symbol: Hall symbol, for example ``"-P 2ybc"``.
        hermann_mauguin: Hermann-Mauguin symbol, optionally with a trailing
            setting suffix such as ``"R -3:R"``.
        symmetry_operations: Explicit CIF-style operations such as
            ``"x, y, z"``; when omitted, operations come from the resolved
            spglib Hall setting.
        lattice: Optional unit cell used to validate metric compatibility.

    Returns:
        A :class:`ResolvedSpaceGroup` with setting-specific symmetry operations.

    Raises:
        ValueError: If the metadata are unknown, malformed or mutually
            inconsistent, or if the operations fail closure/cell validation.
    """
    if hermann_mauguin is not None and setting is None and ":" in hermann_mauguin:
        base_symbol, suffix = hermann_mauguin.rsplit(":", 1)
        if suffix.strip():
            hermann_mauguin = base_symbol.strip()
            setting = suffix.strip()
    if (
        it_number is None
        and setting is None
        and hall_number is None
        and hall_symbol is None
        and hermann_mauguin is None
        and not symmetry_operations
    ):
        raise ValueError("no space-group identifiers supplied")

    candidate_halls = _resolve_hall_candidates(
        it_number=it_number,
        setting=setting,
        hall_number=hall_number,
        hall_symbol=hall_symbol,
        hermann_mauguin=hermann_mauguin,
    )

    if symmetry_operations:
        explicit_ops = tuple(
            _parse_symmetry_operation(raw) for raw in symmetry_operations
        )
        validate_space_group_operations(explicit_ops)
        explicit_keys = _operation_keys(explicit_ops)
        matched_halls: list[_HallType] = []
        for candidate in candidate_halls:
            entry = _hall_type(candidate)
            database_ops = _operations_from_database(entry.hall_number)
            if _operation_keys(database_ops) == explicit_keys:
                matched_halls.append(entry)
        if not matched_halls:
            raise ValueError(
                "explicit symmetry operations do not match the supplied "
                "space-group number, setting, Hall symbol or Hermann-Mauguin symbol"
            )
        entry = matched_halls[0]
        operations = explicit_ops
    else:
        entry = _hall_type(candidate_halls[0])
        operations = _operations_for_entry(entry)

    validate_space_group_operations(operations, lattice=lattice)
    standard_hall = _standard_hall_number(entry.number)
    return ResolvedSpaceGroup(
        int_number=entry.number,
        symbol=_format_hermann_mauguin(entry.full_symbol),
        point_group=entry.point_group,
        symmetry_ops=operations,
        hall_number=entry.hall_number,
        hall_symbol=entry.hall_symbol,
        choice=entry.choice if entry.choice else str(setting or ""),
        is_standard=entry.hall_number == standard_hall,
    )


def space_group_from_cif_metadata(
    *,
    it_number: int | None,
    hermann_mauguin: str | None,
    hall_symbol: str | None,
    setting: str | None,
    symmetry_operations: Sequence[str],
    lattice: Lattice | None,
) -> ResolvedSpaceGroup:
    """Resolve the space-group metadata read from a CIF block.

    Explicit symmetry operations take precedence over the Hall symbol, H-M name
    and space-group number, but all supplied metadata must remain consistent.

    Args:
        it_number: Space-group number from the CIF block, if present.
        hermann_mauguin: Hermann-Mauguin name from the CIF block, if present.
        hall_symbol: Hall symbol from the CIF block, if present.
        setting: Setting token stored alongside the CIF metadata, if present.
        symmetry_operations: Explicit symmetry-operation strings from the CIF.
        lattice: Unit cell parsed from the CIF block.

    Returns:
        The resolved space-group setting with CIF-consistent operations.
    """
    if setting is not None and it_number is None:
        base = resolve_space_group(
            hermann_mauguin=hermann_mauguin,
            hall_symbol=hall_symbol,
            symmetry_operations=symmetry_operations or None,
            lattice=lattice,
        )
        it_number = base.int_number
    return resolve_space_group(
        it_number=it_number,
        setting=setting,
        hermann_mauguin=hermann_mauguin,
        hall_symbol=hall_symbol,
        symmetry_operations=symmetry_operations or None,
        lattice=lattice,
    )

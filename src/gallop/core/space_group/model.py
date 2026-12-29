"""Resolved space-group setting record and serialisation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pymatgen.core.operations import SymmOp

from gallop.core.space_group.hall import (
    _match_hall_entry_for_operations,
    _standard_hall_number,
)
from gallop.core.space_group.operations import (
    _format_hermann_mauguin,
    _parse_symmetry_operation,
    same_symmetry_operations,
    validate_space_group_operations,
)


@dataclass(frozen=True, slots=True)
class ResolvedSpaceGroup:
    """Space-group setting resolved to symmetry operations in the cell basis.

    Args:
        int_number: International Tables space-group number (1-230).
        symbol: Hermann-Mauguin symbol for the resolved setting.
        point_group: Hermann-Mauguin point-group symbol.
        symmetry_ops: Symmetry operations of the resolved setting.
        hall_number: spglib Hall number (1-530) of the resolved setting.
            Resolution rejects operation sets that do not match the Hall
            database, so resolved settings always carry a Hall number.
        hall_symbol: Hall symbol of the resolved setting, when available.
        choice: Canonical spglib setting choice (for example ``"b1"``,
            ``"b3"``, ``"H"``, ``"R"`` or an origin-choice number).  Empty
            when the space group has a single setting, regardless of how the
            setting was supplied.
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
    def has_origin_centered_inversion(self) -> bool:
        """Return whether inversion through the origin is present modulo the lattice.

        The identity ``B = sum f sin(2*pi*h.r) = 0`` for every reflection holds
        only when the inversion operation has an integral translation after
        reduction modulo the unit cell.  Centrosymmetric origin-choice settings
        such as SG 48 choice 1 place the inversion at a fractional translation,
        where ``B`` is generally nonzero even though the group is centrosymmetric.
        """
        inversion = -np.eye(3)
        for operation in self.symmetry_ops:
            matrix = np.asarray(operation.affine_matrix, dtype=np.float64)
            if not np.allclose(matrix[:3, :3], inversion, atol=1e-6):
                continue
            translation = np.mod(matrix[:3, 3], 1.0)
            if np.allclose(translation, 0.0, atol=1e-6) or np.allclose(
                translation, 1.0, atol=1e-6
            ):
                return True
        return False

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
        """Reconstruct and validate a resolved space group from :meth:`as_dict` output.

        The symmetry operations are matched against the spglib Hall database and
        the canonical setting metadata are recomputed from the matched setting.
        Supplied ``int_number``, ``hall_number``, ``is_standard``, ``symbol``,
        ``point_group``, ``hall_symbol`` and ``choice`` values must agree with
        the operations and are rejected when inconsistent, so a tampered record
        cannot be accepted with mismatched space-group metadata.
        """
        raw_operations = data.get("symmetry_operations")
        if not isinstance(raw_operations, (list, tuple)) or len(raw_operations) == 0:
            raise ValueError("resolved space group requires symmetry operations")
        operations = tuple(
            _parse_symmetry_operation(str(raw)) for raw in raw_operations
        )
        validate_space_group_operations(operations)
        hall_number_raw = data.get("hall_number")
        hall_number = None if hall_number_raw is None else int(hall_number_raw)
        entry = _match_hall_entry_for_operations(
            operations,
            hall_number=hall_number,
            claimed_choice=data.get("choice"),
            claimed_hall_symbol=data.get("hall_symbol"),
            claimed_symbol=data.get("symbol"),
            claimed_point_group=data.get("point_group"),
        )
        if "int_number" not in data:
            raise ValueError("resolved space group metadata requires int_number")
        claimed_int_number = int(data["int_number"])
        if claimed_int_number != entry.number:
            raise ValueError(
                f"int_number {claimed_int_number} is inconsistent with Hall number "
                f"{entry.hall_number} (space-group number {entry.number})"
            )
        is_standard = entry.hall_number == _standard_hall_number(entry.number)
        if "is_standard" in data and bool(data["is_standard"]) != is_standard:
            raise ValueError(
                f"is_standard={bool(data['is_standard'])!r} is inconsistent with "
                f"Hall number {entry.hall_number} for space-group number "
                f"{entry.number}"
            )
        return cls(
            int_number=entry.number,
            symbol=_format_hermann_mauguin(entry.full_symbol),
            point_group=entry.point_group,
            symmetry_ops=operations,
            hall_number=entry.hall_number,
            hall_symbol=entry.hall_symbol,
            choice=entry.choice,
            is_standard=is_standard,
        )

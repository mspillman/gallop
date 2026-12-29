"""Resolve space-group metadata into a setting-aware record."""

from __future__ import annotations

from collections.abc import Sequence

from pymatgen.core.lattice import Lattice

from gallop.core.space_group.hall import (
    _hall_type,
    _HallType,
    _operations_for_entry,
    _operations_from_database,
    _resolve_hall_candidates,
    _split_hermann_mauguin_setting,
    _standard_hall_number,
)
from gallop.core.space_group.model import ResolvedSpaceGroup
from gallop.core.space_group.operations import (
    _format_hermann_mauguin,
    _operation_keys,
    _parse_symmetry_operation,
    validate_space_group_operations,
)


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
    silently coercing conflicting metadata to the default setting.  A trailing
    ``:setting`` suffix on ``hermann_mauguin`` is always parsed and merged with
    an explicit ``setting`` token; when no International Tables number is
    supplied, the number is derived from an unambiguous base H-M or Hall symbol.

    Args:
        it_number: International Tables space-group number (1-230).
        setting: Setting token such as ``"b1"``, ``"b3"``, ``"H"``, ``"R"``
            or a 1-based numeric setting index for the space-group number.
        hall_number: spglib Hall number (1-530).
        hall_symbol: Hall symbol, for example ``"-P 2ybc"``.
        hermann_mauguin: Hermann-Mauguin symbol, optionally with a trailing
            setting suffix such as ``"R -3:R"``.  The suffix must agree with an
            explicit ``setting`` token when both are supplied.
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
    settings: list[str] = []
    if hermann_mauguin is not None:
        hermann_mauguin, suffix = _split_hermann_mauguin_setting(hermann_mauguin)
        if suffix is not None:
            settings.append(suffix)
    if setting is not None:
        settings.append(setting)
    if (
        it_number is None
        and not settings
        and hall_number is None
        and hall_symbol is None
        and hermann_mauguin is None
        and not symmetry_operations
    ):
        raise ValueError("no space-group identifiers supplied")

    candidate_halls = _resolve_hall_candidates(
        it_number=it_number,
        settings=settings,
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
        choice=entry.choice,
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

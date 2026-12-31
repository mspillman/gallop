"""spglib Hall-database lookup and setting-candidate resolution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import spglib
from pymatgen.core.operations import SymmOp
from pymatgen.symmetry.groups import SpaceGroup

from gallop.core.space_group.operations import (
    _normalise_hall_symbol,
    _normalise_symbol,
    _validate_operation_matrix,
    format_hermann_mauguin,
    operation_keys,
    same_symmetry_operations,
)

get_spacegroup_type = spglib.get_spacegroup_type  # type: ignore[attr-defined]
get_symmetry_from_database = spglib.get_symmetry_from_database  # type: ignore[attr-defined]


@dataclass(frozen=True, slots=True)
class HallType:
    """Cached metadata for one spglib Hall-number entry."""

    hall_number: int
    number: int
    short_symbol: str
    full_symbol: str
    hall_symbol: str
    choice: str
    point_group: str


@lru_cache(maxsize=1)
def _hall_types() -> tuple[HallType, ...]:
    """Return cached metadata for all 530 spglib Hall-number settings."""
    entries: list[HallType] = []
    for hall_number in range(1, 531):
        raw: Any = get_spacegroup_type(hall_number)
        entries.append(
            HallType(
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


def hall_type(hall_number: int) -> HallType:
    """Return the validated metadata record for a Hall number."""
    if not 1 <= hall_number <= 530:
        raise ValueError(f"Hall number {hall_number} must lie between 1 and 530")
    return _hall_types()[hall_number - 1]


def _halls_for_number(int_number: int) -> list[HallType]:
    """Return all Hall settings for an International Tables space-group number."""
    if not 1 <= int_number <= 230:
        raise ValueError(f"space-group number {int_number} must lie between 1 and 230")
    return [entry for entry in _hall_types() if entry.number == int_number]


def standard_hall_number(int_number: int) -> int:
    """Return the first (default International Tables) Hall number for a group."""
    halls = _halls_for_number(int_number)
    return halls[0].hall_number


def operations_from_database(
    hall_number: int,
) -> tuple[SymmOp, ...]:
    """Return symmetry operations for one spglib Hall number in its setting basis."""
    data: Any = get_symmetry_from_database(hall_number)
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


def operations_for_entry(entry: HallType) -> tuple[SymmOp, ...]:
    """Return setting operations for a resolved Hall entry.

    The spglib Hall database defines each setting basis.  For the default
    International Tables setting pymatgen's canonical operation ordering and
    fractional-translation representation is used when the exact symbol (or,
    for symbols pymatgen cannot parse in full form, the short symbol) matches
    the database group, preserving historical numerical output; non-standard
    settings use the Hall-database operations directly.
    """
    database_ops = operations_from_database(entry.hall_number)
    if entry.hall_number != standard_hall_number(entry.number):
        return database_ops
    database_keys = operation_keys(database_ops)
    for symbol in (entry.full_symbol, entry.short_symbol):
        try:
            pymatgen_ops = tuple(SpaceGroup(symbol).symmetry_ops)
        except (ValueError, KeyError):
            continue
        if (
            len(pymatgen_ops) == len(database_ops)
            and operation_keys(pymatgen_ops) == database_keys
        ):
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


def _hall_symbols(entry: HallType) -> set[str]:
    """Return all normalised Hermann-Mauguin spellings for one Hall entry."""
    spellings = {entry.short_symbol, entry.full_symbol}
    spellings.update(part.strip() for part in entry.short_symbol.split("="))
    return {_normalise_symbol(spelling) for spelling in spellings if spelling}


def _validate_claimed_hall_metadata(
    entry: HallType,
    *,
    claimed_symbol: Any,
    claimed_point_group: Any,
    claimed_hall_symbol: Any,
    claimed_choice: Any,
) -> None:
    """Validate supplied metadata fields against a matched Hall-database entry."""
    if claimed_symbol is not None and _normalise_symbol(
        str(claimed_symbol)
    ) not in _hall_symbols(entry):
        raise ValueError(
            f"symbol {claimed_symbol!r} is inconsistent with Hall number "
            f"{entry.hall_number} ({format_hermann_mauguin(entry.full_symbol)!r})"
        )
    if claimed_point_group is not None and _normalise_symbol(
        str(claimed_point_group)
    ) != _normalise_symbol(entry.point_group):
        raise ValueError(
            f"point_group {claimed_point_group!r} is inconsistent with Hall "
            f"number {entry.hall_number} ({entry.point_group!r})"
        )
    if claimed_hall_symbol is not None and _normalise_hall_symbol(
        str(claimed_hall_symbol)
    ) != _normalise_hall_symbol(entry.hall_symbol):
        raise ValueError(
            f"hall_symbol {claimed_hall_symbol!r} is inconsistent with Hall "
            f"number {entry.hall_number} ({entry.hall_symbol!r})"
        )
    if claimed_choice is not None and str(claimed_choice) != entry.choice:
        raise ValueError(
            f"choice {claimed_choice!r} is inconsistent with Hall number "
            f"{entry.hall_number} ({entry.choice!r})"
        )


def _match_hall_entry_for_operations(
    operations: Sequence[SymmOp],
    *,
    hall_number: int | None,
    claimed_choice: Any,
    claimed_hall_symbol: Any,
    claimed_symbol: Any,
    claimed_point_group: Any,
) -> HallType:
    """Match parsed operations to a spglib Hall entry and validate metadata."""
    if hall_number is not None:
        entry = hall_type(hall_number)
        if not same_symmetry_operations(
            operations, operations_from_database(hall_number)
        ):
            raise ValueError(
                f"symmetry operations do not match Hall number {hall_number}"
            )
    else:
        keys = operation_keys(operations)
        matches = [
            entry
            for entry in _hall_types()
            if operation_keys(operations_from_database(entry.hall_number)) == keys
        ]
        if not matches:
            raise ValueError(
                "symmetry operations do not match any Hall-database space-group setting"
            )
        if len(matches) > 1:
            if claimed_choice is not None:
                matches = [
                    entry for entry in matches if str(claimed_choice) == entry.choice
                ]
            if claimed_hall_symbol is not None:
                target_hall = _normalise_hall_symbol(str(claimed_hall_symbol))
                matches = [
                    entry
                    for entry in matches
                    if _normalise_hall_symbol(entry.hall_symbol) == target_hall
                ]
            if claimed_symbol is not None:
                target_symbol = _normalise_symbol(str(claimed_symbol))
                matches = [
                    entry for entry in matches if target_symbol in _hall_symbols(entry)
                ]
            if len(matches) != 1:
                raise ValueError(
                    "symmetry operations match multiple Hall settings; "
                    "supply a consistent hall_number and metadata"
                )
        entry = matches[0]
    _validate_claimed_hall_metadata(
        entry,
        claimed_symbol=claimed_symbol,
        claimed_point_group=claimed_point_group,
        claimed_hall_symbol=claimed_hall_symbol,
        claimed_choice=claimed_choice,
    )
    return entry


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


def split_hermann_mauguin_setting(symbol: str) -> tuple[str, str | None]:
    """Split a trailing ``:setting`` suffix from a Hermann-Mauguin symbol."""
    if ":" not in symbol:
        return symbol, None
    base_symbol, suffix = symbol.rsplit(":", 1)
    base_symbol = base_symbol.strip()
    suffix = suffix.strip()
    if not suffix:
        raise ValueError(
            f"space-group setting suffix in Hermann-Mauguin symbol {symbol!r} "
            "must not be empty"
        )
    return base_symbol, suffix


def resolve_hall_candidates(
    *,
    it_number: int | None,
    settings: Sequence[str],
    hall_number: int | None,
    hall_symbol: str | None,
    hermann_mauguin: str | None,
) -> list[int]:
    """Narrow all Hall settings using the supplied metadata constraints."""
    if (
        it_number is None
        and not settings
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
        hall_type(hall_number)
        narrow({hall_number})
    if hall_symbol is not None:
        narrow(set(_candidate_halls_for_hall_symbol(hall_symbol)))
    if hermann_mauguin is not None:
        narrow(set(_candidate_halls_for_hermann_mauguin(hermann_mauguin)))
    if it_number is not None:
        narrow({entry.hall_number for entry in _halls_for_number(it_number)})
    if settings:
        if it_number is not None:
            for token in settings:
                narrow({_candidate_halls_for_setting(it_number, token)})
        else:
            if candidates is None:
                raise ValueError(
                    "a space-group setting token requires an International Tables number"
                )
            by_number: dict[int, set[int]] = {}
            for hall in candidates:
                entry = hall_type(hall)
                by_number.setdefault(entry.number, set()).add(hall)
            selected_halls: set[int] = set()
            unknown_errors: list[ValueError] = []
            for number, number_halls in by_number.items():
                try:
                    selected = {
                        _candidate_halls_for_setting(number, token)
                        for token in settings
                    }
                except ValueError as exc:
                    unknown_errors.append(exc)
                    continue
                if len(selected) != 1:
                    continue
                selected_hall = next(iter(selected))
                if selected_hall in number_halls:
                    selected_halls.add(selected_hall)
            if not selected_halls:
                if len(by_number) == 1 and unknown_errors:
                    raise unknown_errors[0]
                if len(by_number) == 1:
                    raise ValueError(
                        "space-group setting tokens are inconsistent: "
                        + ", ".join(repr(token) for token in settings)
                    )
                raise ValueError(
                    "no space-group setting "
                    + ", ".join(repr(token) for token in settings)
                    + " matches the supplied space-group identifiers"
                )
            narrow(selected_halls)
    if not candidates:
        raise ValueError(
            "space-group identifiers are inconsistent: "
            f"number={it_number!r}, setting={tuple(settings)!r}, "
            f"hall_number={hall_number!r}, hall_symbol={hall_symbol!r}, "
            f"hermann_mauguin={hermann_mauguin!r}"
        )
    if settings and it_number is None and hall_number is None:
        matched_numbers = sorted({hall_type(hall).number for hall in candidates})
        if len(matched_numbers) > 1:
            numbers_text = ", ".join(str(number) for number in matched_numbers)
            raise ValueError(
                "space-group setting is ambiguous: it matches International "
                f"Tables numbers {numbers_text}"
            )
    return sorted(candidates)

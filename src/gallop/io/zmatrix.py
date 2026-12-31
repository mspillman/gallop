"""DASH and Gaussian Z-matrix readers and boundary conversion to core fragments."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

import numpy as np

from gallop.core.fragments import Fragment
from gallop.io.models import ZMatrixData
from gallop.io.parsing import parse_float, parse_int

logger = logging.getLogger(__name__)


def read_dash_zmatrix(filename: str) -> ZMatrixData:
    """Read a DASH-format Z-matrix file into a validated ZMatrixData record."""
    elements: list[str] = []
    bond_lengths: list[float] = []
    bond_connections: list[int] = []
    bond_refinable: list[int] = []
    angles: list[float] = []
    angle_connections: list[int] = []
    angle_refinable: list[int] = []
    torsions: list[float] = []
    torsion_connections: list[int] = []
    torsion_refinable: list[int] = []
    occupancies: list[float] = []
    atom_names: list[str] = []
    dw_factors: dict[str, float] = {}
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            if line_no <= 3:
                continue
            fields = raw_line.split()
            if not fields:
                continue
            if len(fields) < 14:
                raise ValueError(
                    f"{filename}:{line_no}: expected at least 14 Z-matrix fields, "
                    f"found {len(fields)}"
                )
            element = fields[0]
            elements.append(element)
            bond_lengths.append(
                parse_float(
                    fields[1], filename=filename, line_no=line_no, field="bond length"
                )
            )
            bond_refinable.append(
                parse_int(
                    fields[2], filename=filename, line_no=line_no, field="bond flag"
                )
            )
            angles.append(
                parse_float(
                    fields[3], filename=filename, line_no=line_no, field="bond angle"
                )
            )
            angle_refinable.append(
                parse_int(
                    fields[4], filename=filename, line_no=line_no, field="angle flag"
                )
            )
            torsions.append(
                parse_float(
                    fields[5], filename=filename, line_no=line_no, field="torsion"
                )
            )
            torsion_refinable.append(
                parse_int(
                    fields[6], filename=filename, line_no=line_no, field="torsion flag"
                )
            )
            bond_connections.append(
                parse_int(
                    fields[7],
                    filename=filename,
                    line_no=line_no,
                    field="bond connection",
                )
            )
            angle_connections.append(
                parse_int(
                    fields[8],
                    filename=filename,
                    line_no=line_no,
                    field="angle connection",
                )
            )
            torsion_connections.append(
                parse_int(
                    fields[9],
                    filename=filename,
                    line_no=line_no,
                    field="torsion connection",
                )
            )
            if element not in dw_factors:
                dw_factors[element] = parse_float(
                    fields[10],
                    filename=filename,
                    line_no=line_no,
                    field="Debye-Waller factor",
                )
            occupancies.append(
                parse_float(
                    fields[11],
                    filename=filename,
                    line_no=line_no,
                    field="occupancy",
                )
            )
            atom_names.append(fields[13])
    if not elements:
        raise ValueError(f"{filename}: Z-matrix contains no atoms")
    coords = np.asarray([bond_lengths, angles, torsions], dtype=np.float64).T
    return ZMatrixData(
        elements=tuple(elements),
        coords=coords,
        bond_connection=np.asarray(bond_connections, dtype=np.int64),
        angle_connection=np.asarray(angle_connections, dtype=np.int64),
        torsion_connection=np.asarray(torsion_connections, dtype=np.int64),
        bond_refinable=np.asarray(bond_refinable, dtype=np.int64),
        angle_refinable=np.asarray(angle_refinable, dtype=np.int64),
        torsion_refinable=np.asarray(torsion_refinable, dtype=np.int64),
        occus=np.asarray(occupancies, dtype=np.float64),
        atom_names=tuple(atom_names),
        dw_factors=dw_factors,
    )


def read_gaussian_zmatrix(filename: str) -> ZMatrixData:
    """Read a Gaussian-format Z-matrix file into a validated ZMatrixData record."""
    variables_dict: dict[str, float] = {}
    zmatrix_rows: list[tuple[list[str], int]] = []
    variables = False
    with open(filename, encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            fields = raw_line.split()
            if not fields:
                continue
            if variables:
                joined = " ".join(fields)
                if "=" in joined:
                    name_part, _, value_part = joined.partition("=")
                    name_part = name_part.strip()
                    tokens = value_part.strip().split()
                    if not name_part or not tokens:
                        raise ValueError(
                            f"{filename}:{line_no}: malformed variable definition"
                        )
                    value_token = tokens[0]
                else:
                    if len(fields) < 2:
                        raise ValueError(
                            f"{filename}:{line_no}: malformed variable definition"
                        )
                    name_part = fields[0]
                    value_token = fields[1]
                variables_dict[name_part] = parse_float(
                    value_token,
                    filename=filename,
                    line_no=line_no,
                    field="variable",
                )
                continue
            if fields[0] == "Variables:":
                variables = True
                continue
            if fields[0].endswith(":"):
                continue
            row = list(fields)
            atom_index = len(zmatrix_rows)
            if len(row) < 7:
                # Fourth-or-later atoms need all three connection fields;
                # zero-padding them would become negative Cartesian indices.
                if atom_index >= 3:
                    missing_connections = [
                        field_name
                        for field_index, field_name in (
                            (1, "bond"),
                            (3, "angle"),
                            (5, "torsion"),
                        )
                        if field_index >= len(row)
                    ]
                    if missing_connections:
                        raise ValueError(
                            f"{filename}:{line_no}: Gaussian Z-matrix atom "
                            f"{atom_index + 1} is missing connection fields: "
                            f"{', '.join(missing_connections)}"
                        )
                # Field 0 is the element; odd fields are integer connection
                # indices and even fields are floating-point values.
                for field_index in range(len(row), 7):
                    row.append("0" if field_index % 2 == 1 else "0.000")
            zmatrix_rows.append((row, line_no))
    if not zmatrix_rows:
        raise ValueError(f"{filename}: Gaussian Z-matrix contains no atoms")
    resolved_rows: list[tuple[list[str], int]] = []
    for row, source_line in zmatrix_rows:
        resolved = [
            str(variables_dict[token]) if token in variables_dict else token
            for token in row
        ]
        resolved_rows.append((resolved, source_line))
    elements = [row[0] for row, _line_no in resolved_rows]
    bond_connection = np.asarray(
        [
            parse_int(
                row[1],
                filename=filename,
                line_no=line_no,
                field="bond connection",
            )
            for row, line_no in resolved_rows
        ],
        dtype=np.int64,
    )
    angle_connection = np.asarray(
        [
            parse_int(
                row[3],
                filename=filename,
                line_no=line_no,
                field="angle connection",
            )
            for row, line_no in resolved_rows
        ],
        dtype=np.int64,
    )
    torsion_connection = np.asarray(
        [
            parse_int(
                row[5],
                filename=filename,
                line_no=line_no,
                field="torsion connection",
            )
            for row, line_no in resolved_rows
        ],
        dtype=np.int64,
    )
    bond = np.asarray(
        [
            parse_float(
                row[2],
                filename=filename,
                line_no=line_no,
                field="bond length",
            )
            for row, line_no in resolved_rows
        ]
    )
    angle = np.asarray(
        [
            parse_float(
                row[4],
                filename=filename,
                line_no=line_no,
                field="bond angle",
            )
            for row, line_no in resolved_rows
        ]
    )
    torsion = np.asarray(
        [
            parse_float(row[6], filename=filename, line_no=line_no, field="torsion")
            for row, line_no in resolved_rows
        ]
    )
    coords = np.vstack([bond, angle, torsion]).T
    atom_names = tuple(
        f"{element}{index + 1}" for index, element in enumerate(elements)
    )
    return ZMatrixData(
        elements=tuple(elements),
        coords=coords,
        bond_connection=bond_connection,
        angle_connection=angle_connection,
        torsion_connection=torsion_connection,
        bond_refinable=np.zeros_like(bond_connection),
        angle_refinable=np.zeros_like(angle_connection),
        torsion_refinable=np.zeros_like(torsion_connection),
        occus=np.ones(len(elements), dtype=np.float64),
        atom_names=atom_names,
        dw_factors={},
    )


def rewrite_dash_zmatrix_atom_labels(text: str, mapping: dict[str, str]) -> str:
    """Rewrite atom labels in DASH Z-matrix text while preserving all numeric fields."""
    if not mapping:
        return text
    output: list[str] = []
    for line_no, line in enumerate(text.splitlines(keepends=True)):
        if line_no < 3 or not line.strip():
            output.append(line)
            continue
        fields = line.split()
        if len(fields) >= 14:
            indent = line[: len(line) - len(line.lstrip())]
            newline = "\n" if line.endswith("\n") else ""
            for index in range(13, len(fields)):
                token = fields[index]
                if token in mapping:
                    fields[index] = mapping[token]
            output.append(indent + "  ".join(fields) + newline)
        else:
            output.append(line)
    return "".join(output)


def rewrite_dash_zmatrix_torsion_flag(text: str, atom_index: int, flag: int = 1) -> str:
    """Rewrite the torsion refinement flag for one DASH Z-matrix atom row.

    Lines 1-3 and all other fields are preserved; only column 7 (the torsion
    refinement flag) of the selected non-empty atom row is changed.

    Args:
        text: Original DASH Z-matrix text.
        atom_index: Zero-based atom row index to update.
        flag: Replacement torsion refinement flag, normally 1.

    Returns:
        Updated DASH Z-matrix text.

    Raises:
        ValueError: If ``atom_index`` is negative or the row is missing or malformed.
    """
    if isinstance(atom_index, bool) or atom_index < 0:
        raise ValueError("atom_index must be a non-negative integer")
    output: list[str] = []
    row_index = 0
    found = False
    for line_no, line in enumerate(text.splitlines(keepends=True), start=1):
        if line_no <= 3 or not line.strip():
            output.append(line)
            continue
        fields = line.split()
        if len(fields) < 14:
            raise ValueError(
                f"Z-matrix atom row {row_index + 1} has fewer than 14 fields"
            )
        if row_index == atom_index:
            fields[6] = str(int(flag))
            indent = line[: len(line) - len(line.lstrip())]
            newline = "\n" if line.endswith("\n") else ""
            output.append(indent + "  ".join(fields) + newline)
            found = True
        else:
            output.append(line)
        row_index += 1
    if not found:
        raise ValueError(f"Z-matrix has no atom row at index {atom_index}")
    return "".join(output)


def _tree_path(
    adjacency: dict[int, set[int]], start: int, goal: int
) -> list[int] | None:
    """Return a path between two atoms in the explicit Z-matrix bond tree."""
    stack: list[tuple[int, list[int]]] = [(start, [start])]
    seen = {start}
    while stack:
        node, path = stack.pop()
        if node == goal:
            return path
        for neighbor in sorted(adjacency.get(node, ())):
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append((neighbor, [*path, neighbor]))
    return None


def ring_opening_torsion(
    data: ZMatrixData, atom1: int, atom2: int
) -> tuple[int, tuple[int, int, int, int]]:
    """Find a refinable ring torsion that opens the selected ring-closing bond.

    The Z-matrix bond connections form a spanning tree; ring-closing bonds are
    absent from that tree but can be inferred from geometry. Marking one
    non-refinable torsion row whose rotating bond lies on the ring path as
    refinable adds a ring degree of freedom and removes the inferred closure
    from the preview. Endpoint rows are preferred so the selected closure is
    the bond whose distance relaxes; rows involving hydrogen atoms are skipped
    so the new torsion remains valid when hydrogens are removed.

    Args:
        data: Validated DASH Z-matrix record with one-based connection indices.
        atom1: Zero-based local index of the first selected ring atom.
        atom2: Zero-based local index of the second selected ring atom.

    Returns:
        Tuple of ``(row_index, (a, b, c, row_atom))`` in zero-based atom indices,
        where ``a-b-c-row_atom`` is the torsion dihedral for the selected row.

    Raises:
        ValueError: If the atom indices are invalid or the selected pair is not
            an openable ring-closing bond with an available ring torsion.
    """
    n_atoms = len(data.elements)
    if not (0 <= atom1 < n_atoms) or not (0 <= atom2 < n_atoms) or atom1 == atom2:
        raise ValueError("ring bond atoms must be two distinct valid atom indices")
    bond_connection = np.asarray(data.bond_connection, dtype=np.int64) - 1
    angle_connection = np.asarray(data.angle_connection, dtype=np.int64) - 1
    torsion_connection = np.asarray(data.torsion_connection, dtype=np.int64) - 1
    adjacency: dict[int, set[int]] = {index: set() for index in range(n_atoms)}
    explicit_edges: set[tuple[int, int]] = set()
    for atom_index, parent_value in enumerate(bond_connection):
        parent = int(parent_value)
        if 0 <= parent < n_atoms and parent != atom_index:
            edge = (min(parent, atom_index), max(parent, atom_index))
            explicit_edges.add(edge)
            adjacency[parent].add(atom_index)
            adjacency[atom_index].add(parent)
    selected = (min(atom1, atom2), max(atom1, atom2))
    if selected in explicit_edges:
        raise ValueError("selected atoms are already joined in the Z-matrix bond tree")
    path = _tree_path(adjacency, atom1, atom2)
    if path is None or len(path) < 3:
        raise ValueError("selected atoms do not form a ring-closing bond")
    ring_edges = {(min(a, b), max(a, b)) for a, b in zip(path, path[1:])}
    for row in range(3, n_atoms):
        if int(data.torsion_refinable[row]) != 1:
            continue
        axis = (
            min(int(angle_connection[row]), int(bond_connection[row])),
            max(int(angle_connection[row]), int(bond_connection[row])),
        )
        if axis in ring_edges:
            raise ValueError("selected ring already contains a refinable torsion")
    path_set = set(path)
    candidates: list[tuple[int, int, tuple[int, int, int, int]]] = []
    for row in range(3, n_atoms):
        if int(data.torsion_refinable[row]) == 1:
            continue
        bond_atom = int(bond_connection[row])
        angle_atom = int(angle_connection[row])
        torsion_atom = int(torsion_connection[row])
        if not all(
            0 <= index < n_atoms for index in (bond_atom, angle_atom, torsion_atom)
        ):
            continue
        if row not in path_set:
            continue
        axis = (min(angle_atom, bond_atom), max(angle_atom, bond_atom))
        if axis not in ring_edges:
            continue
        if any(
            str(data.elements[index]).strip().upper() == "H"
            for index in (row, bond_atom, angle_atom, torsion_atom)
        ):
            continue
        endpoint_rank = 0 if row in selected else 1
        candidates.append(
            (
                endpoint_rank,
                row,
                (torsion_atom, angle_atom, bond_atom, row),
            )
        )
    if not candidates:
        raise ValueError(
            "no non-hydrogen ring torsion is available to open this ring bond"
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    _rank, row_index, atoms = candidates[0]
    return row_index, atoms


def unique_dash_zmatrix_labels(
    text: str, reserved_labels: Iterable[str] = ()
) -> tuple[str, list[tuple[str, str]]]:
    """Auto-rename duplicate DASH Z-matrix atom labels deterministically.

    Labels are made unique within the file and against ``reserved_labels`` by
    appending numeric suffixes. Atom rows are processed in order; the first
    occurrence of a free label is kept and later collisions become ``_2``,
    ``_3``, and so on. The linked-atom label columns are rewritten from the
    one-based connection indices so every row keeps referring to the same atom.

    Args:
        text: DASH Z-matrix file text.
        reserved_labels: Atom labels already used by other Z-matrices that must
            remain untouched.

    Returns:
        Tuple of ``(updated_text, renamed_pairs)`` where ``renamed_pairs`` lists
        ``(old_label, new_label)`` for each renamed atom occurrence. When no
        label changes, the original text is returned unchanged.

    Raises:
        ValueError: If an atom row has fewer than 14 fields or the file has no
            atom rows.
    """
    lines = text.splitlines(keepends=True)
    rows: list[tuple[int, list[str]]] = []
    for line_no, line in enumerate(lines, start=1):
        if line_no <= 3 or not line.strip():
            continue
        fields = line.split()
        if len(fields) < 14:
            raise ValueError(
                f"Z-matrix atom row {len(rows) + 1} has fewer than 14 fields"
            )
        rows.append((line_no - 1, fields))
    if not rows:
        raise ValueError("Z-matrix contains no atoms")
    used = {str(label) for label in reserved_labels}
    assigned: list[str] = []
    renamed: list[tuple[str, str]] = []
    for _line_index, fields in rows:
        original = fields[13]
        candidate = original
        suffix = 2
        while candidate in used:
            candidate = f"{original}_{suffix}"
            suffix += 1
        if candidate != original:
            renamed.append((original, candidate))
        used.add(candidate)
        assigned.append(candidate)
    if not renamed:
        return text, []
    for row_index, (line_index, fields) in enumerate(rows):
        updated = list(fields)
        updated[13] = assigned[row_index]
        for connection_column, label_column in ((7, 14), (8, 15), (9, 16)):
            if len(updated) <= label_column:
                continue
            try:
                connection = int(fields[connection_column])
            except ValueError:
                continue
            if 1 <= connection <= len(rows):
                updated[label_column] = assigned[connection - 1]
        if updated != fields:
            line = lines[line_index]
            indent = line[: len(line) - len(line.lstrip())]
            newline = "\n" if line.endswith("\n") else ""
            lines[line_index] = indent + "  ".join(updated) + newline
    return "".join(lines), renamed


def load_zmatrix_data(filename: str, zmformat: str = "DASH") -> ZMatrixData:
    """Read a Z-matrix file in the requested format into a validated data record."""
    folded = zmformat.lower()
    if folded == "dash":
        return read_dash_zmatrix(filename)
    if folded == "gaussian":
        return read_gaussian_zmatrix(filename)
    raise ValueError(
        f"{filename}: unsupported Z-matrix format {zmformat!r}; choose DASH or Gaussian"
    )


def _validate_connection_indices(data: ZMatrixData, filename: str | None) -> None:
    """Require connection indices to be in-range one-based atom references."""
    n_atoms = len(data.elements)
    for name, connections in (
        ("bond_connection", data.bond_connection),
        ("angle_connection", data.angle_connection),
        ("torsion_connection", data.torsion_connection),
    ):
        for atom_index, connection in enumerate(connections):
            if connection < 0 or connection > n_atoms:
                raise ValueError(
                    f"{filename or '<zmatrix>'}: atom {atom_index + 1} has "
                    f"invalid {name} {int(connection)}; expected an atom index "
                    f"in [0, {n_atoms}]"
                )
            if atom_index >= 3 and not (1 <= connection <= atom_index):
                forward_hydrogen_torsion = (
                    name == "torsion_connection"
                    and connection <= n_atoms
                    and data.elements[int(connection) - 1] == "H"
                )
                if not forward_hydrogen_torsion:
                    raise ValueError(
                        f"{filename or '<zmatrix>'}: atom {atom_index + 1} has "
                        f"invalid {name} {int(connection)}; expected an earlier atom "
                        f"in [1, {atom_index}]"
                    )


def fragment_from_zmatrix(data: ZMatrixData, filename: str | None = None) -> Fragment:
    """Convert a validated ZMatrixData record into a core Fragment representation."""
    _validate_connection_indices(data, filename)
    fragment = Fragment()
    fragment.filename = "" if filename is None else filename
    fragment.elements = list(data.elements)
    fragment.coords = np.array(data.coords, dtype=np.float64, copy=True)
    fragment.bond_connection = np.array(data.bond_connection, dtype=np.int64, copy=True)
    fragment.angle_connection = np.array(
        data.angle_connection, dtype=np.int64, copy=True
    )
    fragment.torsion_connection = np.array(
        data.torsion_connection, dtype=np.int64, copy=True
    )
    fragment.bond_refinable = np.array(data.bond_refinable, dtype=np.int64, copy=True)
    fragment.angle_refinable = np.array(data.angle_refinable, dtype=np.int64, copy=True)
    fragment.torsion_refinable = np.array(
        data.torsion_refinable, dtype=np.int64, copy=True
    )
    fragment.occus = np.array(data.occus, dtype=np.float64, copy=True)
    fragment.atom_names = list(data.atom_names)
    fragment.dw_factors = dict(data.dw_factors)
    fragment.coords_radians = fragment.zm_angles_to_radians(fragment.coords)
    fragment.bond_refinable_indices = np.where(fragment.bond_refinable == 1)[0]
    fragment.angle_refinable_indices = np.where(fragment.angle_refinable == 1)[0]
    fragment.torsion_refinable_indices = np.where(fragment.torsion_refinable == 1)[0]
    fragment.remove_H_from_zm()
    fragment.coords_radians_no_H = fragment.zm_angles_to_radians(fragment.coords_no_H)
    fragment.bond_connection -= 1
    fragment.angle_connection -= 1
    fragment.torsion_connection -= 1
    fragment.bond_connection_no_H -= 1
    fragment.angle_connection_no_H -= 1
    fragment.torsion_connection_no_H -= 1
    fragment.initial_cartesian = fragment.zm_to_cart(
        fragment.coords_radians,
        fragment.bond_connection,
        fragment.angle_connection,
        fragment.torsion_connection,
    )
    try:
        fragment.initial_cartesian_no_H = fragment.zm_to_cart(
            fragment.coords_radians_no_H,
            fragment.bond_connection_no_H,
            fragment.angle_connection_no_H,
            fragment.torsion_connection_no_H,
        )
        fragment.H_atom_torsion_defs = False
    except IndexError:
        logger.error(
            "Error in Z-matrix %s: check to see if refinable torsions are "
            "defined in terms of hydrogen atoms in original Z-matrix",
            fragment.filename,
        )
        logger.error(
            "All atoms refinable torsions = %s",
            fragment.torsion_refinable.sum(),
        )
        logger.error(
            "Non-H atoms refinable torsions = %s",
            fragment.torsion_refinable_no_H.sum(),
        )
        fragment.H_atom_torsion_defs = True
    if fragment.bond_refinable.sum() > 0:
        logger.warning("refinable bonds not yet supported")
    if fragment.angle_refinable.sum() > 0:
        logger.warning("refinable angles not yet supported")
    fragment.get_degrees_of_freedom()
    fragment.initial_D2 = fragment.get_initial_D2_for_torch(
        fragment.coords_radians, fragment.torsion_refinable_indices
    )
    fragment.initial_D2_no_H = fragment.get_initial_D2_for_torch(
        fragment.coords_radians_no_H, fragment.torsion_refinable_indices_no_H
    )
    return fragment


def read_fragment(filename: str, zmformat: str = "DASH") -> Fragment:
    """Read a Z-matrix file and return the converted core Fragment."""
    data = load_zmatrix_data(filename, zmformat)
    return fragment_from_zmatrix(data, filename=filename)


def add_zmatrix(
    crystal: Any, filename: str, verbose: bool = True, zmformat: str = "DASH"
) -> None:
    """Read a Z-matrix file and append the resulting Fragment to a Crystal."""
    fragment = read_fragment(filename, zmformat=zmformat)
    crystal.zmatrices.append(fragment)
    if verbose:
        logger.info("Added Z-matrix with %s", crystal.zmatrices[-1])

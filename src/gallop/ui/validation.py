"""Draft validation and parse-only structure preview.

Authoritative scientific validation lives in the typed ``gallop.config`` models
and the existing IO/core parsers. This module maps draft file references onto
those parsers, collects structured issues for the readiness rail, and builds the
effective ``RunRequest`` inputs used for a run snapshot. It never runs
optimisation.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from gallop.api.run_tuning import (
    resolved_restraint_backend_name,
    triton_probe_unavailable_reason,
)
from gallop.config import RunSettings
from gallop.core.crystal import Crystal
from gallop.core.fragments import Fragment
from gallop.io.zmatrix import add_zmatrix, read_fragment

from .capabilities import backend_issues, preview_backend, probe_devices
from .models import (
    BackendPreview,
    DataPreview,
    Draft,
    FileRef,
    FileRole,
    Issue,
    PreviewAtom,
    PreviewFragment,
    Program,
    StructurePreview,
    StructureSummary,
    ValidationResult,
)
from .settings_schema import FIELD_META, changed_from_default, default_settings_dict
from .workspace import WorkspaceStore, slugify

SOURCE_BY_PROGRAM: dict[Program, str] = {
    "DASH": "DASH",
    "GSAS-II": "GSAS",
    "TOPAS": "TOPAS",
    "SHELX": "SHELX",
}

ROLE_BY_KIND: dict[str, FileRole] = {
    "dash_sdi": "primary",
    "gsas_gpx_pickle": "primary",
    "topas_out": "primary",
    "shelx_hkl": "hkl",
    "shelx_ins": "cell",
    "shelx_cif": "cell",
    "zmatrix": "zmatrix",
    "dbf_mdb": "mdb",
    "settings_json": "settings",
    "dash_hcv": "supporting",
    "dash_pik": "supporting",
    "dash_tic": "supporting",
    "dash_dsl": "supporting",
}


@dataclass
class ResolvedFile:
    """A stored file resolved against the workspace, with its active role."""

    ref: FileRef
    path: Path
    role: FileRole


@dataclass
class RunPlan:
    """Effective validated plan used to snapshot and launch a run."""

    validation: ValidationResult
    effective_settings: RunSettings
    display_name: str
    slug: str
    program: Program
    source: str
    primary: ResolvedFile | None = None
    zmatrices: list[ResolvedFile] = field(default_factory=list)
    supporting: list[ResolvedFile] = field(default_factory=list)
    hkl: ResolvedFile | None = None
    cell: ResolvedFile | None = None
    mdb: ResolvedFile | None = None
    profile: bool = False
    step: int = 1
    save_trajectories: bool = False
    memory_opt: bool = False
    h_torsion_override: bool = False


def _display_name(
    draft: Draft, primary: ResolvedFile | None, cell: ResolvedFile | None
) -> tuple[str, str]:
    """Derive display name (spaces preserved) and safe slug from the draft."""
    explicit = draft.launch.structure_name.strip()
    if explicit:
        display = explicit
    elif draft.program == "SHELX" and cell is not None:
        display = Path(cell.ref.original_name).stem
    elif primary is not None:
        display = Path(primary.ref.original_name).stem
    else:
        display = "Untitled structure"
    display = display.replace("_", " ").strip() or "Untitled structure"
    return display, slugify(display)


def _resolve_files(
    store: WorkspaceStore, workspace_id: str, draft: Draft
) -> tuple[list[ResolvedFile], list[Issue]]:
    """Resolve draft file references to stored files and verify active roles."""
    resolved: list[ResolvedFile] = []
    issues: list[Issue] = []
    seen_ids: set[str] = set()
    for ref in draft.files:
        if ref.file_id in seen_ids:
            continue
        seen_ids.add(ref.file_id)
        try:
            record = store.get_file_record(workspace_id, ref.file_id)
            path = store.file_path(workspace_id, ref.file_id)
        except Exception as exc:
            issues.append(
                Issue(
                    path="files",
                    severity="error",
                    code="file_missing",
                    message=f"File `{ref.original_name}` is no longer in the workspace: {exc}",
                    file_id=ref.file_id,
                    action="Re-upload the file or remove the reference.",
                )
            )
            continue
        expected_role = ROLE_BY_KIND.get(record.kind)
        active_role = ref.role
        if expected_role is not None and active_role != expected_role:
            issues.append(
                Issue(
                    path="files",
                    severity="error",
                    code="file_role_invalid",
                    message=(
                        f"`{record.original_name}` is a {record.kind} file; its role must be "
                        f"`{expected_role}`, not `{active_role}`."
                    ),
                    file_id=record.file_id,
                )
            )
            continue
        resolved.append(ResolvedFile(ref=record, path=path, role=active_role))
    seen_names: dict[str, str] = {}
    for item in resolved:
        name = item.ref.original_name.lower()
        if name in seen_names and seen_names[name] != item.ref.file_id:
            issues.append(
                Issue(
                    path="files",
                    severity="error",
                    code="duplicate_filename",
                    message=f"Two different files are both named `{item.ref.original_name}`; DASH parsers resolve sibling files by name.",
                    file_id=item.ref.file_id,
                    action="Remove one of the same-named files.",
                )
            )
        else:
            seen_names[name] = item.ref.file_id
    return resolved, issues


@contextmanager
def staged_resolved_files(
    store: WorkspaceStore, resolved: list[ResolvedFile]
) -> Iterator[dict[str, ResolvedFile]]:
    """Copy stored uploads into a scratch folder under original names for parsers.

    DASH ``.sdi`` files reference sibling ``.hcv/.pik/.tic/.dsl`` files by
    relative filename, while the workspace stores uploads with content-addressed
    prefixes. Staging restores the parser-visible layout without writing to the
    process CWD; the scratch folder is removed after use.
    """
    scratch_parent = store.root
    with tempfile.TemporaryDirectory(prefix=".validate-", dir=scratch_parent) as tmp:
        base = Path(tmp)
        staged: dict[str, ResolvedFile] = {}
        for index, item in enumerate(resolved):
            target_name = item.ref.original_name
            target = base / target_name
            if target.exists():
                target = base / f"{index}__{target_name}"
            try:
                os.link(item.path, target)
            except OSError:
                shutil.copyfile(item.path, target)
            staged[item.ref.file_id] = ResolvedFile(
                ref=item.ref, path=target, role=item.role
            )
        yield staged


def _count_restraints(settings: RunSettings) -> dict[str, Any]:
    """Count active restraints by type for the readiness summary."""
    counts: dict[str, Any] = {"distance": 0, "angle": 0, "torsion": 0}
    for restraint in settings.optimiser.restraints:
        counts[restraint.type] = counts.get(restraint.type, 0) + 1
    counts["total"] = sum(counts.values())
    counts["weight_type"] = settings.optimiser.restraint_weight_type.value
    return counts


def _event_warnings(settings: RunSettings, issues: list[Issue]) -> None:
    """Add non-blocking warnings for scheduled events that cannot trigger."""
    iters = int(settings.run.n_GALLOP_iters)
    pso = settings.pso
    if pso.global_update and pso.global_update_freq > iters:
        issues.append(
            Issue(
                path="pso.global_update_freq",
                severity="warning",
                code="event_never_triggers",
                message=f"All-swarm global update will never trigger in {iters} iterations (frequency {pso.global_update_freq}).",
            )
        )
    if pso.randomise_worst and pso.randomise_freq > iters:
        issues.append(
            Issue(
                path="pso.randomise_freq",
                severity="warning",
                code="event_never_triggers",
                message=f"Randomise-worst will never trigger in {iters} iterations (frequency {pso.randomise_freq}).",
            )
        )


def _tuning_issues(
    settings: RunSettings, preview: BackendPreview, issues: list[Issue]
) -> None:
    """Add tuning-mode issues derived from the resolved device and backend."""
    particle_auto = settings.pso.particle_count_mode == "auto_throughput"
    if particle_auto:
        uses_multi_gpu = settings.run.device == "multi"
        resolved_device = preview.device
        is_cuda = resolved_device is not None and resolved_device.startswith("cuda")
        configured_swarms = int(settings.pso.n_swarms)
        configured_swarm_size = int(settings.pso.swarm_size)
        configured_total = configured_swarms * configured_swarm_size
        auto_max_particles = int(settings.pso.auto_max_particles)
        if auto_max_particles > 0 and auto_max_particles < configured_swarm_size:
            issues.append(
                Issue(
                    path="pso.auto_max_particles",
                    severity="warning",
                    code="particle_tuning_cap",
                    message=(
                        "Automatic particle-count tuning has a maximum of "
                        f"{auto_max_particles} particles, which is smaller than "
                        f"particles per swarm ({configured_swarm_size}). No positive "
                        "whole-swarm population fits this cap."
                    ),
                    action=(
                        "Set Maximum particles to at least "
                        f"{configured_swarm_size}, or set it to 0 for no limit."
                    ),
                )
            )
            fallback_note = (
                "Fallback runs will use the minimum one-swarm population "
                f"({configured_swarm_size} particles) because no positive "
                "whole-swarm total fits the cap."
            )
        elif auto_max_particles > 0 and configured_total > auto_max_particles:
            capped_swarms = auto_max_particles // configured_swarm_size
            capped_total = capped_swarms * configured_swarm_size
            issues.append(
                Issue(
                    path="pso.auto_max_particles",
                    severity="warning",
                    code="particle_tuning_cap",
                    message=(
                        "The configured particle counts "
                        f"({configured_swarms} swarms x {configured_swarm_size} "
                        f"particles per swarm = {configured_total} particles) exceed "
                        f"the automatic particle cap of {auto_max_particles}. "
                        "Fallback runs will be clamped to "
                        f"{capped_total} particles ({capped_swarms} swarms)."
                    ),
                    action=(
                        "Raise Maximum particles to at least the configured total, "
                        "or lower the configured particle counts."
                    ),
                )
            )
            fallback_note = (
                "Fallback runs will use the cap-clamped population "
                f"({capped_swarms} swarms x {configured_swarm_size} particles per swarm "
                f"= {capped_total} particles), not the configured particle counts."
            )
        else:
            fallback_note = (
                "The configured particle counts "
                f"({configured_swarms} swarms x {configured_swarm_size} particles per swarm "
                f"= {configured_total} particles) will be used."
            )
        if uses_multi_gpu:
            message = (
                "Automatic particle-count tuning requires a single CUDA device; "
                "this run is configured for multi-GPU execution. " + fallback_note
            )
        elif not is_cuda:
            message = (
                "Automatic particle-count tuning requires a single CUDA device; "
                f"this run resolves to {resolved_device or 'an unavailable device'}. "
                + fallback_note
            )
        else:
            message = ""
        if message:
            issues.append(
                Issue(
                    path="pso.particle_count_mode",
                    severity="warning",
                    code="particle_tuning_unsupported",
                    message=message,
                    action=(
                        "Select a single CUDA device to enable particle-count "
                        "probing, or switch particle count mode to Manual."
                    ),
                )
            )

    auto_fields: list[tuple[str, str]] = []
    if settings.backend.triton_block_mode == "auto":
        auto_fields.append(("backend.triton_block_mode", "sample block size"))
    if settings.backend.intensity_triton_blocks == "auto":
        auto_fields.append(("backend.intensity_triton_blocks", "intensity block sizes"))
    if not auto_fields:
        return
    is_cuda = preview.device is not None and preview.device.startswith("cuda")
    has_restraints = bool(settings.optimiser.restraints)
    restraint_backend = resolved_restraint_backend_name(
        restraint_request=settings.backend.backend,
        is_cuda=is_cuda,
        cuda_kernel_support=preview.fused_available,
        has_restraints=has_restraints,
    )
    reason = triton_probe_unavailable_reason(
        is_multi_gpu=settings.run.device == "multi",
        is_cuda=is_cuda,
        device_label=preview.device or "unavailable",
        cuda_kernel_support=preview.fused_available,
        geometry_backend=preview.geometry_backend,
        intensity_backend=preview.intensities_backend,
        restraint_backend=restraint_backend,
        has_restraints=has_restraints,
    )
    if reason is None:
        return
    for path, label in auto_fields:
        issues.append(
            Issue(
                path=path,
                severity="warning",
                code="triton_auto_fallback",
                message=(
                    f"Automatic CUDA kernel {label} tuning is unavailable for this "
                    f"run: {reason}; tested defaults will be used without probing."
                ),
                action=(
                    "Use the Manual/Default setting to silence this note, or run on a "
                    "single CUDA device with fused CUDA kernels to enable probing."
                ),
            )
        )


def _aggregate_checks(
    settings: RunSettings,
    draft: Draft,
    program: Program,
    preview: BackendPreview,
    issues: list[Issue],
) -> None:
    """Collect non-structure validation issues and settings warnings."""
    issues.extend(backend_issues(preview))
    _tuning_issues(settings, preview, issues)
    if draft.launch.profile and program != "DASH":
        issues.append(
            Issue(
                path="launch.profile",
                severity="warning",
                code="profile_unavailable",
                message=(
                    "Profile χ² optimisation and the profile χ² ratio are available for DASH data only. "
                    "Profile optimisation will be disabled for this run; GSAS-II runs can still display "
                    "the static observed/calculated profile extracted from the .gpx input."
                ),
            )
        )
    total_particles = int(settings.pso.n_swarms) * int(settings.pso.swarm_size)
    if total_particles >= 200_000:
        issues.append(
            Issue(
                path="pso.swarm_size",
                severity="warning",
                code="large_plan",
                message=f"This plan runs {total_particles:,} particles per iteration; runtime and memory use will be very high.",
            )
        )
    elif total_particles >= 50_000:
        issues.append(
            Issue(
                path="pso.swarm_size",
                severity="warning",
                code="large_plan",
                message=f"This plan runs {total_particles:,} particles per iteration; expect high GPU memory use and long iteration times.",
            )
        )
    if draft.launch.save_trajectories:
        issues.append(
            Issue(
                path="launch.save_trajectories",
                severity="warning",
                code="animation_placeholder",
                message="Trajectory saving is passed to Runner, but animation playback and HTML artifacts are not yet available.",
            )
        )
    if draft.launch.memory_opt:
        issues.append(
            Issue(
                path="launch.memory_opt",
                severity="info",
                code="memory_warmup_note",
                message="Memory-friendly warm-up runs one gradient-free evaluation before the run at a small start-up cost.",
            )
        )
    _event_warnings(settings, issues)


COVALENT_RADII: dict[str, float] = {
    "H": 0.31,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Br": 1.20,
    "I": 1.39,
}


def _bond_path(
    adjacency: dict[int, set[int]], start: int, goal: int
) -> list[int] | None:
    """Return one path between two atoms in the explicit Z-matrix bond graph."""
    stack: list[tuple[int, list[int]]] = [(start, [start])]
    seen = {start}
    while stack:
        node, path = stack.pop()
        if node == goal:
            return path
        for neighbor in sorted(adjacency.get(node, ())):
            if neighbor in seen:
                continue
            seen.add(neighbor)
            stack.append((neighbor, [*path, neighbor]))
    return None


def _infer_ring_closure_pairs(
    fragment: Fragment,
    elements: list[str],
    coords: np.ndarray,
    explicit_bonds: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Infer distance-compatible ring-closing bonds for frozen Z-matrix rings.

    A Z-matrix ``bond_connection`` table is a spanning tree, so ring-closing
    bonds are absent from it. A deliberately cut ring has a refinable torsion
    around one of its ring bonds; closing such a ring in the preview would hide
    the flexible joint. Only missing covalent bonds whose cycle contains no
    refinable torsion axis are inferred; cut/flexible rings remain visible as
    gaps.
    """
    n_atoms = len(elements)
    if n_atoms < 2:
        return []
    adjacency: dict[int, set[int]] = {index: set() for index in range(n_atoms)}
    for first, second in explicit_bonds:
        adjacency[first].add(second)
        adjacency[second].add(first)

    torsion_flags = np.asarray(getattr(fragment, "torsion_refinable", ()), dtype=int)
    bond_connections = np.asarray(getattr(fragment, "bond_connection", ()), dtype=int)
    angle_connections = np.asarray(getattr(fragment, "angle_connection", ()), dtype=int)
    bond_flags = np.asarray(getattr(fragment, "bond_refinable", ()), dtype=int)
    angle_flags = np.asarray(getattr(fragment, "angle_refinable", ()), dtype=int)
    refinable_axes: set[tuple[int, int]] = set()
    for atom_index in range(min(len(torsion_flags), n_atoms)):
        if int(torsion_flags[atom_index]) != 1:
            continue
        if atom_index >= len(bond_connections) or atom_index >= len(angle_connections):
            continue
        first = int(bond_connections[atom_index])
        second = int(angle_connections[atom_index])
        if 0 <= first < n_atoms and 0 <= second < n_atoms and first != second:
            refinable_axes.add((min(first, second), max(first, second)))
    for atom_index in range(min(len(bond_flags), len(bond_connections), n_atoms)):
        if int(bond_flags[atom_index]) != 1:
            continue
        neighbor = int(bond_connections[atom_index])
        if 0 <= neighbor < n_atoms and neighbor != atom_index:
            refinable_axes.add((min(atom_index, neighbor), max(atom_index, neighbor)))
    for atom_index in range(
        min(len(angle_flags), len(bond_connections), len(angle_connections), n_atoms)
    ):
        if int(angle_flags[atom_index]) != 1:
            continue
        first = int(bond_connections[atom_index])
        second = int(angle_connections[atom_index])
        valid = [index for index in (atom_index, first, second) if 0 <= index < n_atoms]
        for left in range(len(valid)):
            for right in range(left + 1, len(valid)):
                if valid[left] != valid[right]:
                    refinable_axes.add(
                        (min(valid[left], valid[right]), max(valid[left], valid[right]))
                    )

    coordinates = np.asarray(coords, dtype=float)
    radii = np.asarray(
        [COVALENT_RADII.get(element.strip().capitalize(), 0.8) for element in elements],
        dtype=float,
    )
    deltas = coordinates[:, None, :] - coordinates[None, :, :]
    distances = np.sqrt((deltas * deltas).sum(axis=2))
    limits = (radii[:, None] + radii[None, :]) * 1.18
    candidates = (distances >= 0.4) & (distances <= limits)
    upper = np.triu(np.ones((n_atoms, n_atoms), dtype=bool), k=1)
    inferred: list[tuple[int, int]] = []
    index_rows: Any = np.argwhere(candidates & upper).tolist()
    for pair in index_rows:
        first, second = int(pair[0]), int(pair[1])
        if (first, second) in explicit_bonds:
            continue
        path = _bond_path(adjacency, first, second)
        if path is None or len(path) < 3:
            continue
        ring_edges = {(min(a, b), max(a, b)) for a, b in zip(path, path[1:])}
        ring_edges.add((first, second))
        if ring_edges & refinable_axes:
            continue
        inferred.append((first, second))
    return inferred


def _build_structure_preview(
    parsed_fragments: list[tuple[ResolvedFile, Fragment]],
    ignore_h: bool,
) -> StructurePreview | None:
    """Build picking geometry from parsed fragments' initial Cartesian models.

    Coordinates come from the full model so every atom has a position; H atoms
    are flagged via ``is_hydrogen``/``in_no_h_model`` and the frontend disables
    them when ``ignore_h`` is effective. Bonds are the Z-matrix bond-parent
    connections expressed as global serial pairs, plus ring-closing bonds
    inferred from covalent distances only for rings with no refinable torsion
    angles (cut/flexible rings remain open gaps). Any unexpected shape or
    missing coordinate array omits the preview rather than failing validation.
    """
    preview_fragments: list[PreviewFragment] = []
    all_labels: list[str] = []
    next_serial = 1
    try:
        for fragment_index, (zm, fragment) in enumerate(parsed_fragments):
            coords = fragment.initial_cartesian
            elements = [str(element) for element in fragment.elements]
            labels = [str(label) for label in fragment.atom_names]
            if coords is None or len(elements) == 0 or len(labels) != len(elements):
                return None
            if int(coords.shape[0]) != len(elements) or int(coords.shape[1]) != 3:
                return None
            no_h_coords = getattr(fragment, "initial_cartesian_no_H", None)
            has_no_h_model = (
                no_h_coords is not None
                and getattr(no_h_coords, "ndim", 0) == 2
                and int(no_h_coords.shape[0])
                == len(getattr(fragment, "elements_no_H", ()))
                and int(no_h_coords.shape[1]) == 3
            )
            base_serial = next_serial
            atoms: list[PreviewAtom] = []
            for local_index, (label, element) in enumerate(zip(labels, elements)):
                is_hydrogen = element.strip().upper() == "H"
                x, y, z = (float(value) for value in coords[local_index])
                atoms.append(
                    PreviewAtom(
                        serial=base_serial + local_index,
                        local_index=local_index,
                        label=label,
                        element=element,
                        is_hydrogen=is_hydrogen,
                        x=x,
                        y=y,
                        z=z,
                        in_no_h_model=bool(has_no_h_model and not is_hydrogen),
                    )
                )
                all_labels.append(label)
            next_serial = base_serial + len(atoms)
            bonds: list[list[int]] = []
            seen_bonds: set[tuple[int, int]] = set()
            explicit_local_bonds: set[tuple[int, int]] = set()
            for index, parent in enumerate(np.asarray(fragment.bond_connection)):
                parent_index = int(parent)
                if (
                    parent_index < 0
                    or parent_index >= len(atoms)
                    or parent_index == index
                ):
                    continue
                local_pair = (
                    min(parent_index, int(index)),
                    max(parent_index, int(index)),
                )
                explicit_local_bonds.add(local_pair)
                pair = (
                    base_serial + local_pair[0],
                    base_serial + local_pair[1],
                )
                if pair not in seen_bonds:
                    seen_bonds.add(pair)
                    bonds.append([pair[0], pair[1]])
            ring_bonds: list[list[int]] = []
            for first, second in _infer_ring_closure_pairs(
                fragment,
                elements,
                np.asarray(coords, dtype=float),
                explicit_local_bonds,
            ):
                pair = (base_serial + first, base_serial + second)
                ring_bonds.append([pair[0], pair[1]])
                if pair not in seen_bonds:
                    seen_bonds.add(pair)
                    bonds.append([pair[0], pair[1]])
            preview_fragments.append(
                PreviewFragment(
                    fragment_index=fragment_index,
                    filename=zm.ref.original_name,
                    file_id=getattr(zm.ref, "file_id", None),
                    atoms=atoms,
                    bonds=bonds,
                    ring_bonds=ring_bonds,
                )
            )
    except Exception:
        return None
    if not preview_fragments:
        return None
    return StructurePreview(
        ignore_h=ignore_h,
        labels_unique=len(set(all_labels)) == len(all_labels),
        fragments=preview_fragments,
    )


def _build_data_preview(
    program: Program,
    profile_data: Any,
    profile_available: bool,
    wavelength: float | None,
    resolution: float | None,
    reflections_available: int,
    reflections_selected: int,
    pawley_chi_sq: float | None,
) -> DataPreview:
    """Build the observed-data preview from the parsed crystal."""
    xs: list[float] = []
    observed: list[float] = []
    if profile_data is not None:
        profile_array = np.asarray(profile_data, dtype=float)
        if (
            profile_array.ndim == 2
            and profile_array.shape[0] > 0
            and profile_array.shape[1] >= 3
        ):
            xs = [round(float(value), 5) for value in profile_array[:, 0]]
            observed = [round(float(value), 6) for value in profile_array[:, 1]]
    return DataPreview(
        program=program,
        x=xs,
        observed=observed,
        x_min=min(xs) if xs else None,
        x_max=max(xs) if xs else None,
        n_points=len(xs) if xs else None,
        wavelength=wavelength,
        resolution=resolution,
        reflections_available=reflections_available,
        reflections_selected=reflections_selected,
        pawley_chi_sq=pawley_chi_sq,
        profile_available=profile_available,
    )


def _parse_structure(
    draft: Draft,
    effective_settings: RunSettings,
    slug: str,
    primary: ResolvedFile | None,
    zmatrices: list[ResolvedFile],
    hkl: ResolvedFile | None,
    cell: ResolvedFile | None,
    program: Program,
    issues: list[Issue],
) -> tuple[StructureSummary | None, list[dict[str, Any]], DataPreview | None]:
    """Build a preview Crystal from parsed inputs and collect fragment facts."""
    fragments: list[dict[str, Any]] = []
    parsed_fragments: list[tuple[ResolvedFile, Fragment]] = []
    preview_parse_failed = False
    atom_labels: set[str] = set()
    total_dof = 0
    h_conflict = False
    parse_ignore_h = effective_settings.structure.ignore_H_atoms
    for zm in sorted(zmatrices, key=lambda item: item.ref.original_name.lower()):
        try:
            fragment = read_fragment(str(zm.path))
        except Exception as exc:
            preview_parse_failed = True
            issues.append(
                Issue(
                    path="files",
                    severity="error",
                    code="zmatrix_parse_error",
                    message=f"Could not read `{zm.ref.original_name}`: {str(exc).replace(str(zm.path.parent) + os.sep, '')}",
                    file_id=zm.ref.file_id,
                )
            )
            continue
        parsed_fragments.append((zm, fragment))
        has_h_torsions = bool(fragment.H_atom_torsion_defs)
        if has_h_torsions:
            h_conflict = True
        dof = int(fragment.degrees_of_freedom)
        if int(fragment.rotation_degrees_of_freedom) == 4:
            dof -= 1
        total_dof += dof
        labels = [str(label) for label in fragment.atom_names]
        atom_labels.update(labels)
        fragments.append(
            {
                "filename": zm.ref.original_name,
                "file_id": zm.ref.file_id,
                "atoms": len(fragment.elements),
                "atoms_no_h": len(fragment.elements_no_H),
                "dof": dof,
                "raw_dof": int(fragment.degrees_of_freedom),
                "internal_dof": int(fragment.internal_degrees_of_freedom),
                "h_atom_torsion_defs": has_h_torsions,
                "atom_labels": labels,
                "derived_from": zm.ref.derived_from,
            }
        )

    if primary is None and program != "SHELX":
        return None, fragments, None
    data_file = cell if program == "SHELX" and cell is not None else primary
    if data_file is None:
        return None, fragments, None
    preview_ignore_h = parse_ignore_h
    if h_conflict and parse_ignore_h and draft.h_torsion_choice != "include_h":
        preview_ignore_h = False
    crystal = Crystal(name=slug, ignore_H_atoms=preview_ignore_h)
    if effective_settings.structure.temperature > 0.0:
        crystal.temperature = effective_settings.structure.temperature
    try:
        crystal.add_data(
            str(data_file.path),
            hklfile=str(hkl.path) if hkl is not None else None,
            source=SOURCE_BY_PROGRAM[program],
            percentage_cutoff=effective_settings.calculation.percentage_cutoff,
        )
    except Exception as exc:
        issues.append(
            Issue(
                path="files",
                severity="error",
                code="data_parse_error",
                message=f"Could not read `{data_file.ref.original_name}`: {exc}",
                file_id=data_file.ref.file_id,
                action="Check the data program, required files and file contents.",
            )
        )
        return None, fragments, None
    for zm in sorted(zmatrices, key=lambda item: item.ref.original_name.lower()):
        if not any(item["file_id"] == zm.ref.file_id for item in fragments):
            continue
        try:
            add_zmatrix(crystal, str(zm.path), verbose=False)
        except Exception as exc:
            preview_parse_failed = True
            issues.append(
                Issue(
                    path="files",
                    severity="error",
                    code="zmatrix_parse_error",
                    message=f"Could not add `{zm.ref.original_name}`: {exc}",
                    file_id=zm.ref.file_id,
                )
            )
    try:
        crystal.get_total_degrees_of_freedom(verbose=False)
    except Exception:
        pass
    for index, restraint in enumerate(effective_settings.optimiser.restraints):
        try:
            crystal.add_restraint(restraint.model_dump(exclude_none=True))
        except ValueError as exc:
            issues.append(
                Issue(
                    path=f"optimiser.restraints.{index}",
                    severity="error",
                    code="restraint_invalid",
                    message=f"Restraint {index + 1}: {exc}",
                    restraint_index=index,
                    action="Fix the atom labels or values in this row.",
                )
            )

    n_available = len(crystal.hkl) if crystal.hkl is not None else 0
    pct = float(effective_settings.calculation.reflection_percentage)
    n_selected = min(int(math.ceil((pct / 100.0) * n_available)), n_available)
    resolution: float | None = None
    if crystal.dspacing is not None and len(crystal.dspacing) >= max(n_selected, 1):
        resolution = float(crystal.dspacing[n_selected - 1])
    elif crystal.data_resolution is not None:
        resolution = float(crystal.data_resolution)
    pawley = crystal.pawley_chisq
    pawley_value = float(pawley) if isinstance(pawley, (int, float)) else None
    profile_data = getattr(crystal, "profile", None)
    profile_available = (
        profile_data is not None
        and len(profile_data) > 0
        and (program != "DASH" or pawley_value is not None)
    )
    space_group = crystal.space_group
    preview_payload = None
    if not preview_parse_failed:
        preview_payload = _build_structure_preview(parsed_fragments, preview_ignore_h)
    summary = StructureSummary(
        name=_display_name(draft, primary, cell)[0],
        slug=slug,
        program=program,
        source=str(crystal.source or SOURCE_BY_PROGRAM[program]),
        space_group_symbol=getattr(space_group, "symbol", None),
        space_group_number=int(
            getattr(space_group, "int_number", 0) or crystal.sg_number or 0
        )
        or None,
        space_group_setting=getattr(space_group, "choice", None),
        space_group_hermann_mauguin=(
            str(crystal.sg_hermann_mauguin)
            if getattr(crystal, "sg_hermann_mauguin", None)
            else (str(getattr(space_group, "symbol", "")) or None)
        ),
        cell={
            "a": float(crystal.lattice.a),
            "b": float(crystal.lattice.b),
            "c": float(crystal.lattice.c),
            "alpha": float(crystal.lattice.alpha),
            "beta": float(crystal.lattice.beta),
            "gamma": float(crystal.lattice.gamma),
            "volume": float(crystal.lattice.volume),
        }
        if crystal.lattice is not None
        else None,
        wavelength=float(crystal.wavelength)
        if crystal.wavelength is not None
        else None,
        reflections_available=n_available,
        reflections_selected=n_selected,
        resolution=resolution,
        pawley_chi_sq=pawley_value,
        fragments=fragments,
        total_dof=total_dof if fragments else None,
        total_external_dof=(
            int(crystal.total_external_degrees_of_freedom)
            if crystal.total_external_degrees_of_freedom is not None
            else None
        ),
        total_internal_dof=(
            int(crystal.total_internal_degrees_of_freedom)
            if crystal.total_internal_degrees_of_freedom is not None
            else None
        ),
        atom_labels=sorted(atom_labels),
        profile_available=profile_available,
        effective_ignore_h_atoms=preview_ignore_h,
        h_torsion_conflict=h_conflict,
        preview=preview_payload,
    )
    data_preview = _build_data_preview(
        program=program,
        profile_data=profile_data,
        profile_available=profile_available,
        wavelength=float(crystal.wavelength)
        if crystal.wavelength is not None
        else None,
        resolution=resolution,
        reflections_available=n_available,
        reflections_selected=n_selected,
        pawley_chi_sq=pawley_value,
    )
    return summary, fragments, data_preview


def validate_draft(store: WorkspaceStore, workspace_id: str, draft: Draft) -> RunPlan:
    """Validate a draft and build the effective run plan.

    Returns a ``RunPlan`` containing structured issues, a parse-only structure
    summary, the effective settings (with explicit H-torsion override applied)
    and resolved input paths. Blocking errors set ``validation.ready = False``.
    """
    issues: list[Issue] = []
    raw_settings = draft.settings if draft.settings else default_settings_dict()
    try:
        settings = RunSettings.model_validate(raw_settings)
    except ValidationError as exc:
        settings_issues: list[Issue] = []
        for error in exc.errors():
            loc = [str(part) for part in error.get("loc", ())]
            raw_message = str(error.get("msg", "Invalid setting value"))
            path = ".".join(loc)
            if not path or path not in FIELD_META:
                # Cross-section and section model validators report at the
                # root or section path with dotted field names in the message.
                matches = []
                for candidate in FIELD_META:
                    if path and not candidate.startswith(f"{path}."):
                        continue
                    tokens = {candidate, candidate.rsplit(".", 1)[-1]}
                    positions = [
                        raw_message.find(token)
                        for token in tokens
                        if raw_message.find(token) >= 0
                    ]
                    if positions:
                        matches.append((min(positions), candidate))
                if matches:
                    matches.sort(key=lambda item: item[0])
                    path = matches[0][1]
                elif not path:
                    path = "settings"
            clean_message = raw_message.removeprefix("Value error, ")
            settings_issues.append(
                Issue(
                    path=path,
                    severity="error",
                    code=str(error.get("type", "validation_error")),
                    message=clean_message,
                    action="Correct this field in Run settings.",
                )
            )
        resolved, resolve_issues = _resolve_files(store, workspace_id, draft)
        issues.extend(resolve_issues)
        issues.extend(settings_issues)
        fallback = RunSettings.model_validate(default_settings_dict())
        primary_items = [item for item in resolved if item.role in {"primary", "cell"}]
        display_name, slug = _display_name(
            draft, primary_items[0] if primary_items else None, None
        )
        return RunPlan(
            validation=ValidationResult(
                ready=False,
                issues=issues,
                structure=None,
                derived_name=display_name,
                slug=slug,
                backend_preview=None,
                planned={},
                changed_fields=[],
            ),
            effective_settings=fallback,
            display_name=display_name,
            slug=slug,
            program=draft.program,
            source=SOURCE_BY_PROGRAM[draft.program],
        )
    resolved, resolve_issues = _resolve_files(store, workspace_id, draft)
    issues.extend(resolve_issues)

    primary_role = "primary" if draft.program != "SHELX" else "hkl"
    primaries = [item for item in resolved if item.role == primary_role]
    cells = [item for item in resolved if item.role == "cell"]
    zmatrices = sorted(
        [item for item in resolved if item.role == "zmatrix"],
        key=lambda item: item.ref.original_name.lower(),
    )
    hkls = [item for item in resolved if item.role == "hkl"]
    mdbs = [item for item in resolved if item.role == "mdb"]
    gsas_files = [item for item in resolved if item.ref.kind == "gsas_gpx_pickle"]
    if draft.program == "SHELX" and cells:
        primary = cells[0]
    elif primaries:
        primary = primaries[0]
    else:
        primary = None
    if draft.program == "SHELX":
        if not hkls:
            issues.append(
                Issue(
                    path="files",
                    severity="error",
                    code="missing_hkl",
                    message="SHELX requires a `.hkl` reflection file (HKLF 4).",
                    action="Upload a .hkl file.",
                )
            )
        if not cells:
            issues.append(
                Issue(
                    path="files",
                    severity="error",
                    code="missing_cell",
                    message="SHELX requires a `.cif` or `.ins` file containing cell and space-group information.",
                    action="Upload a .cif or .ins file.",
                )
            )
    elif primary is None:
        ext_hint = {
            "DASH": ".sdi",
            "GSAS-II": ".gpx",
            "TOPAS": ".out",
        }[draft.program]
        issues.append(
            Issue(
                path="files",
                severity="error",
                code="missing_primary",
                message=f"Choose a {draft.program} `{ext_hint}` data file to continue.",
                action=f"Upload a {ext_hint} file or switch program.",
            )
        )
    if len(primaries) > 1 or (draft.program == "SHELX" and len(hkls) > 1):
        issues.append(
            Issue(
                path="files",
                severity="error",
                code="multiple_primary",
                message="Only one primary data file can be active for a run. Remove or replace the extra file.",
                action="Remove the extra data file.",
            )
        )
    if len(cells) > 1 and draft.program == "SHELX":
        issues.append(
            Issue(
                path="files",
                severity="error",
                code="multiple_cell",
                message="Only one cell/space-group file (.cif or .ins) can be active.",
                action="Remove the extra .cif/.ins file.",
            )
        )
    if not zmatrices:
        issues.append(
            Issue(
                path="files",
                severity="error",
                code="missing_zmatrix",
                message="Add at least one `.zmatrix` fragment file.",
                action="Upload a .zmatrix file from DASH.",
            )
        )

    acknowledgements = set(draft.acknowledgements)
    unacknowledged_gsas = [
        item
        for item in gsas_files
        if f"gsas_pickle:{item.ref.sha256}" not in acknowledgements
    ]
    trust_blocked = False
    if gsas_files:
        if unacknowledged_gsas:
            trust_blocked = True
            for item in unacknowledged_gsas:
                token = f"gsas_pickle:{item.ref.sha256}"
                issues.append(
                    Issue(
                        path="ack.gsas_pickle",
                        severity="warning",
                        code="gsas_pickle",
                        message=(
                            "GSAS-II `.gpx` files are Python pickle streams: opening one can execute arbitrary code. "
                            "Only use files from a trusted source. The acknowledgement is bound to this file's "
                            f"content hash (`{token}`), so replacing the file requires a new acknowledgement."
                        ),
                        action=(
                            f"Acknowledge the trust notice for `{item.ref.original_name}` "
                            "to continue, or switch to DASH, TOPAS or SHELX."
                        ),
                        requires_ack=True,
                        file_id=item.ref.file_id,
                        ack_token=token,
                    )
                )
        else:
            issues.append(
                Issue(
                    path="ack.gsas_pickle",
                    severity="info",
                    code="gsas_pickle_acknowledged",
                    message="GSAS-II .gpx pickle input acknowledged as trusted for this run.",
                )
            )

    h_conflict = False
    for zm in zmatrices:
        try:
            fragment = read_fragment(str(zm.path))
        except Exception:
            continue
        if fragment.H_atom_torsion_defs:
            h_conflict = True
            if settings.structure.ignore_H_atoms:
                if draft.h_torsion_choice is None:
                    issues.append(
                        Issue(
                            path="structure.ignore_H_atoms",
                            severity="error",
                            code="h_torsion_conflict",
                            message=(
                                f"`{zm.ref.original_name}` defines refinable torsions through hydrogen atoms, "
                                "but Remove H atoms is on."
                            ),
                            action="Include hydrogens for this run, or regenerate the Z-matrix without H-defined torsions.",
                        )
                    )
                elif draft.h_torsion_choice == "cancel":
                    issues.append(
                        Issue(
                            path="structure.ignore_H_atoms",
                            severity="error",
                            code="h_torsion_regenerate",
                            message=(
                                f"`{zm.ref.original_name}` needs hydrogens to define torsions. Regenerate the Z-matrix "
                                "with non-hydrogen atoms first (or choose to include hydrogens for this run)."
                            ),
                            action="Include hydrogens for this run after regenerating, or switch the choice.",
                        )
                    )
                elif draft.h_torsion_choice == "include_h":
                    issues.append(
                        Issue(
                            path="structure.ignore_H_atoms",
                            severity="warning",
                            code="h_torsion_override",
                            message=(
                                f"Hydrogens will be included for this run because `{zm.ref.original_name}` "
                                "defines torsions through H atoms; Remove H atoms is overridden and recorded in provenance."
                            ),
                        )
                    )

    effective_settings = settings
    h_override = False
    if (
        h_conflict
        and settings.structure.ignore_H_atoms
        and draft.h_torsion_choice == "include_h"
    ):
        effective_settings = settings.model_copy(
            update={
                "structure": settings.structure.model_copy(
                    update={"ignore_H_atoms": False}
                )
            }
        )
        h_override = True

    display_name, slug = _display_name(
        draft, primary, cells[0] if draft.program == "SHELX" and cells else None
    )
    preview = preview_backend(effective_settings, probe_devices())
    _aggregate_checks(effective_settings, draft, draft.program, preview, issues)

    structure: StructureSummary | None = None
    fragments: list[dict[str, Any]] = []
    data_preview: DataPreview | None = None
    if (
        not trust_blocked
        and (primary is not None or draft.program != "SHELX")
        and zmatrices
    ):
        with staged_resolved_files(store, resolved) as staged:
            staged_primary = (
                staged.get(primary.ref.file_id) if primary is not None else None
            )
            staged_zms = [
                staged[zm.ref.file_id] for zm in zmatrices if zm.ref.file_id in staged
            ]
            staged_hkl = staged.get(hkls[0].ref.file_id) if hkls else None
            staged_cell = (
                staged.get(cells[0].ref.file_id)
                if draft.program == "SHELX" and cells
                else None
            )
            structure, fragments, data_preview = _parse_structure(
                draft,
                effective_settings,
                slug,
                staged_primary,
                staged_zms,
                staged_hkl,
                staged_cell,
                draft.program,
                issues,
            )
        if structure is not None:
            structure = structure.model_copy(
                update={"name": display_name, "slug": slug}
            )

    profile_effective = bool(
        draft.launch.profile
        and draft.program == "DASH"
        and structure is not None
        and structure.profile_available
    )
    n_selected = structure.reflections_selected if structure is not None else None
    n_available = structure.reflections_available if structure is not None else None
    total_particles = int(effective_settings.pso.n_swarms) * int(
        effective_settings.pso.swarm_size
    )
    total_iterations = int(effective_settings.run.n_GALLOP_runs) * int(
        effective_settings.run.n_GALLOP_iters
    )
    restraints = _count_restraints(effective_settings)
    outputs = [
        "Per-iteration CIFs",
        "Best CIF",
        "Settings and request snapshots",
        "Manifest and run log",
        "Results archive (ZIP)",
    ]
    if profile_effective:
        outputs.append("Profile data (observed/calculated/residual)")
    if effective_settings.optimiser.find_lr:
        outputs.append("Learning-rate search result")
    else:
        outputs.append("Manual learning rate")
    if draft.launch.save_trajectories:
        outputs.append("Trajectory flag (animation artifact deferred)")
    planned: dict[str, Any] = {
        "total_particles": total_particles,
        "total_iterations": total_iterations,
        "n_GALLOP_runs": int(effective_settings.run.n_GALLOP_runs),
        "n_GALLOP_iters": int(effective_settings.run.n_GALLOP_iters),
        "n_LO_iters": int(effective_settings.optimiser.n_LO_iters),
        "swarms": int(effective_settings.pso.n_swarms),
        "swarm_size": int(effective_settings.pso.swarm_size),
        "optimiser": effective_settings.optimiser.optim.value,
        "find_lr": bool(effective_settings.optimiser.find_lr),
        "lr": float(effective_settings.optimiser.lr),
        "mult": float(effective_settings.optimiser.mult),
        "find_lr_auto_mult": bool(effective_settings.optimiser.find_lr_auto_mult),
        "schedule": effective_settings.optimiser.learning_rate_schedule.value,
        "seed": int(effective_settings.run.seed),
        "device": preview.device,
        "device_setting": effective_settings.run.device,
        "resolved_backend": preview.resolved,
        "requested_backend": preview.requested,
        "reflections_selected": n_selected,
        "reflections_available": n_available,
        "reflection_percentage": float(
            effective_settings.calculation.reflection_percentage
        ),
        "profile": profile_effective,
        "profile_requested": bool(draft.launch.profile),
        "step": int(draft.launch.step),
        "restraints": restraints,
        "outputs": outputs,
        "structure_name": display_name,
        "slug": slug,
    }
    changed = [item["path"] for item in changed_from_default(effective_settings)]
    has_blocking = any(
        issue.severity == "error" or issue.requires_ack for issue in issues
    )
    validation = ValidationResult(
        ready=not has_blocking,
        issues=issues,
        structure=structure,
        derived_name=display_name,
        slug=slug,
        backend_preview=preview,
        planned=planned,
        changed_fields=changed,
        data_preview=data_preview,
    )
    return RunPlan(
        validation=validation,
        effective_settings=effective_settings,
        display_name=display_name,
        slug=slug,
        program=draft.program,
        source=SOURCE_BY_PROGRAM[draft.program],
        primary=primary,
        zmatrices=zmatrices,
        supporting=[item for item in resolved if item.role == "supporting"],
        hkl=hkls[0] if hkls else None,
        cell=cells[0] if cells else None,
        mdb=mdbs[0] if mdbs else None,
        profile=profile_effective,
        step=int(draft.launch.step),
        save_trajectories=bool(draft.launch.save_trajectories),
        memory_opt=bool(draft.launch.memory_opt),
        h_torsion_override=h_override,
    )

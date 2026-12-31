"""Typed UI adapter for preflight tuning estimates and resolved settings summaries.

The browser UI never probes hardware itself. This module stages draft inputs
under the workspace root, calls the public ``gallop.api`` tuning helper and
maps the resolved tuning provenance into the snapshot/settings-summary shapes
shared by the estimate endpoint and run preparation.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from gallop.api import RunTuningResolution, prepare_tuning_for_request
from gallop.config import RunRequest, RunSettings

from .models import TuningEstimateResponse
from .validation import ResolvedFile, RunPlan, staged_resolved_files
from .workspace import WorkspaceStore


def build_settings_summary(
    settings: RunSettings,
    *,
    profile: bool,
    step: int,
    memory_opt: bool,
    save_trajectories: bool,
) -> dict[str, Any]:
    """Build the snapshot settings summary from requested or resolved settings."""
    n_swarms = int(settings.pso.n_swarms)
    swarm_size = int(settings.pso.swarm_size)
    total_particles = n_swarms * swarm_size
    return {
        "n_GALLOP_runs": int(settings.run.n_GALLOP_runs),
        "n_GALLOP_iters": int(settings.run.n_GALLOP_iters),
        "n_LO_iters": int(settings.optimiser.n_LO_iters),
        "swarms": n_swarms,
        "swarm_size": swarm_size,
        "total_particles": total_particles,
        "requested_swarms": n_swarms,
        "resolved_swarms": n_swarms,
        "requested_swarm_size": swarm_size,
        "requested_total_particles": total_particles,
        "resolved_swarm_size": swarm_size,
        "resolved_total_particles": total_particles,
        "optimiser": settings.optimiser.optim.value,
        "find_lr": bool(settings.optimiser.find_lr),
        "lr": float(settings.optimiser.lr),
        "profile": bool(profile),
        "step": int(step),
        "memory_opt": bool(memory_opt),
        "save_trajectories": bool(save_trajectories),
        "restraints_total": len(settings.optimiser.restraints),
        "reflection_percentage": float(settings.calculation.reflection_percentage),
        "particle_count_mode": str(settings.pso.particle_count_mode),
        "auto_max_particles": int(settings.pso.auto_max_particles),
        "auto_memory_fraction": float(settings.pso.auto_memory_fraction),
        "auto_probe_seconds": float(settings.pso.auto_probe_seconds),
        "triton_block_mode": str(settings.backend.triton_block_mode),
        "triton_block_s": int(settings.backend.triton_block_s),
        "intensity_triton_blocks": str(settings.backend.intensity_triton_blocks),
    }


def apply_tuning_to_settings_summary(
    summary: dict[str, Any], tuning: Mapping[str, Any] | None
) -> None:
    """Apply resolved tuning values to a settings summary, preserving requested modes.

    Top-level ``swarms``/``swarm_size``/``total_particles``/``triton_block_s``
    become the effective resolved values, while ``requested_*`` keys and
    requested mode strings remain explicit provenance for snapshots and Review
    screens. Automatic particle resolution selects ``n_swarms`` while keeping
    ``swarm_size`` fixed.
    """
    if not isinstance(tuning, Mapping):
        return
    modes = tuning.get("requested_modes")
    particle = tuning.get("particle")
    triton = tuning.get("triton")
    if isinstance(modes, Mapping):
        for key in (
            "particle_count_mode",
            "triton_block_mode",
            "intensity_triton_blocks",
        ):
            value = modes.get(key)
            if isinstance(value, str):
                summary[key] = value
    if isinstance(particle, Mapping):
        requested_swarms = particle.get("requested_n_swarms")
        selected_swarms = particle.get("selected_n_swarms")
        requested_swarm = particle.get("requested_swarm_size")
        requested_particles = particle.get("requested_particles")
        selected_swarm = particle.get("selected_swarm_size")
        selected_particles = particle.get("selected_particles")
        if isinstance(requested_swarms, int) and not isinstance(requested_swarms, bool):
            summary["requested_swarms"] = requested_swarms
        if isinstance(requested_swarm, int) and not isinstance(requested_swarm, bool):
            summary["requested_swarm_size"] = requested_swarm
        if isinstance(requested_particles, int) and not isinstance(
            requested_particles, bool
        ):
            summary["requested_total_particles"] = requested_particles
        if isinstance(selected_swarms, int) and not isinstance(selected_swarms, bool):
            summary["swarms"] = selected_swarms
            summary["resolved_swarms"] = selected_swarms
        if isinstance(selected_swarm, int) and not isinstance(selected_swarm, bool):
            summary["swarm_size"] = selected_swarm
            summary["resolved_swarm_size"] = selected_swarm
        if isinstance(selected_particles, int) and not isinstance(
            selected_particles, bool
        ):
            summary["total_particles"] = selected_particles
            summary["resolved_total_particles"] = selected_particles
        source = particle.get("source")
        if isinstance(source, str):
            summary["particle_source"] = source
    if isinstance(triton, Mapping):
        if "requested_triton_block_s" not in summary and isinstance(
            summary.get("triton_block_s"), int
        ):
            summary["requested_triton_block_s"] = summary["triton_block_s"]
        triton_block = triton.get("triton_block_s")
        if isinstance(triton_block, int) and not isinstance(triton_block, bool):
            summary["triton_block_s"] = triton_block
            summary["resolved_triton_block_s"] = triton_block
        intensity_blocks = triton.get("intensity_blocks")
        if isinstance(intensity_blocks, list):
            summary["intensity_blocks"] = [
                int(value) for value in intensity_blocks if isinstance(value, int)
            ]
        fast_trig = triton.get("fast_trig")
        if isinstance(fast_trig, bool):
            summary["triton_fast_trig"] = fast_trig
    performed = tuning.get("tuning_performed")
    if isinstance(performed, bool):
        summary["tuning_performed"] = performed


def _plan_resolved_files(plan: RunPlan) -> list[ResolvedFile]:
    """Collect unique resolved plan inputs for parser-visible staging."""
    candidates: list[ResolvedFile] = []
    if plan.primary is not None:
        candidates.append(plan.primary)
    candidates.extend(plan.supporting)
    if plan.hkl is not None:
        candidates.append(plan.hkl)
    if plan.cell is not None:
        candidates.append(plan.cell)
    candidates.extend(plan.zmatrices)
    if plan.mdb is not None:
        candidates.append(plan.mdb)
    unique: list[ResolvedFile] = []
    seen: set[str] = set()
    for item in candidates:
        if item.ref.file_id in seen:
            continue
        seen.add(item.ref.file_id)
        unique.append(item)
    return unique


@contextmanager
def staged_plan_request(store: WorkspaceStore, plan: RunPlan) -> Iterator[RunRequest]:
    """Stage plan inputs under original names and yield a matching RunRequest.

    The scratch directory lives under the workspace root, is removed on exit and
    restores DASH sibling filenames without touching the process CWD.
    """
    if plan.primary is None:
        raise ValueError("Run plan has no primary data input")
    resolved = _plan_resolved_files(plan)
    with staged_resolved_files(store, resolved) as staged:
        primary = staged[plan.primary.ref.file_id]
        zmatrices = [staged[item.ref.file_id] for item in plan.zmatrices]
        hkl = staged.get(plan.hkl.ref.file_id) if plan.hkl is not None else None
        mdb = staged.get(plan.mdb.ref.file_id) if plan.mdb is not None else None
        yield RunRequest(
            settings=plan.effective_settings,
            data_file=str(primary.path),
            source=plan.source,
            zmatrices=[str(item.path) for item in zmatrices],
            hkl_file=str(hkl.path) if hkl is not None else None,
            name=plan.slug,
            percentage_cutoff=None,
            profile=plan.profile,
            step=plan.step,
            save_trajectories=plan.save_trajectories,
            save_cif=True,
            mdb_file=str(mdb.path) if mdb is not None else None,
            use_progress_bar=False,
            verbose=False,
        )


def estimate_tuning(
    store: WorkspaceStore,
    workspace_id: str,
    plan: RunPlan,
    *,
    force_refresh: bool = False,
) -> TuningEstimateResponse:
    """Resolve tuning for a validated plan without creating a run or mutating the draft."""
    cache_dir = store.workspace_tuning_cache_dir(workspace_id)
    with staged_plan_request(store, plan) as request:
        resolution: RunTuningResolution = prepare_tuning_for_request(
            request,
            tuning_cache_dir=cache_dir,
            force_refresh=force_refresh,
        )
    tuning = resolution.to_dict()
    summary = build_settings_summary(
        plan.effective_settings,
        profile=plan.profile,
        step=plan.step,
        memory_opt=plan.memory_opt,
        save_trajectories=plan.save_trajectories,
    )
    apply_tuning_to_settings_summary(summary, tuning)
    return TuningEstimateResponse(
        resolution=tuning,
        warnings=list(resolution.warnings),
        settings_summary=summary,
    )

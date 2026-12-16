"""Run results and configuration conversion for the public API."""

from __future__ import annotations

from gallop.config.request import RunSummary
from gallop.config.settings import RunSettings
from gallop.optim.settings import Settings
from gallop.result import RunResult


def run_settings_to_settings(run_settings: RunSettings) -> Settings:
    """Convert validated RunSettings into the frozen pydantic-free optimiser Settings."""
    run = run_settings.run
    structure = run_settings.structure
    calculation = run_settings.calculation
    optimiser = run_settings.optimiser
    pso = run_settings.pso
    backend = run_settings.backend
    particle_division = (
        None
        if run.particle_division is None
        else tuple((int(gpu), float(weight)) for gpu, weight in run.particle_division)
    )
    return Settings(
        n_GALLOP_runs=run.n_GALLOP_runs,
        n_GALLOP_iters=run.n_GALLOP_iters,
        seed=run.seed,
        temperature=structure.temperature,
        optim=optimiser.optim.value,
        n_LO_iters=optimiser.n_LO_iters,
        ignore_H_atoms=structure.ignore_H_atoms,
        device=run.device,
        particle_division=particle_division,
        include_PO=calculation.include_PO,
        PO_axis=calculation.PO_axis,
        find_lr=optimiser.find_lr,
        find_lr_auto_mult=optimiser.find_lr_auto_mult,
        mult=optimiser.mult,
        lr=optimiser.lr,
        learning_rate_schedule=optimiser.learning_rate_schedule.value,
        n_cooldown=optimiser.n_cooldown,
        loss=optimiser.loss.value,
        reflection_percentage=calculation.reflection_percentage,
        include_dw_factors=calculation.include_dw_factors,
        percentage_cutoff=calculation.percentage_cutoff,
        torsion_shadowing=optimiser.torsion_shadowing,
        Z_prime=optimiser.Z_prime,
        shadow_iters=optimiser.shadow_iters,
        restraint_weight_type=optimiser.restraint_weight_type.value,
        n_swarms=pso.n_swarms,
        swarm_size=pso.swarm_size,
        global_update=pso.global_update,
        global_update_freq=pso.global_update_freq,
        randomise_worst=pso.randomise_worst,
        randomise_percentage=pso.randomise_percentage,
        randomise_freq=pso.randomise_freq,
        c1=pso.c1,
        c2=pso.c2,
        inertia_type=pso.inertia_type.value,
        inertia=pso.inertia,
        inertia_bounds=pso.inertia_bounds,
        limit_velocity=pso.limit_velocity,
        vmax=pso.vmax,
        backend=backend.backend,
        geometry_backend=backend.geometry_backend,
        intensities_backend=backend.intensities_backend,
        triton_block_s=backend.triton_block_s,
        allow_compile=backend.allow_compile,
        compile_mode=backend.compile_mode,
        pso_representation=pso.pso_representation,
        pso_quat_correct=pso.pso_quat_correct,
        pso_haar_init=pso.pso_haar_init,
        pso_asu=pso.pso_asu,
        pso_perm=pso.pso_perm,
        pso_clamp_frac=pso.pso_clamp_frac,
        restraints=tuple(
            restraint.model_dump(exclude_none=True)
            for restraint in optimiser.restraints
        ),
    )


__all__ = ["RunResult", "RunSummary", "run_settings_to_settings"]

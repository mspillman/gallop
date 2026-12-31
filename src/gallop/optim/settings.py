"""Frozen runtime settings passed from the configuration boundary to optimisers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from gallop.core.backends.selector import Backend


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime configuration consumed by optimisation and kernel dispatch.

    Instances are built from ``gallop.config.RunSettings`` at the API boundary,
    keeping pydantic and environment access out of the optimisation and numerical
    layers. The frozen fields intentionally mirror the pydantic section models;
    ``gallop.api.results.run_settings_to_settings`` converts all section fields
    dynamically and fails fast if the mirror drifts. Restraint specifications
    are carried as plain dictionaries for the orchestration layer to apply to a
    Crystal before optimisation.
    """

    n_GALLOP_runs: int = 1
    n_GALLOP_iters: int = 100
    seed: int = -1
    temperature: float = 0.0
    optim: str = "Adam"
    n_LO_iters: int = 500
    ignore_H_atoms: bool = True
    device: str = "auto"
    particle_division: tuple[tuple[int, float], ...] | None = None
    include_PO: bool = False
    PO_axis: tuple[int, int, int] = (0, 0, 1)
    find_lr: bool = True
    find_lr_auto_mult: bool = True
    mult: float = 0.75
    lr: float = 0.05
    learning_rate_schedule: str = "1cycle"
    n_cooldown: int = 100
    loss: str = "sum"
    reflection_percentage: float = 100.0
    include_dw_factors: bool = True
    dw_annealing_enabled: bool = False
    dw_annealing_schedule: str = "linear"
    dw_annealing_start_boost: float = 20.0
    dw_annealing_end_boost: float = 0.0
    percentage_cutoff: float = 20.0
    torsion_shadowing: bool = False
    Z_prime: int = 1
    shadow_iters: int = 10
    restraint_weight_type: str = "chisqd"
    n_swarms: int = 10
    swarm_size: int = 1000
    global_update: bool = False
    global_update_freq: int = 100
    randomise_worst: bool = False
    randomise_percentage: float = 0.0
    randomise_freq: int = 101
    c1: float = 1.5
    c2: float = 1.5
    inertia_type: str = "ranked"
    inertia: float = 0.7
    inertia_bounds: tuple[float, float] = (0.4, 0.9)
    limit_velocity: bool = True
    vmax: float = 1.0
    backend: Backend | Literal["auto"] = "auto"
    geometry_backend: Backend | None = None
    intensities_backend: Backend | None = None
    triton_block_s: int = 128
    triton_block_mode: str = "auto"
    intensity_triton_blocks: str = "auto"
    allow_compile: bool = True
    compile_mode: str = "default"
    pso_representation: str = "angles"
    pso_quat_correct: bool = True
    pso_haar_init: bool = True
    pso_asu: bool = True
    pso_perm: bool = False
    pso_clamp_frac: float = 0.10
    particle_count_mode: str = "auto_throughput"
    auto_max_particles: int = 0
    auto_memory_fraction: float = 0.8
    auto_probe_seconds: float = 30.0
    restraints: tuple[dict[str, Any], ...] = ()

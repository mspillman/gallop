"""Configuration resolution for the local minimiser.

Explicit ``minimise`` arguments are carried in one frozen override record and
resolved against the frozen :class:`~gallop.optim.settings.Settings` into four
focused policy sections: optimiser, model, output and backend.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from gallop.core import backends
from gallop.core.device import resolve_device
from gallop.optim.dw_annealing import (
    DW_ANNEALING_MAX_BOOST,
    DW_ANNEALING_SCHEDULES,
    dw_boost_from_sigma,
)
from gallop.optim.schedules import (
    DEFAULT_ONE_CYCLE_BOUNDS,
    validate_one_cycle_window,
)
from gallop.optim.settings import Settings

LearningRateValue = float | np.ndarray | Sequence[float]
LossSpec = str | Callable[..., torch.Tensor]

DEFAULT_BETAS: tuple[float, float] = (0.9, 0.9)


@dataclass(frozen=True, slots=True)
class OptimiserPolicy:
    """Resolved iteration, learning-rate, loss and optimiser settings."""

    n_iterations: int
    n_cooldown: int
    learning_rate_schedule: str
    learning_rate: LearningRateValue
    optimizer: Any
    loss: LossSpec
    b_bounds_1_cycle: dict[str, float]
    betas: tuple[float, float] | list[float]
    eps: float
    check_min: int


@dataclass(frozen=True, slots=True)
class ModelPolicy:
    """Resolved device, dtype, fragment, correction and restraint settings."""

    device: torch.device
    dtype: torch.dtype
    n_reflections: int | None
    torsion_shadowing: bool
    Z_prime: int
    mapping: bool
    include_dw_factors: bool
    dw_annealing_boost: float
    dw_annealing_final_boost: float
    restraint_weight_type: str
    include_PO: bool
    po_axis: tuple[int, int, int]
    use_restraints: bool
    profile: bool
    step: int


@dataclass(frozen=True, slots=True)
class OutputPolicy:
    """Resolved logging, progress, callback and artefact-saving options."""

    verbose: bool
    print_every: int
    start_time: float | None
    run: int
    save_trajectories: bool
    save_grad: bool
    save_loss: bool
    chisqd_solved: float | None
    use_progress_bar: bool
    save_cif: bool
    progress_callback: Callable[[int, int, float], None] | None
    notebook: bool


@dataclass(frozen=True, slots=True)
class BackendPolicy:
    """Resolved per-domain backend selection and kernel compile options."""

    geometry_backend: backends.Backend | str
    intensity_backend: backends.Backend | str
    restraint_backend: backends.Backend | str
    allow_compile: bool
    compile_mode: str
    triton_block_s: int
    triton_block_mode: str
    intensity_triton_blocks: str
    intensity_block_sizes: tuple[int, int, int, int] | None = None
    intensity_fast_trig: bool | None = None


@dataclass(frozen=True, slots=True)
class MinimiseConfig:
    """Sectioned configuration for one local-minimisation run."""

    optimiser: OptimiserPolicy
    model: ModelPolicy
    output: OutputPolicy
    backend: BackendPolicy


@dataclass(frozen=True, slots=True)
class MinimiseOverrides:
    """Explicit ``minimise`` arguments that override or extend run settings."""

    n_iterations: int | None
    n_cooldown: int | None
    device: torch.device | str | None
    dtype: torch.dtype | None
    n_reflections: int | None
    learning_rate_schedule: str | None
    b_bounds_1_cycle: dict[str, float] | None
    check_min: int
    optimizer: Any
    verbose: bool
    print_every: int
    learning_rate: LearningRateValue | None
    betas: tuple[float, float] | list[float] | None
    eps: float
    loss: LossSpec | None
    start_time: float | None
    run: int
    torsion_shadowing: bool | None
    Z_prime: int | None
    mapping: bool
    save_trajectories: bool
    save_grad: bool
    save_loss: bool
    include_dw_factors: bool | None
    dw_annealing_boost: float | None
    dw_annealing_final_boost: float | None
    chisqd_solved: float | None
    use_progress_bar: bool
    save_cif: bool
    progress_callback: Callable[[int, int, float], None] | None
    use_restraints: bool | None
    restraint_weight_type: str | None
    include_PO: bool | None
    po_axis: tuple[int, int, int] | None
    notebook: bool
    profile: bool
    step: int
    intensity_block_sizes: tuple[int, int, int, int] | None = None
    intensity_fast_trig: bool | None = None


def _resolve_device(
    settings: Settings, device: torch.device | str | None
) -> torch.device:
    """Resolve an explicit device override or the configured settings device."""
    if device is not None:
        return resolve_device(device)
    if settings.device == "multi":
        if not settings.particle_division:
            raise ValueError("multi-device requires particle_division")
        return resolve_device(f"cuda:{int(settings.particle_division[0][0])}")
    return resolve_device(settings.device)


def _resolve_restraint_flag(crystal: Any, explicit: bool | None) -> bool:
    """Resolve explicit restraint use or auto-detect restraints on the crystal."""
    if explicit is not None:
        return explicit
    return bool(
        crystal.distance_restraints
        or crystal.angle_restraints
        or crystal.torsion_restraints
    )


def resolve_config(
    crystal: Any,
    settings: Settings,
    overrides: MinimiseOverrides,
) -> MinimiseConfig:
    """Resolve settings defaults and explicit minimiser overrides into policies.

    Args:
        crystal: GALLOP structure carrying restraint definitions.
        settings: Frozen runtime settings supplying fallback defaults.
        overrides: Explicit ``minimise`` keyword arguments.

    Returns:
        Sectioned :class:`MinimiseConfig` with every run option resolved.

    Raises:
        ValueError: If the resolved 1cycle cooldown window is invalid, the
            multi-device placeholder lacks a particle division, or the device
            specification cannot be resolved.
    """
    n_iterations = (
        settings.n_LO_iters
        if overrides.n_iterations is None
        else overrides.n_iterations
    )
    n_cooldown = (
        settings.n_cooldown if overrides.n_cooldown is None else overrides.n_cooldown
    )
    schedule = (
        settings.learning_rate_schedule
        if overrides.learning_rate_schedule is None
        else overrides.learning_rate_schedule
    )
    validate_one_cycle_window(schedule, n_iterations, n_cooldown)
    learning_rate = (
        settings.lr if overrides.learning_rate is None else overrides.learning_rate
    )
    optimizer = settings.optim if overrides.optimizer is None else overrides.optimizer
    loss = settings.loss if overrides.loss is None else overrides.loss
    bounds = (
        dict(DEFAULT_ONE_CYCLE_BOUNDS)
        if overrides.b_bounds_1_cycle is None
        else overrides.b_bounds_1_cycle
    )
    betas: tuple[float, float] | list[float] = (
        list(DEFAULT_BETAS) if overrides.betas is None else overrides.betas
    )

    torsion_shadowing = (
        settings.torsion_shadowing
        if overrides.torsion_shadowing is None
        else overrides.torsion_shadowing
    )
    z_prime = settings.Z_prime if overrides.Z_prime is None else overrides.Z_prime
    include_dw_factors = (
        settings.include_dw_factors
        if overrides.include_dw_factors is None
        else overrides.include_dw_factors
    )
    if overrides.dw_annealing_boost is not None:
        dw_annealing_boost = float(overrides.dw_annealing_boost)
    elif settings.dw_annealing_enabled:
        dw_annealing_boost = dw_boost_from_sigma(
            float(settings.dw_annealing_start_sigma)
        )
    else:
        dw_annealing_boost = 0.0
    if overrides.dw_annealing_final_boost is not None:
        dw_annealing_final_boost = float(overrides.dw_annealing_final_boost)
    elif settings.dw_annealing_enabled:
        dw_annealing_final_boost = dw_boost_from_sigma(
            float(settings.dw_annealing_end_sigma)
        )
    else:
        dw_annealing_final_boost = 0.0
    if not include_dw_factors:
        dw_annealing_boost = 0.0
        dw_annealing_final_boost = 0.0
    dw_schedule = str(settings.dw_annealing_schedule).strip().lower()
    if dw_schedule not in DW_ANNEALING_SCHEDULES:
        raise ValueError(
            "dw_annealing_schedule must be one of: " + ", ".join(DW_ANNEALING_SCHEDULES)
        )
    for name, value in (
        ("dw_annealing_boost", dw_annealing_boost),
        ("dw_annealing_final_boost", dw_annealing_final_boost),
    ):
        if not math.isfinite(value) or value < 0.0 or value > DW_ANNEALING_MAX_BOOST:
            raise ValueError(
                f"{name} must be finite and between 0 and {DW_ANNEALING_MAX_BOOST:g} Å²"
            )
    if dw_annealing_final_boost > dw_annealing_boost:
        raise ValueError("dw_annealing_final_boost must not exceed dw_annealing_boost")
    restraint_weight_type = (
        settings.restraint_weight_type
        if overrides.restraint_weight_type is None
        else overrides.restraint_weight_type
    )
    include_po = (
        settings.include_PO if overrides.include_PO is None else overrides.include_PO
    )
    po_axis = settings.PO_axis if overrides.po_axis is None else overrides.po_axis
    use_restraints = _resolve_restraint_flag(crystal, overrides.use_restraints)

    geometry_backend = (
        settings.geometry_backend
        if settings.geometry_backend is not None
        else settings.backend
    )
    intensity_backend = (
        settings.intensities_backend
        if settings.intensities_backend is not None
        else settings.backend
    )
    if overrides.check_min < 1:
        raise ValueError("check_min must be at least 1")
    resolved_device = _resolve_device(settings, overrides.device)
    resolved_dtype: torch.dtype = (
        torch.float32 if overrides.dtype is None else overrides.dtype
    )

    optimiser = OptimiserPolicy(
        n_iterations=n_iterations,
        n_cooldown=n_cooldown,
        learning_rate_schedule=schedule,
        learning_rate=learning_rate,
        optimizer=optimizer,
        loss=loss,
        b_bounds_1_cycle=bounds,
        betas=betas,
        eps=overrides.eps,
        check_min=overrides.check_min,
    )
    model = ModelPolicy(
        device=resolved_device,
        dtype=resolved_dtype,
        n_reflections=overrides.n_reflections,
        torsion_shadowing=torsion_shadowing,
        Z_prime=z_prime,
        mapping=overrides.mapping,
        include_dw_factors=include_dw_factors,
        dw_annealing_boost=dw_annealing_boost,
        dw_annealing_final_boost=dw_annealing_final_boost,
        restraint_weight_type=restraint_weight_type,
        include_PO=include_po,
        po_axis=po_axis,
        use_restraints=use_restraints,
        profile=overrides.profile,
        step=overrides.step,
    )
    output = OutputPolicy(
        verbose=overrides.verbose,
        print_every=overrides.print_every,
        start_time=overrides.start_time,
        run=overrides.run,
        save_trajectories=overrides.save_trajectories,
        save_grad=overrides.save_grad,
        save_loss=overrides.save_loss,
        chisqd_solved=overrides.chisqd_solved,
        use_progress_bar=overrides.use_progress_bar,
        save_cif=overrides.save_cif,
        progress_callback=overrides.progress_callback,
        notebook=overrides.notebook,
    )
    backend = BackendPolicy(
        geometry_backend=geometry_backend,
        intensity_backend=intensity_backend,
        restraint_backend=settings.backend,
        allow_compile=settings.allow_compile,
        compile_mode=settings.compile_mode,
        triton_block_s=settings.triton_block_s,
        triton_block_mode=settings.triton_block_mode,
        intensity_triton_blocks=settings.intensity_triton_blocks,
        intensity_block_sizes=overrides.intensity_block_sizes,
        intensity_fast_trig=overrides.intensity_fast_trig,
    )
    return MinimiseConfig(
        optimiser=optimiser,
        model=model,
        output=output,
        backend=backend,
    )

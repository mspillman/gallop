"""Forward optimisation loop and per-iteration evaluation stages.

Runs the geometry, intensity, chi-squared, restraint and loss stages for every
iteration and collects trajectories, losses and gradients.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import torch

from gallop.core import chisqd as chisqd_core
from gallop.core import chisqd_inputs, geometry, intensities, restraints
from gallop.optim.local.config import MinimiseConfig
from gallop.optim.local.losses import get_loss
from gallop.optim.local.preparation import (
    POTensors,
    PreparedRun,
    iteration_geometry_inputs,
    prefer_atom_major_layout,
)
from gallop.optim.schedules import update_learning_rate
from gallop.result import RunResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ForwardOutput:
    """Raw result and optional records produced by the forward loop."""

    result: RunResult
    trajectories: list[Any]
    gradients: list[Any]
    losses: list[Any]
    start_time: float


@dataclass(slots=True)
class ProgressHandles:
    """Iteration handle for one progress display mode."""

    iterable: Any


def geometry_stage(
    tensors: chisqd_inputs.ChisqdInputs,
    config: MinimiseConfig,
    *,
    atom_major: bool = False,
) -> torch.Tensor:
    """Run the geometry stage for one forward pass."""
    return geometry.asymmetric_coords(
        tensors,
        atom_major=atom_major,
        backend=config.backend.geometry_backend,
        triton_block_s=config.backend.triton_block_s,
    )


def intensity_stage(
    tensors: chisqd_inputs.ChisqdInputs,
    asymmetric_frac_coords: torch.Tensor,
    config: MinimiseConfig,
    *,
    coords_sample_major: bool = True,
) -> torch.Tensor:
    """Run the intensity stage for one forward pass."""
    return intensities.calculate_intensities(
        tensors,
        asymmetric_frac_coords,
        coords_sample_major=coords_sample_major,
        backend=config.backend.intensity_backend,
        allow_compile=config.backend.allow_compile,
        compile_mode=config.backend.compile_mode,
        intensity_block_sizes=config.backend.intensity_block_sizes,
        intensity_fast_trig=config.backend.intensity_fast_trig,
    )


def asymmetric_and_intensities(
    tensors: chisqd_inputs.ChisqdInputs,
    config: MinimiseConfig,
    prefer_atom_major: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the ZM-to-Cart and intensity stages with an explicit coordinate layout."""
    asymmetric_frac_coords = geometry_stage(
        tensors, config, atom_major=prefer_atom_major
    )
    calculated_intensities = intensity_stage(
        tensors,
        asymmetric_frac_coords,
        config,
        coords_sample_major=not prefer_atom_major,
    )
    return asymmetric_frac_coords, calculated_intensities


def intensities_to_chisqd(
    calculated_intensities: torch.Tensor,
    tensors: chisqd_inputs.ChisqdInputs,
    profile_tensors: dict[str, Any] | None,
) -> torch.Tensor:
    """Convert calculated intensities into intensity or profile chi-squared."""
    if profile_tensors is not None:
        return chisqd_core.calc_prof_chisqd(calculated_intensities, **profile_tensors)
    return chisqd_core.calc_int_chisqd(
        calculated_intensities,
        inverse_covariance_matrix=tensors.inv_cov,
        observed_intensities=tensors.observed,
        chisqd_scale_sum_1_1=tensors.chisqd_scale_sum_1_1,
    )


def evaluate_chisqd(
    tensors: chisqd_inputs.ChisqdInputs,
    profile_tensors: dict[str, Any] | None,
    po_tensors: POTensors | None,
    config: MinimiseConfig,
    *,
    prefer_atom_major: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate chi-squared and asymmetric coordinates for one forward pass."""
    if prefer_atom_major is None:
        prefer_atom_major = prefer_atom_major_layout(tensors, config, profile_tensors)
    asymmetric_frac_coords, calculated_intensities = asymmetric_and_intensities(
        tensors, config, prefer_atom_major
    )
    if po_tensors is not None:
        calculated_intensities = intensities.apply_md_po_correction(
            calculated_intensities,
            po_tensors.cos_p,
            po_tensors.sin_p,
            po_tensors.factor,
        )
    chisqd = intensities_to_chisqd(calculated_intensities, tensors, profile_tensors)
    return chisqd, asymmetric_frac_coords


def build_progress(config: MinimiseConfig) -> ProgressHandles:
    """Create tqdm or plain iteration handles for the forward loop."""
    output = config.output
    if output.use_progress_bar:
        if output.notebook:
            from tqdm.notebook import trange
        else:
            from tqdm import trange
        return ProgressHandles(iterable=trange(config.optimiser.n_iterations))
    return ProgressHandles(iterable=range(config.optimiser.n_iterations))


def should_report(iteration: int, print_every: int) -> bool:
    """Return whether this 1-based iteration is due for progress reporting."""
    return iteration == 1 or iteration % print_every == 0


def log_iteration(
    config: MinimiseConfig,
    iteration: int,
    learning_rate: float,
    chisqd: torch.Tensor,
    best: float,
    best_iteration: int,
    start_time: float,
) -> None:
    """Log one formatted local-optimiser progress line when due."""
    output = config.output
    if not should_report(iteration, output.print_every):
        return
    elapsed = time.time() - start_time
    if output.chisqd_solved is not None:
        detached = chisqd.detach().cpu().numpy()
        n_solved = detached[detached < output.chisqd_solved]
        message = (
            "GALLOP iter {:04d} | LO iter {:04d} | lr {:.3f} || "
            "max/mean/min chi^2 {:.1f} / {:.1f} / {:.1f} || "
            "Time {:.1f} (s) / {:.1f} (min) || Best {:.1f} "
            "in iter {:04d} || n<{:.1f}: {:05d}"
        ).format(
            output.run + 1,
            iteration,
            learning_rate,
            chisqd.max().item(),
            chisqd.mean().item(),
            chisqd.min().item(),
            elapsed,
            elapsed / 60,
            best,
            best_iteration,
            output.chisqd_solved,
            n_solved.shape[0],
        )
    else:
        message = (
            "GALLOP iter {:04d} | LO iter {:04d} | lr {:.3f} || "
            "max/mean/min chi^2 {:.1f} / {:.1f} / {:.1f} || "
            "Time {:.1f} (s) / {:.1f} (min) || Best {:.1f} in iter {:04d}"
        ).format(
            output.run + 1,
            iteration,
            learning_rate,
            chisqd.max().item(),
            chisqd.mean().item(),
            chisqd.min().item(),
            elapsed,
            elapsed / 60,
            best,
            best_iteration,
        )
    logger.info("%s", message)


def run_forward_optimisation(
    config: MinimiseConfig,
    prepared: PreparedRun,
) -> ForwardOutput:
    """Run the forward optimisation loop and collect trajectories, losses and gradients.

    Raises:
        RuntimeError: If restraint inputs or gradients were not prepared.
        ValueError: If no iterations run or coordinates are missing.
    """
    optimiser = config.optimiser
    model = config.model
    output = config.output
    optimizer = prepared.optimizer
    tensors = prepared.tensors
    progress = build_progress(config)
    trajectories: list[Any] = []
    gradients: list[Any] = []
    losses: list[Any] = []
    start_time = time.time() if output.start_time is None else output.start_time
    best_value = float("inf")
    best_iteration = 0
    chisqd: torch.Tensor | None = None
    expanded_internal: torch.Tensor | None = None
    for step_index in progress.iterable:
        iteration = step_index + 1
        # Zero out gradient, else they will accumulate between iterations
        optimizer.zero_grad()

        lr = update_learning_rate(
            step_index,
            optimizer,
            optimiser.learning_rate,
            optimiser.learning_rate_schedule,
            optimiser.n_iterations,
            optimiser.n_cooldown,
            optimiser.b_bounds_1_cycle,
        )

        geometry_inputs = iteration_geometry_inputs(
            tensors,
            prepared.torsion_permutations,
            model.Z_prime,
        )
        expanded_internal = geometry_inputs.expanded_internal

        # Forward pass - this gets a tensor of shape (n_samples, 1) with a
        # chisqd value for each set of external/internal DoFs.
        chisqd, asymmetric_frac_coords = evaluate_chisqd(
            geometry_inputs.tensors,
            prepared.profile_tensors,
            prepared.po_tensors,
            config,
            prefer_atom_major=prepared.prefer_atom_major,
        )

        if model.use_restraints:
            if prepared.restraint_inputs is None:
                raise RuntimeError("restraint inputs were not prepared")
            restraint_penalty: torch.Tensor | int = restraints.get_restraint_penalties(
                asymmetric_frac_coords,
                prepared.restraint_inputs,
                coords_sample_major=not prepared.prefer_atom_major,
                backend=config.backend.restraint_backend,
                triton_block_s=config.backend.triton_block_s,
            )
        else:
            restraint_penalty = 0

        loss_value = get_loss(
            chisqd, restraint_penalty, optimiser.loss, model.restraint_weight_type
        )

        if output.save_grad and geometry_inputs.expanded_internal is not None:
            geometry_inputs.expanded_internal.retain_grad()
        # Backward pass to calculate gradients
        torch.autograd.backward(loss_value)
        if output.save_loss:
            losses.append(loss_value.detach().cpu().numpy())
        should_report_now = should_report(iteration, output.print_every)
        check_due = step_index == 0 or step_index % optimiser.check_min == 0
        needs_host_min = (
            check_due
            or ((output.verbose or output.use_progress_bar) and should_report_now)
            or output.progress_callback is not None
        )
        min_chisqd: float | None = None
        if needs_host_min:
            min_chisqd = float(torch.min(chisqd.detach()).item())
        if check_due and min_chisqd is not None:
            if step_index == 0 or min_chisqd < best_value:
                best_value = min_chisqd
                best_iteration = iteration
        if output.verbose:
            log_iteration(
                config,
                iteration,
                lr,
                chisqd,
                best_value,
                best_iteration,
                start_time,
            )
        elif output.use_progress_bar:
            if should_report_now:
                assert min_chisqd is not None
                progress.iterable.set_description(
                    "GALLOP iter {:04d} LO iter {:04d} min chisqd {:.1f}".format(
                        output.run + 1, iteration, min_chisqd
                    )
                )
        if tensors.external is None or tensors.internal is None:
            raise ValueError("optimisation requires external and internal coordinates")
        saved_external = geometry_inputs.tensors.external
        saved_internal = geometry_inputs.tensors.internal
        if saved_external is None or saved_internal is None:
            raise ValueError("optimisation requires external and internal coordinates")
        if output.save_trajectories:
            trajectories.append(
                [
                    saved_external.detach().cpu().numpy(),
                    saved_internal.detach().cpu().numpy(),
                    chisqd.detach().cpu().numpy(),
                    loss_value.detach().cpu().numpy(),
                ]
            )
        if output.save_grad:
            if saved_external.grad is None or saved_internal.grad is None:
                raise RuntimeError("gradients were not populated")
            gradients.append(
                [
                    saved_external.grad.detach().cpu().numpy(),
                    saved_internal.grad.detach().cpu().numpy(),
                ]
            )
        if iteration != optimiser.n_iterations:
            optimizer.step()
        if output.progress_callback is not None:
            assert min_chisqd is not None
            output.progress_callback(iteration, optimiser.n_iterations, min_chisqd)
    if chisqd is None:
        raise ValueError("n_iterations must be at least 1")
    if tensors.external is None or tensors.internal is None:
        raise ValueError("optimisation requires external and internal coordinates")
    result = RunResult(
        external=tensors.external.detach().cpu().numpy(),
        internal=tensors.internal.detach().cpu().numpy(),
        chisqd=chisqd.detach().cpu().numpy(),
        iteration=output.run,
    )
    if model.torsion_shadowing:
        if expanded_internal is None:
            raise RuntimeError(
                "torsion shadowing did not produce expanded internal coordinates"
            )
        result.internal = expanded_internal.detach().cpu().numpy()
    return ForwardOutput(
        result=result,
        trajectories=trajectories,
        gradients=gradients,
        losses=losses,
        start_time=start_time,
    )

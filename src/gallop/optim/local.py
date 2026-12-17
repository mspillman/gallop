"""Local optimisation stages, loss composition and learning-rate search.

The public ``minimise`` entry point resolves configuration, prepares tensors and
optimiser state, runs the forward optimisation loop, then computes best-particle
reference outputs and optional result artefacts. Focused stage helpers and
typed internal records keep those phases independently testable while preserving
the local-optimiser contract.
"""

from __future__ import annotations

import copy
import inspect
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast
import torch
import numpy as np
import torch_optimizer as t_optim

from gallop.core import backends
from gallop.core import chisqd as chisqd_core
from gallop.core import chisqd_inputs
from gallop.core.device import resolve_device
from gallop.io.results import write_best_result_cif
from gallop.result import RunResult
from gallop.core import intensities
from gallop.core import geometry
from gallop.core import restraints
from gallop.optim.schedules import update_learning_rate
from gallop.optim.settings import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _MinimiseConfig:
    """Resolved settings and policy values for one local-minimisation run."""

    n_iterations: int
    n_cooldown: int
    learning_rate_schedule: str
    learning_rate: float | np.ndarray | Sequence[float]
    optimizer: Any
    loss: str | Callable[..., torch.Tensor]
    b_bounds_1_cycle: dict[str, float]
    betas: tuple[float, float] | list[float]
    eps: float
    device: torch.device | str
    dtype: torch.dtype
    n_reflections: int | None
    check_min: int
    verbose: bool
    print_every: int
    start_time: float | None
    run: int
    torsion_shadowing: bool
    Z_prime: int
    include_dw_factors: bool
    restraint_weight_type: str
    include_PO: bool
    PO_axis: tuple[int, int, int]
    use_restraints: bool
    save_trajectories: bool
    save_grad: bool
    save_loss: bool
    chisqd_solved: float | None
    use_progress_bar: bool
    save_CIF: bool
    progress_callback: Callable[[int, int, float], None] | None
    notebook: bool
    profile: bool
    step: int
    geometry_backend: backends.Backend | str
    intensity_backend: backends.Backend | str
    restraint_backend: backends.Backend | str
    allow_compile: bool
    compile_mode: str
    triton_block_s: int


@dataclass(frozen=True, slots=True)
class _POTensors:
    """Precomputed March-Dollase preferred-orientation tensors."""

    cos_p: torch.Tensor
    sin_p: torch.Tensor
    factor: torch.Tensor


@dataclass(frozen=True, slots=True)
class _PreparedRun:
    """Forward-run state produced by one-time tensor and optimiser setup."""

    tensors: chisqd_inputs.ChisqdInputs
    torsion_permutations: torch.Tensor | None
    profile_tensors: dict[str, Any] | None
    restraint_inputs: restraints.RestraintInputs | None
    prefer_atom_major: bool
    po_tensors: _POTensors | None
    optimizer: Any


@dataclass(frozen=True, slots=True)
class _GeometryInputs:
    """Per-iteration inputs prepared for the geometry calculation."""

    tensors: chisqd_inputs.ChisqdInputs
    expanded_internal: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class _ForwardOutput:
    """Raw result and optional records produced by the forward loop."""

    result: RunResult
    trajectories: list[Any]
    gradients: list[Any]
    losses: list[Any]
    start_time: float


@dataclass(slots=True)
class _ProgressHandles:
    """Iteration handle for one progress display mode."""

    iterable: Any


def _weighted_restraint_penalty(
    chisqd: torch.Tensor,
    restraint_penalty: torch.Tensor | int,
    restraint_weight_type: str,
) -> torch.Tensor | int:
    """Scale restraint weights relative to the detached chi-squared when requested.

    Raises:
        ValueError: If ``restraint_weight_type`` is not one of the canonical
            values ``chisqd``, ``min_chisqd`` or ``constant``.
    """
    if restraint_weight_type == "constant":
        return restraint_penalty
    if restraint_weight_type not in {"chisqd", "min_chisqd"}:
        raise ValueError(
            f"unknown restraint weight type {restraint_weight_type!r}; "
            "choose one of: chisqd, min_chisqd, constant"
        )
    with torch.no_grad():
        if restraint_weight_type == "min_chisqd":
            scale = chisqd.min()
        else:
            scale = chisqd.clone().detach()
    return scale * restraint_penalty


def _call_custom_loss(
    loss: Callable[..., torch.Tensor],
    chisqd: torch.Tensor,
    weighted_penalty: torch.Tensor | int,
) -> torch.Tensor:
    """Invoke a custom loss callable with two arguments when it accepts them.

    Args:
        loss: Callable loss accepting ``(chisqd, weighted_penalty)`` or
            ``(chisqd,)``.
        chisqd: Chi-squared tensor for the current structures.
        weighted_penalty: Weighted restraint penalty tensor or zero.

    Returns:
        Scalar loss tensor returned by the callable.
    """
    try:
        signature = inspect.signature(loss)
    except (TypeError, ValueError):
        return loss(chisqd, weighted_penalty)
    parameters = list(signature.parameters.values())
    has_var_positional = any(
        parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters
    )
    positional_count = sum(
        1
        for parameter in parameters
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    )
    if has_var_positional or positional_count >= 2:
        return loss(chisqd, weighted_penalty)
    return loss(chisqd)


def get_loss(
    chisqd: torch.Tensor,
    restraint_penalty: torch.Tensor | int,
    loss: str | Callable[..., torch.Tensor] | None,
    restraint_weight_type: str,
) -> torch.Tensor:
    """Calculate the loss function - what is actually optimised by pytorch

    Args:
        chisqd (Tensor): The chisqd for the current crystal structures
        restraint_penalty (Tensor or int): The penalty for restraints (if used)
            or 0
        loss (str, callable or None): How to combine the chisqd_values and
            weighted restraint penalties into a single scalar; ``None`` defaults
            to the sum loss. A callable receives ``(chisqd, weighted_penalty)``
            when it accepts two arguments, or ``(chisqd,)`` when it accepts one.
        restraint_weight_type (str): How to weight the restraint penalties

    Returns:
        Tensor: Scalar loss combining chi-squared and any restraint penalty.
    """
    # PyTorch expects a single value for backwards pass.
    # Need a function to convert all of the chisqd values into a scalar
    weighted_penalty = _weighted_restraint_penalty(
        chisqd, restraint_penalty, restraint_weight_type
    )
    if isinstance(loss, str):
        loss_key = loss.lower()
        if loss_key == "sse":
            return ((chisqd + weighted_penalty) ** 2).sum()
        if loss_key == "sum":
            return (chisqd + weighted_penalty).sum()
        if loss_key == "xlogx":
            return ((torch.log(chisqd) * chisqd) + weighted_penalty).sum()
        raise ValueError(f"unknown loss {loss!r}; choose one of: sum, sse, xlogx")
    if loss is None:
        # Default to the sum operation if loss is None
        return (chisqd + weighted_penalty).sum()
    return _call_custom_loss(loss, chisqd, weighted_penalty)


def find_learning_rate(
    Crystal: Any,
    external: Any = None,
    internal: Any = None,
    min_lr: float = -4,
    max_lr: float = np.log10(0.15),
    n_trials: int = 200,
    settings: Settings | None = None,
    plot: bool = False,
    multiplication_factor: float | None = 0.75,
    logplot: bool = True,
    figsize: tuple[float, float] = (10, 6),
    n_reflections: int | None = None,
    device: Any = None,
    dtype: Any = torch.float32,
    profile: bool = False,
    step: int = 1,
    save_trajectories: bool = False,
    use_progress_bar: bool = True,
    verbose: bool = False,
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Sweep a log-spaced range of learning rates and return the best trial.

    Runs the local minimiser once per trial rate and chooses the rate at the
    lowest loss, optionally applying a multiplicative adjustment (and a further
    reduction for constant schedules).

    Args:
        Crystal: GALLOP structure to optimise.
        external: Fixed external degrees of freedom.
        internal: Fixed internal degrees of freedom.
        min_lr: Base-10 logarithm of the lowest learning rate to try.
        max_lr: Base-10 logarithm of the highest learning rate to try.
        n_trials: Number of log-spaced trial learning rates.
        settings: Frozen runtime settings passed through to ``minimise``.
        plot: Plot learning rate against loss.
        multiplication_factor: Adjustment applied to the best learning rate;
            None chooses an adjustment from the loss tail.
        logplot: Use a logarithmic x-axis when plotting.
        figsize: Figure size for the diagnostic plot.
        n_reflections: Reflection subset size passed to ``minimise``.
        device: Torch device passed to ``minimise``.
        dtype: Torch dtype passed to ``minimise``.
        profile: Use profile chi-squared in the trial runs.
        step: Profile sampling step used with ``profile``.
        save_trajectories: Save per-iteration trajectories during trials.
        use_progress_bar: Show the trial progress bar.
        verbose: Enable verbose local-minimiser logging.
        progress_callback: Optional per-iteration callback for UI progress.

    Returns:
        Trial rates, losses, multiplication factor and adjusted best learning
        rate; None when no runtime settings are supplied.
    """
    if settings is None:
        logger.error("Minimiser Settings are needed for find_learning_rate")
        return None
    trial_values = np.logspace(min_lr, max_lr, n_trials)
    result = minimise(
        Crystal,
        external=external,
        internal=internal,
        n_iterations=len(trial_values),
        learning_rate=trial_values,
        learning_rate_schedule="array",
        run=-1,
        save_CIF=False,
        save_loss=True,
        save_trajectories=save_trajectories,
        use_progress_bar=use_progress_bar,
        verbose=verbose,
        progress_callback=progress_callback,
        settings=settings,
        n_reflections=n_reflections,
        device=device,
        dtype=dtype,
        profile=profile,
        step=step,
    )
    losses = result.losses
    if losses is None:
        raise ValueError("learning-rate trial run did not return losses")
    if plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=figsize)
        if logplot:
            plt.semilogx(trial_values, losses)
        else:
            plt.plot(trial_values, losses)
        plt.xlabel("learning rate")
        plt.ylabel("loss")
        plt.show()
    best_trial = int(np.argmin(losses))
    best_lr = float(trial_values[best_trial])
    if multiplication_factor is not None:
        factor = float(multiplication_factor)
        if settings.learning_rate_schedule == "constant":
            factor = factor / 2.0
        best_lr *= factor
    else:
        if len(losses) >= 2 and float(losses[-1]) > float(losses[-2]):
            factor = 0.5
        else:
            factor = 0.75
        best_lr *= factor
    return trial_values, np.asarray(losses), factor, best_lr


def _resolve_config(
    Crystal: Any,
    *,
    n_iterations: int | None,
    n_cooldown: int | None,
    device: Any,
    dtype: Any,
    n_reflections: int | None,
    learning_rate_schedule: str | None,
    b_bounds_1_cycle: dict[str, float] | None,
    check_min: int,
    optimizer: Any,
    verbose: bool,
    print_every: int,
    learning_rate: float | np.ndarray | Sequence[float] | None,
    betas: tuple[float, float] | None,
    eps: float,
    loss: str | Callable[..., torch.Tensor] | None,
    start_time: float | None,
    run: int,
    torsion_shadowing: bool | None,
    Z_prime: int | None,
    save_trajectories: bool,
    save_grad: bool,
    save_loss: bool,
    include_dw_factors: bool | None,
    chisqd_solved: float | None,
    use_progress_bar: bool,
    save_CIF: bool,
    progress_callback: Callable[[int, int, float], None] | None,
    use_restraints: bool | None,
    restraint_weight_type: str | None,
    include_PO: bool | None,
    PO_axis: tuple[int, int, int] | None,
    notebook: bool,
    profile: bool,
    step: int,
    settings: Settings | None,
) -> _MinimiseConfig:
    """Resolve settings defaults and explicit keyword overrides into one config."""
    run_settings = settings if settings is not None else Settings()
    resolved_iterations = (
        run_settings.n_LO_iters if n_iterations is None else n_iterations
    )
    resolved_cooldown = run_settings.n_cooldown if n_cooldown is None else n_cooldown
    resolved_schedule = (
        run_settings.learning_rate_schedule
        if learning_rate_schedule is None
        else learning_rate_schedule
    )
    resolved_optimizer = run_settings.optim if optimizer is None else optimizer
    resolved_loss = run_settings.loss if loss is None else loss
    resolved_learning_rate = run_settings.lr if learning_rate is None else learning_rate
    if str(resolved_schedule).lower() == "1cycle" and (
        resolved_cooldown < 1 or resolved_iterations - resolved_cooldown < 2
    ):
        raise ValueError(
            "1cycle learning-rate schedule requires n_cooldown >= 1 and at least "
            "2 iterations outside cooldown, got "
            f"n_iterations={resolved_iterations}, n_cooldown={resolved_cooldown}"
        )
    resolved_shadowing = (
        run_settings.torsion_shadowing
        if torsion_shadowing is None
        else torsion_shadowing
    )
    resolved_z_prime = run_settings.Z_prime if Z_prime is None else Z_prime
    resolved_dw = (
        run_settings.include_dw_factors
        if include_dw_factors is None
        else include_dw_factors
    )
    resolved_weight_type = (
        run_settings.restraint_weight_type
        if restraint_weight_type is None
        else restraint_weight_type
    )
    resolved_include_po = run_settings.include_PO if include_PO is None else include_PO
    resolved_po_axis = run_settings.PO_axis if PO_axis is None else PO_axis
    resolved_restraints = (
        bool(
            Crystal.distance_restraints
            or Crystal.angle_restraints
            or Crystal.torsion_restraints
        )
        if use_restraints is None
        else use_restraints
    )
    resolved_geometry_backend = (
        run_settings.geometry_backend
        if run_settings.geometry_backend is not None
        else run_settings.backend
    )
    resolved_intensity_backend = (
        run_settings.intensities_backend
        if run_settings.intensities_backend is not None
        else run_settings.backend
    )
    resolved_restraint_backend = run_settings.backend
    if device is not None:
        resolved_device = resolve_device(device)
    elif run_settings.device == "multi":
        if not run_settings.particle_division:
            raise ValueError("multi-device requires particle_division")
        resolved_device = resolve_device(
            f"cuda:{int(run_settings.particle_division[0][0])}"
        )
    else:
        resolved_device = resolve_device(run_settings.device)
    resolved_dtype: torch.dtype = torch.float32 if dtype is None else dtype
    resolved_bounds = (
        {
            "upperb1": 0.95,
            "lowb1": 0.85,
            "upperb2": 0.9,
            "lowb2": 0.9,
        }
        if b_bounds_1_cycle is None
        else b_bounds_1_cycle
    )
    resolved_betas: tuple[float, float] | list[float] = (
        [0.9, 0.9] if betas is None else betas
    )
    return _MinimiseConfig(
        n_iterations=resolved_iterations,
        n_cooldown=resolved_cooldown,
        learning_rate_schedule=resolved_schedule,
        learning_rate=resolved_learning_rate,
        optimizer=resolved_optimizer,
        loss=resolved_loss,
        b_bounds_1_cycle=resolved_bounds,
        betas=resolved_betas,
        eps=eps,
        device=resolved_device,
        dtype=resolved_dtype,
        n_reflections=n_reflections,
        check_min=check_min,
        verbose=verbose,
        print_every=print_every,
        start_time=start_time,
        run=run,
        torsion_shadowing=resolved_shadowing,
        Z_prime=resolved_z_prime,
        include_dw_factors=resolved_dw,
        restraint_weight_type=resolved_weight_type,
        include_PO=resolved_include_po,
        PO_axis=resolved_po_axis,
        use_restraints=resolved_restraints,
        save_trajectories=save_trajectories,
        save_grad=save_grad,
        save_loss=save_loss,
        chisqd_solved=chisqd_solved,
        use_progress_bar=use_progress_bar,
        save_CIF=save_CIF,
        progress_callback=progress_callback,
        notebook=notebook,
        profile=profile,
        step=step,
        geometry_backend=resolved_geometry_backend,
        intensity_backend=resolved_intensity_backend,
        restraint_backend=resolved_restraint_backend,
        allow_compile=run_settings.allow_compile,
        compile_mode=run_settings.compile_mode,
        triton_block_s=run_settings.triton_block_s,
    )


def _build_torsion_permutations(
    Crystal: Any,
    internal: Any,
    z_prime: int,
    mapping: bool,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Build the torsion sign permutations used to shadow Z'>1 fragments."""
    permutations = np.ones((internal.shape[0], z_prime))
    if not Crystal.centrosymmetric or mapping:
        for block in range(z_prime - 1):
            for offset in range(2**block):
                permutations[offset + (2**block) :: 2 ** (block + 1), -block - 1] *= -1
    return torch.from_numpy(permutations).type(dtype).to(device)


def _initial_learning_rate(
    learning_rate: float | np.ndarray | Sequence[float], learning_rate_schedule: str
) -> float:
    """Return the initial learning rate for a scalar or array schedule.

    Raises:
        ValueError: If the ``array`` schedule is given a non-sequence rate or an
            empty sequence.
    """
    if learning_rate_schedule.lower() == "array":
        if isinstance(learning_rate, np.ndarray):
            if learning_rate.ndim != 1:
                raise ValueError(
                    "learning-rate schedule 'array' requires a sequence of rates "
                    f"as a 1-D numpy array, got {learning_rate.ndim}-D array with "
                    f"shape {learning_rate.shape}"
                )
        elif isinstance(learning_rate, (str, bytes, bytearray)) or not isinstance(
            learning_rate, Sequence
        ):
            raise ValueError(
                "learning-rate schedule 'array' requires a sequence of rates "
                f"(list, tuple or 1-D numpy array), got {type(learning_rate).__name__}"
            )
        if len(learning_rate) == 0:
            raise ValueError("Learning-rate array must not be empty")
        return float(learning_rate[0])
    return float(cast(float, learning_rate))


def _build_optimizer(
    config: _MinimiseConfig,
    tensors: chisqd_inputs.ChisqdInputs,
    po_factor: torch.Tensor | None,
) -> Any:
    """Construct or configure the torch-compatible optimizer for this run."""
    if tensors.external is None or tensors.internal is None:
        raise ValueError("optimisation requires external and internal coordinates")
    trainable = [tensors.external, tensors.internal]
    requested = config.optimizer
    optimizer: Any
    if isinstance(requested, str):
        initial_lr = _initial_learning_rate(
            config.learning_rate, config.learning_rate_schedule
        )
        betas = (float(config.betas[0]), float(config.betas[1]))
        name = requested.lower()
        if name == "adam":
            optimizer = torch.optim.Adam(
                trainable,
                lr=initial_lr,
                betas=betas,
                eps=config.eps,
            )
        elif name == "yogi":
            optimizer = t_optim.Yogi(
                trainable,
                lr=initial_lr,
                betas=betas,
                eps=config.eps,
            )
        elif name == "diffgrad":
            optimizer = t_optim.DiffGrad(
                trainable,
                lr=initial_lr,
                betas=betas,
                eps=config.eps,
            )
        else:
            raise ValueError(
                'Only supported optimizers are "Adam", "DiffGrad" or "Yogi".'
            )
    else:
        # Ensure that the optimizer is a torch compatible optimizer that
        # accepts learning rate changes
        optimizer = requested
        if not hasattr(optimizer, "param_groups"):
            raise ValueError("Optimizer not compatible")
        optimizer.param_groups[0]["params"] = trainable
        for param_group in optimizer.param_groups:
            param_group["lr"] = _initial_learning_rate(
                config.learning_rate, config.learning_rate_schedule
            )
    if po_factor is not None:
        optimizer.add_param_group({"params": [po_factor]})
    return optimizer


def _make_po_tensors(
    Crystal: Any, config: _MinimiseConfig, n_samples: int
) -> _POTensors:
    """Build the preferred-orientation tensors for this run."""
    cos_p, sin_p, factor = chisqd_inputs.get_PO_tensors(
        Crystal,
        config.PO_axis,
        config.n_reflections,
        n_samples,
        config.device,
        config.dtype,
    )
    return _POTensors(cos_p=cos_p, sin_p=sin_p, factor=factor)


def _prepare_run(
    Crystal: Any,
    config: _MinimiseConfig,
    external: Any,
    internal: Any,
    n_samples: int,
    mapping: bool,
) -> _PreparedRun:
    """Prepare torsion permutations, calculation tensors, PO parameters and optimiser."""
    torsion_permutations: torch.Tensor | None = None
    effective_internal = internal
    if config.torsion_shadowing:
        # Only pay attention to the first block of torsions accounting for Z'>1.
        # This assumes that all of the fragments have similar torsion angles.
        # This can significantly speed up solving Z'>1 structures where this
        # assumption is valid.
        # To use this, the ZMs supplied must be in blocks that correspond to the
        # unique fragments in Z', for example, a structure with two flexible
        # fragments and two ions would need to be entered into the structure as
        # ion1 fragment1 ion2 fragment2
        # This is different to the way DASH converts ZMs by default, where ions
        # tend to come as zm1 and zm2, then the flex fragments as zm3 and zm4.
        if internal is None:
            raise RuntimeError(
                "You must supply the internal coordinates if using torsion shadowing"
            )
        torsion_permutations = _build_torsion_permutations(
            Crystal, internal, config.Z_prime, mapping, config.dtype, config.device
        )
        effective_internal = internal[:, : int(internal.shape[1] / config.Z_prime)]

    restraint_inputs = (
        chisqd_inputs.get_restraint_tensors(Crystal, config.dtype, config.device)
        if config.use_restraints
        else None
    )
    profile_tensors = (
        chisqd_inputs.get_profile_tensors(
            Crystal, config.step, config.dtype, config.device
        )
        if config.profile
        else None
    )
    tensors = chisqd_inputs.build_chisqd_inputs(
        Crystal,
        external=external,
        internal=effective_internal,
        n_samples=n_samples,
        device=config.device,
        dtype=config.dtype,
        n_reflections=config.n_reflections,
        verbose=config.verbose,
        include_dw_factors=config.include_dw_factors,
    )
    po_tensors = (
        _make_po_tensors(Crystal, config, tensors.n_samples)
        if config.include_PO
        else None
    )
    optimizer = _build_optimizer(
        config, tensors, po_tensors.factor if po_tensors is not None else None
    )
    return _PreparedRun(
        tensors=tensors,
        torsion_permutations=torsion_permutations,
        profile_tensors=profile_tensors,
        restraint_inputs=restraint_inputs,
        prefer_atom_major=_prefer_atom_major_layout(tensors, config, profile_tensors),
        po_tensors=po_tensors,
        optimizer=optimizer,
    )


def _iteration_geometry_inputs(
    tensors: chisqd_inputs.ChisqdInputs,
    torsion_permutations: torch.Tensor | None,
    z_prime: int,
) -> _GeometryInputs:
    """Expand shadowed torsions into per-sample inputs for one iteration."""
    if torsion_permutations is None:
        return _GeometryInputs(tensors=tensors, expanded_internal=None)
    if tensors.internal is None:
        raise ValueError("torsion shadowing requires internal coordinates")
    internal = tensors.internal
    expanded_internal = torch.einsum(
        "ij,ik->ikj", internal, torsion_permutations
    ).reshape(internal.shape[0], internal.shape[1] * z_prime)
    return _GeometryInputs(
        tensors=replace(tensors, internal=expanded_internal),
        expanded_internal=expanded_internal,
    )


def _prefer_atom_major_layout(
    tensors: chisqd_inputs.ChisqdInputs,
    config: _MinimiseConfig,
    profile_tensors: dict[str, Any] | None,
) -> bool:
    """Return whether this forward pass can request the fused atom-major layout."""
    if profile_tensors is not None or config.include_PO or config.torsion_shadowing:
        return False
    if tensors.external is None or tensors.internal is None:
        return False
    unavailable_reason = backends.chain_unavailable_reason(
        external=tensors.external,
        internal=tensors.internal,
        position=list(tensors.position),
        rotation=list(tensors.rotation),
        torsion=list(tensors.torsion),
        initial_D2=list(tensors.initial_D2),
        zmatrices_degrees_of_freedom=list(tensors.zmatrices_degrees_of_freedom),
        bond_connection=list(tensors.bond_connection),
        angle_connection=list(tensors.angle_connection),
        torsion_connection=list(tensors.torsion_connection),
        torsion_refinable_indices=list(tensors.torsion_refinable_indices),
        lattice_inv_matrix=tensors.lattice_inv,
        init_cart_coords=list(tensors.init_cart_coords),
    )
    resolved = backends.resolve_chain_backend(
        config.geometry_backend, unavailable_reason
    )
    return resolved is backends.Backend.FUSED


def _geometry_stage(
    tensors: chisqd_inputs.ChisqdInputs,
    config: _MinimiseConfig,
    *,
    atom_major: bool = False,
) -> torch.Tensor:
    """Run the geometry stage for one forward pass."""
    return geometry.asymmetric_coords(
        tensors,
        atom_major=atom_major,
        backend=config.geometry_backend,
        triton_block_s=config.triton_block_s,
    )


def _intensity_stage(
    tensors: chisqd_inputs.ChisqdInputs,
    asymmetric_frac_coords: torch.Tensor,
    config: _MinimiseConfig,
    *,
    coords_sample_major: bool = True,
) -> torch.Tensor:
    """Run the intensity stage for one forward pass."""
    return intensities.calculate_intensities(
        tensors,
        asymmetric_frac_coords,
        coords_sample_major=coords_sample_major,
        backend=config.intensity_backend,
        allow_compile=config.allow_compile,
        compile_mode=config.compile_mode,
    )


def _asymmetric_and_intensities(
    tensors: chisqd_inputs.ChisqdInputs,
    config: _MinimiseConfig,
    prefer_atom_major: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the ZM-to-Cart and intensity stages with an explicit coordinate layout."""
    asymmetric_frac_coords = _geometry_stage(
        tensors, config, atom_major=prefer_atom_major
    )
    calculated_intensities = _intensity_stage(
        tensors,
        asymmetric_frac_coords,
        config,
        coords_sample_major=not prefer_atom_major,
    )
    return asymmetric_frac_coords, calculated_intensities


def _intensities_to_chisqd(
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


def _evaluate_chisqd(
    tensors: chisqd_inputs.ChisqdInputs,
    profile_tensors: dict[str, Any] | None,
    po_tensors: _POTensors | None,
    config: _MinimiseConfig,
    *,
    prefer_atom_major: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate chi-squared and asymmetric coordinates for one forward pass."""
    if prefer_atom_major is None:
        prefer_atom_major = _prefer_atom_major_layout(tensors, config, profile_tensors)
    asymmetric_frac_coords, calculated_intensities = _asymmetric_and_intensities(
        tensors, config, prefer_atom_major
    )
    if po_tensors is not None:
        calculated_intensities = intensities.apply_MD_PO_correction(
            calculated_intensities,
            po_tensors.cos_p,
            po_tensors.sin_p,
            po_tensors.factor,
        )
    chisqd = _intensities_to_chisqd(calculated_intensities, tensors, profile_tensors)
    return chisqd, asymmetric_frac_coords


def _build_progress(config: _MinimiseConfig) -> _ProgressHandles:
    """Create tqdm or plain iteration handles for the forward loop."""
    if config.use_progress_bar:
        if config.notebook:
            from tqdm.notebook import trange
        else:
            from tqdm import trange
        return _ProgressHandles(iterable=trange(config.n_iterations))
    return _ProgressHandles(iterable=range(config.n_iterations))


def _should_report(iteration: int, print_every: int) -> bool:
    """Return whether this 1-based iteration is due for progress reporting."""
    return iteration == 1 or iteration % print_every == 0


def _log_iteration(
    config: _MinimiseConfig,
    iteration: int,
    learning_rate: float,
    chisqd: torch.Tensor,
    best: float,
    best_iteration: int,
    start_time: float,
) -> None:
    """Log one formatted local-optimiser progress line when due."""
    if not _should_report(iteration, config.print_every):
        return
    elapsed = time.time() - start_time
    if config.chisqd_solved is not None:
        detached = chisqd.detach().cpu().numpy()
        n_solved = detached[detached < config.chisqd_solved]
        message = (
            "GALLOP iter {:04d} | LO iter {:04d} | lr {:.3f} || "
            "max/mean/min chi^2 {:.1f} / {:.1f} / {:.1f} || "
            "Time {:.1f} (s) / {:.1f} (min) || Best {:.1f} "
            "in iter {:04d} || n<{:.1f}: {:05d}"
        ).format(
            config.run + 1,
            iteration,
            learning_rate,
            chisqd.max().item(),
            chisqd.mean().item(),
            chisqd.min().item(),
            elapsed,
            elapsed / 60,
            best,
            best_iteration,
            config.chisqd_solved,
            n_solved.shape[0],
        )
    else:
        message = (
            "GALLOP iter {:04d} | LO iter {:04d} | lr {:.3f} || "
            "max/mean/min chi^2 {:.1f} / {:.1f} / {:.1f} || "
            "Time {:.1f} (s) / {:.1f} (min) || Best {:.1f} in iter {:04d}"
        ).format(
            config.run + 1,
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


def _run_forward_optimisation(
    config: _MinimiseConfig,
    prepared: _PreparedRun,
) -> _ForwardOutput:
    """Run the forward optimisation loop and collect trajectories, losses and gradients."""
    optimizer = prepared.optimizer
    tensors = prepared.tensors
    progress = _build_progress(config)
    trajectories: list[Any] = []
    gradients: list[Any] = []
    losses: list[Any] = []
    start_time = time.time() if config.start_time is None else config.start_time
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
            config.learning_rate,
            config.learning_rate_schedule,
            config.n_iterations,
            config.n_cooldown,
            config.b_bounds_1_cycle,
        )

        geometry_inputs = _iteration_geometry_inputs(
            tensors,
            prepared.torsion_permutations,
            config.Z_prime,
        )
        expanded_internal = geometry_inputs.expanded_internal

        # Forward pass - this gets a tensor of shape (n_samples, 1) with a
        # chisqd value for each set of external/internal DoFs.
        chisqd, asymmetric_frac_coords = _evaluate_chisqd(
            geometry_inputs.tensors,
            prepared.profile_tensors,
            prepared.po_tensors,
            config,
            prefer_atom_major=prepared.prefer_atom_major,
        )

        if config.use_restraints:
            if prepared.restraint_inputs is None:
                raise RuntimeError("restraint inputs were not prepared")
            restraint_penalty: torch.Tensor | int = restraints.get_restraint_penalties(
                asymmetric_frac_coords,
                prepared.restraint_inputs,
                coords_sample_major=not prepared.prefer_atom_major,
                backend=config.restraint_backend,
                triton_block_s=config.triton_block_s,
            )
        else:
            restraint_penalty = 0

        loss_value = get_loss(
            chisqd, restraint_penalty, config.loss, config.restraint_weight_type
        )

        # Backward pass to calculate gradients
        torch.autograd.backward(loss_value)
        if config.save_loss:
            losses.append(loss_value.detach().cpu().numpy())
        min_chisqd = float(torch.min(chisqd).item())
        if step_index == 0:
            best_value = min_chisqd
            best_iteration = 1
        elif step_index % config.check_min == 0 and min_chisqd < best_value:
            best_value = min_chisqd
            best_iteration = step_index
        if config.verbose:
            _log_iteration(
                config,
                iteration,
                lr,
                chisqd,
                best_value,
                best_iteration,
                start_time,
            )
        elif config.use_progress_bar:
            if _should_report(iteration, config.print_every):
                progress.iterable.set_description(
                    "GALLOP iter {:04d} LO iter {:04d} min chisqd {:.1f}".format(
                        config.run + 1, iteration, min_chisqd
                    )
                )
        if tensors.external is None or tensors.internal is None:
            raise ValueError("optimisation requires external and internal coordinates")
        if config.save_trajectories:
            trajectories.append(
                [
                    tensors.external.detach().cpu().numpy(),
                    tensors.internal.detach().cpu().numpy(),
                    chisqd.detach().cpu().numpy(),
                    loss_value.detach().cpu().numpy(),
                ]
            )
        if config.save_grad:
            if tensors.external.grad is None or tensors.internal.grad is None:
                raise RuntimeError("gradients were not populated")
            gradients.append(
                [
                    tensors.external.grad.detach().cpu().numpy(),
                    tensors.internal.grad.detach().cpu().numpy(),
                ]
            )
        if iteration != config.n_iterations:
            optimizer.step()
        if config.progress_callback is not None:
            config.progress_callback(iteration, config.n_iterations, min_chisqd)
    if chisqd is None:
        raise ValueError("n_iterations must be at least 1")
    if tensors.external is None or tensors.internal is None:
        raise ValueError("optimisation requires external and internal coordinates")
    result = RunResult(
        external=tensors.external.detach().cpu().numpy(),
        internal=tensors.internal.detach().cpu().numpy(),
        chisqd=chisqd.detach().cpu().numpy(),
        iteration=config.run,
    )
    if config.torsion_shadowing:
        if expanded_internal is None:
            raise RuntimeError(
                "torsion shadowing did not produce expanded internal coordinates"
            )
        result.internal = expanded_internal.detach().cpu().numpy()
    return _ForwardOutput(
        result=result,
        trajectories=trajectories,
        gradients=gradients,
        losses=losses,
        start_time=start_time,
    )


def _best_particle_reference(
    Crystal: Any,
    result: RunResult,
    config: _MinimiseConfig,
    po_tensors: _POTensors | None,
) -> tuple[float, torch.Tensor]:
    """Recompute best-particle intensities and H-inclusive chi-squared on CPU."""
    best_mask = result.chisqd == result.chisqd.min()
    best_index = int(np.flatnonzero(best_mask)[0])
    ignore_H_setting = Crystal.ignore_H_atoms
    best_crystal = copy.copy(Crystal)
    best_crystal.ignore_H_atoms = False
    best_inputs = chisqd_inputs.build_chisqd_inputs(
        best_crystal,
        external=result.external[best_index].reshape(1, -1),
        internal=result.internal[best_index].reshape(1, -1),
        n_reflections=config.n_reflections,
        include_dw_factors=config.include_dw_factors,
        requires_grad=False,
        device=resolve_device("cpu"),
        verbose=False,
    )

    with torch.no_grad():
        best_asym = geometry.asymmetric_coords(
            best_inputs,
            backend="reference",
            triton_block_s=config.triton_block_s,
        )
        best_intensities = intensities.calculate_intensities(
            best_inputs,
            best_asym,
            backend="reference",
            allow_compile=config.allow_compile,
            compile_mode=config.compile_mode,
        )
        if po_tensors is not None:
            best_intensities = intensities.apply_MD_PO_correction(
                best_intensities,
                po_tensors.cos_p.cpu(),
                po_tensors.sin_p.cpu(),
                po_tensors.factor[best_index].cpu().reshape(1, 1),
            )

    if ignore_H_setting:
        chisqd_h = chisqd_core.calc_int_chisqd(
            best_intensities,
            inverse_covariance_matrix=best_inputs.inv_cov,
            observed_intensities=best_inputs.observed,
            chisqd_scale_sum_1_1=best_inputs.chisqd_scale_sum_1_1,
        )
        best_chisqd_with_h = float(chisqd_h.detach().cpu().numpy()[0])
    else:
        best_chisqd_with_h = float(result.chisqd.min())
    return best_chisqd_with_h, best_intensities


def _dash_profile_fields(
    Crystal: Any,
    result: RunResult,
    best_intensities: torch.Tensor,
) -> None:
    """Populate the DASH rescaled profile chi-squared fields for the best particle."""
    if Crystal.source is None or Crystal.source.lower() != "dash":
        return
    intensity_values = best_intensities.detach().cpu().numpy().reshape(-1)
    n_reflections = int(intensity_values.shape[0])
    calc_profile = (
        intensity_values.reshape(n_reflections, 1)
        * Crystal.baseline_peaks[:n_reflections]
    ).sum(axis=0)
    subset = Crystal.n_contributing_peaks != 0
    sum1 = calc_profile[subset].sum()
    sum2 = Crystal.profile[:, 1][subset].sum()
    rescale = sum2 / sum1
    profile_chisqd = (
        (Crystal.profile[:, 2] ** (-2))
        * (rescale * calc_profile - Crystal.profile[:, 1]) ** 2
    )[subset].sum() / (subset.sum() - 2)
    result.profile_chisqd = float(profile_chisqd)
    result.calculated_profile = rescale * calc_profile


def _postprocess_result(
    Crystal: Any,
    config: _MinimiseConfig,
    forward: _ForwardOutput,
    po_tensors: _POTensors | None,
) -> RunResult:
    """Attach reference H-inclusive/profile results, saved arrays, PO data and CIF."""
    result = forward.result
    best_chisqd_with_h, best_intensities = _best_particle_reference(
        Crystal, result, config, po_tensors
    )
    result.best_chisqd_with_h = best_chisqd_with_h
    _dash_profile_fields(Crystal, result, best_intensities)
    if config.save_trajectories:
        result.trajectories = forward.trajectories
    if config.save_loss:
        result.losses = np.array(forward.losses)
    if config.save_grad:
        result.gradients = forward.gradients
    if po_tensors is not None:
        result.md_factor = po_tensors.factor.detach().cpu().numpy() ** 2
        result.po_axis = config.PO_axis
    if config.save_CIF:
        write_best_result_cif(Crystal, result, forward.start_time, config.n_reflections)
    return result


def minimise(
    Crystal: Any,
    external: Any = None,
    internal: Any = None,
    n_samples: int = 10000,
    n_iterations: int | None = None,
    n_cooldown: int | None = None,
    device: Any = None,
    dtype: Any = torch.float32,
    n_reflections: int | None = None,
    learning_rate_schedule: str | None = None,
    b_bounds_1_cycle: Any = None,
    check_min: int = 1,
    optimizer: str | None = None,
    verbose: bool = False,
    print_every: int = 10,
    learning_rate: float | np.ndarray | Sequence[float] | None = None,
    betas: tuple[float, float] | None = None,
    eps: float = 1e-8,
    loss: str | Callable[..., torch.Tensor] | None = None,
    start_time: float | None = None,
    run: int = 1,
    torsion_shadowing: bool | None = None,
    Z_prime: int | None = None,
    mapping: bool = False,
    save_trajectories: bool = False,
    save_grad: bool = False,
    save_loss: bool = False,
    include_dw_factors: bool | None = None,
    chisqd_solved: float | None = None,
    use_progress_bar: bool = True,
    save_CIF: bool = True,
    progress_callback: Callable[[int, int, float], None] | None = None,
    use_restraints: bool | None = None,
    restraint_weight_type: str | None = None,
    include_PO: bool | None = None,
    PO_axis: tuple[int, int, int] | None = None,
    notebook: bool = False,
    profile: bool = False,
    step: int = 1,
    settings: Settings | None = None,
) -> RunResult:
    """
    Main minimiser function used by GALLOP. Take a set of input external and
    internal degrees of freedom (as numpy arrays) together with the observed
    intensities and inverse covariance matrix, and optimise the chi-squared
    factor of agreement between the calculated and observed intensities.

    This forms one part of the GALLOP algorithm, the other part is a particle
    swarm optimisation step which is used to generate the starting positions
    that are passed to this minimisation function.

    Args:
        Crystal (Crystal object):   Contains all of the information about
            the crystal structure including PXRD data, Z-matrices, unit cell etc
        external (Numpy array, optional):   The external degrees of freedom for
            n_samples. Defaults to None. If None, then these will be randomly
            generated.
        internal (Numpy array, optional):   The internal degrees of freedom for
            n_samples. Defaults to None. If None, then these will be randomly
            generated.
        n_samples (int, optional):  If the external/internal DoFs are None,
            how many samples to generate. Defaults to 10000.
        n_iterations (int, optional): Total number of iterations to run the
            local-optimisation algorithm. Defaults to 500.
        n_cooldown (int, optional): Used in the 1-cycle learning rate policy.
            The number of iterations at the end of a local optimisation run with
            a low learning rate. Defaults to 100.
        device (torch.device, optional):    Where to run the calculations. If
            None, then check to see if a GPU exists and use it by default.
        dtype (torch datatype, optional): What datatype to use. Defaults to
            torch.float32.
        n_reflections (int, optional): The number of reflections to use for the
            chisqd calculation. If None, use all available.
        learning_rate_schedule (str, optional): How to modify the learning rate
            during the optimisation process.
            One of: "1cycle", "sqrt", "constant", "array".
            "1cycle"    -   rapidly increase then decrease the learning rate,
                            before a "cooldown" period with a lower learning
                            rates. See this link for more details:
                            https://sgugger.github.io/the-1cycle-policy.html
            "sqrt"      -   decay the learning rate after each iteration
                            according to:
                                lr = learning_rate * 1/np.sqrt((iteration)+1.)
            "constant"  -   constant learning rate
            "array"     -   read the learning rate at each iteration from an
                            array
            Defaults to "1cycle".
        learning_rate (Float or array, optional):   Depends on
            learning_rate_schedule. If float, then this is the initial learning
            rate used with the decay schedule. If an array, then the learning
            rate will be read from the array at each iteration.
            Defaults to 0.05.
        b_bounds_1_cycle (dict, optional): Used in the 1cycle learning rate
            policy to set the upper and lower beta values. If set to None,
            then the following values will be used:
            {"upperb1":0.95, "lowb1":0.85, "upperb2":0.9, "lowb2":0.9}
        check_min (int, optional):  The number of iterations after which the
            best value of chisqd obtained so far is checked. Defaults to 1.
        optimizer (str or torch-compatible optimizer): Either a string or a
            torch-compatible optimizer. The only strings currently used are
            "Adam", "DiffGrad" and "Yogi".
        verbose (bool, optional): Print out information during the run.
            Defaults to False.
        print_every (int, optional):    If verbose is True, then how frequently
            to print out the information on the run progress. Also controls
            how often the best chisqd value is updated for the progress-bar.
        betas (list, optional): beta1 and beta2 values to use in Adam. Defaults
            to [0.9, 0.9] (if None set) which is equivalent to
            [beta1=0.9, beta2=0.9]
        eps (float, optional): Epsilon value to use in Adam or Adam derived
            optimizers. Defaults to 1e-8.
        loss (str or function, optional):   Pytorch requires a scalar to
            determine the gradients so the series of chisqd values obtained from
            the n_samples must be combined through some function before the
            gradient is determined. Different functions can be used to scale
            the gradients in different ways. This may be advantageous if there
            is a significant difference in the magnitude of the gradient when
            chisqd is large vs when it is small. If string, must be one of:
            sum, sse, xlogx
                sum     -   add all the chisqd values together. The gradient for
                            each independent run will be the derivative of chisqd
                            with respect to the degrees of freedom.
                sse     -   sum(chisqd^2) (sum of squared errors). The gradient
                            for each independent run will be the derivative of
                            chisqd (wrt DoF) multiplied by 2*chisqd.
                xlogx   -   sum(chisqd * log(chisqd)). The gradient for each
                            independent run will be the derivative of chisqd (wrt
                            DoF) multiplied by log(chisqd) + 1.
            If a callable, it must accept either ``(chisqd, weighted_penalty)``
            or ``(chisqd,)`` and return a scalar pytorch tensor. Callables
            accepting two positional arguments (or ``*args``) receive the
            weighted restraint penalty as the second argument; single-argument
            callables receive only the chisqd tensor.
            Defaults to "sum".
        start_time (time.time(), optional): The start time of a run or set of
            runs. Useful in full GALLOP runs, but if set to None then the start
            time will automatically be determined.
        run (int, optional): If a set of runs are being performed, then the run
            number can be passed for printing. Defaults to 1.
        torsion_shadowing (bool, optional) : Pin the torsion angles for Z'>1
            structures so that all fragments have the same torsion angles. This
            can result in faster solutions, and once a "good" result is found,
            this can be set to False to allow each fragment to refine freely.
            Defaults to False
        Z_prime (int, optional): If using torsion_shadowing, this is the Z' for
            the current unit cell. Defaults to 1.
        mapping (bool, optional): If using torsion shadowing, this will toggle
            permuting the mapped torsions by factors of + and -1 for all of the
            different fragments. This is automatically used for structures in
            non-centrosymmetric space groups.
        save_trajectories (bool, optional): Store the DoF, chisqd and loss value
            after every iteration. This will be slow, as it requires transfer
            from the GPU to CPU. Defaults to False.
        save_grad (bool, optional): Store the gradients of the internal and
            external DoF with respect to the chisqd / loss values after every
            iteration. This will be slow, as it requires transfer from the GPU
            to CPU. Defaults to False.
        save_loss (bool, optional) : Save the value of the loss at each
            iteration. Used by find_learning_rate. Defaults to False.
        include_dw_factors (bool, optional): Include Debye-Waller factors in
            the intensity calculations. Defaults to True.
        chisqd_solved (float, optional):  The value below which a structure is
            considered solved (if known). Used for some printed information.
            If None, then this is ignored. Defaults to None.
        use_progress_bar (bool, optional): Use a progress bar to provide visual
            feedback on run progress. Defaults to True.
        save_CIF (bool, optional): Save a CIF of the best structure found
            after optimising. Defaults to True.
        progress_callback (callable, optional): Optional callback receiving
            (iteration, total_iterations, min_chisqd) for UI progress.
        use_restraints (bool, optional): Use restraints as an additional penalty
            term in the loss function. When None, auto-detects whether restraints
            were added to the Crystal via Crystal.add_restraint(). Defaults to
            None (auto-detect).
        restraint_weight_type (str, optional): One of chisqd, min_chisqd, constant.
            If constant, then instead of weighting the restraints relative to the
            chisqd value (or minimum of all chisqd values), the supplied weights
            are used as constant weighting factors. Defaults to the Settings value
            (chisqd).
        include_PO (bool, optional): Include a preferred orientation correction
            to the intensities during optimization. Defaults to False.
        PO_axis (tuple, optional): The axis along which to apply the
            March-Dollase PO correction. Defaults to (0, 0, 1).
        notebook (bool, optional): If the code is running in a Jupyter notebook,
            use the tqdm notebook progress bars instead. Defaults to False.
        profile (bool, optional): If set to True, the profile chisquared will be
            used instead of intensity chisquared. Defaults to False.
        step (int, optional): If using profile chisquared, step is the step size
            of points to include in the calculation. 1 uses the full profile, 2
            would use every other point, 3 every third point etc. Defaults to 1.

    Returns:
        RunResult containing the optimised external and internal degrees of
        freedom and their associated chi-squared values, plus optional
        trajectory, loss, gradient, PO and profile fields.
    """
    config = _resolve_config(
        Crystal,
        n_iterations=n_iterations,
        n_cooldown=n_cooldown,
        device=device,
        dtype=dtype,
        n_reflections=n_reflections,
        learning_rate_schedule=learning_rate_schedule,
        b_bounds_1_cycle=b_bounds_1_cycle,
        check_min=check_min,
        optimizer=optimizer,
        verbose=verbose,
        print_every=print_every,
        learning_rate=learning_rate,
        betas=betas,
        eps=eps,
        loss=loss,
        start_time=start_time,
        run=run,
        torsion_shadowing=torsion_shadowing,
        Z_prime=Z_prime,
        save_trajectories=save_trajectories,
        save_grad=save_grad,
        save_loss=save_loss,
        include_dw_factors=include_dw_factors,
        chisqd_solved=chisqd_solved,
        use_progress_bar=use_progress_bar,
        save_CIF=save_CIF,
        progress_callback=progress_callback,
        use_restraints=use_restraints,
        restraint_weight_type=restraint_weight_type,
        include_PO=include_PO,
        PO_axis=PO_axis,
        notebook=notebook,
        profile=profile,
        step=step,
        settings=settings,
    )
    prepared = _prepare_run(
        Crystal,
        config,
        external=external,
        internal=internal,
        n_samples=n_samples,
        mapping=mapping,
    )
    forward = _run_forward_optimisation(config, prepared)
    return _postprocess_result(Crystal, config, forward, prepared.po_tensors)

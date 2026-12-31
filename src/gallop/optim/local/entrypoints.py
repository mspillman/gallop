"""Public local-minimisation facade, loss composition and learning-rate search.

``minimise`` resolves configuration, prepares tensors and optimiser state, runs
the forward optimisation loop, then computes best-particle reference outputs and
optional result artefacts. The configuration, preparation, forward-loop and
post-processing stages live in focused sibling modules; this module keeps the
public entry points and the learning-rate search.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

from gallop.optim.dw_annealing import dw_boost_from_sigma
from gallop.optim.local.config import (
    MinimiseOverrides,
    resolve_config,
)
from gallop.optim.local.loop import run_forward_optimisation
from gallop.optim.local.losses import get_loss as get_loss
from gallop.optim.local.postprocess import postprocess_result
from gallop.optim.local.preparation import prepare_run
from gallop.optim.settings import Settings
from gallop.result import RunResult

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal

logger = logging.getLogger(__name__)

__all__ = ["find_learning_rate", "get_loss", "minimise"]


DEFAULT_LR_SEARCH_MIN_LOG10 = -4.0
DEFAULT_LR_SEARCH_MAX = 0.15


class LearningRateSweep(NamedTuple):
    """Outcome of a learning-rate sweep."""

    trial_values: np.ndarray
    losses: np.ndarray
    multiplication_factor: float
    learning_rate: float


def find_learning_rate(
    crystal: Crystal,
    external: Any = None,
    internal: Any = None,
    min_lr: float = DEFAULT_LR_SEARCH_MIN_LOG10,
    max_lr: float = float(np.log10(DEFAULT_LR_SEARCH_MAX)),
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
    dw_annealing_boost: float | None = None,
    intensity_block_sizes: tuple[int, int, int, int] | None = None,
    intensity_fast_trig: bool | None = None,
) -> LearningRateSweep:
    """Sweep a log-spaced range of learning rates and return the best trial.

    Runs the local minimiser once per trial rate and chooses the rate at the
    lowest loss, optionally applying a multiplicative adjustment (and a further
    reduction for constant schedules).

    Args:
        crystal: GALLOP structure to optimise.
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
        dw_annealing_boost: Optional global additive Debye-Waller boost in Å²
            applied during the trial minimisations; the search uses losses only
            and mirrors this objective boost for the disposable trial FOM.
        intensity_block_sizes: Optional resolved intensity Triton block tuple
            forwarded to each trial minimisation.
        intensity_fast_trig: Optional resolved fast-trig flag forwarded to each
            trial minimisation.

    Returns:
        Named record with trial rates, losses, multiplication factor and
        adjusted best learning rate.

    Raises:
        ValueError: If ``settings`` is not supplied.
    """
    if settings is None:
        raise ValueError("settings are required for find_learning_rate")
    if dw_annealing_boost is not None:
        objective_boost = float(dw_annealing_boost)
    elif settings.dw_annealing_enabled and settings.include_dw_factors:
        objective_boost = dw_boost_from_sigma(float(settings.dw_annealing_start_sigma))
    else:
        objective_boost = 0.0
    trial_values = np.logspace(min_lr, max_lr, n_trials)
    result = minimise(
        crystal,
        external=external,
        internal=internal,
        n_iterations=len(trial_values),
        learning_rate=trial_values,
        learning_rate_schedule="array",
        run=-1,
        save_cif=False,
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
        dw_annealing_boost=dw_annealing_boost,
        dw_annealing_final_boost=objective_boost,
        intensity_block_sizes=intensity_block_sizes,
        intensity_fast_trig=intensity_fast_trig,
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
    return LearningRateSweep(
        trial_values=np.asarray(trial_values),
        losses=np.asarray(losses),
        multiplication_factor=float(factor),
        learning_rate=float(best_lr),
    )


def minimise(
    crystal: Crystal,
    external: Any = None,
    internal: Any = None,
    n_samples: int = 10000,
    n_iterations: int | None = None,
    n_cooldown: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = torch.float32,
    n_reflections: int | None = None,
    learning_rate_schedule: str | None = None,
    b_bounds_1_cycle: dict[str, float] | None = None,
    check_min: int = 1,
    optimizer: Any = None,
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
    dw_annealing_boost: float | None = None,
    dw_annealing_final_boost: float | None = None,
    chisqd_solved: float | None = None,
    use_progress_bar: bool = True,
    save_cif: bool = True,
    progress_callback: Callable[[int, int, float], None] | None = None,
    use_restraints: bool | None = None,
    restraint_weight_type: str | None = None,
    include_PO: bool | None = None,
    po_axis: tuple[int, int, int] | None = None,
    notebook: bool = False,
    profile: bool = False,
    step: int = 1,
    settings: Settings | None = None,
    intensity_block_sizes: tuple[int, int, int, int] | None = None,
    intensity_fast_trig: bool | None = None,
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
        crystal (crystal object):   Contains all of the information about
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
            local-optimisation algorithm. Defaults to the configured settings
            value.
        n_cooldown (int, optional): Used in the 1-cycle learning rate policy.
            The number of iterations at the end of a local optimisation run with
            a low learning rate. Defaults to the configured settings value.
        device (torch.device, optional):    Where to run the calculations. If
            None, then the configured settings device is resolved.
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
            Defaults to the configured settings value.
        learning_rate (Float or array, optional):   Depends on
            learning_rate_schedule. If float, then this is the initial learning
            rate used with the decay schedule. If an array, then the learning
            rate will be read from the array at each iteration.
            Defaults to the configured settings value.
        b_bounds_1_cycle (dict, optional): Used in the 1cycle learning rate
            policy to set the upper and lower beta values. If set to None,
            then the shared defaults in
            :data:`gallop.optim.schedules.DEFAULT_ONE_CYCLE_BOUNDS` are used.
        check_min (int, optional):  The number of iterations after which the
            best value of chisqd obtained so far is checked. Defaults to 1.
        optimizer (str or torch-compatible optimizer): Either a string or a
            torch-compatible optimizer. The only strings currently used are
            "Adam", "DiffGrad" and "Yogi". Defaults to the configured settings
            value.
        verbose (bool, optional): Log information during the run.
            Defaults to False.
        print_every (int, optional):    If verbose is True, then how frequently
            to log the information on the run progress. Also controls
            how often the best chisqd value is updated for the progress-bar.
        betas (tuple[float, float] | list[float], optional): beta1 and beta2
            values to use in Adam. Defaults to (0.9, 0.9) when None, which is
            equivalent to beta1=0.9 and beta2=0.9.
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
            Defaults to the configured settings value (``sum``).
        start_time (time.time(), optional): The start time of a run or set of
            runs. Useful in full GALLOP runs, but if set to None then the start
            time will automatically be determined.
        run (int, optional): If a set of runs are being performed, then the run
            number can be passed for printing. Defaults to 1.
        torsion_shadowing (bool, optional) : Pin the torsion angles for Z'>1
            structures so that all fragments have the same torsion angles. This
            can result in faster solutions, and once a "good" result is found,
            this can be set to False to allow each fragment to refine freely.
            Defaults to the configured settings value.
        Z_prime (int, optional): If using torsion_shadowing, this is the Z' for
            the current unit cell. Defaults to the configured settings value.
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
            the intensity calculations. Defaults to the configured settings
            value.
        dw_annealing_boost (float, optional): Global additive Debye-Waller
            boost in Å² applied to the scattering prefix during local
            optimisation. When None, the settings enable flag selects the start
            boost (or zero when disabled); ignored when ``include_dw_factors``
            is false.
        dw_annealing_final_boost (float, optional): Final global additive
            Debye-Waller boost in Å² used to evaluate the returned chi-squared
            FOM, best-particle reference and profile outputs on a common
            baseline. When None, the settings enable flag selects the end boost
            (or zero when disabled); ignored when ``include_dw_factors`` is
            false.
        chisqd_solved (float, optional):  The value below which a structure is
            considered solved (if known). Used for some printed information.
            If None, then this is ignored. Defaults to None.
        use_progress_bar (bool, optional): Use a progress bar to provide visual
            feedback on run progress. Defaults to True.
        save_cif (bool, optional): Save a CIF of the best structure found
            after optimising. Defaults to True.
        progress_callback (callable, optional): Optional callback receiving
            (iteration, total_iterations, min_chisqd) for UI progress.
        use_restraints (bool, optional): Use restraints as an additional penalty
            term in the loss function. When None, auto-detects whether restraints
            were added to the crystal via crystal.add_restraint(). Defaults to
            None (auto-detect).
        restraint_weight_type (str, optional): One of chisqd, min_chisqd, constant.
            If constant, then instead of weighting the restraints relative to the
            chisqd value (or minimum of all chisqd values), the supplied weights
            are used as constant weighting factors. Defaults to the configured
            settings value (chisqd).
        include_PO (bool, optional): Include a preferred orientation correction
            to the intensities during optimization. Defaults to the configured
            settings value.
        po_axis (tuple, optional): The axis along which to apply the
            March-Dollase PO correction. Defaults to the configured settings
            value.
        notebook (bool, optional): If the code is running in a Jupyter notebook,
            use the tqdm notebook progress bars instead. Defaults to False.
        profile (bool, optional): If set to True, the profile chisquared will be
            used instead of intensity chisquared. Defaults to False.
        step (int, optional): If using profile chisquared, step is the step size
            of points to include in the calculation. 1 uses the full profile, 2
            would use every other point, 3 every third point etc. Defaults to 1.
        settings (Settings, optional): Frozen runtime settings supplying
            defaults for all settings-backed options. Defaults to
            ``Settings()``.
        intensity_block_sizes (tuple[int, int, int, int], optional): Resolved
            intensity Triton block tuple forwarded to the fused intensity
            dispatcher. ``None`` keeps process defaults.
        intensity_fast_trig (bool, optional): Resolved fast-trig selector for
            the fused intensity dispatcher. ``None`` keeps process defaults.

    Returns:
        RunResult containing the optimised external and internal degrees of
        freedom and their associated chi-squared values, plus optional
        trajectory, loss, gradient, PO and profile fields.
    """
    overrides = MinimiseOverrides(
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
        mapping=mapping,
        save_trajectories=save_trajectories,
        save_grad=save_grad,
        save_loss=save_loss,
        include_dw_factors=include_dw_factors,
        dw_annealing_boost=dw_annealing_boost,
        dw_annealing_final_boost=dw_annealing_final_boost,
        chisqd_solved=chisqd_solved,
        use_progress_bar=use_progress_bar,
        save_cif=save_cif,
        progress_callback=progress_callback,
        use_restraints=use_restraints,
        restraint_weight_type=restraint_weight_type,
        include_PO=include_PO,
        po_axis=po_axis,
        notebook=notebook,
        profile=profile,
        step=step,
        intensity_block_sizes=intensity_block_sizes,
        intensity_fast_trig=intensity_fast_trig,
    )
    run_settings = settings if settings is not None else Settings()
    config = resolve_config(crystal, run_settings, overrides)
    prepared = prepare_run(
        crystal,
        config,
        external=external,
        internal=internal,
        n_samples=n_samples,
    )
    forward = run_forward_optimisation(config, prepared)
    return postprocess_result(crystal, config, forward, prepared)

# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""
Provides functions for local optimisation
"""

from collections.abc import Callable
from typing import Any
import logging
import time
import torch
import numpy as np
import torch_optimizer as t_optim

from gallop.core import chisqd as chisqd_core
from gallop.core import chisqd_inputs
from gallop.report.cif import save_CIF_of_best_result
from gallop.api.results import RunResult
from gallop.core import intensities
from gallop.core import geometry
from gallop.core import restraints
from gallop.optim.settings import Settings

logger = logging.getLogger(__name__)


def adjust_lr_1_over_sqrt(
    optimizer: Any, iteration: int, learning_rate: float
) -> float:
    """
    Decay the learning_rate used in the local optimizer by 1/sqrt(iteration+1)
    Called by the minimise function

    Args:
        optimizer (pytorch optimizer): A pytorch compatible optimizer
        iteration (int): The current iteration
        learning_rate (float): The initial learning rate used

    Returns:
        float: the new learning rate
    """
    lr = learning_rate * 1 / np.sqrt((iteration) + 1.0)
    # lr = learning_rate * 1/np.sqrt((iteration/2.)+1.)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


def adjust_lr_1_cycle(
    optimizer: Any,
    iteration: int,
    low: float,
    high: float,
    final: int,
    num_iterations: int,
    upperb1: float = 0.95,
    lowb1: float = 0.85,
    upperb2: float = 0.9,
    lowb2: float = 0.9,
) -> float:
    """
    See here: https://sgugger.github.io/the-1cycle-policy.html

    Args:
        optimizer (pytorch optimizer): the optimizer object
        iteration (int): Current optimiser iteration index.
        low (float): initial learning rate
        high (float): maximum learning rate
        final (float): the cooldown iterations at the end of the run
        num_iterations (int): the number of iterations that will be performed
        upperb1 (float, optional): maximum beta1 / momentum. Defaults to 0.95.
        lowb1 (float, optional): minimum beta1 / momentum. Defaults to 0.85.
        upperb2 (float, optional): maximum beta2. Defaults to 0.9.
        lowb2 (float, optional): minimum beta2. Defaults to 0.9.

    Returns:
        float: the learning rate
    """
    increment = (high - low) / (final // 2)
    b1_increment = (upperb1 - lowb1) / (final // 2)
    b2_increment = (upperb2 - lowb2) / (final // 2)
    final_increment = low / (num_iterations - final)
    lr, b1, b2 = 0, 0, 0
    if iteration < final // 2:
        lr = increment * (iteration) + low
        b1 = upperb1 - b1_increment * iteration
        b2 = lowb2 + b2_increment * iteration
    elif iteration <= final:
        lr = ((increment * (final // 2)) + low) - (
            increment * ((iteration) - (final // 2))
        )
        b1 = lowb1 + b1_increment * (iteration - (final // 2))
        b2 = upperb2 - b2_increment * (iteration - (final // 2))
    else:
        lr = low - (final_increment * (iteration - final))
        b1 = upperb1
        b2 = lowb2
    for i, param_group in enumerate(optimizer.param_groups):
        if i == 0:
            param_group["lr"] = lr
        else:
            # Slower updates for second parameter group, i.e. PO factor
            param_group["lr"] = lr / 10
        if "betas" in param_group.keys():
            if len(param_group["betas"]) <= 2:
                param_group["betas"] = [b1, b2]
            else:
                param_group["betas"][0] = b1
                param_group["betas"][0] = b2
        param_group["momentum"] = b1
    return lr


def get_loss(
    chisqd: torch.Tensor,
    restraint_penalty: torch.Tensor,
    loss: str | Callable[..., torch.Tensor] | None,
    restraint_weight_type: str,
) -> torch.Tensor:
    """Calculate the loss function - what is actually optimised by pytorch

    Args:
        chisqd (Tensor): The chisqd for the current crystal structures
        restraint_penalty (Tensor): The penalty for restraints (if used) or 0
        loss (str, callable or None): How to combine the chisqd_values and restraints
            into a single scalar; None defaults to the sum loss.
        restraint_weight_type (str): How to weight the restraint penalties

    Returns:
        Tensor: Scalar loss combining chi-squared and any restraint penalty.
    """
    # PyTorch expects a single value for backwards pass.
    # Need a function to convert all of the chisqd values into a scalar
    if "chisqd" in restraint_weight_type.lower():
        if "min" in restraint_weight_type.lower():
            with torch.no_grad():
                chisqd_no_grad = chisqd.min()
        else:
            with torch.no_grad():
                chisqd_no_grad = chisqd.clone().detach()
    if isinstance(loss, str):
        if loss.lower() == "sse":
            if restraint_weight_type == "constant":
                L = ((chisqd + restraint_penalty) ** 2).sum()
            else:
                L = ((chisqd + chisqd_no_grad * restraint_penalty) ** 2).sum()
        elif loss.lower() == "sum":
            if restraint_weight_type == "constant":
                L = (chisqd + restraint_penalty).sum()
            else:
                L = (chisqd + chisqd_no_grad * restraint_penalty).sum()
        elif loss.lower() == "xlogx":
            if restraint_weight_type == "constant":
                L = ((torch.log(chisqd) * chisqd) + restraint_penalty).sum()
            else:
                L = (
                    (torch.log(chisqd) * chisqd) + chisqd_no_grad * restraint_penalty
                ).sum()

    else:
        if loss is None:
            # Default to the sum operation if loss is None
            if restraint_weight_type == "constant":
                L = (chisqd + restraint_penalty).sum()
            else:
                L = (chisqd + chisqd_no_grad * restraint_penalty).sum()
        else:
            try:
                L = loss(chisqd, restraint_penalty)
            except TypeError:
                try:
                    L = loss(chisqd)
                except RuntimeError:
                    logger.error("Unknown / incompatible loss function %s", loss)
    return L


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
    streamlit: bool = False,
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
        streamlit: Use Streamlit progress widgets.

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
        streamlit=streamlit,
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


def update_learning_rate(
    i: int,
    optimizer: Any,
    learning_rate: float | np.ndarray,
    learning_rate_schedule: str,
    n_iterations: int,
    n_cooldown: int,
    b_bounds_1_cycle: Any,
) -> float:
    """Apply the selected learning-rate schedule for iteration i and return the current rate."""
    if learning_rate_schedule.lower() == "1cycle":
        lr = adjust_lr_1_cycle(
            optimizer,
            i,
            learning_rate / 10,
            learning_rate,
            n_iterations - n_cooldown,
            n_iterations,
            **b_bounds_1_cycle,
        )
    elif learning_rate_schedule.lower() == "sqrt":
        lr = adjust_lr_1_over_sqrt(optimizer, i, learning_rate)
    elif learning_rate_schedule.lower() == "constant":
        lr = learning_rate
    elif learning_rate_schedule.lower() == "array":
        try:
            lr = learning_rate[i]
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
        except IndexError:
            logger.error("Error in learning rate array")
            if len(learning_rate) < i:
                logger.warning("Insufficient entries in list, using last value")
                lr = learning_rate[-1]
            else:
                raise ValueError("Learning-rate array has insufficient entries")
    else:
        if i == 0:
            logger.warning("Learning rate scheduler unknown, using 1cycle")
            learning_rate_schedule = "1cycle"
            lr = adjust_lr_1_cycle(
                optimizer,
                i,
                learning_rate / 10,
                learning_rate,
                n_iterations - n_cooldown,
                n_iterations,
            )
        else:
            logger.error("An error has occurred with lr scheduling")
    return lr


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
    learning_rate: float | np.ndarray | None = None,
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
    streamlit: bool = False,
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
            rate used with the decay schedule. If an array, then the learing
            rate will be read from the array at each iteration.
            Defaults to 3e-2.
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
            gradient is determined. Different functions can be used to scaled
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
            If a function, this function must must take as input a pytorch
            tensor and return a scalar.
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
        streamlit (bool, optional): If using the streamlit webapp interface,
            this is set to True to enable a progress bar etc. Defaults to False
        use_restraints (bool, optional): Use distance-based restraints as an
            additional penalty term in the loss function. Must be added to the
            Crystal object via Crystal.add_restraint() before use. Defaults
            to False.
        restraint_weight_type (str, optional): One of chisqd, min_chisqd, constant.
            If constant, then then instead of weighting the restraints relative
            to the chisqd value (or minimum of all chisqd values), the weights
            supplied are used as constant weighting factors. Defaults to min_chisqd.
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
    run_settings = settings if settings is not None else Settings()
    if n_iterations is None:
        n_iterations = run_settings.n_LO_iters
    if n_cooldown is None:
        n_cooldown = run_settings.n_cooldown
    if learning_rate_schedule is None:
        learning_rate_schedule = run_settings.learning_rate_schedule
    if optimizer is None:
        optimizer = run_settings.optim
    if loss is None:
        loss = run_settings.loss
    if learning_rate is None:
        learning_rate = run_settings.lr
    if torsion_shadowing is None:
        torsion_shadowing = run_settings.torsion_shadowing
    if Z_prime is None:
        Z_prime = run_settings.Z_prime
    if include_dw_factors is None:
        include_dw_factors = run_settings.include_dw_factors
    if restraint_weight_type is None:
        restraint_weight_type = run_settings.restraint_weight_type
    if include_PO is None:
        include_PO = run_settings.include_PO
    if PO_axis is None:
        PO_axis = run_settings.PO_axis
    if use_restraints is None:
        use_restraints = bool(
            Crystal.distance_restraints
            or Crystal.angle_restraints
            or Crystal.torsion_restraints
        )
    geometry_backend = (
        run_settings.geometry_backend
        if run_settings.geometry_backend is not None
        else run_settings.backend
    )
    intensity_backend = (
        run_settings.intensities_backend
        if run_settings.intensities_backend is not None
        else run_settings.backend
    )
    compile_kwargs = {
        "allow_compile": run_settings.allow_compile,
        "compile_mode": run_settings.compile_mode,
    }
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dtype is None:
        dtype = torch.float32
    if b_bounds_1_cycle is None:
        b_bounds_1_cycle = {
            "upperb1": 0.95,
            "lowb1": 0.85,
            "upperb2": 0.9,
            "lowb2": 0.9,
        }
    if betas is None:
        betas = [0.9, 0.9]
    if streamlit:
        import streamlit as st
    trajectories = []
    gradients = []
    losses = []

    if torsion_shadowing:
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
        if internal is not None:
            t_permutations = np.ones((internal.shape[0], Z_prime))
        else:
            raise RuntimeError(
                "You must supply the internal coordinates if using torsion shadowing"
            )
        if not Crystal.centrosymmetric or mapping:
            for i in range(Z_prime - 1):
                for j in range(2**i):
                    t_permutations[j + (2**i) :: 2 ** (i + 1), -i - 1] *= -1
        t_permutations = torch.from_numpy(t_permutations).type(dtype).to(device)
        internal = internal[:, : int(internal.shape[1] / Z_prime)]

    if use_restraints:
        restraint_tensors = chisqd_inputs.get_restraint_tensors(Crystal, dtype, device)

    if profile:
        profile_tensors = chisqd_inputs.get_profile_tensors(
            Crystal, step, dtype, device
        )
    # Load the tensors and other parameters needed
    tensors = chisqd_inputs.get_all_required_tensors(
        Crystal,
        external=external,
        internal=internal,
        n_samples=n_samples,
        device=device,
        dtype=dtype,
        n_reflections=n_reflections,
        verbose=verbose,
        include_dw_factors=include_dw_factors,
    )
    if include_PO:
        cosP, sinP, factor = chisqd_inputs.get_PO_tensors(
            Crystal,
            PO_axis,
            n_reflections,
            tensors["zm"]["external"].shape[0],
            device,
            dtype,
        )
    # Initialize the optimizer
    if isinstance(optimizer, str):
        if learning_rate_schedule.lower() == "array":
            init_lr = learning_rate[0]
        else:
            init_lr = learning_rate
        if optimizer.lower() == "adam":
            optimizer = torch.optim.Adam(
                [tensors["zm"]["external"], tensors["zm"]["internal"]],
                lr=init_lr,
                betas=betas,
                eps=eps,
            )
        elif optimizer.lower() == "yogi":
            optimizer = t_optim.Yogi(
                [tensors["zm"]["external"], tensors["zm"]["internal"]],
                lr=init_lr,
                betas=betas,
                eps=eps,
            )
        elif optimizer.lower() == "diffgrad":
            optimizer = t_optim.DiffGrad(
                [tensors["zm"]["external"], tensors["zm"]["internal"]],
                lr=init_lr,
                betas=betas,
                eps=eps,
            )
        else:
            raise ValueError(
                'Only supported optimizers are "Adam", "DiffGrad" or "Yogi".'
            )
    else:
        # Ensure that the optimizer is a torch compatible optimizer that
        # accepts learning rate changes
        if not hasattr(optimizer, "param_groups"):
            raise ValueError("Optimizer not compatible")
        else:
            optimizer.param_groups[0]["params"] = [
                tensors["zm"]["external"],
                tensors["zm"]["internal"],
            ]
            for param_group in optimizer.param_groups:
                if learning_rate_schedule.lower() == "array":
                    param_group["lr"] = learning_rate[0]
                else:
                    param_group["lr"] = learning_rate

    if include_PO:
        optimizer.add_param_group({"params": [factor]})

    if start_time is None:
        t1 = time.time()
    else:
        t1 = start_time

    # Add the progress bar, if using
    if use_progress_bar and not streamlit:
        if notebook:
            from tqdm.notebook import trange
        else:
            from tqdm import trange
        iters = trange(n_iterations)
    else:
        iters = range(n_iterations)
        if streamlit:
            col1, col2, col3 = st.columns([10, 1, 1])
            with col1:
                prog_bar = st.progress(0.0)
            with col2:
                st.write(r"$\chi^{2}_{min}$")
            with col3:
                chisqd_result = st.empty()

    # Now perform the optimisation iterations
    for i in iters:
        # Zero out gradient, else they will accumulate between iterations
        optimizer.zero_grad()

        lr = update_learning_rate(
            i,
            optimizer,
            learning_rate,
            learning_rate_schedule,
            n_iterations,
            n_cooldown,
            b_bounds_1_cycle,
        )

        # Forward pass - this gets a tensor of shape (n_samples, 1) with a
        # chisqd value for each set of external/internal DoFs.
        if use_restraints or include_PO or torsion_shadowing:
            if torsion_shadowing:
                internal = tensors["zm"]["internal"]
                all_tors = torch.einsum("ij,ik->ikj", internal, t_permutations).reshape(
                    internal.shape[0], internal.shape[1] * Z_prime
                )
                zm_tensors = {}
                zm_tensors.update(tensors["zm"])
                zm_tensors["internal"] = all_tors
                asymmetric_frac_coords = geometry.asymmetric_coords(
                    **zm_tensors,
                    backend=geometry_backend,
                    triton_block_s=run_settings.triton_block_s,
                )
            else:
                asymmetric_frac_coords = geometry.asymmetric_coords(
                    **tensors["zm"],
                    backend=geometry_backend,
                    triton_block_s=run_settings.triton_block_s,
                )

            calculated_intensities = intensities.calculate_intensities(
                asymmetric_frac_coords,
                backend=intensity_backend,
                **compile_kwargs,
                **tensors["int_tensors"],
            )
            chisqd_intensities = calculated_intensities
            if include_PO:
                chisqd_intensities = intensities.apply_MD_PO_correction(
                    calculated_intensities, cosP, sinP, factor
                )
            if profile:
                chisqd = chisqd_core.calc_prof_chisqd(
                    chisqd_intensities, **profile_tensors
                )
            else:
                chisqd = chisqd_core.calc_int_chisqd(
                    chisqd_intensities, **tensors["chisqd_tensors"]
                )
        else:
            if profile:
                chisqd = chisqd_core.get_chisqd(
                    **tensors,
                    profile=profile_tensors,
                    backend=run_settings.backend,
                    geometry_backend=geometry_backend,
                    intensities_backend=intensity_backend,
                    allow_compile=run_settings.allow_compile,
                    compile_mode=run_settings.compile_mode,
                    triton_block_s=run_settings.triton_block_s,
                )
            else:
                chisqd = chisqd_core.get_chisqd(
                    **tensors,
                    backend=run_settings.backend,
                    geometry_backend=geometry_backend,
                    intensities_backend=intensity_backend,
                    allow_compile=run_settings.allow_compile,
                    compile_mode=run_settings.compile_mode,
                    triton_block_s=run_settings.triton_block_s,
                )

        if use_restraints:
            restraint_penalty = restraints.get_restraint_penalties(
                asymmetric_frac_coords, **restraint_tensors
            )
        else:
            restraint_penalty = 0

        L = get_loss(chisqd, restraint_penalty, loss, restraint_weight_type)

        # Backward pass to calculate gradients
        L.backward()
        if save_loss:
            losses.append(L.detach().cpu().numpy())
        if i == 0:
            best = torch.min(chisqd).item()
            best_iteration = 1
        else:
            if i % check_min == 0:
                if torch.min(chisqd).item() < best:
                    best = torch.min(chisqd).item()
                    best_iteration = i
        i += 1
        if verbose:
            if i % print_every == 0 or i == 1:
                detached_chisqd = chisqd.detach().cpu().numpy()
                if chisqd_solved is not None:
                    n_solved = detached_chisqd[detached_chisqd < chisqd_solved]
                    printstring = (
                        "GALLOP iter {:04d} | LO iter {:04d} | lr {:.3f} ||",
                        "max/mean/min chi^2 {:.1f} / {:.1f} / {:.1f} ||",
                        "Time {:.1f} (s) / {:.1f} (min) || Best {:.1f}",
                        "in iter {:04d} || n<{:.1f}: {:05d}",
                    )
                    logger.info(
                        "%s",
                        "".join(printstring).format(
                            run + 1,
                            i,
                            lr,
                            chisqd.max().item(),
                            chisqd.mean().item(),
                            chisqd.min().item(),
                            time.time() - t1,
                            (time.time() - t1) / 60,
                            best,
                            best_iteration,
                            chisqd_solved,
                            n_solved.shape[0],
                        ),
                    )
                else:
                    printstring = (
                        "GALLOP iter {:04d} | LO iter {:04d} | lr {:.3f} ||",
                        "max/mean/min chi^2 {:.1f} / {:.1f} / {:.1f} ||",
                        "Time {:.1f} (s) / {:.1f} (min) || Best {:.1f}in iter {:04d}",
                    )
                    logger.info(
                        "%s",
                        "".join(printstring).format(
                            run + 1,
                            i,
                            lr,
                            chisqd.max().item(),
                            chisqd.mean().item(),
                            chisqd.min().item(),
                            time.time() - t1,
                            (time.time() - t1) / 60,
                            best,
                            best_iteration,
                        ),
                    )
        elif use_progress_bar and not streamlit:
            if i % print_every == 0 or i == 1:
                iters.set_description(
                    "GALLOP iter {:04d} LO iter {:04d} min chisqd {:.1f}".format(
                        run + 1, i, chisqd.min().item()
                    )
                )
        if save_trajectories:
            trajectories.append(
                [
                    tensors["zm"]["external"].detach().cpu().numpy(),
                    tensors["zm"]["internal"].detach().cpu().numpy(),
                    chisqd.detach().cpu().numpy(),
                    L.detach().cpu().numpy(),
                ]
            )
        if save_grad:
            gradients.append(
                [
                    tensors["zm"]["external"].grad.detach().cpu().numpy(),
                    tensors["zm"]["internal"].grad.detach().cpu().numpy(),
                ]
            )
        if i != n_iterations:
            optimizer.step()
        if streamlit:
            # prog_bar.progress(i/n_iterations)
            # with col1:
            prog_bar.progress(i / n_iterations)
            # with col2:
            if i % print_every == 0 or i == 1:
                with chisqd_result:
                    st.write(str(chisqd.min().item())[:6])
    result = RunResult(
        external=tensors["zm"]["external"].detach().cpu().numpy(),
        internal=tensors["zm"]["internal"].detach().cpu().numpy(),
        chisqd=chisqd.detach().cpu().numpy(),
        iteration=run,
    )

    if torsion_shadowing:
        result.internal = all_tors.detach().cpu().numpy()

    # Calculate H-inclusive intensity chi-squared and optional profile chi-squared.
    ignore_H_setting = Crystal.ignore_H_atoms
    Crystal.ignore_H_atoms = False
    best = result.chisqd == result.chisqd.min()
    if best.sum() > 1:
        best_tensors = chisqd_inputs.get_all_required_tensors(
            Crystal,
            external=result.external[best][0].reshape(1, -1),
            internal=result.internal[best][0].reshape(1, -1),
            requires_grad=False,
            device=torch.device("cpu"),
            verbose=False,
        )
    else:
        best_tensors = chisqd_inputs.get_all_required_tensors(
            Crystal,
            external=result.external[best].reshape(1, -1),
            internal=result.internal[best].reshape(1, -1),
            requires_grad=False,
            device=torch.device("cpu"),
            verbose=False,
        )
    Crystal.ignore_H_atoms = ignore_H_setting

    with torch.no_grad():
        best_asym = geometry.asymmetric_coords(
            **best_tensors["zm"],
            backend="reference",
            triton_block_s=run_settings.triton_block_s,
        )

        best_intensities = intensities.calculate_intensities(
            best_asym,
            backend="reference",
            **compile_kwargs,
            **best_tensors["int_tensors"],
        )
        if include_PO:
            best_intensities = intensities.apply_MD_PO_correction(
                best_intensities,
                cosP.cpu(),
                sinP.cpu(),
                factor[best][0].cpu().reshape(1, 1),
            )

    if ignore_H_setting:
        chisqd_h = chisqd_core.calc_int_chisqd(
            best_intensities, **best_tensors["chisqd_tensors"]
        )
        result.best_chisqd_with_h = float(chisqd_h.detach().cpu().numpy()[0])
    else:
        result.best_chisqd_with_h = float(result.chisqd.min())

    if Crystal.source.lower() == "dash":
        calc_profile = (
            best_intensities.detach()
            .cpu()
            .numpy()
            .reshape(max(best_intensities.shape), 1)
            * Crystal.baseline_peaks[: max(best.shape)]
        ).sum(axis=0)
        sum1 = calc_profile[Crystal.n_contributing_peaks != 0].sum()
        sum2 = Crystal.profile[:, 1][Crystal.n_contributing_peaks != 0].sum()
        rescale = sum2 / sum1
        subset = Crystal.n_contributing_peaks != 0
        profile_chisqd = (
            (Crystal.profile[:, 2] ** (-2))
            * (rescale * calc_profile - Crystal.profile[:, 1]) ** 2
        )[subset].sum() / (subset.sum() - 2)
        result.profile_chisqd = float(profile_chisqd)
        result.calculated_profile = rescale * calc_profile

    if save_trajectories:
        result.trajectories = trajectories
    if save_loss:
        result.losses = np.array(losses)
    if save_grad:
        result.gradients = gradients
    if include_PO:
        result.md_factor = factor.detach().cpu().numpy() ** 2
        result.po_axis = PO_axis
        del factor, cosP, sinP

    if save_CIF:
        save_CIF_of_best_result(Crystal, result, start_time, n_reflections)

    if torsion_shadowing:
        del t_permutations
    if use_restraints:
        del restraint_tensors
    if profile:
        del profile_tensors
    del tensors
    return result

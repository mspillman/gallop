"""PSO velocity, position, best and reset updates.

The update rules operate on the swarm's mutable state and delegate layout and
quaternion arithmetic to :class:`SwarmRepresentation`. Velocity randomness is
drawn from numpy's global RNG in the same order as before so fixed seeds keep
their trajectories.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, cast

import numpy as np

from gallop.optim.swarm.representation import SwarmRepresentation

logger = logging.getLogger(__name__)

InertiaValue = str | float | int | np.integer[Any] | np.floating[Any] | np.ndarray


class ResultLike(Protocol):
    """Structural protocol for a local-minimisation result consumed by the swarm."""

    external: np.ndarray
    internal: np.ndarray
    chisqd: np.ndarray
    iteration: int


class SwarmState(Protocol):
    """Structural interface of the coordinator state used by update rules."""

    position: np.ndarray | None
    velocity: np.ndarray | None
    particle_best_position: np.ndarray | None
    best_chisqd: np.ndarray | None
    best_subswarm_chisqd: list[float]
    swarm_progress: list[Any]
    n_particles: int
    n_swarms: int
    inertia: InertiaValue
    c1: float
    c2: float
    inertia_bounds: tuple[float, float]
    use_matrix: bool
    limit_velocity: bool
    vmax: float
    global_update: bool
    global_update_freq: int
    representation: SwarmRepresentation

    def pso_velocity_update(
        self,
        previous_velocity: np.ndarray,
        position: np.ndarray,
        particle_best_pos: np.ndarray,
        best_chisqd: np.ndarray,
        inertia: InertiaValue | None = None,
        c1: float | None = None,
        c2: float | None = None,
        inertia_bounds: tuple[float, float] | None = None,
        use_matrix: bool | None = None,
        col_period: np.ndarray | None = None,
        quat_slices: list[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        """Run one PSO velocity update for the supplied particle subset."""


def _ranked_inertia_values(
    best_chisqd: np.ndarray,
    inertia_bounds: tuple[float, float],
    *,
    reverse: bool = False,
) -> np.ndarray:
    """Assign linearly ranked inertia values between the configured bounds.

    Reverse ranking orders by ``-best_chisqd`` rather than its reciprocal so
    zero, infinite and NaN chi-squared values are ordered without a
    divide-by-zero warning.
    """
    order = np.argsort(-best_chisqd if reverse else best_chisqd, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, order.size + 1)
    values = (
        inertia_bounds[0]
        + (ranks * (inertia_bounds[1] - inertia_bounds[0])) / ranks.shape[0]
    )
    return cast(np.ndarray, values.reshape(-1, 1))


def resolve_inertia(
    inertia: InertiaValue,
    best_chisqd: np.ndarray,
    inertia_bounds: tuple[float, float],
    n_particles: int,
) -> float | np.ndarray:
    """Resolve inertia to a scalar or per-particle column array.

    Args:
        inertia: Explicit scalar or array inertia, or one of the named
            strategies ``random``, ``ranked``, ``r_ranked`` or ``ranked_all``.
            The ``r_ranked`` and ``ranked_all`` strategies are available
            programmatically through ``Swarm(inertia=...)`` and are not exposed
            by the ``InertiaType`` configuration enum. Numeric scalars
            (``int``, ``float`` or NumPy integer/floating values, excluding
            ``bool``) resolve to a Python ``float``.
        best_chisqd: Per-particle best chi-squared values used for ranking.
        inertia_bounds: Lower and upper inertia bounds for named strategies.
        n_particles: Particle count used for random inertia draws.

    Returns:
        Scalar inertia, the supplied inertia array, or a ``(n_particles, 1)``
        inertia array for named strategies.

    Raises:
        ValueError: If ``inertia`` is an unknown strategy name, a non-string
            non-numeric value, or the ``constant`` strategy name is supplied
            without a numeric value.
    """
    if isinstance(inertia, np.ndarray):
        return inertia
    if isinstance(inertia, (int, float, np.integer, np.floating)) and not isinstance(
        inertia, (bool, np.bool_)
    ):
        return float(inertia)
    if not isinstance(inertia, str):
        raise ValueError(
            f"unknown inertia value {inertia!r}; choose one of: "
            "random, ranked, r_ranked, ranked_all, or pass a numeric value"
        )
    strategy = inertia.lower()
    if strategy == "random":
        return np.random.uniform(
            inertia_bounds[0],
            inertia_bounds[1],
            size=(n_particles, 1),
        )
    if strategy in {"ranked", "ranked_all"}:
        return _ranked_inertia_values(best_chisqd, inertia_bounds)
    if strategy == "r_ranked":
        return _ranked_inertia_values(best_chisqd, inertia_bounds, reverse=True)
    if strategy == "constant":
        raise ValueError(
            "inertia strategy 'constant' requires a numeric inertia value; "
            "pass a float or array instead"
        )
    raise ValueError(
        f"unknown inertia strategy {inertia!r}; choose one of: "
        "random, ranked, r_ranked, ranked_all, or pass a numeric value"
    )


def compute_velocity_update(
    representation: SwarmRepresentation,
    *,
    previous_velocity: np.ndarray,
    position: np.ndarray,
    particle_best_pos: np.ndarray,
    global_best_pos: np.ndarray,
    best_chisqd: np.ndarray,
    inertia: InertiaValue = "ranked",
    c1: float = 1.5,
    c2: float = 1.5,
    inertia_bounds: tuple[float, float] = (0.4, 0.9),
    use_matrix: bool = True,
    col_period: np.ndarray | None = None,
    quat_slices: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Apply the PSO velocity equation with representation-aware pulls."""
    resolved_inertia = resolve_inertia(
        inertia, best_chisqd, inertia_bounds, previous_velocity.shape[0]
    )
    if use_matrix:
        R1 = np.random.uniform(0, 1, size=(position.shape[0], position.shape[1]))
        R2 = np.random.uniform(0, 1, size=(position.shape[0], position.shape[1]))
    else:
        R1 = np.random.uniform(0, 1, size=(position.shape[0], 1))
        R2 = np.random.uniform(0, 1, size=(position.shape[0], 1))
    diff_g = representation.reference_difference(
        global_best_pos, position, col_period, quat_slices
    )
    diff_p = representation.reference_difference(
        particle_best_pos, position, col_period, quat_slices
    )
    new_velocity = (
        resolved_inertia * previous_velocity + c1 * R1 * diff_g + c2 * R2 * diff_p
    )
    return representation.project_quaternion_velocity(
        new_velocity, position, quat_slices
    )


def select_global_best(
    particle_best_pos: np.ndarray, best_chisqd: np.ndarray
) -> np.ndarray:
    """Return the first particle best position with the lowest chi-squared.

    The selected position has shape ``(n_dof,)`` whether the minimum is unique
    or tied, matching one row of ``particle_best_pos``.
    """
    best_index = int(np.argmin(best_chisqd))
    return cast(np.ndarray, particle_best_pos[best_index])


def update_velocity_step(
    swarm: SwarmState,
    global_update: bool = True,
    verbose: bool = True,
) -> None:
    """Update all particle velocities globally or per subswarm."""
    position = swarm.position
    velocity = swarm.velocity
    particle_best_position = swarm.particle_best_position
    best_chisqd = swarm.best_chisqd
    n_particles = swarm.n_particles
    if (
        position is None
        or velocity is None
        or particle_best_position is None
        or best_chisqd is None
    ):
        raise RuntimeError("swarm state must be initialised before updating velocities")
    if swarm.n_swarms <= 0 or n_particles % swarm.n_swarms != 0:
        raise ValueError(
            "n_particles must be divisible by n_swarms for velocity updates"
        )
    subswarm = n_particles // swarm.n_swarms
    layout = swarm.representation.velocity_layout()
    col_period = layout.col_period
    quat_slices = layout.quat_slices
    use_ranked_all = False
    ranked_inertia: np.ndarray | None = None
    if isinstance(swarm.inertia, str) and swarm.inertia.lower() == "ranked_all":
        ranked_inertia = _ranked_inertia_values(best_chisqd, swarm.inertia_bounds)
        use_ranked_all = True
    if global_update:
        if verbose:
            logger.info("Global update across all particles")
        if use_ranked_all and ranked_inertia is not None:
            inertia: InertiaValue = ranked_inertia
        else:
            inertia = swarm.inertia
        swarm.velocity = swarm.pso_velocity_update(
            velocity,
            position,
            particle_best_position,
            best_chisqd,
            inertia=inertia,
            c1=swarm.c1,
            c2=swarm.c2,
            inertia_bounds=swarm.inertia_bounds,
            use_matrix=swarm.use_matrix,
            col_period=col_period,
            quat_slices=quat_slices,
        )
        swarm.best_subswarm_chisqd = [
            float(best_chisqd[j * subswarm : (j + 1) * subswarm].min())
            for j in range(swarm.n_swarms)
        ]
        swarm.swarm_progress.append(list(swarm.best_subswarm_chisqd))
    else:
        subswarm_best: list[float] = []
        for j in range(swarm.n_swarms):
            begin = j * subswarm
            end = (j + 1) * subswarm
            swarm_v = velocity[begin:end]
            swarm_pos = position[begin:end]
            swarm_best_pos = particle_best_position[begin:end]
            swarm_chisqd = best_chisqd[begin:end]
            if use_ranked_all and ranked_inertia is not None:
                inertia = ranked_inertia[begin:end]
            elif (
                isinstance(swarm.inertia, np.ndarray)
                and swarm.inertia.ndim >= 1
                and swarm.inertia.shape[0] == n_particles
            ):
                inertia = swarm.inertia[begin:end]
            else:
                inertia = swarm.inertia
            new_vel = swarm.pso_velocity_update(
                swarm_v,
                swarm_pos,
                swarm_best_pos,
                swarm_chisqd,
                inertia=inertia,
                c1=swarm.c1,
                c2=swarm.c2,
                inertia_bounds=swarm.inertia_bounds,
                use_matrix=swarm.use_matrix,
                col_period=col_period,
                quat_slices=quat_slices,
            )
            velocity[begin:end] = new_vel
            subswarm_best.append(swarm_chisqd.min())
        swarm.best_subswarm_chisqd = subswarm_best
        swarm.swarm_progress.append(list(swarm.best_subswarm_chisqd))
    if swarm.limit_velocity:
        updated_velocity = swarm.velocity
        if updated_velocity is None:
            raise RuntimeError("swarm velocity missing after update")
        swarm.representation.clamp_velocity(updated_velocity, col_period, swarm.vmax)


def update_best(
    chisqd: np.ndarray,
    position: np.ndarray,
    particle_best_position: np.ndarray,
    best_chisqd: np.ndarray,
) -> None:
    """Keep the per-particle position and chi-squared only where they improve."""
    better = chisqd < best_chisqd
    particle_best_position[better] = position[better]
    best_chisqd[better] = chisqd[better]


def update_position_step(
    swarm: SwarmState,
    *,
    result: ResultLike | None = None,
    external: np.ndarray | None = None,
    internal: np.ndarray | None = None,
    chisqd: np.ndarray | None = None,
    run: int | None = None,
    global_update: bool = False,
    verbose: bool = False,
    n_swarms: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance swarm state from one local-minimisation result and return next DoF."""
    if result is not None:
        external = result.external
        internal = result.internal
        chisqd = result.chisqd
        run = result.iteration
    else:
        if external is None and internal is None:
            raise ValueError("No DoFs supplied!")
    if external is None or internal is None or chisqd is None:
        raise ValueError("external, internal and chisqd must all be supplied")
    position = swarm.representation.position_from_dof(external, internal)
    swarm.position = position
    if n_swarms is not None:
        swarm.n_swarms = n_swarms
    if swarm.particle_best_position is None:
        swarm.particle_best_position = np.copy(position)
        swarm.best_chisqd = np.copy(chisqd)
    if swarm.velocity is None:
        swarm.velocity = np.zeros_like(position)
    if (
        swarm.particle_best_position is None
        or swarm.best_chisqd is None
        or swarm.velocity is None
    ):
        raise RuntimeError("swarm state must be initialised before velocity update")
    update_best(chisqd, swarm.position, swarm.particle_best_position, swarm.best_chisqd)
    if not global_update:
        if swarm.global_update_freq is not None and swarm.global_update:
            if (
                run is not None
                and (run + 1) % swarm.global_update_freq == 0
                and run != 0
            ):
                global_update = True
    update_velocity_step(swarm, global_update=global_update, verbose=verbose)
    swarm.position = swarm.position + swarm.velocity
    if verbose:
        logger.info(
            "velocity min=%s max=%s mean=%s std=%s abs_mean=%s abs_std=%s",
            swarm.velocity.min(),
            swarm.velocity.max(),
            swarm.velocity.mean(),
            swarm.velocity.std(),
            np.abs(swarm.velocity).mean(),
            np.abs(swarm.velocity).std(),
        )
    return swarm.representation.dof_from_position(swarm.position)


def reset_state(swarm: SwarmState) -> None:
    """Clear per-run best, velocity and progress state for a fresh swarm."""
    swarm.particle_best_position = None
    swarm.velocity = None
    swarm.swarm_progress = []
    swarm.best_subswarm_chisqd = []

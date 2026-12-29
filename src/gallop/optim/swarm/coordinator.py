"""Particle-swarm coordinator used by the GALLOP optimiser.

``Swarm`` keeps the mutable particle state and the public PSO methods. The
numerical work is delegated to focused collaborators:

* :mod:`gallop.optim.swarm.representation` - DoF layout/conversion, wrapped
  differences, quaternion canonicalisation and velocity clamping;
* :mod:`gallop.optim.swarm.initialisation` - seeded Latin hypercube,
  Haar, kernel density estimate and Mogul Distribution Bias sampling;
* :mod:`gallop.optim.swarm.updates` - velocity, position, best and reset rules;
* :mod:`gallop.optim.swarm.asu` - ASU minimal-image/fragment placement, with
  identical-copy S_k assignment delegated to :mod:`gallop.optim.permutation`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from gallop.optim.settings import Settings
from gallop.optim.swarm.asu import AsuPlacement
from gallop.optim.swarm.initialisation import sample_initial_positions
from gallop.optim.swarm.representation import SwarmConfig, SwarmRepresentation
from gallop.optim.swarm.updates import (
    InertiaValue,
    ResultLike,
    compute_velocity_update,
    reset_state,
    select_global_best,
    update_position_step,
    update_velocity_step,
)
from gallop.optim.swarm.updates import update_best as apply_best_update

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal

logger = logging.getLogger(__name__)


class Swarm:
    """Coordinator for the particle swarm optimiser state and public methods."""

    def __init__(
        self,
        crystal: Crystal,
        n_particles: int | None = None,
        n_swarms: int | None = None,
        particle_best_position: np.ndarray | None = None,
        best_chisqd: np.ndarray | None = None,
        velocity: np.ndarray | None = None,
        position: np.ndarray | None = None,
        best_subswarm_chisqd: list[float] | None = None,
        inertia: InertiaValue | None = None,
        c1: float | None = None,
        c2: float | None = None,
        inertia_bounds: tuple[float, float] | None = None,
        use_matrix: bool = True,
        limit_velocity: bool | None = None,
        global_update: bool | None = None,
        global_update_freq: int | None = None,
        vmax: float | None = None,
        settings: Settings | None = None,
    ) -> None:
        """
        Class for the particle swarm optimiser used in GALLOP.

        Args:
            crystal (class): GALLOP structure object
            n_particles (int, optional): The number of particles to optimise.
                Defaults to 10000.
            n_swarms (int, optional): The number of independent swarms which
                are represented by the n_particles. Defaults to 10.
            particle_best_position (numpy array, optional): the best position
                on the hypersurface obtained by each particle. Defaults to None.
            best_chisqd (numpy array, optional): The best chisqd obtained by each
                particle. Defaults to None.
            velocity (numpy array, optional): The current velocity of the
                particles. Defaults to None.
            position (numpy array, optional): The current position of the
                particles. Defaults to None.
            best_subswarm_chisqd (list, optional): The best chisqd found in each
                subswarm. Defaults to [].
            inertia (float, str or numpy array, optional): The inertia to use
                in the velocity update. Named strategies are "random" (sample a
                uniform value in inertia_bounds), "ranked" (linearly ranked
                with the lowest inertia for the lowest chisqd), and the
                programmatic strategies "r_ranked" (reverse ranking) and
                "ranked_all" (ranked across one global update). The
                InertiaType configuration enum exposes only ranked, random and
                constant; r_ranked and ranked_all are selected programmatically
                through this argument. A numeric scalar (int, float or NumPy
                integer/floating) or per-particle numpy array is applied
                directly. Defaults to "ranked".
            c1 (int, optional): c1 parameter multiplying the global-best
                (social) pull in this implementation's PSO convention.
                Defaults to 1.5.
            c2 (int, optional): c2 parameter multiplying the personal-best
                (cognitive) pull in this implementation's PSO convention.
                Defaults to 1.5.
            inertia_bounds (list, optional): The upper and lower bound of the
                values that inertia will take if inertia is set to "random" or
                "ranked".
                Defaults to [0.4,0.9].
            use_matrix (bool, optional): Take a different step size in every
                degree of freedom. Defaults to True.
            limit_velocity (bool, optional): Restrict velocities. In wrapped
                mode each component is limited to pso_clamp_frac of its periodic
                range scaled by vmax; in sin/cos mode a flat (-vmax, vmax)
                clamp is used. Defaults to True.
            global_update (bool, optional): If True, allow global updates (see
                below). Defaults to False.
            global_update_freq (int, optional): If using subswarms, it may be
                desirable to occasionally update all subswarms swarm as a single
                swarm to allow communication of information from different
                regions of the hypersurface. Setting this to an integer will
                activate the global update when
                ``(run + 1) % global_update_freq == 0`` and ``run != 0``.
                Defaults to 100. If the frequency exceeds the run length it
                never triggers; validate configured values against
                ``n_GALLOP_iters`` when the setting must take effect.
            vmax (float, optional): Scale factor for the velocity limits when
                limit_velocity is True. Defaults to 1.0.
            settings (Settings, optional): Frozen PSO configuration; defaults
                to Settings() with angles representation, quaternion correction,
                Haar initialisation and ASU canonicalisation enabled.
        """
        resolved_settings = settings if settings is not None else Settings()
        resolved_n_swarms = resolved_settings.n_swarms if n_swarms is None else n_swarms
        resolved_n_particles = (
            resolved_settings.swarm_size * resolved_n_swarms
            if n_particles is None
            else n_particles
        )
        resolved_inertia: InertiaValue = (
            (
                resolved_settings.inertia
                if resolved_settings.inertia_type == "constant"
                else resolved_settings.inertia_type
            )
            if inertia is None
            else inertia
        )
        self.crystal = crystal
        self.particle_best_position: np.ndarray | None = particle_best_position
        self.best_chisqd: np.ndarray | None = best_chisqd
        self.velocity: np.ndarray | None = velocity
        self.position: np.ndarray | None = position
        self.n_swarms = resolved_n_swarms
        if best_subswarm_chisqd is not None:
            self.best_subswarm_chisqd = best_subswarm_chisqd
        else:
            self.best_subswarm_chisqd = []
        self.inertia: InertiaValue = resolved_inertia
        self.c1 = resolved_settings.c1 if c1 is None else c1
        self.c2 = resolved_settings.c2 if c2 is None else c2
        self.inertia_bounds = (
            resolved_settings.inertia_bounds
            if inertia_bounds is None
            else inertia_bounds
        )
        self.use_matrix = use_matrix
        self.swarm_progress: list[Any] = []
        self.limit_velocity = (
            resolved_settings.limit_velocity
            if limit_velocity is None
            else limit_velocity
        )
        self.n_particles = resolved_n_particles
        self.best_low_res_chisqd: float | None = None
        self.best_high_res_chisqd: float | None = None
        self.global_update = (
            resolved_settings.global_update if global_update is None else global_update
        )
        self.global_update_freq = (
            resolved_settings.global_update_freq
            if global_update_freq is None
            else global_update_freq
        )
        self.vmax = resolved_settings.vmax if vmax is None else vmax
        self.settings = resolved_settings
        self.config = SwarmConfig.from_settings(self.settings)
        self.representation = SwarmRepresentation(self.crystal, self.config)
        self.asu = AsuPlacement(self.crystal, self.representation, self.config)
        self.distributions: np.ndarray | None = None
        self.permutation_groups: list[list[int]] | None = None
        self.permutation_stats: dict[str, Any] = {
            "calls": 0,
            "swapped": 0,
            "particles": 0,
            "groups": [],
        }

    def get_initial_positions(
        self, method: str = "latin", mdb: Any = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate the initial starting points for a GALLOP attempt. The
        recommended method uses latin hypercube sampling which provides a
        more even coverage of the search space than random uniform sampling,
        which can produce clusters or leave regions unexplored.

        Args:
            method (str, optional): The sampling method to use. Can be one of
                "latin" or "uniform". Defaults to "latin".
            mdb (str, optional): Supply a DASH .dbf containing the Mogul
                Distribution Bias information for the Z-matrices used. They
                must have been entered into DASH in the same order used for
                GALLOP. Defaults to None.

        Returns:
            tuple: Tuple of numpy arrays containing the initial external and
            internal degrees of freedom.

        Raises:
            ValueError: If ``method`` is unknown or fewer particles than swarms
                were requested. If ``n_particles`` is not divisible by
                ``n_swarms`` the instance rounds ``n_particles`` down to the
                nearest multiple before sampling.
        """
        if self.crystal.total_internal_degrees_of_freedom is None:
            self.crystal.get_total_degrees_of_freedom()
        if method not in ["uniform", "latin"]:
            raise ValueError("method must be latin or uniform")
        if self.n_particles < self.n_swarms:
            raise ValueError(
                f"n_particles ({self.n_particles}) must be at least "
                f"n_swarms ({self.n_swarms})"
            )
        if self.n_particles % self.n_swarms != 0:
            logger.warning("n_particles should be divisible by n_swarms.")
            self.n_particles = self.n_swarms * (self.n_particles // self.n_swarms)
            logger.info("Setting n_particles to %s", self.n_particles)
        samples = sample_initial_positions(
            self.representation.counts(),
            n_particles=self.n_particles,
            n_swarms=self.n_swarms,
            method=method,
            haar_init=self.config.haar_init,
            mdb=mdb,
            distributions=self.distributions,
        )
        self.distributions = samples.distributions
        return samples.external, samples.internal

    def update_best(self, chisqd: np.ndarray) -> None:
        """
        Update the swarm with the best position and chisqd for each particle

        Args:
            chisqd (numpy array): the most recently obtained chisqd values
        """
        if (
            self.position is None
            or self.particle_best_position is None
            or self.best_chisqd is None
        ):
            raise RuntimeError("swarm state must be initialised before update_best")
        apply_best_update(
            chisqd, self.position, self.particle_best_position, self.best_chisqd
        )

    def get_position_from_dof(
        self, external: np.ndarray, internal: np.ndarray
    ) -> np.ndarray:
        """
        Normalise external/internal degrees of freedom into the swarm position
        representation.

        Delegates to :meth:`SwarmRepresentation.position_from_dof`: angles are
        stored as native radians for the default wrapped layout and as sine/cosine
        pairs only for the ``sincos`` layout; quaternions are
        canonicalised and translations are wrapped into the periodic range.

        Args:
            external (numpy array): External degrees of freedom.
            internal (numpy array): Internal degrees of freedom.

        Returns:
            numpy array: Stacked position vector in translation, rotation,
                torsion block order.
        """
        return self.representation.position_from_dof(external, internal)

    def get_new_external_internal(
        self, position: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert the swarm representation of position back to external and
        internal degrees of freedom expected by GALLOP.

        Args:
            position: Swarm position array in the active representation. The
                ``angles`` layout stores fractional translations in ``[0, 1)``,
                quaternion components and torsions in radians; the ``sincos``
                layout stores translations and torsions as stacked sine/cosine
                pairs. See :meth:`SwarmRepresentation.dof_from_position`.

        Returns:
            Tuple of numpy arrays containing external and internal degrees of
            freedom.
        """
        return self.representation.dof_from_position(position)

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
        """
        Update the velocity of the particles in the swarm

        Args:
            previous_velocity (numpy array): Current velocity
            position (numpy array): Current position
            particle_best_pos (numpy array): Best position for each particle
            best_chisqd (numpy array): Best chisqd for each particle
            inertia (str, numpy array or numeric scalar, optional): Inertia to
                use. If string, can be "random", "ranked", "r_ranked" or
                "ranked_all". "random" sets a draw for each particle within
                inertia_bounds; "ranked" assigns inertia linearly between the
                bounds with the lowest inertia for the best particle;
                "r_ranked" reverses that ranking (highest inertia for the best
                particle); "ranked_all" ranks all particles once in
                update_velocity_step. The InertiaType configuration enum
                exposes only ranked, random and constant, so r_ranked and
                ranked_all are programmatic-only strategies. A per-particle
                numpy array or numeric scalar (int, float or NumPy
                integer/floating) assigns the supplied inertia directly.
                Defaults to the swarm's configured ``inertia``.
            c1 (float, optional): c1 (social) parameter in PSO equation.
                Defaults to the swarm's configured ``c1``.
            c2 (float, optional): c2 (cognitive) parameter in PSO equation.
                Defaults to the swarm's configured ``c2``.
            inertia_bounds (tuple, optional): The upper and lower bound of the
                values that inertia can take if inertia is "random", "ranked"
                or "r_ranked". Defaults to the swarm's configured
                ``inertia_bounds``.
            use_matrix (bool, optional): Take a different step size in every
                degree of freedom. Defaults to the swarm's configured value.
            col_period (numpy array, optional): Per-column periodic span used
                for wrapped (minimal-image) pull differences; non-positive
                entries mark non-periodic columns. Defaults to None.
            quat_slices (list of tuple, optional): (start, end) column slices of
                quaternion blocks. References are sign-canonicalised against the
                particle before differencing and the resulting quaternion
                velocity is projected onto the tangent space. Defaults to None.

        Returns:
            numpy array: The updated velocity of each particle
        """
        global_best_pos = select_global_best(particle_best_pos, best_chisqd)
        # Compare against the space-group image of each reference that is
        # closest to the particle. Nothing is moved, so a particle already on
        # an equivalent image feels (almost) no pull.
        if (self.config.asu or self.config.perm) and position is not None:
            particle_best_pos = self._canonicalise_reference(
                particle_best_pos, position
            )
            global_best_pos = self._canonicalise_reference(global_best_pos, position)
        return compute_velocity_update(
            self.representation,
            previous_velocity=previous_velocity,
            position=position,
            particle_best_pos=particle_best_pos,
            global_best_pos=global_best_pos,
            best_chisqd=best_chisqd,
            inertia=self.inertia if inertia is None else inertia,
            c1=self.c1 if c1 is None else c1,
            c2=self.c2 if c2 is None else c2,
            inertia_bounds=self.inertia_bounds
            if inertia_bounds is None
            else inertia_bounds,
            use_matrix=self.use_matrix if use_matrix is None else use_matrix,
            col_period=col_period,
            quat_slices=quat_slices,
        )

    def get_new_velocities(
        self, global_update: bool | None = None, verbose: bool = True
    ) -> None:
        """
        Update the particle velocities using the PSO equations.
        Can either update all particles as a single swarm, or treat them as a
        set of independent swarms (or subswarms).

        Args:
            global_update (bool, optional): If True, update all of the particles
                as a single swarm. If False, then update n_swarms separately.
                Defaults to the swarm's configured ``global_update`` flag.
            verbose (bool, optional): Log velocity statistics and whether a
                global update is being performed. Defaults to True.
        """
        resolved_global_update = (
            self.global_update if global_update is None else global_update
        )
        update_velocity_step(
            self, global_update=resolved_global_update, verbose=verbose
        )

    def update_position(
        self,
        result: ResultLike | None = None,
        external: np.ndarray | None = None,
        internal: np.ndarray | None = None,
        chisqd: np.ndarray | None = None,
        run: int | None = None,
        global_update: bool = False,
        verbose: bool = False,
        n_swarms: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Take a set of results from the minimisation algorithm and use
        them to generate a new set of starting points to be minimised. This
        will also update the internal swarm representation of position and
        velocity.

        Args:
            result (RunResult, optional): The result from a GALLOP minimise run.
                Defaults to None.
            external (numpy array, optional): If no result object is supplied,
                then pass a numpy array of the external DoF. Defaults to None.
            internal (numpy array, optional): If no result object is supplied,
                then pass a numpy array of the internal DoF. Defaults to None.
            chisqd (numpy array, optional): If no result object is supplied,
                then pass a numpy array of the chisqd values. Defaults to None.
            run (int, optional): If no result object is supplied, then pass the
                run number. Defaults to None.
            global_update (bool, optional): If True, update all of the particles
                as a single swarm. Defaults to False.
            verbose (bool, optional): Log progress information. Defaults to False.
            n_swarms (int, optional): If global_update is False, it use the
                Swarm.n_swarms parameter. This value can be overwritten if
                desired by supplying it as an argument. This could be useful for
                strategies that enable small subswarms to communicate, e.g.
                initially have 2^n swarms, then after some iterations, change to
                2^(n-1) swarms for 1 or more iterations. This would propagate
                information between swarms without doing a full global update.
                Defaults to None.

        Returns:
            tuple: Tuple of numpy arrays containing the external and internal
                degrees of freedom
        """
        return update_position_step(
            self,
            result=result,
            external=external,
            internal=internal,
            chisqd=chisqd,
            run=run,
            global_update=global_update,
            verbose=verbose,
            n_swarms=n_swarms,
        )

    def reset_position_and_velocity(self) -> None:
        """
        Reset the Particle swarm
        """
        reset_state(self)

    def _canonicalise_reference(
        self, ref_vec: np.ndarray, pos_vec: np.ndarray
    ) -> np.ndarray:
        """Canonicalise reference placements over space-group images and optional permutation."""
        if not self.config.perm:
            return self.asu.minimal_image(ref_vec, pos_vec)
        from gallop.optim import permutation as _perm

        stats: list[dict[str, Any]] = []
        out = _perm.permutation_minimal_image(self, ref_vec, pos_vec, stats=stats)
        self.permutation_stats["calls"] += 1
        for entry in stats:
            if "n_swapped" in entry:
                self.permutation_stats["swapped"] += entry["n_swapped"]
                self.permutation_stats["particles"] += entry["n"]
            else:
                self.permutation_stats["groups"] = entry["group"]
        return out

"""Run results, legacy key mapping and configuration conversion for the public API."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gallop.config.request import RunSummary
from gallop.config.settings import RunSettings
from gallop.optim.settings import Settings

LEGACY_KEY_MAP: dict[str, str] = {
    "chisqd": "chi_2",
    "iteration": "GALLOP Iter",
    "best_chisqd_with_h": "best_chi_2_with_H",
    "profile_chisqd": "prof_chi_2",
    "calculated_profile": "calc_profile",
    "md_factor": "MD_factor",
    "po_axis": "PO_axis",
}


def run_settings_to_settings(run_settings: RunSettings) -> Settings:
    """Convert validated RunSettings into the frozen pydantic-free optimiser Settings."""
    particle_division = (
        None
        if run_settings.particle_division is None
        else tuple(
            (int(gpu), float(weight)) for gpu, weight in run_settings.particle_division
        )
    )
    return Settings(
        n_GALLOP_runs=run_settings.n_GALLOP_runs,
        n_GALLOP_iters=run_settings.n_GALLOP_iters,
        seed=run_settings.seed,
        temperature=run_settings.temperature,
        optim=run_settings.optim.value,
        n_LO_iters=run_settings.n_LO_iters,
        ignore_H_atoms=run_settings.ignore_H_atoms,
        device=run_settings.device,
        particle_division=particle_division,
        include_PO=run_settings.include_PO,
        PO_axis=run_settings.PO_axis,
        find_lr=run_settings.find_lr,
        find_lr_auto_mult=run_settings.find_lr_auto_mult,
        mult=run_settings.mult,
        lr=run_settings.lr,
        learning_rate_schedule=run_settings.learning_rate_schedule.value,
        n_cooldown=run_settings.n_cooldown,
        loss=run_settings.loss.value,
        reflection_percentage=run_settings.reflection_percentage,
        include_dw_factors=run_settings.include_dw_factors,
        percentage_cutoff=run_settings.percentage_cutoff,
        torsion_shadowing=run_settings.torsion_shadowing,
        Z_prime=run_settings.Z_prime,
        shadow_iters=run_settings.shadow_iters,
        restraint_weight_type=run_settings.restraint_weight_type.value,
        n_swarms=run_settings.n_swarms,
        swarm_size=run_settings.swarm_size,
        global_update=run_settings.global_update,
        global_update_freq=run_settings.global_update_freq,
        randomise_worst=run_settings.randomise_worst,
        randomise_percentage=run_settings.randomise_percentage,
        randomise_freq=run_settings.randomise_freq,
        c1=run_settings.c1,
        c2=run_settings.c2,
        inertia_type=run_settings.inertia_type.value,
        inertia=run_settings.inertia,
        inertia_bounds=run_settings.inertia_bounds,
        limit_velocity=run_settings.limit_velocity,
        vmax=run_settings.vmax,
        backend=run_settings.backend,
        geometry_backend=run_settings.geometry_backend,
        intensities_backend=run_settings.intensities_backend,
        triton_block_s=run_settings.triton_block_s,
        allow_compile=run_settings.allow_compile,
        compile_mode=run_settings.compile_mode,
        pso_representation=run_settings.pso_representation,
        pso_quat_correct=run_settings.pso_quat_correct,
        pso_haar_init=run_settings.pso_haar_init,
        pso_asu=run_settings.pso_asu,
        pso_perm=run_settings.pso_perm,
        pso_clamp_frac=run_settings.pso_clamp_frac,
        restraints=tuple(
            restraint.model_dump(exclude_none=True)
            for restraint in run_settings.restraints
        ),
    )


@dataclass
class RunResult:
    """Heavy numerical result of one local optimisation or run iteration.

    The mapping between domain field names and the legacy result-dictionary keys
    is recorded in ``LEGACY_KEY_MAP`` and preserved by ``to_legacy_dict``.
    """

    external: np.ndarray
    internal: np.ndarray
    chisqd: np.ndarray
    iteration: int
    best_chisqd_with_h: float | None = None
    profile_chisqd: float | None = None
    calculated_profile: np.ndarray | None = None
    trajectories: list[Any] | None = None
    losses: np.ndarray | None = None
    gradients: list[Any] | None = None
    md_factor: np.ndarray | None = None
    po_axis: tuple[int, int, int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_legacy_dict(
        cls,
        result: Mapping[str, Any],
        *,
        resolved_backend: str | None = None,
        settings: Settings | None = None,
    ) -> RunResult:
        """Build a RunResult from a legacy minimise() result dictionary."""
        metadata: dict[str, Any] = {"resolved_backend": resolved_backend}
        if settings is not None:
            metadata["settings"] = settings
        best_with_h = result.get("best_chi_2_with_H")
        profile_chisqd = result.get("prof_chi_2")
        md = result.get("MD_factor")
        po_axis = result.get("PO_axis")
        return cls(
            external=np.asarray(result["external"]),
            internal=np.asarray(result["internal"]),
            chisqd=np.asarray(result["chi_2"]),
            iteration=int(result.get("GALLOP Iter", 0)),
            best_chisqd_with_h=(None if best_with_h is None else float(best_with_h)),
            profile_chisqd=None if profile_chisqd is None else float(profile_chisqd),
            calculated_profile=(
                None
                if result.get("calc_profile") is None
                else np.asarray(result["calc_profile"])
            ),
            trajectories=result.get("trajectories"),
            losses=(
                None if result.get("losses") is None else np.asarray(result["losses"])
            ),
            gradients=result.get("gradients"),
            md_factor=None if md is None else np.asarray(md),
            po_axis=(
                None
                if po_axis is None
                else (int(po_axis[0]), int(po_axis[1]), int(po_axis[2]))
            ),
            metadata=metadata,
        )

    def to_legacy_dict(self) -> dict[str, Any]:
        """Return the legacy result-dictionary representation of this result."""
        result: dict[str, Any] = {
            "external": self.external,
            "internal": self.internal,
            "chi_2": self.chisqd,
            "GALLOP Iter": self.iteration,
        }
        optional = {
            "best_chi_2_with_H": self.best_chisqd_with_h,
            "prof_chi_2": self.profile_chisqd,
            "calc_profile": self.calculated_profile,
            "trajectories": self.trajectories,
            "losses": self.losses,
            "gradients": self.gradients,
            "MD_factor": self.md_factor,
            "PO_axis": self.po_axis,
        }
        for key, value in optional.items():
            if value is not None:
                result[key] = value
        return result

    def to_summary(
        self,
        *,
        elapsed_seconds: float = 0.0,
        cif_path: str | None = None,
    ) -> RunSummary:
        """Build a small scalar RunSummary from this run result."""
        md_factor = None if self.md_factor is None else float(np.mean(self.md_factor))
        return RunSummary(
            iteration=self.iteration,
            best_chisqd=float(np.min(self.chisqd)),
            mean_chisqd=float(np.mean(self.chisqd)),
            elapsed_seconds=float(elapsed_seconds),
            cif_path=cif_path,
            md_factor=md_factor,
            best_chisqd_with_h=self.best_chisqd_with_h,
            profile_chisqd=self.profile_chisqd,
            resolved_backend=self.metadata.get("resolved_backend"),
        )

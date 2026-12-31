"""Top-level orchestration loop for programmatic GALLOP runs."""

from __future__ import annotations

import logging
import multiprocessing as mp
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gallop.api.metadata import (
    backend_disable_state,
    combine_fallback_notes,
    merge_backend_metadata,
    merge_disable_state,
    resolved_backend_metadata,
)
from gallop.api.multigpu import MultiGpuBackend
from gallop.api.results import RunResult, run_settings_to_settings
from gallop.api.run_tuning import (
    RunTuningResolution,
    resolve_run_tuning,
)
from gallop.api.runner_devices import cuda_arch, triton_version
from gallop.api.runner_models import LearningRateSweep as LearningRateSweep
from gallop.api.runner_models import NullReporter as NullReporter
from gallop.api.runner_models import ProgressUpdate as ProgressUpdate
from gallop.api.runner_models import Reporter as Reporter
from gallop.api.runner_models import is_out_of_memory_error as is_out_of_memory_error
from gallop.config.request import RunRequest
from gallop.core.backends import (
    Backend,
    run_cache_scope,
    triton_available,
)
from gallop.core.crystal import Crystal
from gallop.core.device import resolve_device
from gallop.io.zmatrix import add_zmatrix, read_fragment
from gallop.optim import local as local_optimiser
from gallop.optim.dw_annealing import (
    dw_annealing_progress,
    dw_annealing_sigma,
    dw_boost_from_sigma,
)
from gallop.optim.local.entrypoints import (
    DEFAULT_LR_SEARCH_MAX,
    DEFAULT_LR_SEARCH_MIN_LOG10,
)
from gallop.optim.seeding import seed_everything
from gallop.optim.settings import Settings
from gallop.optim.swarm import Swarm

logger = logging.getLogger(__name__)

# Radians added to internal coordinates when torsion shadowing is lifted.
TORSION_SHADOW_PERTURBATION_RAD = 0.157


class Runner:
    """Own the GALLOP run loop, backend selection, reporting and per-run caches."""

    def __init__(
        self,
        request: RunRequest,
        reporter: Reporter | None = None,
        tuning_cache_dir: Path | str | None = None,
    ) -> None:
        """Validate the request, construct the structure and resolve run settings."""
        self.request = request
        self.reporter: Reporter = reporter if reporter is not None else NullReporter()
        self.settings: Settings = run_settings_to_settings(request.settings)
        self._base_settings: Settings = self.settings
        self.tuning_cache_dir: Path | str | None = tuning_cache_dir
        self.tuning_resolution: RunTuningResolution | None = None
        self.structure: Crystal = self._build_structure()
        self.swarm: Swarm | None = None
        self.device: torch.device = self._resolve_device()
        self.use_multi_gpu: bool = self._uses_multi_gpu()
        self.multi_gpu_backend: MultiGpuBackend | None = None
        self.n_reflections: int = self._reflection_count()
        self.learning_rate: float = self.settings.lr
        self.learning_rate_search: LearningRateSweep | None = None
        self.metadata: dict[str, Any] = self._build_metadata()
        self.results: list[list[RunResult]] = []

    def _build_structure(self) -> Crystal:
        """Load PXRD data, Z-matrices and configured restraints into a Crystal."""
        name = self.request.name or Path(self.request.data_file).stem
        structure = Crystal(
            name=name,
            ignore_H_atoms=self.settings.ignore_H_atoms,
        )
        if self.settings.temperature > 0.0:
            structure.temperature = self.settings.temperature
        cutoff = (
            self.request.percentage_cutoff
            if self.request.percentage_cutoff is not None
            else self.settings.percentage_cutoff
        )
        structure.add_data(
            self.request.data_file,
            hklfile=self.request.hkl_file,
            source=self.request.source,
            percentage_cutoff=cutoff,
        )
        for zmatrix_file in self.request.zmatrices:
            check = read_fragment(zmatrix_file)
            if self.settings.ignore_H_atoms and check.H_atom_torsion_defs:
                self.reporter.warn(
                    f"Z-matrix {zmatrix_file} defines refinable torsions using "
                    "hydrogen atoms; including hydrogen atoms for this run"
                )
                structure.ignore_H_atoms = False
            add_zmatrix(structure, zmatrix_file, verbose=False)
        for restraint in self.settings.restraints:
            structure.add_restraint(dict(restraint))
        return structure

    def warm_memory(self) -> None:
        """Run one gradient-free particle evaluation to warm allocator and kernel caches."""
        from gallop.core import chisqd as chisqd_core
        from gallop.core import chisqd_inputs

        swarm = Swarm(
            crystal=self.structure,
            settings=self.settings,
            n_particles=1,
            n_swarms=1,
        )
        external, internal = swarm.get_initial_positions()
        ext = np.asarray(external)
        intl = np.asarray(internal)
        dw_state = self._dw_annealing_state(
            0, 0, int(self.settings.n_GALLOP_iters), self.settings
        )
        inputs = chisqd_inputs.build_chisqd_inputs(
            self.structure,
            external=ext,
            internal=intl,
            n_samples=int(ext.shape[0]),
            device=self.device,
            dtype=torch.float32,
            n_reflections=int(self.n_reflections),
            verbose=False,
            include_dw_factors=bool(self.settings.include_dw_factors),
            dw_annealing_boost=float(dw_state["boost"]),
            requires_grad=False,
        )
        values = chisqd_core.get_chisqd(inputs)
        del inputs, values

    def prepare_tuning(self, force_refresh: bool = False) -> RunTuningResolution:
        """Resolve automatic tuning once and return the concrete run resolution.

        The method is idempotent: repeated calls return the cached resolution
        unless ``force_refresh`` requests a fresh probe. Automatic particle
        tuning optimises per-local-step throughput and falls back to the
        configured population with warning provenance on CPU, multi-GPU,
        non-CUDA and probe/runtime failure contexts. Manual particle and
        manual/default Triton modes perform no probe or cache work.

        Args:
            force_refresh: Ignore cached tuning results and recompute.

        Returns:
            Typed :class:`RunTuningResolution` with effective concrete values
            and JSON provenance recorded in ``metadata['tuning']``.
        """
        if self.tuning_resolution is not None and not force_refresh:
            return self.tuning_resolution
        if self.tuning_resolution is None:
            self._base_settings = self.settings
        resolution = resolve_run_tuning(
            self.structure,
            self._base_settings,
            device=self.device,
            use_multi_gpu=self.use_multi_gpu,
            n_reflections=self.n_reflections,
            profile=self.request.profile,
            step=self.request.step,
            dtype=torch.float32,
            learning_rate=self._base_settings.lr,
            mdb_file=self.request.mdb_file,
            cache_dir=self.tuning_cache_dir,
            force_refresh=force_refresh,
            reporter=self.reporter,
        )
        self.tuning_resolution = resolution
        self.settings = resolution.apply_to_settings(self._base_settings)
        self.metadata["tuning"] = resolution.to_dict()
        return resolution

    def _intensity_override_kwargs(self) -> dict[str, Any]:
        """Return resolved intensity kernel kwargs for calls that support them."""
        resolution = self.tuning_resolution
        if resolution is None or not resolution.use_resolved_intensity_options:
            return {}
        selection = resolution.triton_selection
        return {
            "intensity_block_sizes": selection.intensity_blocks,
            "intensity_fast_trig": selection.fast_trig,
        }

    def _resolve_device(self) -> torch.device:
        """Resolve the configured run device into a concrete torch device.

        A multi-device request with no usable CUDA devices warns and falls back
        to CPU single-device execution so the run still starts on such hosts.
        """
        if self.settings.device == "multi":
            division = self.settings.particle_division
            if not division:
                raise ValueError("multi-device requires particle_division")
            if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
                self.reporter.warn(
                    f"multi-GPU requested with {len(division)} splits but no "
                    "CUDA devices are available; falling back to single-device "
                    "execution"
                )
                return resolve_device("cpu")
            return resolve_device(f"cuda:{int(division[0][0])}")
        return resolve_device(self.settings.device)

    def _uses_multi_gpu(self) -> bool:
        """Return whether the run splits particles across multiple CUDA devices."""
        division = self.settings.particle_division
        if self.settings.device != "multi" or division is None:
            return False
        if self.device.type != "cuda":
            return False
        available = torch.cuda.device_count()
        if available < len(division):
            self.reporter.warn(
                f"multi-GPU requested with {len(division)} splits but only "
                f"{available} CUDA device(s) are available; falling back to "
                "single-device execution"
            )
            return False
        return True

    def _reflection_count(self) -> int:
        """Return the reflection subset selected by the configured percentage."""
        n_available = len(getattr(self.structure, "hkl"))
        n_reflections = int(
            np.ceil((self.settings.reflection_percentage / 100.0) * n_available)
        )
        return min(n_reflections, n_available)

    def _has_restraints(self) -> bool:
        """Return whether the structure has configured or UI-applied restraints."""
        return bool(
            self.settings.restraints
            or self.structure.distance_restraints
            or self.structure.angle_restraints
            or self.structure.torsion_restraints
        )

    def _build_metadata(self) -> dict[str, Any]:
        """Select backends up front and record versions, seed and device."""
        requested_backend = (
            self.settings.backend.value
            if isinstance(self.settings.backend, Backend)
            else str(self.settings.backend)
        )
        backend_metadata = resolved_backend_metadata(
            self.settings,
            is_cuda=self.device.type == "cuda",
            triton_available=triton_available(),
            has_restraints=self._has_restraints(),
            strict=True,
        )
        return {
            "requested_backend": requested_backend,
            **backend_metadata,
            "torch_version": torch.__version__,
            "triton_version": triton_version(),
            "cuda_arch": cuda_arch(self.device),
            "seed": self.settings.seed,
            "device": str(self.device),
        }

    def _refresh_metadata(
        self, result_metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Refresh runner metadata for fused or compile fallbacks and return a copy."""
        reported = dict(result_metadata or {})
        core_state = backend_disable_state()
        combined_state = merge_disable_state(core_state, self.metadata, reported)
        resolved = resolved_backend_metadata(
            self.settings,
            is_cuda=self.device.type == "cuda",
            triton_available=triton_available(),
            has_restraints=self._has_restraints(),
            disable_state=combined_state,
        )
        reported_backends: dict[str, Any] = {
            key: reported[key]
            for key in ("geometry_backend", "intensities_backend")
            if key in reported and reported[key] is not None
        }
        if reported_backends:
            merged_backends = merge_backend_metadata([resolved, reported_backends])
            resolved["geometry_backend"] = merged_backends["geometry_backend"]
            resolved["intensities_backend"] = merged_backends["intensities_backend"]
            resolved["resolved_backend"] = merged_backends["resolved_backend"]
        combined_note = combine_fallback_notes(
            resolved.get("fallback_note"),
            reported.get("fallback_note"),
            self.metadata.get("fallback_note"),
        )
        if combined_note is not None:
            resolved["fallback_note"] = combined_note
        else:
            resolved.pop("fallback_note", None)
            self.metadata.pop("fallback_note", None)
        self.metadata.update(resolved)
        return dict(self.metadata)

    def _make_swarm(self) -> Swarm:
        """Construct a Swarm from the frozen run settings."""
        return Swarm(crystal=self.structure, settings=self.settings)

    def _initial_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Generate initial particle positions from the current swarm."""
        assert self.swarm is not None
        external, internal = self.swarm.get_initial_positions(mdb=self.request.mdb_file)
        return np.asarray(external), np.asarray(internal)

    def _dw_annealing_state(
        self,
        run_index: int,
        iteration: int,
        total_iterations: int,
        settings: Settings,
    ) -> dict[str, Any]:
        """Return per-iteration global DW annealing provenance and effective boost."""
        enabled = bool(settings.dw_annealing_enabled)
        active = bool(enabled and settings.include_dw_factors)
        start_sigma = float(settings.dw_annealing_start_sigma)
        end_sigma = float(settings.dw_annealing_end_sigma)
        start_boost = dw_boost_from_sigma(start_sigma)
        end_boost = dw_boost_from_sigma(end_sigma)
        progress = 0.0
        sigma = 0.0
        boost = 0.0
        final_sigma = 0.0
        final_boost = 0.0
        if active:
            progress = dw_annealing_progress(iteration, total_iterations)
            sigma = dw_annealing_sigma(
                start_sigma=start_sigma,
                end_sigma=end_sigma,
                schedule=str(settings.dw_annealing_schedule),
                iteration=iteration,
                n_iterations=total_iterations,
            )
            boost = dw_boost_from_sigma(sigma)
            final_sigma = end_sigma
            final_boost = end_boost
        state: dict[str, Any] = {
            "enabled": enabled,
            "active": active,
            "schedule": str(settings.dw_annealing_schedule),
            "start_sigma": start_sigma,
            "end_sigma": end_sigma,
            "start_boost": start_boost,
            "end_boost": end_boost,
            "run_index": int(run_index),
            "iteration": int(iteration),
            "n_iterations": int(total_iterations),
            "progress": float(progress),
            "sigma": float(sigma),
            "boost": float(boost),
            "final_sigma": float(final_sigma),
            "final_boost": float(final_boost),
        }
        if enabled and not settings.include_dw_factors:
            state["inactive_reason"] = "include_dw_factors_disabled"
        return state

    def _find_learning_rate(self, external: np.ndarray, internal: np.ndarray) -> float:
        """Run the configured learning-rate search, report results and return the rate."""
        end = len(external)
        if self.use_multi_gpu and self.settings.particle_division is not None:
            percentage = self.settings.particle_division[0][1] / 100.0
            end = int(np.ceil(len(external) * percentage))
            if end <= 0:
                raise ValueError(
                    "multi-GPU learning-rate search requires a positive particle "
                    "percentage for the first device split"
                )
        lr_dw_state = self._dw_annealing_state(
            0, 0, int(self.settings.n_GALLOP_iters), self.settings
        )
        with run_cache_scope():
            result = local_optimiser.find_learning_rate(
                self.structure,
                external=external[0:end],
                internal=internal[0:end],
                multiplication_factor=(
                    None if self.settings.find_lr_auto_mult else self.settings.mult
                ),
                min_lr=DEFAULT_LR_SEARCH_MIN_LOG10,
                max_lr=float(np.log10(DEFAULT_LR_SEARCH_MAX)),
                plot=False,
                logplot=False,
                settings=self.settings,
                n_reflections=self.n_reflections,
                device=self.device,
                profile=self.request.profile,
                step=self.request.step,
                save_trajectories=self.request.save_trajectories,
                use_progress_bar=False,
                verbose=False,
                progress_callback=self._report_local_progress,
                dw_annealing_boost=float(lr_dw_state["boost"]),
                **self._intensity_override_kwargs(),
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        search = LearningRateSweep(
            trial_values=np.asarray(result.trial_values),
            losses=np.asarray(result.losses),
            multiplication_factor=float(result.multiplication_factor),
            learning_rate=float(result.learning_rate),
        )
        self.learning_rate_search = search
        self._report_learning_rate(search)
        return search.learning_rate

    def _report_learning_rate(self, search: LearningRateSweep) -> None:
        """Forward a completed learning-rate search when the reporter provides the hook."""
        hook = getattr(self.reporter, "learning_rate", None)
        if callable(hook):
            hook(search)

    def _report_phase(self, phase: str) -> None:
        """Forward a phase transition when the reporter provides the optional hook."""
        hook = getattr(self.reporter, "phase", None)
        if callable(hook):
            hook(phase)

    def _report_local_progress(
        self, iteration: int, total_iterations: int, min_chisqd: float
    ) -> None:
        """Forward a local-optimiser progress sample when the reporter provides the hook."""
        hook = getattr(self.reporter, "local_progress", None)
        if callable(hook):
            hook(iteration, total_iterations, min_chisqd)

    def _optimise_iteration(
        self,
        iteration: int,
        external: np.ndarray,
        internal: np.ndarray,
        settings: Settings,
        start_time: float,
        pool: Any,
        dw_annealing_boost: float = 0.0,
        dw_annealing_final_boost: float = 0.0,
    ) -> RunResult:
        """Run one local-minimisation iteration on the single- or multi-GPU path."""
        if self.use_multi_gpu:
            backend = self.multi_gpu_backend
            if backend is None:
                raise RuntimeError("multi-GPU backend has not been initialised")
            return backend.minimise(
                iteration,
                self.structure,
                external,
                internal,
                settings,
                pool=pool,
                start_time=start_time,
                dw_annealing_boost=dw_annealing_boost,
                dw_annealing_final_boost=dw_annealing_final_boost,
            )
        return local_optimiser.minimise(
            self.structure,
            external=external,
            internal=internal,
            settings=settings,
            n_reflections=self.n_reflections,
            device=self.device,
            dtype=torch.float32,
            learning_rate=self.learning_rate,
            n_iterations=settings.n_LO_iters,
            n_cooldown=settings.n_cooldown,
            learning_rate_schedule=settings.learning_rate_schedule,
            optimizer=settings.optim,
            loss=settings.loss,
            include_dw_factors=settings.include_dw_factors,
            dw_annealing_boost=dw_annealing_boost,
            dw_annealing_final_boost=dw_annealing_final_boost,
            torsion_shadowing=settings.torsion_shadowing,
            Z_prime=settings.Z_prime,
            restraint_weight_type=settings.restraint_weight_type,
            include_PO=settings.include_PO,
            po_axis=settings.PO_axis,
            profile=self.request.profile,
            step=self.request.step,
            save_trajectories=self.request.save_trajectories,
            save_cif=self.request.save_cif,
            run=iteration,
            start_time=start_time,
            use_progress_bar=self.request.use_progress_bar,
            verbose=self.request.verbose,
            progress_callback=self._report_local_progress,
            **self._intensity_override_kwargs(),
        )

    def run(self) -> RunResult:
        """Execute all configured GALLOP runs and iterations and return the last result."""
        self.prepare_tuning()
        if self.settings.seed != -1:
            seed_everything(self.settings.seed, change_backend=False)
        self.results = []
        self.swarm = self._make_swarm()
        external, internal = self._initial_positions()
        total_runs = int(self.settings.n_GALLOP_runs)
        total_iterations = int(self.settings.n_GALLOP_iters)
        initial_dw_state = self._dw_annealing_state(
            0, 0, total_iterations, self.settings
        )
        self.metadata["dw_annealing"] = initial_dw_state
        if initial_dw_state["enabled"] and not initial_dw_state["active"]:
            logger.warning(
                "DW annealing is enabled but include_dw_factors is disabled; "
                "the annealing boost is a no-op"
            )
        if self.settings.find_lr:
            self._report_phase("learning_rate")
            self.learning_rate = self._find_learning_rate(external, internal)
        else:
            self.learning_rate = self.settings.lr
        if self.use_multi_gpu:
            self.multi_gpu_backend = MultiGpuBackend(
                devices=tuple(
                    (int(gpu), float(weight))
                    for gpu, weight in (self.settings.particle_division or ())
                ),
                n_reflections=self.n_reflections,
                dtype=torch.float32,
                learning_rate=self.learning_rate,
                save_trajectories=self.request.save_trajectories,
                profile=self.request.profile,
                step=self.request.step,
                use_progress_bar=self.request.use_progress_bar,
                verbose=self.request.verbose,
                save_cif=self.request.save_cif,
            )
        else:
            self.multi_gpu_backend = None
        self._report_phase("running")
        last_result: RunResult | None = None
        for run_index in range(total_runs):
            if run_index > 0:
                self.swarm = self._make_swarm()
                external, internal = self._initial_positions()
            torsion_shadowing = self.settings.torsion_shadowing
            current_settings = self.settings
            run_start_time = time.time()
            run_results: list[RunResult] = []
            pool: Any = None
            if self.multi_gpu_backend is not None:
                context = mp.get_context("spawn")
                pool = context.Pool(processes=len(self.multi_gpu_backend.devices))
            try:
                with run_cache_scope():
                    for iteration in range(total_iterations):
                        self._report(
                            run_index,
                            total_runs,
                            iteration,
                            total_iterations,
                            result=None,
                            start_time=run_start_time,
                        )
                        dw_state = self._dw_annealing_state(
                            run_index,
                            iteration,
                            total_iterations,
                            current_settings,
                        )
                        if dw_state["active"]:
                            logger.info(
                                "Run %d iteration %d/%d: global DW annealing sigma %.6g Å, objective boost %.6g Å², final sigma %.6g Å, final FOM boost %.6g Å² (%s schedule)",
                                run_index + 1,
                                iteration + 1,
                                total_iterations,
                                float(dw_state["sigma"]),
                                float(dw_state["boost"]),
                                float(dw_state["final_sigma"]),
                                float(dw_state["final_boost"]),
                                dw_state["schedule"],
                            )
                        try:
                            result = self._optimise_iteration(
                                iteration,
                                external,
                                internal,
                                current_settings,
                                run_start_time,
                                pool,
                                dw_annealing_boost=float(dw_state["boost"]),
                                dw_annealing_final_boost=float(dw_state["final_boost"]),
                            )
                        except RuntimeError as exc:
                            if is_out_of_memory_error(exc):
                                self.reporter.warn(
                                    f"GPU out of memory during optimisation: {exc}"
                                )
                            else:
                                self.reporter.warn(f"Optimisation failed: {exc}")
                            raise
                        result.metadata["dw_annealing"] = dw_state
                        result.metadata["dw_annealing_sigma"] = float(dw_state["sigma"])
                        result.metadata["dw_annealing_boost"] = float(dw_state["boost"])
                        result.metadata["dw_annealing_final_sigma"] = float(
                            dw_state["final_sigma"]
                        )
                        result.metadata["dw_annealing_final_boost"] = float(
                            dw_state["final_boost"]
                        )
                        self.metadata["dw_annealing"] = dw_state
                        result.metadata.update(self._refresh_metadata(result.metadata))
                        run_results.append(result)
                        last_result = result
                        self._report(
                            run_index,
                            total_runs,
                            iteration,
                            total_iterations,
                            result=result,
                            start_time=run_start_time,
                        )
                        swarm = self.swarm
                        if swarm is None:
                            raise RuntimeError("swarm has not been initialised")
                        external, internal = swarm.update_position(
                            result=result, verbose=False
                        )
                        external = np.asarray(external)
                        internal = np.asarray(internal)
                        self._maybe_randomise_worst(
                            swarm, iteration, external, internal
                        )
                        torsion_shadowing, current_settings = (
                            self._maybe_finish_torsion_shadowing(
                                iteration,
                                torsion_shadowing,
                                current_settings,
                                internal,
                            )
                        )
            finally:
                if pool is not None:
                    pool.close()
                    pool.join()
            self.results.append(run_results)
        if last_result is None:
            raise RuntimeError("Runner completed no optimisation iterations")
        return last_result

    def _maybe_randomise_worst(
        self,
        swarm: Swarm,
        iteration: int,
        external: np.ndarray,
        internal: np.ndarray,
    ) -> None:
        """Randomise the worst swarm particles when the configured cadence triggers."""
        if not self.settings.randomise_worst:
            return
        if (iteration + 1) % self.settings.randomise_freq != 0:
            return
        percentage = self.settings.randomise_percentage / 100.0
        if percentage <= 0.0:
            return
        best_chisqd = swarm.best_chisqd
        velocity = swarm.velocity
        if best_chisqd is None or velocity is None:
            raise RuntimeError("swarm has no state before randomise-worst")
        threshold = np.percentile(best_chisqd, 100.0 - percentage)
        to_randomise = best_chisqd >= threshold
        external[to_randomise] = np.random.uniform(
            -1.0, 1.0, size=external[to_randomise].shape
        )
        internal[to_randomise] = np.random.uniform(
            -np.pi,
            np.pi,
            size=internal[to_randomise].shape,
        )
        best_chisqd[to_randomise] = np.inf
        velocity[to_randomise] *= 0

    def _maybe_finish_torsion_shadowing(
        self,
        iteration: int,
        torsion_shadowing: bool,
        current_settings: Settings,
        internal: np.ndarray,
    ) -> tuple[bool, Settings]:
        """Disable torsion shadowing after its configured iterations and perturb torsions."""
        if torsion_shadowing and (iteration + 1) == self.settings.shadow_iters:
            internal += np.random.uniform(
                -TORSION_SHADOW_PERTURBATION_RAD,
                TORSION_SHADOW_PERTURBATION_RAD,
                size=internal.shape,
            )
            return False, replace(current_settings, torsion_shadowing=False)
        return torsion_shadowing, current_settings

    def _report(
        self,
        run_index: int,
        total_runs: int,
        iteration: int,
        total_iterations: int,
        result: RunResult | None,
        start_time: float,
    ) -> None:
        """Send one structured progress update to the configured reporter."""
        update = ProgressUpdate(
            run_index=run_index,
            total_runs=total_runs,
            iteration=iteration,
            total_iterations=total_iterations,
            message=(
                f"Run {run_index + 1} of {total_runs}, "
                f"GALLOP iteration {iteration + 1} of {total_iterations}"
            ),
            result=result,
            elapsed_seconds=time.time() - start_time,
        )
        self.reporter.progress(update)

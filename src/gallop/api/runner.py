"""Top-level orchestration loop for programmatic GALLOP runs."""

from __future__ import annotations

import importlib.metadata
import logging
import multiprocessing as mp
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from gallop.api.metadata import (
    backend_disable_state,
    combine_fallback_notes,
    merge_backend_metadata,
    resolved_backend_metadata,
)
from gallop.api.multigpu import MultiGpuBackend
from gallop.api.results import RunResult, run_settings_to_settings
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
from gallop.optim.seeding import seed_everything
from gallop.optim.settings import Settings
from gallop.optim.swarm import Swarm

logger = logging.getLogger(__name__)

_TOLERANCES = {
    "geometry_relative": 1e-5,
    "intensity_relative": 2e-4,
    "chisqd_relative": 1e-6,
    "weighted_gradient_relative": 5e-5,
}


@dataclass(frozen=True, slots=True)
class ProgressUpdate:
    """Progress payload sent to a Reporter before and after one optimisation iteration."""

    run_index: int
    total_runs: int
    iteration: int
    total_iterations: int
    message: str
    result: RunResult | None = None
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class LearningRateSearch:
    """Completed learning-rate sweep payload sent to a Reporter."""

    trial_values: np.ndarray
    losses: np.ndarray
    multiplication_factor: float
    learning_rate: float


@runtime_checkable
class Reporter(Protocol):
    """Progress and warning callbacks for Runner.

    Reporters may additionally implement the optional ``local_progress`` and
    ``learning_rate`` hooks; Runner calls those hooks only when they exist on
    the supplied reporter object.
    """

    def progress(self, update: ProgressUpdate) -> None:
        """Receive a progress or iteration-completion update."""

    def warn(self, message: str) -> None:
        """Receive a non-fatal warning message."""


class NullReporter:
    """Default reporter that logs warnings and ignores progress updates."""

    def progress(self, update: ProgressUpdate) -> None:
        """Ignore a progress update."""
        del update

    def warn(self, message: str) -> None:
        """Log a warning message."""
        logger.warning("%s", message)

    def local_progress(
        self, iteration: int, total_iterations: int, min_chisqd: float
    ) -> None:
        """Ignore a local-optimiser progress update."""
        del iteration, total_iterations, min_chisqd

    def learning_rate(self, result: LearningRateSearch) -> None:
        """Ignore a completed learning-rate search."""
        del result


def is_out_of_memory_error(exc: BaseException) -> bool:
    """Return whether an exception represents a CUDA or GPU out-of-memory failure.

    Native ``torch.cuda.OutOfMemoryError`` instances are classified directly;
    the message check keeps older ``RuntimeError`` messages from CUDA drivers
    and user code classified as memory guidance rather than unknown errors.
    """
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        "out of memory" in str(exc).lower()
    )


def _triton_version() -> str:
    """Return the installed Triton package version, or 'absent'."""
    try:
        return importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def _cuda_arch(device: torch.device) -> str:
    """Return the CUDA compute-capability label for a device, or 'cpu'."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return "cpu"
    index = 0 if device.index is None else int(device.index)
    major, minor = torch.cuda.get_device_capability(index)
    return f"sm_{major}{minor}"


class Runner:
    """Own the GALLOP run loop, backend selection, reporting and per-run caches."""

    def __init__(
        self,
        request: RunRequest,
        reporter: Reporter | None = None,
    ) -> None:
        """Validate the request, construct the structure and resolve run settings."""
        self.request = request
        self.reporter: Reporter = reporter if reporter is not None else NullReporter()
        self.settings: Settings = run_settings_to_settings(request.settings)
        self.structure: Crystal = self._build_structure()
        self.swarm: Swarm | None = None
        self.device: torch.device = self._resolve_device()
        self.use_multi_gpu: bool = self._uses_multi_gpu()
        self.multi_gpu_backend: MultiGpuBackend | None = None
        self.n_reflections: int = self._reflection_count()
        self.learning_rate: float = self.settings.lr
        self.learning_rate_search: LearningRateSearch | None = None
        self.metadata: dict[str, Any] = self._build_metadata()
        self._baseline_fused_stages: tuple[bool, bool] = (
            self._resolve_baseline_fused_stages()
        )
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
        for zmatrix_file in sorted(self.request.zmatrices):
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
        """Select backends up front and record versions, seed, device and tolerances."""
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
            "triton_version": _triton_version(),
            "cuda_arch": _cuda_arch(self.device),
            "seed": self.settings.seed,
            "device": str(self.device),
            "tolerances": dict(_TOLERANCES),
        }

    def _resolve_baseline_fused_stages(self) -> tuple[bool, bool]:
        """Return whether geometry and intensity select fused with no disable flags."""
        baseline = resolved_backend_metadata(
            self.settings,
            is_cuda=self.device.type == "cuda",
            triton_available=triton_available(),
            has_restraints=False,
            disable_state={flag: False for flag in backend_disable_state()},
        )
        return (
            baseline["geometry_backend"] == Backend.FUSED.value,
            baseline["intensities_backend"] == Backend.FUSED.value,
        )

    def _refresh_metadata(
        self, result_metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Refresh runner metadata for fused or compile fallbacks and return a copy."""
        reported = dict(result_metadata or {})
        core_state = backend_disable_state()
        combined_state = {
            "geometry_fused_disabled": bool(
                core_state["geometry_fused_disabled"]
                or self.metadata.get("geometry_fused_disabled")
                or reported.get("geometry_fused_disabled")
            ),
            "intensities_fused_disabled": bool(
                core_state["intensities_fused_disabled"]
                or self.metadata.get("intensities_fused_disabled")
                or reported.get("intensities_fused_disabled")
            ),
            "restraints_fused_disabled": bool(
                core_state["restraints_fused_disabled"]
                or self.metadata.get("restraints_fused_disabled")
                or reported.get("restraints_fused_disabled")
            ),
            "compile_disabled": bool(
                core_state["compile_disabled"]
                or self.metadata.get("compile_disabled")
                or reported.get("compile_disabled")
            ),
        }
        if reported.get("fused_disabled"):
            # Legacy metadata only reports the umbrella flag, so infer each
            # affected stage from the pre-disable capability unless that stage
            # reported fused or carried its own precise disable flag.
            baseline_geometry, baseline_intensity = self._baseline_fused_stages
            geometry_reported = reported.get("geometry_backend")
            if (
                baseline_geometry
                and "geometry_fused_disabled" not in reported
                and not combined_state["geometry_fused_disabled"]
                and geometry_reported != Backend.FUSED.value
            ):
                combined_state["geometry_fused_disabled"] = True
            intensity_reported = reported.get("intensities_backend")
            if (
                baseline_intensity
                and "intensities_fused_disabled" not in reported
                and not combined_state["intensities_fused_disabled"]
                and intensity_reported != Backend.FUSED.value
            ):
                combined_state["intensities_fused_disabled"] = True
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
        settings = self.settings
        inertia: str | float = (
            settings.inertia
            if settings.inertia_type == "constant"
            else settings.inertia_type
        )
        return Swarm(
            Crystal=self.structure,
            settings=settings,
            n_particles=int(settings.swarm_size * settings.n_swarms),
            n_swarms=int(settings.n_swarms),
            global_update=settings.global_update,
            global_update_freq=settings.global_update_freq,
            inertia_bounds=settings.inertia_bounds,
            inertia=inertia,
            c1=settings.c1,
            c2=settings.c2,
            limit_velocity=settings.limit_velocity,
            vmax=settings.vmax,
        )

    def _initial_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Generate initial particle positions from the current swarm."""
        assert self.swarm is not None
        external, internal = self.swarm.get_initial_positions(MDB=self.request.mdb_file)
        return np.asarray(external), np.asarray(internal)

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
        with run_cache_scope():
            result = local_optimiser.find_learning_rate(
                self.structure,
                external=external[0:end],
                internal=internal[0:end],
                multiplication_factor=(
                    None if self.settings.find_lr_auto_mult else self.settings.mult
                ),
                min_lr=-4,
                max_lr=float(np.log10(0.15)),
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
            )
        if result is None:
            raise RuntimeError("learning-rate search did not return an estimate")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        trial_values, losses, factor, learning_rate = result
        search = LearningRateSearch(
            trial_values=np.asarray(trial_values),
            losses=np.asarray(losses),
            multiplication_factor=float(factor),
            learning_rate=float(learning_rate),
        )
        self.learning_rate_search = search
        self._report_learning_rate(search)
        return search.learning_rate

    def _report_learning_rate(self, search: LearningRateSearch) -> None:
        """Forward a completed learning-rate search when the reporter provides the hook."""
        hook = getattr(self.reporter, "learning_rate", None)
        if callable(hook):
            hook(search)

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
            torsion_shadowing=settings.torsion_shadowing,
            Z_prime=settings.Z_prime,
            restraint_weight_type=settings.restraint_weight_type,
            include_PO=settings.include_PO,
            PO_axis=settings.PO_axis,
            profile=self.request.profile,
            step=self.request.step,
            save_trajectories=self.request.save_trajectories,
            save_CIF=self.request.save_cif,
            run=iteration,
            start_time=start_time,
            use_progress_bar=self.request.use_progress_bar,
            verbose=self.request.verbose,
            progress_callback=self._report_local_progress,
        )

    def run(self) -> RunResult:
        """Execute all configured GALLOP runs and iterations and return the last result."""
        if self.settings.seed != -1:
            seed_everything(self.settings.seed, change_backend=False)
        self.results = []
        self.swarm = self._make_swarm()
        external, internal = self._initial_positions()
        self.learning_rate = (
            self._find_learning_rate(external, internal)
            if self.settings.find_lr
            else self.settings.lr
        )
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
        last_result: RunResult | None = None
        total_runs = int(self.settings.n_GALLOP_runs)
        total_iterations = int(self.settings.n_GALLOP_iters)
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
                        try:
                            result = self._optimise_iteration(
                                iteration,
                                external,
                                internal,
                                current_settings,
                                run_start_time,
                                pool,
                            )
                        except RuntimeError as exc:
                            if is_out_of_memory_error(exc):
                                self.reporter.warn(
                                    f"GPU out of memory during optimisation: {exc}"
                                )
                            else:
                                self.reporter.warn(f"Optimisation failed: {exc}")
                            raise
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
                        if self.settings.randomise_worst and (
                            (iteration + 1) % self.settings.randomise_freq == 0
                        ):
                            percentage = self.settings.randomise_percentage / 100.0
                            if percentage > 0.0:
                                best_chisqd = swarm.best_chisqd
                                velocity = swarm.velocity
                                if best_chisqd is None or velocity is None:
                                    raise RuntimeError(
                                        "swarm has no state before randomise-worst"
                                    )
                                threshold = np.percentile(
                                    best_chisqd, 100.0 - percentage
                                )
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
                        if (
                            iteration + 1
                        ) == self.settings.shadow_iters and torsion_shadowing:
                            torsion_shadowing = False
                            current_settings = replace(
                                current_settings, torsion_shadowing=False
                            )
                            internal += np.random.uniform(
                                -0.157, 0.157, size=internal.shape
                            )
            finally:
                if pool is not None:
                    pool.close()
                    pool.join()
            self.results.append(run_results)
        if last_result is None:
            raise RuntimeError("Runner completed no optimisation iterations")
        return last_result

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

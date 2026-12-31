"""Typed multi-GPU execution backend for local particle minimisation."""

from __future__ import annotations

import math
import multiprocessing as mp
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch

from gallop import optim
from gallop.api.metadata import merge_backend_metadata, resolved_backend_metadata
from gallop.core import crystal
from gallop.core.backends import triton_available
from gallop.core.crystal import Crystal
from gallop.core.device import resolve_device
from gallop.io.results import write_best_result_cif
from gallop.optim.settings import Settings
from gallop.result import RunResult

__all__ = [
    "GpuResult",
    "GpuTask",
    "MultiGpuBackend",
    "WorkerCallback",
    "WorkerConfig",
    "run_gpu_worker",
]


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Picklable configuration passed from the parent process to a GPU worker.

    The structure is carried as its serialised attribute dictionary so every
    worker rebuilds its own ``Crystal`` and backend caches instead of receiving
    closure state, live objects or cache handles across the spawn boundary.
    """

    structure_attributes: dict[str, Any]
    settings: Settings
    n_reflections: int | None = None
    dtype: torch.dtype = torch.float32
    learning_rate: float | np.ndarray | None = None
    save_trajectories: bool = False
    profile: bool = False
    step: int = 1
    use_progress_bar: bool = False
    verbose: bool = False
    dw_annealing_boost: float | None = None
    dw_annealing_final_boost: float | None = None


@dataclass(frozen=True, slots=True)
class GpuTask:
    """Picklable work item for one GPU worker's contiguous particle slice."""

    gpu: int
    external: np.ndarray
    internal: np.ndarray
    config: WorkerConfig


@dataclass(frozen=True, slots=True)
class GpuResult:
    """Result returned by one GPU worker, tagged with its device id."""

    gpu: int
    result: RunResult


WorkerCallback = Callable[[GpuTask], GpuResult]


def run_gpu_worker(task: GpuTask) -> GpuResult:
    """Run one particle slice on its assigned CUDA device in a worker process.

    This module-level function is the default picklable worker callback. It
    reconstructs the structure from the task's serialised attributes, runs the
    local minimiser on ``cuda:<gpu>`` and releases the device cache afterwards.
    """
    structure = crystal.Crystal()
    structure.from_json(task.config.structure_attributes, is_json=False)
    result = optim.local.minimise(
        structure,
        external=task.external,
        internal=task.internal,
        settings=task.config.settings,
        device=resolve_device(f"cuda:{task.gpu}"),
        dtype=task.config.dtype,
        n_reflections=task.config.n_reflections,
        learning_rate=task.config.learning_rate,
        save_trajectories=task.config.save_trajectories,
        save_cif=False,
        use_progress_bar=task.config.use_progress_bar,
        verbose=task.config.verbose,
        profile=task.config.profile,
        step=task.config.step,
        dw_annealing_boost=task.config.dw_annealing_boost,
        dw_annealing_final_boost=task.config.dw_annealing_final_boost,
    )
    has_restraints = bool(
        task.config.settings.restraints
        or getattr(structure, "distance_restraints", ())
        or getattr(structure, "angle_restraints", ())
        or getattr(structure, "torsion_restraints", ())
    )
    result.metadata.update(
        resolved_backend_metadata(
            task.config.settings,
            is_cuda=True,
            triton_available=triton_available(),
            has_restraints=has_restraints,
        )
    )
    torch.cuda.empty_cache()
    return GpuResult(gpu=task.gpu, result=result)


def _select_profile_result(results: Sequence[RunResult]) -> RunResult | None:
    """Return the result carrying the lowest profile chi-squared, if any."""
    best: RunResult | None = None
    best_value = np.inf
    for result in results:
        if result.profile_chisqd is None:
            continue
        value = float(result.profile_chisqd)
        if value < best_value:
            best_value = value
            best = result
    return best


def _merge_results(slices: Sequence[GpuResult], iteration: int) -> RunResult:
    """Merge per-device typed results into one RunResult in device order."""
    if not slices:
        raise ValueError("cannot merge results from an empty GPU split")
    results = [item.result for item in slices]
    merged = RunResult(
        external=np.vstack([result.external for result in results]),
        internal=np.vstack([result.internal for result in results]),
        chisqd=np.hstack([result.chisqd for result in results]),
        iteration=iteration,
    )
    best_values = [
        float(result.best_chisqd_with_h)
        for result in results
        if result.best_chisqd_with_h is not None
    ]
    if best_values:
        merged.best_chisqd_with_h = min(best_values)
    best_profile = _select_profile_result(results)
    if best_profile is not None:
        merged.profile_chisqd = best_profile.profile_chisqd
        merged.calculated_profile = best_profile.calculated_profile
    po_results = [result for result in results if result.po_axis is not None]
    if po_results:
        merged.po_axis = po_results[0].po_axis
        md_factors = [
            result.md_factor for result in po_results if result.md_factor is not None
        ]
        if md_factors:
            merged.md_factor = np.vstack(md_factors)
    if all(result.losses is not None for result in results):
        merged.losses = np.sum(
            [np.asarray(result.losses) for result in results], axis=0
        )
    if all(result.gradients is not None for result in results):
        first_gradients = results[0].gradients
        if first_gradients is not None and all(
            len(result.gradients or []) == len(first_gradients) for result in results
        ):
            merged_gradients: list[list[np.ndarray]] = []
            for frame_index in range(len(first_gradients)):
                external = np.vstack(
                    [
                        np.asarray(result.gradients[frame_index][0])
                        for result in results
                        if result.gradients is not None
                    ]
                )
                internal = np.vstack(
                    [
                        np.asarray(result.gradients[frame_index][1])
                        for result in results
                        if result.gradients is not None
                    ]
                )
                merged_gradients.append([external, internal])
            merged.gradients = merged_gradients
    if all(result.trajectories is not None for result in results):
        first_trajectories = results[0].trajectories
        if first_trajectories is not None and all(
            len(result.trajectories or []) == len(first_trajectories)
            for result in results
        ):
            merged_trajectories: list[list[Any]] = []
            for frame_index in range(len(first_trajectories)):
                external = np.vstack(
                    [
                        np.asarray(result.trajectories[frame_index][0])
                        for result in results
                        if result.trajectories is not None
                    ]
                )
                internal = np.vstack(
                    [
                        np.asarray(result.trajectories[frame_index][1])
                        for result in results
                        if result.trajectories is not None
                    ]
                )
                chisqd = np.hstack(
                    [
                        np.asarray(result.trajectories[frame_index][2])
                        for result in results
                        if result.trajectories is not None
                    ]
                )
                loss = sum(
                    np.asarray(result.trajectories[frame_index][3])
                    for result in results
                    if result.trajectories is not None
                )
                merged_trajectories.append([external, internal, chisqd, loss])
            merged.trajectories = merged_trajectories
    merged.metadata.update(
        merge_backend_metadata([result.metadata for result in results])
    )
    return merged


@dataclass(frozen=True, slots=True)
class MultiGpuBackend:
    """Execution backend splitting one local-minimisation iteration across GPUs.

    The backend holds only picklable configuration and a module-level worker
    callback. The parent process serialises the structure once per iteration,
    slices the particle arrays, maps the tasks across the supplied or owned
    spawn pool and merges the returned ``RunResult`` objects in device order.
    """

    devices: tuple[tuple[int, float], ...]
    n_reflections: int | None = None
    dtype: torch.dtype = torch.float32
    learning_rate: float | np.ndarray | None = None
    save_trajectories: bool = False
    profile: bool = False
    step: int = 1
    use_progress_bar: bool = False
    verbose: bool = False
    save_cif: bool = True
    worker: WorkerCallback = run_gpu_worker

    def __post_init__(self) -> None:
        """Reject empty splits, non-positive weights or weights that do not total 100."""
        if not self.devices:
            raise ValueError("multi-GPU backend requires at least one device split")
        if any(
            not math.isfinite(weight) or weight <= 0.0 for _gpu, weight in self.devices
        ):
            raise ValueError("multi-GPU device weights must be finite and positive")
        total = sum(weight for _gpu, weight in self.devices)
        if not math.isfinite(total) or abs(total - 100.0) > 1e-6:
            raise ValueError(f"multi-GPU device weights must sum to 100, got {total}")

    def build_tasks(
        self,
        structure: Crystal,
        external: np.ndarray,
        internal: np.ndarray,
        settings: Settings,
        dw_annealing_boost: float | None = None,
        dw_annealing_final_boost: float | None = None,
    ) -> list[GpuTask]:
        """Split particles across devices into picklable worker tasks."""
        structure_attributes = cast(
            dict[str, Any], structure.to_json(return_json=False)
        )
        n_particles = int(external.shape[0])
        n_devices = len(self.devices)
        if n_particles < n_devices:
            raise ValueError(
                f"multi-GPU split requires at least {n_devices} particles for "
                f"{n_devices} device(s), got {n_particles}"
            )
        tasks: list[GpuTask] = []
        start = 0
        for index, (gpu_value, percentage_value) in enumerate(self.devices):
            gpu = int(gpu_value)
            percentage = float(percentage_value) / 100.0
            remaining_devices = n_devices - index - 1
            max_end = n_particles - remaining_devices
            end = start + int(np.ceil(percentage * n_particles))
            end = max(start + 1, min(end, max_end))
            tasks.append(
                GpuTask(
                    gpu=gpu,
                    external=external[start:end],
                    internal=internal[start:end],
                    config=WorkerConfig(
                        structure_attributes=structure_attributes,
                        settings=settings,
                        n_reflections=self.n_reflections,
                        dtype=self.dtype,
                        learning_rate=self.learning_rate,
                        save_trajectories=self.save_trajectories,
                        profile=self.profile,
                        step=self.step,
                        use_progress_bar=self.use_progress_bar and index == 0,
                        verbose=self.verbose,
                        dw_annealing_boost=dw_annealing_boost,
                        dw_annealing_final_boost=dw_annealing_final_boost,
                    ),
                )
            )
            start = end
        return tasks

    def minimise(
        self,
        iteration: int,
        structure: Crystal,
        external: np.ndarray,
        internal: np.ndarray,
        settings: Settings,
        *,
        pool: Any = None,
        start_time: float | None = None,
        dw_annealing_boost: float | None = None,
        dw_annealing_final_boost: float | None = None,
    ) -> RunResult:
        """Run one iteration across GPUs, merge typed results and write the best CIF."""
        tasks = self.build_tasks(
            structure,
            external,
            internal,
            settings,
            dw_annealing_boost=dw_annealing_boost,
            dw_annealing_final_boost=dw_annealing_final_boost,
        )
        if start_time is None:
            start_time = time.time()
        owns_pool = pool is None
        if pool is None:
            pool = mp.get_context("spawn").Pool(processes=len(self.devices))
        try:
            slices = list(pool.map(self.worker, tasks))
        finally:
            if owns_pool:
                pool.close()
                pool.join()
        if [item.gpu for item in slices] != [task.gpu for task in tasks]:
            raise RuntimeError("GPU worker results do not match the requested split")
        merged = _merge_results(slices, iteration)
        if self.save_cif:
            write_best_result_cif(structure, merged, start_time, self.n_reflections)
        return merged

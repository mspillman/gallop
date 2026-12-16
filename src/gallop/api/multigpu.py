"""Multi-GPU local-minimisation helpers using typed settings and results."""

from __future__ import annotations

import multiprocessing as mp
import time
from typing import Any

import numpy as np
import torch

from gallop import optim
from gallop.api.results import RunResult
from gallop.core import crystal
from gallop.optim.settings import Settings
from gallop.report.cif import save_CIF_of_best_result


def multiGPU(
    GPU: int,
    start: int,
    end: int,
    external: np.ndarray,
    internal: np.ndarray,
    structure_files: Any,
    settings: Settings,
    n_reflections: int | None = None,
    dtype: Any = torch.float32,
    learning_rate: float | np.ndarray | None = None,
    save_trajectories: bool = False,
    profile: bool = False,
    step: int = 1,
    use_progress_bar: bool = False,
    verbose: bool = False,
) -> dict[int, RunResult]:
    """Run one particle slice on a GPU worker and return its typed result keyed by GPU."""
    temp_struct = crystal.Crystal()
    temp_struct.from_json(structure_files, is_json=False)
    result = optim.local.minimise(
        temp_struct,
        external=external[start:end],
        internal=internal[start:end],
        settings=settings,
        device=torch.device(f"cuda:{GPU}"),
        dtype=dtype,
        n_reflections=n_reflections,
        learning_rate=learning_rate,
        save_trajectories=save_trajectories,
        save_CIF=False,
        streamlit=False,
        use_progress_bar=use_progress_bar,
        verbose=verbose,
        profile=profile,
        step=step,
    )
    torch.cuda.empty_cache()
    return {GPU: result}


def _merge_results(
    combined: dict[int, RunResult], devices: list[int], iteration: int
) -> RunResult:
    """Merge per-GPU typed results into one RunResult in device order."""
    merged = RunResult(
        external=np.vstack([combined[gpu].external for gpu in devices]),
        internal=np.vstack([combined[gpu].internal for gpu in devices]),
        chisqd=np.hstack([combined[gpu].chisqd for gpu in devices]),
        iteration=iteration,
    )
    best_values = [
        combined[gpu].best_chisqd_with_h
        for gpu in devices
        if combined[gpu].best_chisqd_with_h is not None
    ]
    if best_values:
        merged.best_chisqd_with_h = min(float(value) for value in best_values)
    profile_results = [
        combined[gpu] for gpu in devices if combined[gpu].profile_chisqd is not None
    ]
    if profile_results:
        best_profile = min(profile_results, key=lambda item: float(item.profile_chisqd))
        merged.profile_chisqd = best_profile.profile_chisqd
        merged.calculated_profile = best_profile.calculated_profile
    po_results = [combined[gpu] for gpu in devices if combined[gpu].po_axis is not None]
    if po_results:
        merged.po_axis = po_results[0].po_axis
        md_factors = [
            item.md_factor for item in po_results if item.md_factor is not None
        ]
        if md_factors:
            merged.md_factor = np.vstack(md_factors)
    return merged


def minimise(
    iteration: int,
    struct: Any,
    swarm: Any,
    external: np.ndarray,
    internal: np.ndarray,
    GPU_split: list[list[float]],
    settings: Settings,
    *,
    n_reflections: int | None = None,
    dtype: Any = torch.float32,
    learning_rate: float | np.ndarray | None = None,
    save_trajectories: bool = False,
    profile: bool = False,
    step: int = 1,
    pool: Any = None,
    start_time: float | None = None,
) -> RunResult:
    """Split one local-minimisation iteration across GPUs and merge typed results."""
    structure_files = struct.to_json(return_json=False)
    worker_args: list[tuple[Any, ...]] = []
    devices: list[int] = []
    end = 0
    for index, (gpu_value, percentage_value) in enumerate(GPU_split):
        gpuid = int(gpu_value)
        devices.append(gpuid)
        percentage = float(percentage_value) / 100.0
        if index == 0:
            start = 0
            end = int(np.ceil(percentage * swarm.n_particles))
        else:
            start = end
            end = start + int(np.ceil(percentage * swarm.n_particles))
        worker_args.append(
            (
                gpuid,
                start,
                end,
                external,
                internal,
                structure_files,
                settings,
                n_reflections,
                dtype,
                learning_rate,
                save_trajectories,
                profile,
                step,
                index == 0,
                False,
            )
        )
    if start_time is None:
        start_time = time.time()
    owns_pool = pool is None
    if pool is None:
        pool = mp.Pool(processes=len(GPU_split))
    try:
        results = pool.starmap(multiGPU, worker_args)
    finally:
        if owns_pool:
            pool.close()
            pool.join()
    combined: dict[int, RunResult] = {}
    for result in results:
        combined.update(result)
    merged = _merge_results(combined, devices, iteration)
    save_CIF_of_best_result(struct, merged, start_time, n_reflections)
    return merged

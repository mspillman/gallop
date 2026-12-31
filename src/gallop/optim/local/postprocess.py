"""Post-processing stages for the local minimiser.

Recomputes best-particle reference outputs, DASH profile fields, saved arrays,
preferred-orientation data and the optional best-structure CIF.
"""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from gallop.core import chisqd as chisqd_core
from gallop.core import chisqd_inputs, geometry, intensities
from gallop.core.device import resolve_device
from gallop.io.results import write_best_result_cif
from gallop.optim.local.config import MinimiseConfig
from gallop.optim.local.loop import ForwardOutput, evaluate_chisqd
from gallop.optim.local.preparation import POTensors, PreparedRun
from gallop.result import RunResult

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal


def best_particle_reference(
    crystal: Crystal,
    result: RunResult,
    config: MinimiseConfig,
    po_tensors: POTensors | None,
) -> tuple[float, torch.Tensor]:
    """Recompute best-particle intensities and H-inclusive chi-squared on CPU."""
    model = config.model
    backend = config.backend
    best_mask = result.chisqd == result.chisqd.min()
    best_index = int(np.flatnonzero(best_mask)[0])
    ignore_H_setting = crystal.ignore_H_atoms
    best_crystal = copy.copy(crystal)
    best_crystal.ignore_H_atoms = False
    best_inputs = chisqd_inputs.build_chisqd_inputs(
        best_crystal,
        external=result.external[best_index].reshape(1, -1),
        internal=result.internal[best_index].reshape(1, -1),
        n_reflections=model.n_reflections,
        include_dw_factors=model.include_dw_factors,
        dw_annealing_boost=model.dw_annealing_final_boost,
        requires_grad=False,
        device=resolve_device("cpu"),
        dtype=model.dtype,
        verbose=False,
    )

    with torch.no_grad():
        best_asym = geometry.asymmetric_coords(
            best_inputs,
            backend="reference",
            triton_block_s=backend.triton_block_s,
        )
        best_intensities = intensities.calculate_intensities(
            best_inputs,
            best_asym,
            backend="reference",
            allow_compile=backend.allow_compile,
            compile_mode=backend.compile_mode,
        )
        if po_tensors is not None:
            best_intensities = intensities.apply_md_po_correction(
                best_intensities,
                po_tensors.cos_p.cpu(),
                po_tensors.sin_p.cpu(),
                po_tensors.factor[best_index].cpu().reshape(1, 1),
            )

    if ignore_H_setting or model.profile:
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


def dash_profile_fields(
    crystal: Crystal,
    result: RunResult,
    best_intensities: torch.Tensor,
    step: int = 1,
    n_reflections: int | None = None,
) -> None:
    """Populate the DASH rescaled profile chi-squared fields for the best particle."""
    if crystal.source is None or crystal.source.lower() != "dash":
        return
    if (
        not isinstance(crystal.profile, np.ndarray)
        or not isinstance(crystal.baseline_peaks, np.ndarray)
        or not isinstance(crystal.n_contributing_peaks, np.ndarray)
    ):
        raise ValueError(
            "DASH profile post-processing requires numpy profile, baseline_peaks "
            "and n_contributing_peaks arrays"
        )
    intensity_values = best_intensities.detach().cpu().numpy().reshape(-1)
    n_refl = int(intensity_values.shape[0])
    if n_reflections is not None:
        n_refl = min(n_refl, int(n_reflections), int(crystal.baseline_peaks.shape[0]))
    baseline = crystal.baseline_peaks[:n_refl]
    subset = crystal.n_contributing_peaks != 0
    profile_subset = crystal.profile[subset][::step]
    if profile_subset.shape[0] < 3:
        raise ValueError("profile post-processing requires at least 3 points")
    calc_profile_full = (intensity_values.reshape(n_refl, 1) * baseline).sum(axis=0)
    calc_profile = calc_profile_full[subset][::step]
    sum1 = calc_profile.sum()
    sum2 = profile_subset[:, 1].sum()
    rescale = sum2 / sum1
    profile_chisqd = (
        (profile_subset[:, 2] ** (-2))
        * (rescale * calc_profile - profile_subset[:, 1]) ** 2
    ).sum() / (profile_subset.shape[0] - 2)
    result.profile_chisqd = float(profile_chisqd)
    result.calculated_profile = rescale * calc_profile_full


def _final_dw_fom(
    crystal: Crystal,
    result: RunResult,
    config: MinimiseConfig,
    profile_tensors: dict[str, Any] | None,
    po_tensors: POTensors | None,
) -> np.ndarray:
    """Evaluate per-particle chi-squared on the final-DW baseline for PSO handoff."""
    model = config.model
    final_inputs = chisqd_inputs.build_chisqd_inputs(
        crystal,
        external=result.external,
        internal=result.internal,
        n_reflections=model.n_reflections,
        include_dw_factors=model.include_dw_factors,
        dw_annealing_boost=model.dw_annealing_final_boost,
        requires_grad=False,
        device=model.device,
        dtype=model.dtype,
        verbose=False,
    )
    with torch.no_grad():
        final_chisqd, _coords = evaluate_chisqd(
            final_inputs, profile_tensors, po_tensors, config
        )
    return np.asarray(final_chisqd.detach().cpu().numpy()).reshape(-1)


def postprocess_result(
    crystal: Crystal,
    config: MinimiseConfig,
    forward: ForwardOutput,
    prepared: PreparedRun,
) -> RunResult:
    """Attach reference H-inclusive/profile results, saved arrays, PO data and CIF."""
    model = config.model
    output = config.output
    result = forward.result
    po_tensors = prepared.po_tensors
    if not math.isclose(
        model.dw_annealing_final_boost,
        model.dw_annealing_boost,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        result.chisqd = _final_dw_fom(
            crystal, result, config, prepared.profile_tensors, po_tensors
        )
    best_chisqd_with_h, best_intensities = best_particle_reference(
        crystal, result, config, po_tensors
    )
    result.best_chisqd_with_h = best_chisqd_with_h
    result.metadata["dw_annealing_boost"] = float(model.dw_annealing_boost)
    result.metadata["dw_annealing_final_boost"] = float(model.dw_annealing_final_boost)
    dash_profile_fields(
        crystal,
        result,
        best_intensities,
        step=model.step,
        n_reflections=model.n_reflections,
    )
    if output.save_trajectories:
        result.trajectories = forward.trajectories
    if output.save_loss:
        result.losses = np.array(forward.losses)
    if output.save_grad:
        result.gradients = forward.gradients
    if po_tensors is not None:
        result.md_factor = po_tensors.factor.detach().cpu().numpy() ** 2
        result.po_axis = model.po_axis
    if output.save_cif:
        write_best_result_cif(crystal, result, forward.start_time, model.n_reflections)
    return result

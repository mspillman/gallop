"""Post-processing stages for the local minimiser.

Recomputes best-particle reference outputs, DASH profile fields, saved arrays,
preferred-orientation data and the optional best-structure CIF.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch

from gallop.core import chisqd as chisqd_core
from gallop.core import chisqd_inputs
from gallop.core import geometry
from gallop.core import intensities
from gallop.core.device import resolve_device
from gallop.io.results import write_best_result_cif
from gallop.optim.local_config import MinimiseConfig
from gallop.optim.local_loop import ForwardOutput
from gallop.optim.local_preparation import POTensors
from gallop.result import RunResult


def best_particle_reference(
    Crystal: Any,
    result: RunResult,
    config: MinimiseConfig,
    po_tensors: POTensors | None,
) -> tuple[float, torch.Tensor]:
    """Recompute best-particle intensities and H-inclusive chi-squared on CPU."""
    model = config.model
    backend = config.backend
    best_mask = result.chisqd == result.chisqd.min()
    best_index = int(np.flatnonzero(best_mask)[0])
    ignore_H_setting = Crystal.ignore_H_atoms
    best_crystal = copy.copy(Crystal)
    best_crystal.ignore_H_atoms = False
    best_inputs = chisqd_inputs.build_chisqd_inputs(
        best_crystal,
        external=result.external[best_index].reshape(1, -1),
        internal=result.internal[best_index].reshape(1, -1),
        n_reflections=model.n_reflections,
        include_dw_factors=model.include_dw_factors,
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
            best_intensities = intensities.apply_MD_PO_correction(
                best_intensities,
                po_tensors.cos_p.cpu(),
                po_tensors.sin_p.cpu(),
                po_tensors.factor[best_index].cpu().reshape(1, 1),
            )

    if ignore_H_setting:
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
    Crystal: Any,
    result: RunResult,
    best_intensities: torch.Tensor,
) -> None:
    """Populate the DASH rescaled profile chi-squared fields for the best particle."""
    if Crystal.source is None or Crystal.source.lower() != "dash":
        return
    intensity_values = best_intensities.detach().cpu().numpy().reshape(-1)
    n_reflections = int(intensity_values.shape[0])
    calc_profile = (
        intensity_values.reshape(n_reflections, 1)
        * Crystal.baseline_peaks[:n_reflections]
    ).sum(axis=0)
    subset = Crystal.n_contributing_peaks != 0
    sum1 = calc_profile[subset].sum()
    sum2 = Crystal.profile[:, 1][subset].sum()
    rescale = sum2 / sum1
    profile_chisqd = (
        (Crystal.profile[:, 2] ** (-2))
        * (rescale * calc_profile - Crystal.profile[:, 1]) ** 2
    )[subset].sum() / (subset.sum() - 2)
    result.profile_chisqd = float(profile_chisqd)
    result.calculated_profile = rescale * calc_profile


def postprocess_result(
    Crystal: Any,
    config: MinimiseConfig,
    forward: ForwardOutput,
    po_tensors: POTensors | None,
) -> RunResult:
    """Attach reference H-inclusive/profile results, saved arrays, PO data and CIF."""
    model = config.model
    output = config.output
    result = forward.result
    best_chisqd_with_h, best_intensities = best_particle_reference(
        Crystal, result, config, po_tensors
    )
    result.best_chisqd_with_h = best_chisqd_with_h
    dash_profile_fields(Crystal, result, best_intensities)
    if output.save_trajectories:
        result.trajectories = forward.trajectories
    if output.save_loss:
        result.losses = np.array(forward.losses)
    if output.save_grad:
        result.gradients = forward.gradients
    if po_tensors is not None:
        result.md_factor = po_tensors.factor.detach().cpu().numpy() ** 2
        result.po_axis = model.PO_axis
    if output.save_CIF:
        write_best_result_cif(Crystal, result, forward.start_time, model.n_reflections)
    return result

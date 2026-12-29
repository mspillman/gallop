"""Reflection, symmetry and chi-squared tensor construction."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from gallop.core.chisqd_inputs.models import ReflectionTensors
from gallop.core.device import resolve_device

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal

logger = logging.getLogger(__name__)


def get_data_related_tensors(
    crystal: Crystal,
    n_reflections: int | None,
    dtype: torch.dtype,
    device: torch.device | str,
    verbose: bool = True,
) -> ReflectionTensors:
    """Build reflection, symmetry and chi-squared tensors from PXRD data.

    Args:
        crystal: GALLOP structure object with hkl, lattice and intensity data.
        n_reflections: Number of reflections to include; ``None`` uses all
            available reflections and values larger than the data are clamped.
        dtype: Floating-point dtype for returned tensors.
        device: Target device specification resolved through
            :func:`gallop.core.device.resolve_device`.
        verbose: Whether to log the selected reflection count and resolution.

    Returns:
        A :class:`ReflectionTensors` input container of contiguous tensors.

    Raises:
        ValueError: If ``n_reflections`` is non-positive.
    """
    device = resolve_device(device)
    if crystal.hkl is None or crystal.lattice is None:
        raise ValueError("crystal must contain hkl and lattice data")
    total_reflections = len(crystal.hkl)
    if total_reflections < 3:
        raise ValueError(
            "reflection data must contain at least 3 reflections for chi-squared"
        )
    if n_reflections is not None:
        if n_reflections <= 0:
            raise ValueError("Cannot optimise with <= 0 reflections")
        if n_reflections > total_reflections:
            n_reflections = total_reflections
    else:
        n_reflections = total_reflections
    if n_reflections < 3:
        raise ValueError("at least 3 reflections are required for chi-squared")
    if verbose:
        res: Any = None
        try:
            if crystal.twotheta is None:
                raise IndexError
            res = crystal.get_resolution(crystal.twotheta[n_reflections - 1])
        except IndexError:
            try:
                if crystal.dspacing is None:
                    raise IndexError
                res = crystal.dspacing[n_reflections - 1]
            except IndexError:
                logger.warning("List index out of range!")
        logger.info(
            "Using %s of %s available reflections.", n_reflections, total_reflections
        )
        logger.info("Resolution with %s reflections: %s", n_reflections, res)

    affine = torch.from_numpy(crystal.affine_matrices).type(dtype).to(device)
    hkl_np = np.ascontiguousarray(crystal.hkl[:n_reflections].T)
    hkl = torch.from_numpy(hkl_np).type(dtype).to(device)
    lattice_inv = (
        torch.from_numpy(np.copy(crystal.lattice.inv_matrix)).type(dtype).to(device)
    )
    inverse_covariance_matrix = crystal.inverse_covariance_matrix[
        :n_reflections, :n_reflections
    ]
    inv_cov = torch.from_numpy(inverse_covariance_matrix).type(dtype).to(device)
    observed = (
        torch.from_numpy(crystal.intensities[:n_reflections]).type(dtype).to(device)
    )
    # mv requires a contiguous covariance; the slice above may be non-contiguous.
    inv_cov = inv_cov.contiguous()
    observed = observed.contiguous()
    scale_sum = torch.mv(inv_cov, observed)

    return ReflectionTensors(
        hkl=hkl,
        affine=affine,
        lattice_inv=lattice_inv,
        observed=observed,
        inv_cov=inv_cov,
        chisqd_scale_sum_1_1=scale_sum,
    )

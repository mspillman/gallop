"""Profile chi-squared tensor construction and per-crystal cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from gallop.core.device import resolve_device

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal

_PROFILE_TENSOR_CACHE_MAX = 4


def get_profile_tensors(
    crystal: Crystal,
    step: int,
    dtype: torch.dtype,
    device: torch.device | str,
    n_reflections: int | None = None,
) -> dict[str, Any]:
    """Build or retrieve cached tensors and constants for profile chi-squared.

    The cache lives on the crystal, is bounded (LRU, evicting the oldest
    entry), and holds references to the source NumPy arrays whose ids are in
    the key so a replaced profile array cannot produce a stale hit. Treat
    profile, baseline and contributing arrays as immutable snapshots: replace
    them instead of mutating them in place for the lifetime of a run.

    Args:
        crystal: GALLOP structure carrying profile, baseline and contributing
            peak arrays.
        step: Stride applied to profile points.
        dtype: Floating-point dtype for returned tensors.
        device: Target device specification.
        n_reflections: Optional reflection subset size; slices baseline peaks
            to the optimised reflections.

    Returns:
        Dictionary of profile tensors, weights and algebraic identity constants.
    """
    device = resolve_device(device)
    profile_np = crystal.profile
    baseline_source = crystal.baseline_peaks
    contributing_np = crystal.n_contributing_peaks
    if (
        not isinstance(profile_np, np.ndarray)
        or not isinstance(baseline_source, np.ndarray)
        or not isinstance(contributing_np, np.ndarray)
    ):
        raise ValueError(
            "profile inputs require numpy profile, baseline_peaks and "
            "n_contributing_peaks arrays"
        )
    if profile_np.shape[0] < 3:
        raise ValueError("profile must contain at least 3 points for chi-squared")
    if n_reflections is not None:
        if n_reflections < 3:
            raise ValueError("profile must use at least 3 reflections")
        n_reflections = min(int(n_reflections), int(baseline_source.shape[0]))
    baseline_np = (
        baseline_source if n_reflections is None else baseline_source[:n_reflections]
    )
    key = (
        id(profile_np),
        id(baseline_source),
        id(contributing_np),
        int(step),
        str(dtype),
        str(device),
        int(n_reflections) if n_reflections is not None else -1,
    )
    cache = getattr(crystal, "_profile_tensor_cache", None)
    if cache is None:
        cache = {}
        setattr(crystal, "_profile_tensor_cache", cache)
    if key in cache:
        cached = cache.pop(key)
        cached_out: dict[str, Any] = cached[0]
        cache[key] = (cached_out, profile_np, baseline_source, contributing_np)
        return cached_out
    subset = contributing_np > 0
    baseline_peaks = (
        torch.from_numpy(baseline_np[:, subset][:, ::step]).type(dtype).to(device)
    )
    profile = torch.from_numpy(profile_np[subset][::step]).type(dtype).to(device)
    scale_numerator = profile[:, 1].sum()
    weights = profile[:, 2] ** (-2)

    out = {
        "baseline_peaks": baseline_peaks,
        "profile": profile,
        "scale_numerator": scale_numerator,
        "weights": weights,
        "n_points": profile.shape[0],
    }
    B64 = baseline_peaks.to(torch.float64)
    w64 = weights.to(torch.float64)
    obs64 = profile[:, 1].to(torch.float64)
    out["M"] = (B64 @ (w64[:, None] * B64.T)).to(dtype)
    out["b"] = (
        B64 @ torch.ones(B64.shape[1], device=B64.device, dtype=torch.float64)
    ).to(dtype)
    out["c"] = (B64 @ (w64 * obs64)).to(dtype)
    out["D"] = (w64 * obs64 * obs64).sum().to(dtype)

    while len(cache) >= _PROFILE_TENSOR_CACHE_MAX:
        cache.pop(next(iter(cache)))
    cache[key] = (out, profile_np, baseline_source, contributing_np)
    return out

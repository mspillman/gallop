"""Profile chi-squared tensor construction and per-crystal cache."""

from __future__ import annotations

from typing import Any

import torch

from gallop.core.device import resolve_device

_PROFILE_TENSOR_CACHE_MAX = 4


def get_profile_tensors(
    Crystal: Any, step: int, dtype: torch.dtype, device: torch.device | str
) -> dict[str, Any]:
    """Build or retrieve cached tensors and constants for profile chi-squared.

    The cache lives on the crystal, is bounded (LRU, evicting the oldest
    entry), and holds references to the source NumPy arrays whose ids are in
    the key so a replaced profile array cannot produce a stale hit.

    Args:
        Crystal: GALLOP structure carrying profile, baseline and contributing
            peak arrays.
        step: Stride applied to profile points.
        dtype: Floating-point dtype for returned tensors.
        device: Target device specification.

    Returns:
        Dictionary of profile tensors, weights and algebraic identity constants.
    """
    device = resolve_device(device)
    profile_np = Crystal.profile
    baseline_np = Crystal.baseline_peaks
    contributing_np = Crystal.n_contributing_peaks
    key = (
        id(profile_np),
        id(baseline_np),
        id(contributing_np),
        int(step),
        str(dtype),
        str(device),
    )
    cache = getattr(Crystal, "_profile_tensor_cache", None)
    if cache is None:
        cache = {}
        Crystal._profile_tensor_cache = cache
    if key in cache:
        cached = cache.pop(key)
        cached_out: dict[str, Any] = cached[0]
        cache[key] = (cached_out, profile_np, baseline_np, contributing_np)
        return cached_out
    subset = Crystal.n_contributing_peaks > 0
    baseline_peaks = (
        torch.from_numpy(Crystal.baseline_peaks[:, subset][:, ::step])
        .type(dtype)
        .to(device)
    )
    profile = torch.from_numpy(Crystal.profile[subset][::step]).type(dtype).to(device)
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
    cache[key] = (out, profile_np, baseline_np, contributing_np)
    return out

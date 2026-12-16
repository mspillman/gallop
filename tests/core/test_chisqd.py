"""χ² tests: closed-form oracle, algebraic identity equivalence, and profile-tensor cache behaviour."""
from __future__ import annotations
from pathlib import Path
from typing import Any

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gallop import chi2, tensor_prep


def _relative_max_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return max|a-b| divided by max|b| (the documented max|ref| denominator)."""
    scale = float(b.abs().max().item())
    return float((a - b).abs().max().item() / max(scale, 1e-30))


def _assert_top_k_ranking_preserved(ref: torch.Tensor, other: torch.Tensor,
                                    k: int = 50, tol_rel: float = 1e-6) -> None:
    """Assert ranking preservation using the documented rank-boundary tie rule."""
    order = torch.argsort(ref)
    n = ref.numel()
    k = min(k, n)
    if n > k:
        tol = tol_rel * max(float(ref.abs().max().item()), 1e-30)
        gap = abs(float(ref[order[k]].item()) - float(ref[order[k - 1]].item()))
        if gap <= 2.0 * tol:
            # Ties straddle the boundary: compare the boundary as a set rather
            # than requiring an arbitrary tie-break order.
            threshold = float(ref[order[k - 1]].item())
            close = ((ref - threshold).abs() <= tol).nonzero(as_tuple=False).flatten()
            other_close = ((other - threshold).abs() <= tol).nonzero(as_tuple=False).flatten()
            assert len(close) == len(other_close)
            return
    assert set(order[:k].tolist()) == set(torch.argsort(other)[:k].tolist())


def _nonuniform_grad_output(shape: tuple[int, ...], seed: int = 1234) -> torch.Tensor:
    """Non-uniform upstream gradient: negative + zero row + seeded jitter."""
    g = torch.Generator().manual_seed(seed)
    w = torch.linspace(-1.0, 2.0, shape[-1]).reshape(shape).clone()
    w.reshape(-1, w.shape[-1])[0, 0] = 0.0
    return w + 0.1 * torch.randn(w.shape, generator=g)


@pytest.fixture
def _chisqd_case() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixture returning fixed intensity, covariance and observation arrays for chi-squared tests."""
    rng = np.random.default_rng(2026)
    n_particles, n_refl = 64, 24
    x = torch.from_numpy(rng.random((n_particles, n_refl), dtype=np.float32))
    b = rng.standard_normal((n_refl, n_refl)).astype(np.float32)
    a = torch.from_numpy(b @ b.T + 0.5 * np.eye(n_refl, dtype=np.float32))
    obs = torch.from_numpy(rng.random(n_refl, dtype=np.float32) + 0.1)
    s11 = a @ obs
    return x, a, obs, s11


def _eval_int_chisqd(monkeypatch: pytest.MonkeyPatch, x: torch.Tensor, a: torch.Tensor, obs: torch.Tensor, s11: torch.Tensor,
                     identity: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate intensity chi-squared and its weighted gradient with the identity flag set."""
    monkeypatch.setenv("GALLOP_CHI2_IDENTITY", "1" if identity else "0")
    xv = x.clone().requires_grad_(True)
    out = chi2.calc_int_chisqd(xv, a, obs, s11)
    w = torch.linspace(-1.0, 2.0, out.numel()).clone()
    w[0] = 0.0
    grad = torch.autograd.grad(out, xv, grad_outputs=w)[0]
    return out.detach(), grad.detach()


def test_int_chisqd_closed_form_matches_definition() -> None:
    """calc_int_chisqd matches the David et al. formula on a closed-form case."""
    x = torch.tensor([[1.0, 2.0, 0.5, 1.5],
                      [0.2, 0.4, 1.1, 0.8]], dtype=torch.float64)
    a = torch.tensor([[2.0, 0.3, 0.0, 0.1],
                      [0.3, 1.5, 0.2, 0.0],
                      [0.0, 0.2, 1.2, 0.1],
                      [0.1, 0.0, 0.1, 1.0]], dtype=torch.float64)
    obs = torch.tensor([1.0, 0.5, 1.2, 0.7], dtype=torch.float64)
    s11 = a @ obs
    expected = []
    for row in x:
        s12 = torch.dot(row, s11)
        s22 = row @ a @ row
        scale = s12 / s22
        d = obs - scale * row
        expected.append((d @ a @ d) / (x.shape[1] - 2))
    expected = torch.stack(expected)
    assert torch.allclose(chi2._calc_int_chisqd_reference(x, a, obs, s11), expected,
                          rtol=0.0, atol=1e-12)


def test_int_chisqd_identity_matches_reference(_chisqd_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], monkeypatch: pytest.MonkeyPatch) -> None:
    """Identity and original agree in value, weighted gradients and ranking."""
    x, a, obs, s11 = _chisqd_case
    ref, g_ref = _eval_int_chisqd(monkeypatch, x, a, obs, s11, identity=False)
    ident, g_ident = _eval_int_chisqd(monkeypatch, x, a, obs, s11, identity=True)
    assert _relative_max_error(ident, ref) <= 1e-6
    assert _relative_max_error(g_ident, g_ref) <= 1e-5
    _assert_top_k_ranking_preserved(ref, ident, k=50, tol_rel=1e-6)


def test_int_chisqd_scale_invariance() -> None:
    """Scaling the calculated intensities while obs and A stay fixed leaves χ² unchanged."""
    x = torch.tensor([[1.0, 2.0, 0.5, 1.5], [0.2, 0.4, 1.1, 0.8]], dtype=torch.float64)
    a = torch.eye(4, dtype=torch.float64)
    obs = torch.tensor([1.0, 0.5, 1.2, 0.7], dtype=torch.float64)
    s11 = a @ obs
    base = chi2._calc_int_chisqd_reference(x, a, obs, s11)
    # Scaling the calculated intensities rescales the optimal scale factor
    # inversely and leaves the residual (and therefore chi2) unchanged.
    scaled = chi2._calc_int_chisqd_reference(3.0 * x, a, obs, s11)
    assert torch.allclose(base, scaled, rtol=0.0, atol=1e-12)


def _profile_structure(seed: int = 7) -> SimpleNamespace:
    """Return a minimal synthetic structure carrying profile arrays."""
    rng = np.random.default_rng(seed)
    n_refl, n_points = 12, 48
    baseline = rng.random((n_refl, n_points)).astype(np.float32)
    obs = rng.random(n_points).astype(np.float32) + 0.5
    esd = rng.random(n_points).astype(np.float32) + 0.5
    profile = np.stack([np.arange(n_points, dtype=np.float32), obs, esd], axis=1)
    return SimpleNamespace(
        profile=profile,
        baseline_peaks=baseline,
        n_contributing_peaks=np.ones(n_points, dtype=int),
    )


def test_profile_tensor_constants_and_lru_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Constants match float64 accumulation and the cache is LRU-bounded."""
    monkeypatch.setenv("GALLOP_PROFILE_IDENTITY", "1")
    s = _profile_structure()
    pt = tensor_prep.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
    assert {"M", "b", "c", "D", "baseline_peaks", "profile", "weights",
            "scale_numerator", "n_points"} <= set(pt)

    subset = s.n_contributing_peaks > 0
    b64 = torch.from_numpy(s.baseline_peaks[:, subset]).to(torch.float64)
    prof64 = torch.from_numpy(s.profile[subset]).to(torch.float64)
    w64 = prof64[:, 2] ** -2
    obs64 = prof64[:, 1]
    assert torch.allclose(pt["M"], (b64 @ (w64[:, None] * b64.T)).float(),
                          rtol=1e-6, atol=1e-6)
    assert torch.allclose(pt["b"], (b64 @ torch.ones(b64.shape[1], dtype=torch.float64)).float(),
                          rtol=1e-6, atol=1e-6)
    assert torch.allclose(pt["c"], (b64 @ (w64 * obs64)).float(),
                          rtol=1e-6, atol=1e-6)
    assert torch.allclose(pt["D"], (w64 * obs64 * obs64).sum().float(),
                          rtol=1e-6, atol=1e-6)

    # Cache hit returns the same stored dictionary.
    assert tensor_prep.get_profile_tensors(s, 1, torch.float32, torch.device("cpu")) is pt
    # Bound is 4: five distinct steps evict the oldest key.
    for step in (2, 3, 4, 5):
        tensor_prep.get_profile_tensors(s, step, torch.float32, torch.device("cpu"))
    assert len(s._profile_tensor_cache) == tensor_prep._PROFILE_TENSOR_CACHE_MAX == 4
    assert tensor_prep.get_profile_tensors(s, 1, torch.float32, torch.device("cpu")) is not pt


def test_profile_tensor_identity_flag_is_part_of_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Toggling GALLOP_PROFILE_IDENTITY cannot reuse an incompatible cache entry."""
    s = _profile_structure()
    monkeypatch.setenv("GALLOP_PROFILE_IDENTITY", "1")
    on = tensor_prep.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
    monkeypatch.setenv("GALLOP_PROFILE_IDENTITY", "0")
    off = tensor_prep.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
    assert {"M", "b", "c", "D"} <= set(on)
    assert not ({"M", "b", "c", "D"} & set(off))
    assert off is not on
    monkeypatch.setenv("GALLOP_PROFILE_IDENTITY", "1")
    assert tensor_prep.get_profile_tensors(s, 1, torch.float32, torch.device("cpu")) is on


def test_profile_tensor_cache_not_stale_after_array_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replacing profile or baseline arrays forces a fresh computation."""
    monkeypatch.setenv("GALLOP_PROFILE_IDENTITY", "1")
    s = _profile_structure()
    first = tensor_prep.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
    s.profile = s.profile.copy()
    s.profile[:, 1] *= 2.0
    s.baseline_peaks = s.baseline_peaks.copy()
    second = tensor_prep.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
    assert second is not first
    assert torch.allclose(second["profile"][:, 1], torch.from_numpy(s.profile[:, 1]))
    assert not torch.allclose(second["c"], first["c"])


def _eval_profile_chisqd(monkeypatch: pytest.MonkeyPatch, s: Any, intensities: torch.Tensor,
                         identity: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate profile chi-squared and its weighted gradient with the identity flag set."""
    monkeypatch.setenv("GALLOP_PROFILE_IDENTITY", "1" if identity else "0")
    pt = tensor_prep.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
    iv = intensities.clone().requires_grad_(True)
    out = chi2.calc_prof_chisqd(iv, **pt)
    w = _nonuniform_grad_output(out.shape, seed=99)
    grad = torch.autograd.grad(out, iv, grad_outputs=w)[0]
    return out.detach(), grad.detach()


def test_profile_chisqd_identity_matches_original(monkeypatch: pytest.MonkeyPatch) -> None:
    """Profile identity agrees on values, weighted gradients and ranking."""
    rng = np.random.default_rng(11)
    s = _profile_structure(seed=13)
    intensities = torch.from_numpy(
        rng.random((64, s.baseline_peaks.shape[0]), dtype=np.float32) + 0.1)
    ref, g_ref = _eval_profile_chisqd(monkeypatch, s, intensities, identity=False)
    ident, g_ident = _eval_profile_chisqd(monkeypatch, s, intensities, identity=True)
    assert _relative_max_error(ident, ref) <= 1e-5
    assert _relative_max_error(g_ident, g_ref) <= 1e-5
    _assert_top_k_ranking_preserved(ref, ident, k=50, tol_rel=1e-5)


def test_get_chi_2_matches_manual_pipeline(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """get_chi_2 matches the explicit asymmetric-coords, intensity and chi-squared pipeline."""
    from gallop import intensities, zm_to_cart
    from gallop.structure import Structure

    monkeypatch.setenv("GALLOP_COMPILE_INTENSITIES", "0")
    monkeypatch.setenv("GALLOP_TRITON", "0")
    monkeypatch.setenv("GALLOP_TRITON_INTENSITIES", "0")
    structure = Structure(name="Famotidine_chi2_pipeline", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    structure.add_zmatrix(str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    tensors = tensor_prep.get_all_required_tensors(
        structure, n_samples=4, device=torch.device("cpu"), dtype=torch.float64,
        n_reflections=8, requires_grad=False, verbose=False,
    )
    direct = chi2.get_chi_2(**tensors)
    asym = zm_to_cart.get_asymmetric_coords(**tensors["zm"])
    calculated = intensities.calculate_intensities(asym, **tensors["int_tensors"])
    manual = chi2.calc_int_chisqd(calculated, **tensors["chisqd_tensors"])
    assert torch.allclose(direct, manual, atol=1e-10)

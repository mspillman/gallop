"""χ² tests: closed-form oracle, algebraic identity equivalence, and profile-tensor cache behaviour."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from gallop.core import chisqd, chisqd_inputs
from gallop.core.backends import state as backend_state
from gallop.core.backends.state import BackendAnnouncement, BackendDomain
from gallop.core.chisqd_inputs.profile import _PROFILE_TENSOR_CACHE_MAX
from gallop.io.zmatrix import add_zmatrix


def _relative_max_error(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return max|a-b| divided by max|b| (the documented max|ref| denominator)."""
    scale = float(b.abs().max().item())
    return float((a - b).abs().max().item() / max(scale, 1e-30))


def _assert_top_k_ranking_preserved(
    ref: torch.Tensor, other: torch.Tensor, k: int = 50, tol_rel: float = 1e-6
) -> None:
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
            close = set(
                ((ref - threshold).abs() <= tol)
                .nonzero(as_tuple=False)
                .flatten()
                .tolist()
            )
            other_close = set(
                ((other - threshold).abs() <= tol)
                .nonzero(as_tuple=False)
                .flatten()
                .tolist()
            )
            assert close == other_close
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


def _eval_int_chisqd(
    x: torch.Tensor,
    a: torch.Tensor,
    obs: torch.Tensor,
    s11: torch.Tensor,
    identity: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate intensity chi-squared and its weighted gradient for one formulation."""
    xv = x.clone().requires_grad_(True)
    if identity:
        out = chisqd.calc_int_chisqd(xv, a, obs, s11)
    else:
        out = chisqd._calc_int_chisqd_reference(xv, a, obs, s11)
    w = torch.linspace(-1.0, 2.0, out.numel()).clone()
    w[0] = 0.0
    grad = torch.autograd.grad(out, xv, grad_outputs=w)[0]
    return out.detach(), grad.detach()


def test_int_chisqd_closed_form_matches_definition() -> None:
    """calc_int_chisqd matches the David et al. formula on a closed-form case."""
    x = torch.tensor([[1.0, 2.0, 0.5, 1.5], [0.2, 0.4, 1.1, 0.8]], dtype=torch.float64)
    a = torch.tensor(
        [
            [2.0, 0.3, 0.0, 0.1],
            [0.3, 1.5, 0.2, 0.0],
            [0.0, 0.2, 1.2, 0.1],
            [0.1, 0.0, 0.1, 1.0],
        ],
        dtype=torch.float64,
    )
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
    assert torch.allclose(
        chisqd._calc_int_chisqd_reference(x, a, obs, s11),
        expected,
        rtol=0.0,
        atol=1e-12,
    )


def test_int_chisqd_identity_matches_reference(
    _chisqd_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Identity and original agree in value, weighted gradients and ranking."""
    x, a, obs, s11 = _chisqd_case
    ref, g_ref = _eval_int_chisqd(x, a, obs, s11, identity=False)
    ident, g_ident = _eval_int_chisqd(x, a, obs, s11, identity=True)
    assert _relative_max_error(ident, ref) <= 1e-6
    assert _relative_max_error(g_ident, g_ref) <= 1e-5
    _assert_top_k_ranking_preserved(ref, ident, k=50, tol_rel=1e-6)


def test_int_chisqd_scale_invariance() -> None:
    """Scaling the calculated intensities while obs and A stay fixed leaves χ² unchanged."""
    x = torch.tensor([[1.0, 2.0, 0.5, 1.5], [0.2, 0.4, 1.1, 0.8]], dtype=torch.float64)
    a = torch.eye(4, dtype=torch.float64)
    obs = torch.tensor([1.0, 0.5, 1.2, 0.7], dtype=torch.float64)
    s11 = a @ obs
    base = chisqd._calc_int_chisqd_reference(x, a, obs, s11)
    # Scaling the calculated intensities rescales the optimal scale factor
    # inversely and leaves the residual (and therefore chisqd) unchanged.
    scaled = chisqd._calc_int_chisqd_reference(3.0 * x, a, obs, s11)
    assert torch.allclose(base, scaled, rtol=0.0, atol=1e-12)


@pytest.mark.characterisation
def test_int_chisqd_small_peak_counts_follow_n_minus_two_denominator() -> None:
    """Peak counts at or below two expose the (n_peaks - 2) denominator as infinity, NaN or zero."""
    two_by_two_a = torch.eye(2, dtype=torch.float64)
    two_obs = torch.tensor([1.0, 2.0], dtype=torch.float64)
    two_s11 = two_by_two_a @ two_obs
    with_residual = chisqd.calc_int_chisqd(
        torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        two_by_two_a,
        two_obs,
        two_s11,
    )
    assert torch.isinf(with_residual).all()
    assert (with_residual > 0).all()
    exact_fit = chisqd.calc_int_chisqd(
        torch.tensor([[2.0, 4.0]], dtype=torch.float64),
        two_by_two_a,
        two_obs,
        two_s11,
    )
    assert torch.isnan(exact_fit).all()

    single_a = torch.tensor([[2.0]], dtype=torch.float64)
    single_obs = torch.tensor([1.0], dtype=torch.float64)
    single_s11 = single_a @ single_obs
    single_nonzero = chisqd.calc_int_chisqd(
        torch.tensor([[1.2]], dtype=torch.float64),
        single_a,
        single_obs,
        single_s11,
    )
    assert torch.isfinite(single_nonzero).all()
    assert torch.allclose(single_nonzero, torch.zeros_like(single_nonzero), atol=1e-12)
    single_zero = chisqd.calc_int_chisqd(
        torch.zeros((1, 1), dtype=torch.float64),
        single_a,
        single_obs,
        single_s11,
    )
    assert torch.isnan(single_zero).all()

    empty_a = torch.zeros((0, 0), dtype=torch.float64)
    empty_obs = torch.zeros(0, dtype=torch.float64)
    no_peaks = chisqd.calc_int_chisqd(
        torch.zeros((2, 0), dtype=torch.float64),
        empty_a,
        empty_obs,
        empty_a @ empty_obs,
    )
    assert no_peaks.shape == (2,)
    assert torch.isnan(no_peaks).all()


def test_int_chisqd_single_sample_matches_manual_quadratic_form() -> None:
    """One calculated pattern agrees with the direct quadratic form and the reference evaluation."""
    x = torch.tensor([[1.2, 0.4, 2.0, 0.8]], dtype=torch.float64)
    a = torch.tensor(
        [
            [2.0, 0.3, 0.1, 0.0],
            [0.3, 1.7, 0.2, 0.1],
            [0.1, 0.2, 1.4, 0.25],
            [0.0, 0.1, 0.25, 1.1],
        ],
        dtype=torch.float64,
    )
    obs = torch.tensor([1.0, 0.5, 1.2, 0.7], dtype=torch.float64)
    s11 = a @ obs
    out = chisqd.calc_int_chisqd(x, a, obs, s11)
    assert out.shape == (1,)
    row = x[0]
    scale = torch.dot(row, s11) / (row @ a @ row)
    diff = obs - scale * row
    expected = (diff @ a @ diff) / (x.shape[1] - 2)
    assert torch.allclose(out, expected.reshape(1), rtol=0.0, atol=1e-12)
    reference = chisqd._calc_int_chisqd_reference(x, a, obs, s11)
    assert torch.allclose(out, reference, rtol=0.0, atol=1e-12)


def test_int_chisqd_non_diagonal_inverse_covariance_uses_off_diagonal_terms() -> None:
    """Off-diagonal inverse-covariance entries contribute to chi-squared rather than being ignored."""
    x = torch.tensor([[0.8, 1.5, 0.3], [1.1, 0.2, 1.9]], dtype=torch.float64)
    diagonal = torch.tensor([1.5, 2.0, 1.2], dtype=torch.float64)
    off_diagonal = torch.tensor(
        [[0.0, 0.45, -0.2], [0.45, 0.0, 0.3], [-0.2, 0.3, 0.0]],
        dtype=torch.float64,
    )
    a = torch.diag(diagonal) + off_diagonal
    obs = torch.tensor([1.0, 0.6, 1.3], dtype=torch.float64)
    s11 = a @ obs
    out = chisqd.calc_int_chisqd(x, a, obs, s11)
    manual = []
    for row in x:
        scale = torch.dot(row, s11) / (row @ a @ row)
        diff = obs - scale * row
        manual.append((diff @ a @ diff) / (x.shape[1] - 2))
    expected = torch.stack(manual)
    assert torch.allclose(out, expected, rtol=0.0, atol=1e-12)
    diagonal_only = chisqd.calc_int_chisqd(
        x,
        torch.diag(diagonal),
        obs,
        torch.diag(diagonal) @ obs,
    )
    assert not torch.allclose(out, diagonal_only, rtol=1e-3, atol=1e-3)
    reference = chisqd._calc_int_chisqd_reference(x, a, obs, s11)
    assert torch.allclose(out, reference, rtol=0.0, atol=1e-12)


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


def test_profile_tensor_constants_and_lru_cache() -> None:
    """Constants match float64 accumulation and the cache is LRU-bounded."""
    s = _profile_structure()
    pt = chisqd_inputs.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
    assert {
        "M",
        "b",
        "c",
        "D",
        "baseline_peaks",
        "profile",
        "weights",
        "scale_numerator",
        "n_points",
    } <= set(pt)

    subset = s.n_contributing_peaks > 0
    b64 = torch.from_numpy(s.baseline_peaks[:, subset]).to(torch.float64)
    prof64 = torch.from_numpy(s.profile[subset]).to(torch.float64)
    w64 = prof64[:, 2] ** -2
    obs64 = prof64[:, 1]
    assert torch.allclose(
        pt["M"], (b64 @ (w64[:, None] * b64.T)).float(), rtol=1e-6, atol=1e-6
    )
    assert torch.allclose(
        pt["b"],
        (b64 @ torch.ones(b64.shape[1], dtype=torch.float64)).float(),
        rtol=1e-6,
        atol=1e-6,
    )
    assert torch.allclose(pt["c"], (b64 @ (w64 * obs64)).float(), rtol=1e-6, atol=1e-6)
    assert torch.allclose(
        pt["D"], (w64 * obs64 * obs64).sum().float(), rtol=1e-6, atol=1e-6
    )

    # Cache hit returns the same stored dictionary.
    assert (
        chisqd_inputs.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
        is pt
    )
    # Bound is 4: five distinct steps evict the oldest key.
    for step in (2, 3, 4, 5):
        chisqd_inputs.get_profile_tensors(s, step, torch.float32, torch.device("cpu"))
    assert len(s._profile_tensor_cache) == _PROFILE_TENSOR_CACHE_MAX == 4
    assert (
        chisqd_inputs.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
        is not pt
    )


def test_profile_tensor_cache_not_stale_after_array_replacement() -> None:
    """Replacing profile or baseline arrays forces a fresh computation."""
    s = _profile_structure()
    first = chisqd_inputs.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
    s.profile = s.profile.copy()
    s.profile[:, 1] *= 2.0
    s.baseline_peaks = s.baseline_peaks.copy()
    second = chisqd_inputs.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
    assert second is not first
    assert torch.allclose(second["profile"][:, 1], torch.from_numpy(s.profile[:, 1]))
    assert not torch.allclose(second["c"], first["c"])
    third_s = _profile_structure(seed=17)
    third_first = chisqd_inputs.get_profile_tensors(
        third_s, 1, torch.float32, torch.device("cpu")
    )
    third_s.n_contributing_peaks = third_s.n_contributing_peaks.copy()
    third_s.n_contributing_peaks[0] = 0
    third_second = chisqd_inputs.get_profile_tensors(
        third_s, 1, torch.float32, torch.device("cpu")
    )
    assert third_second is not third_first
    assert third_second["profile"].shape[0] == third_s.profile.shape[0] - 1


def _eval_profile_chisqd(
    s: Any, intensities: torch.Tensor, identity: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate profile chi-squared and its weighted gradient for one formulation."""
    pt = chisqd_inputs.get_profile_tensors(s, 1, torch.float32, torch.device("cpu"))
    iv = intensities.clone().requires_grad_(True)
    if identity:
        out = chisqd.calc_prof_chisqd(iv, **pt)
    else:
        out = chisqd.calc_prof_chisqd(
            iv,
            pt["baseline_peaks"],
            pt["scale_numerator"],
            pt["weights"],
            pt["profile"],
        )
    w = _nonuniform_grad_output(out.shape, seed=99)
    grad = torch.autograd.grad(out, iv, grad_outputs=w)[0]
    return out.detach(), grad.detach()


def test_profile_identity_announcement_is_centralised_and_resettable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The profile-identity notice is claimed once through central backend state."""
    caplog.set_level("INFO", logger="gallop.core.chisqd")
    s = _profile_structure(seed=13)
    intensities = torch.ones((2, s.baseline_peaks.shape[0]), dtype=torch.float32)
    _eval_profile_chisqd(s, intensities, identity=True)
    _eval_profile_chisqd(s, intensities, identity=True)
    messages = [
        record.getMessage()
        for record in caplog.records
        if "profile chisqd algebraic identity" in record.getMessage()
    ]
    assert len(messages) == 1
    assert (
        backend_state.announce_once(BackendAnnouncement.PROFILE_CHISQD_IDENTITY)
        is False
    )
    backend_state.reset_backend_state()
    _eval_profile_chisqd(s, intensities, identity=True)
    messages = [
        record.getMessage()
        for record in caplog.records
        if "profile chisqd algebraic identity" in record.getMessage()
    ]
    assert len(messages) == 2


def test_profile_chisqd_identity_matches_original() -> None:
    """Profile identity agrees on values, weighted gradients and ranking."""
    rng = np.random.default_rng(11)
    s = _profile_structure(seed=13)
    intensities = torch.from_numpy(
        rng.random((64, s.baseline_peaks.shape[0]), dtype=np.float32) + 0.1
    )
    ref, g_ref = _eval_profile_chisqd(s, intensities, identity=False)
    ident, g_ident = _eval_profile_chisqd(s, intensities, identity=True)
    assert _relative_max_error(ident, ref) <= 1e-5
    assert _relative_max_error(g_ident, g_ref) <= 1e-5
    _assert_top_k_ranking_preserved(ref, ident, k=50, tol_rel=1e-5)


def test_get_chisqd_matches_manual_pipeline(data_dir: Path) -> None:
    """get_chisqd matches the explicit asymmetric-coords, intensity and chi-squared pipeline."""
    from gallop.core import geometry, intensities
    from gallop.core.crystal import Crystal

    structure = Crystal(name="Famotidine_chisqd_pipeline", ignore_H_atoms=True)
    structure.add_data(str(data_dir / "Famotidine.sdi"), source="DASH")
    add_zmatrix(structure, str(data_dir / "FOGVIG03_1.zmatrix"), verbose=False)
    structure.get_total_degrees_of_freedom(verbose=False)
    inputs = chisqd_inputs.build_chisqd_inputs(
        structure,
        n_samples=4,
        device=torch.device("cpu"),
        dtype=torch.float64,
        n_reflections=8,
        requires_grad=False,
        verbose=False,
    )
    direct = chisqd.get_chisqd(inputs, backend="reference")
    assert inputs.external is not None and inputs.internal is not None
    asym = geometry.asymmetric_coords(inputs, backend="reference")
    calculated = intensities.calculate_intensities(inputs, asym, backend="reference")
    manual = chisqd.calc_int_chisqd(
        calculated,
        inverse_covariance_matrix=inputs.inv_cov,
        observed_intensities=inputs.observed,
        chisqd_scale_sum_1_1=inputs.chisqd_scale_sum_1_1,
    )
    assert torch.allclose(direct, manual, atol=1e-10)


def test_get_chisqd_layout_matches_chain_backend_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_chisqd requests atom-major coordinates only when the fused chain backend is available."""
    geometry_calls: list[dict[str, Any]] = []
    intensity_calls: list[dict[str, Any]] = []

    def fake_asym(inputs: object, **kwargs: Any) -> torch.Tensor:
        """Record geometry kwargs and return dummy sample-major coordinates."""
        del inputs
        geometry_calls.append(kwargs)
        return torch.zeros((2, 1, 3), dtype=torch.float32)

    def fake_intensities(
        inputs: object, asymmetric_frac_coords: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Record intensity kwargs and return dummy calculated intensities."""
        del inputs, asymmetric_frac_coords
        intensity_calls.append(kwargs)
        return torch.ones((2, 3), dtype=torch.float32)

    monkeypatch.setattr(chisqd.geometry, "asymmetric_coords", fake_asym)
    monkeypatch.setattr(chisqd.intensities, "calculate_intensities", fake_intensities)
    monkeypatch.setattr(
        chisqd.backends, "chain_unavailable_reason", lambda inputs: None
    )
    inputs = chisqd_inputs.ChisqdInputs(
        external=torch.zeros((2, 1), dtype=torch.float32),
        internal=torch.zeros((2, 1), dtype=torch.float32),
        hkl=torch.zeros((3, 3), dtype=torch.float32),
        prefix_full=torch.ones((3, 1), dtype=torch.float32),
        affine=torch.eye(4, dtype=torch.float32).unsqueeze(0),
        lattice_inv=torch.eye(3, dtype=torch.float32),
        observed=torch.ones(3, dtype=torch.float32),
        inv_cov=torch.eye(3, dtype=torch.float32),
        chisqd_scale_sum_1_1=torch.ones(3, dtype=torch.float32),
        centrosymmetric=True,
        position=(),
        rotation=(),
        torsion=(),
        initial_D2=(),
        zmatrices_degrees_of_freedom=(),
        bond_connection=(),
        angle_connection=(),
        torsion_connection=(),
        torsion_refinable_indices=(),
        init_cart_coords=(),
    )

    monkeypatch.setattr(chisqd.backends, "triton_available", lambda: True)
    backend_state.reset_fused_state(BackendDomain.GEOMETRY)
    chisqd.get_chisqd(inputs, backend="auto")
    assert geometry_calls[-1]["atom_major"] is True
    assert intensity_calls[-1]["coords_sample_major"] is False

    geometry_calls.clear()
    intensity_calls.clear()
    monkeypatch.setattr(chisqd.backends, "triton_available", lambda: False)
    chisqd.get_chisqd(inputs, backend="auto")
    assert geometry_calls[-1]["atom_major"] is False
    assert intensity_calls[-1]["coords_sample_major"] is True

    geometry_calls.clear()
    intensity_calls.clear()
    monkeypatch.setattr(chisqd.backends, "triton_available", lambda: True)
    backend_state.mark_fused_disabled(BackendDomain.GEOMETRY)
    chisqd.get_chisqd(inputs, backend="auto")
    assert geometry_calls[-1]["atom_major"] is False
    assert intensity_calls[-1]["coords_sample_major"] is True


def test_profile_chisqd_closed_form_oracle() -> None:
    """calc_prof_chisqd matches an independent NumPy evaluation of the profile formula."""
    calculated = torch.tensor([[1.0, 2.0], [3.0, 1.0]], dtype=torch.float64)
    baseline = torch.tensor(
        [[0.5, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.5, 0.0]],
        dtype=torch.float64,
    )
    profile = torch.tensor(
        [
            [0.0, 1.0, 1.0],
            [0.0, 2.0, 2.0],
            [0.0, 3.0, 1.5],
            [0.0, 4.0, 2.5],
            [0.0, 5.0, 1.0],
        ],
        dtype=torch.float64,
    )
    weights = torch.tensor([1.0, 0.5, 2.0, 1.5, 0.75], dtype=torch.float64)
    scale_numerator = torch.tensor(2.5, dtype=torch.float64)
    out = chisqd.calc_prof_chisqd(
        calculated, baseline, scale_numerator, weights, profile
    )
    calc_profile = calculated @ baseline
    scale = scale_numerator / calc_profile.sum(dim=1).unsqueeze(1)
    expected = (weights * (scale * calc_profile - profile[:, 1]) ** 2).sum(dim=1) / (
        profile.shape[0] - 2
    )
    assert out.shape == (2,)
    assert torch.allclose(out, expected, atol=1e-12)
    harder_profile = profile.clone()
    harder_profile[:, 1] += 1.0
    worse = chisqd.calc_prof_chisqd(
        calculated, baseline, scale_numerator, weights, harder_profile
    )
    assert torch.all(worse >= out)


def test_profile_chisqd_zero_residual_for_exact_profile() -> None:
    """An exact scaled profile has zero weighted residual and positive residual raises chi-squared."""
    calculated = torch.tensor([[2.0]], dtype=torch.float64)
    baseline = torch.ones((1, 5), dtype=torch.float64)
    weights = torch.ones(5, dtype=torch.float64)
    exact_profile = torch.zeros((5, 3), dtype=torch.float64)
    exact_profile[:, 1] = 2.0
    scale_numerator = torch.tensor(10.0, dtype=torch.float64)
    exact = chisqd.calc_prof_chisqd(
        calculated, baseline, scale_numerator, weights, exact_profile
    )
    assert exact.item() == pytest.approx(0.0, abs=1e-12)
    perturbed_profile = exact_profile.clone()
    perturbed_profile[0, 1] = 3.0
    perturbed = chisqd.calc_prof_chisqd(
        calculated, baseline, scale_numerator, weights, perturbed_profile
    )
    assert perturbed.item() > 0.0


def test_get_chisqd_profile_argument_uses_profile_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supplying profile tensors switches get_chisqd to calc_prof_chisqd."""
    s = _profile_structure(seed=23)
    rng = np.random.default_rng(29)
    calculated = torch.from_numpy(
        rng.random((2, s.baseline_peaks.shape[0]), dtype=np.float32) + 0.1
    )

    def fake_asym(inputs: object, **kwargs: Any) -> torch.Tensor:
        """Return a dummy asymmetric coordinate tensor without running geometry."""
        del inputs, kwargs
        return torch.zeros((2, 1, 3), dtype=torch.float32)

    def fake_intensities(
        inputs: object, asymmetric_frac_coords: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Return fixed calculated intensities without running the intensity kernel."""
        del inputs, asymmetric_frac_coords, kwargs
        return calculated

    monkeypatch.setattr(chisqd.geometry, "asymmetric_coords", fake_asym)
    monkeypatch.setattr(chisqd.intensities, "calculate_intensities", fake_intensities)
    profile_args = chisqd_inputs.get_profile_tensors(
        s, 1, torch.float32, torch.device("cpu")
    )
    inputs = chisqd_inputs.ChisqdInputs(
        external=torch.zeros((2, 1), dtype=torch.float32),
        internal=torch.zeros((2, 1), dtype=torch.float32),
        hkl=torch.zeros((3, 3), dtype=torch.float32),
        prefix_full=torch.ones((3, 1), dtype=torch.float32),
        affine=torch.eye(4, dtype=torch.float32).unsqueeze(0),
        lattice_inv=torch.eye(3, dtype=torch.float32),
        observed=torch.ones(3, dtype=torch.float32),
        inv_cov=torch.eye(3, dtype=torch.float32),
        chisqd_scale_sum_1_1=torch.ones(3, dtype=torch.float32),
        centrosymmetric=True,
        position=(),
        rotation=(),
        torsion=(),
        initial_D2=(),
        zmatrices_degrees_of_freedom=(),
        bond_connection=(),
        angle_connection=(),
        torsion_connection=(),
        torsion_refinable_indices=(),
        init_cart_coords=(),
    )
    result = chisqd.get_chisqd(inputs, profile=profile_args)
    expected = chisqd.calc_prof_chisqd(calculated, **profile_args)
    assert torch.allclose(result, expected, atol=1e-6)

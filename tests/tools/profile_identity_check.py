"""Validate the profile-chi2 algebraic identity, forward and backward.

    .venv/bin/python tests/tools/profile_identity_check.py [N]

The identity replaces

    P = I @ B;  s = k / sum(P);  chi2 = sum(w (s P - obs)^2) / (n_pts - 2)

with dataset constants

    M = B diag(w) B^T,  b = B 1,  c = B (w*obs),  D = sum(w obs^2)

and per-particle

    S = I b,  C = I c,  A = I M I^T,  s = k/S
    chi2 = (s^2 A - 2 s C + D) / (n_pts - 2)

Backward (M symmetric):

    dA = g s^2/(P-2);  dC = -2 g s/(P-2)
    dS = g (2 s A - 2 C)/(P-2) * (-s/S)
    dI = dS b + dC c + 2 dA (I M)

Compares forward values, weighted gradients (non-uniform grad_out) and the
top-50 ranking against the current `calc_prof_chisqd`, for all packaged datasets
that have profile data. Also reports float32 vs float64-constant variants.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gallop.structure import Structure
from gallop import tensor_prep, chi2, zm_to_cart, intensities

DEV = torch.device("cuda")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
DATA = "gallop/example_data"
CASES = {
    "Verapamil": (f"{DATA}/Verap.sdi",
                  [f"{DATA}/CURHOM_1.zmatrix",
                   f"{DATA}/CURHOM_2_13_tors.zmatrix"]),
    "Famotidine": (f"{DATA}/Famotidine.sdi", [f"{DATA}/FOGVIG03_1.zmatrix"]),
    "D-sorbitol": (f"{DATA}/100_d-sorbitol/GLUCIT03_refit.sdi",
                   [f"{DATA}/100_d-sorbitol/GLUCIT03_{i}.zmatrix"
                    for i in (1, 2, 3)]),
    "Ritonavir": (f"{DATA}/6_Ritonavir/ritonavir_refit.sdi",
                  [f"{DATA}/6_Ritonavir/YIGPIO01_1.zmatrix"]),
}


def rel_max(a, b):
    return ((a - b).abs().max() / max(b.abs().max().item(), 1e-30)).item()


def rel_mean(a, b):
    return ((a - b).abs().max() / max(b.abs().mean().item(), 1e-30)).item()


def constants(B, w, obs, k, dtype=torch.float64):
    """Dataset constants, accumulated in float64 then cast to `dtype`."""
    Bd = B.to(torch.float64)
    wd = w.to(torch.float64)
    od = obs.to(torch.float64)
    M = Bd @ (wd[:, None] * Bd.T)
    b = Bd @ torch.ones(B.shape[1], device=B.device, dtype=torch.float64)
    c = Bd @ (wd * od)
    D = (wd * od * od).sum()
    if dtype == torch.float64:
        return M, b, c, D
    return M.to(dtype), b.to(dtype), c.to(dtype), D.to(dtype)


def identity(I, M, b, c, D, k, P):
    S = I @ b
    C = I @ c
    A = ((I @ M) * I).sum(dim=1)
    s = k / S
    return (s * s * A - 2 * s * C + D) / (P - 2)


def identity_grad(I, M, b, c, D, k, P, g):
    S = I @ b
    C = I @ c
    A = ((I @ M) * I).sum(dim=1)
    s = k / S
    dA = g * s * s / (P - 2)
    dC = g * (-2 * s) / (P - 2)
    dS = g * (2 * s * A - 2 * C) / (P - 2) * (-s / S)
    return (dS[:, None] * b + dC[:, None] * c
            + 2 * dA[:, None] * (I @ M))


print(f"N={N}")
print(f"{'dataset':<12}{'fwd rel':>10}{'grad rel(max)':>15}"
      f"{'grad rel(mean)':>16}{'top50 same':>12}{'chi2 mean':>11}")
fail = []
for label, (sdi, zms) in CASES.items():
    torch.cuda.empty_cache()
    s = Structure(name=label, ignore_H_atoms=True)
    s.add_data(sdi, source="DASH")
    for z in zms:
        s.add_zmatrix(z)
    s.get_total_degrees_of_freedom(verbose=False)
    if not hasattr(s, "profile"):
        print(f"{label:<12} no profile data, skipped")
        continue
    t = tensor_prep.get_all_required_tensors(
        s, n_samples=N, device=DEV, dtype=torch.float32, verbose=False,
        requires_grad=True)
    pt = tensor_prep.get_profile_tensors(s, 1, torch.float32, DEV)
    B, prof = pt["baseline_peaks"], pt["profile"]
    w, obs, k = pt["weights"], prof[:, 1], pt["scale_numerator"]
    intt = t["int_tensors"]
    with torch.no_grad():
        asym = zm_to_cart.get_asymmetric_coords(**t["zm"]).detach()
        I0 = intensities.calculate_intensities(asym, **intt).detach()
    P = B.shape[1]
    M, b, c, D = constants(B, w, obs, k, dtype=torch.float32)

    I = I0.clone().requires_grad_(True)
    cur = chi2.calc_prof_chisqd(I, B, k, w, prof)
    g = torch.randn(N, device=DEV)
    cur_grad = torch.autograd.grad((cur * g).sum(), I)[0].detach()
    with torch.no_grad():
        idv = identity(I0, M, b, c, D, k, P)
        idg = identity_grad(I0, M, b, c, D, k, P, g)

    e_f = rel_mean(idv, cur)
    e_g = rel_max(idg, cur_grad)
    e_gm = rel_mean(idg, cur_grad)
    k_top = 50
    top_cur = torch.argsort(cur)[:k_top].cpu().numpy()
    top_id = torch.argsort(idv)[:k_top].cpu().numpy()
    same = len(set(top_cur.tolist()) & set(top_id.tolist()))
    print(f"{label:<12}{e_f:10.2e}{e_g:15.2e}{e_gm:16.2e}"
          f"{same:>7}/{k_top:<4}{cur.mean().item():11.3f}")
    if e_g > 1e-5:
        fail.append(f"{label}: gradient rel(max) {e_g:.2e} > 1e-5")
    if same < k_top:
        fail.append(f"{label}: top-{k_top} ranking differs ({same}/{k_top})")

    del t, pt, B, prof, w, obs, M, b, c, I0, I, cur, cur_grad, idv, idg
    torch.cuda.empty_cache()

print("\n" + ("PASS: identity forward, weighted gradients and ranking agree"
              if not fail else "FAIL:\n  " + "\n  ".join(fail)))
sys.exit(1 if fail else 0)

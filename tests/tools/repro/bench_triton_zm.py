"""Benchmark the prototype Triton kernels against the measured baseline."""
import os
import sys
import time
import numpy as np
import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import triton_zm as tz
from gallop.core.crystal import Crystal
from gallop.core import geometry

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.path.join(ROOT, "gallop", "example_data")
torch.manual_seed(0)
dev = torch.device("cuda")


def syn_fragment(n_atoms, n_tors, long_range=False):
    """Standard-chain synthetic fragment (bond=i-1, angle=i-2, tors=i-3)."""
    rng = np.random.default_rng(0)
    R = rng.uniform(1.2, 1.6, n_atoms)
    th = rng.uniform(1.0, 2.2, n_atoms)
    amp = R * np.sin(th)
    D2 = np.zeros((n_atoms, 3), dtype=np.float32)
    D2[:, 0] = -R * np.cos(th)
    D2[:, 1] = amp          # post-division value
    D2[:, 2] = amp
    slot = np.full(n_atoms, -1, dtype=np.int64)
    ref_atoms = np.arange(3, n_atoms, max(1, (n_atoms - 3) // n_tors))[:n_tors]
    for k, atom in enumerate(ref_atoms):
        slot[atom] = k
    bond = np.maximum(np.arange(n_atoms) - 1, 0)
    angle = np.maximum(np.arange(n_atoms) - 2, 0)
    tors = np.maximum(np.arange(n_atoms) - 3, 0)
    if long_range:      # stress the cache with distant parents
        for i in range(6, n_atoms, 5):
            tors[i] = rng.integers(0, max(1, i - 4))
    return tz.Fragment(
        torch.as_tensor(D2), torch.as_tensor(amp.astype(np.float32)),
        torch.as_tensor(slot), torch.as_tensor(bond), torch.as_tensor(angle),
        torch.as_tensor(tors), len(ref_atoms), dev)


def bench(fn, warmup=10, reps=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


# --------------------------------------------------------------- fragments
s = Crystal(name="V", ignore_H_atoms=True)
s.add_data(f"{DATA}/Verap.sdi", source="DASH")
s.add_zmatrix(f"{DATA}/CURHOM_1.zmatrix")
s.add_zmatrix(f"{DATA}/CURHOM_2_13_tors.zmatrix")
frags = {
    "verap (33 atoms, 13 tors)": tz.Fragment.from_zmatrix(s.zmatrices[1], dev),
    "synth 64 atoms": syn_fragment(64, 20),
    "synth 100 atoms": syn_fragment(100, 30),
    "synth 100 long-range": syn_fragment(100, 30, long_range=True),
}

N = 10000
lattice_inv = torch.from_numpy(np.copy(s.lattice.inv_matrix)).float().to(dev)

print(f"N = {N} samples\n")
print(f"{'fragment':<26}{'BLOCK_S':>8}{'fwd(scratch)':>14}{'fwd(+out)':>11}"
      f"{'transpose':>11}{'fwd+bwd':>10}{'launches':>10}")
for label, frag in frags.items():
    tors = (torch.rand((N, frag.n_tors), device=dev) - 0.5) * 2 * np.pi
    L = torch.eye(3, device=dev).reshape(1, 9).repeat(N, 1)
    t = torch.zeros((N, 3), device=dev)
    scratch = torch.empty((frag.n_atoms, N, 3), device=dev)
    out = torch.empty((N, frag.n_atoms, 3), device=dev)
    gout = torch.randn((frag.n_atoms, N, 3), device=dev)

    best = None
    for bs in (32, 64, 128, 256):
        try:
            f1 = bench(lambda: tz.forward(frag, tors, L, t, scratch, out,
                                          block_s=bs, write_out=False))
        except Exception:
            continue
        if best is None or f1 < best[1]:
            best = (bs, f1)
    bs = best[0]

    f_scratch = best[1]
    f_out = bench(lambda: tz.forward(frag, tors, L, t, scratch, out,
                                     block_s=bs, write_out=True))
    # transpose cost
    grid = lambda META: (triton.cdiv(frag.n_atoms, META["BLOCK_A"]),
                         triton.cdiv(N, META["BLOCK_S"]))
    t_tr = bench(lambda: tz.transpose_kernel[grid](
        scratch, out, frag.n_atoms, N, N * 3, BLOCK_A=32, BLOCK_S=32))
    fb = bench(lambda: (
        tz.forward(frag, tors, L, t, scratch, out, block_s=bs, write_out=False),
        tz.backward(frag, tors, L, scratch, gout, block_s=bs)))

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        tz.forward(frag, tors, L, t, scratch, out, block_s=bs, write_out=False)
        tz.backward(frag, tors, L, scratch, gout, block_s=bs)
        torch.cuda.synchronize()
    nl = sum(e.count for e in prof.key_averages() if e.self_device_time_total > 0)

    print(f"{label:<26}{bs:>8}{f_scratch:>14.3f}{f_out:>11.3f}"
          f"{t_tr:>11.3f}{fb:>10.3f}{nl:>10}")

# ------------------------------------------- per-sample work left in torch
print("\n=== per-sample torch work (rotation + rigid transform), N=10000 ===")
frag = frags["verap (33 atoms, 13 tors)"]
q = torch.randn((N, 4), device=dev)
q = q / q.norm(dim=-1, keepdim=True)
R = torch.empty((N, 3, 3), device=dev)


def rot_mat():
    a, b, c, d = (q[:, k].unsqueeze(1) for k in range(4))
    r1 = torch.cat((1 - 2 * (c * c + d * d), 2 * (b * c - d * a),
                    2 * (b * d + c * a)), 1).unsqueeze(2)
    r2 = torch.cat((2 * (b * c + d * a), 1 - 2 * (b * b + d * d),
                    2 * (c * d - b * a)), 1).unsqueeze(2)
    r3 = torch.cat((2 * (b * d - c * a), 2 * (c * d + b * a),
                    1 - 2 * (b * b + c * c)), 1).unsqueeze(2)
    return torch.cat((r1, r2, r3), 2)


t_rot = bench(rot_mat)
t_L = bench(lambda: torch.einsum("jk,bki->bji", lattice_inv, rot_mat()))
gout_full = torch.randn((frag.n_atoms, N, 3), device=dev)
P = torch.randn((N, 33, 3), device=dev)
gS = gout_full.permute(1, 0, 2).contiguous()
t_red = bench(lambda: torch.einsum("bki,bkj->bij", gS, P))
print(f"  quaternion -> R       : {t_rot:.3f} ms")
print(f"  L = lattice_inv @ R   : {t_L:.3f} ms")
print(f"  grad_L reduction      : {t_red:.3f} ms")
print("\n=== reference baseline for the same structure (measured earlier) ===")
print("  get_asymmetric_coords fwd      : 5.830 ms")
print("  get_asymmetric_coords fwd+bwd  : 31.300 ms")

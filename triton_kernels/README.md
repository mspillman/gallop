# triton_kernels — Z-matrix → Cartesian acceleration prototype

Standalone prototype and benchmark code for replacing the NeRF
internal→Cartesian chain with fused Triton kernels. Kept out of the `gallop`
package so the repo layout is untouched; the *integrated* version lives in
`gallop/zm_to_cart_triton.py`.

Named `triton_kernels/` rather than `triton/` deliberately: a top-level
directory called `triton` invites confusion with the Triton package itself.

## Files

| File | Purpose |
|---|---|
| `triton_zm.py` | The ZM->Cart kernels and host wrappers. Self-contained: `Fragment.from_zmatrix`, `forward`, `backward`, `transpose_kernel`. |
| `test_triton_zm.py` | Correctness vs the reference: forward values and torsion gradients against autograd. |
| `bench_triton_zm.py` | Per-fragment benchmarks (Verapamil + synthetic 64/100-atom) vs the measured baseline. |
| `zmbench.py` | The baseline harness for the *existing* implementation. Fresh process per stage, CUDA events, warmup, median of N, separates CPU launch cost from GPU throughput. Use this to re-measure before/after. |
| `debug_fwd.py` | Atom-by-atom comparison used to localise the `C`/`B`/`A` indexing bug. |
| `integration_check.py` | Wired-in Triton chain vs reference through the real `chi2` pipeline: coords, chi2, gradients, timing. |
| `minimise_check.py` | End-to-end `local.minimise` run, both paths, comparing results and wall time. |
| `prep_intensity_probe.py` | Traffic analysis of the intensity stage and the inductor fusion test. |
| `intensity_check.py` | Wired-in compiled intensities vs TorchScript: agreement and timing. |

Run from the repository root with the project venv:

```bash
.venv/bin/python triton_kernels/test_triton_zm.py
.venv/bin/python triton_kernels/bench_triton_zm.py
.venv/bin/python triton_kernels/zmbench.py verap zm_fwd_bwd 10000 20
```

## Measured results (RTX 2060, sm_75, triton 3.3.1, N = 10000)

Baseline, Verapamil (33-atom fragment, 13 torsions), via `zmbench.py`:

| stage | serial median | launches |
|---|---:|---:|
| `zm_fwd` | 5.83 ms | 475 |
| `zm_fwd_bwd` | 31.30 ms | 2794 |
| `int_fwd` | 12.48 ms | 5 |
| `int_fwd_bwd` | 23.92 ms | 27 |
| full iteration fwd+bwd | 60.17 ms | 2837 |

Fused kernels, same shapes:

| fragment | fwd (scratch) | fwd (+sample-major out) | transpose | fwd+bwd | launches |
|---|---:|---:|---:|---:|---:|
| Verapamil (33 atoms, 13 tors) | 0.058 | 0.176 | 0.074 | **0.219** | **6** |
| synth 64 atoms | 0.088 | 0.323 | 0.116 | 0.359 | 6 |
| synth 100 atoms | 0.115 | 0.545 | 0.168 | 0.707 | 6 |
| synth 100 atoms, long-range parents | 0.119 | 0.544 | 0.159 | 0.736 | 6 |

Correctness (N=4096, Verapamil): forward max abs diff 6.2e-6 (values ~2.3);
torsion gradient error 6.7e-6 (linear loss) and 1.2e-5 (quadratic loss) relative
to the gradient scale; `∂L/∂L` and `∂L/∂t` reductions to ~3e-5.

**Important:** the chain kernels are only part of the story. The per-sample work
around them, still in PyTorch, costs:

| per-sample torch work | cost |
|---|---:|
| quaternion → R | 0.366 ms |
| L = R @ lattice_inv | 0.431 ms |
| ∂L/∂L reduction | 0.665 ms |

So fusing only the chain leaves roughly 1.5 ms of launch-bound tiny-tensor ops in
place, and the stage win is ~10-14x rather than the ~140x the kernel table
suggests. Fusing the rigid transform (and its gradient) into the same kernel is
the next step; it is only ~21 flops per sample.

## Intensity calculation: inductor, not kernels

The intensity stage is the *opposite* problem to the chain: 5 kernel launches for
12.5 ms. It materialises a `(n_samples, n_refl, n_atoms)` tensor - 327 MB at
10k samples / 252 refl / 34 atoms - and touches it four times, so it already runs
at the memory roofline and the only way to speed it up is to fuse the
intermediate away.

Per-op, SG 2, N=2000 (each measured alone):

| op | time | traffic | achieved BW |
|---|---:|---:|---:|
| `einsum` -> phase | 0.817 ms | 196 MB | 240 GB/s |
| `2*cos(phase)` | 0.955 ms | 196 MB | 205 GB/s |
| `prefix * A` | 0.474 ms | 196 MB | 414 GB/s |
| `sum(atoms)**2` | 0.906 ms | 67 MB | 74 GB/s |

Every op is already at the roofline. So the fix is fusion, and `torch.compile`
does it - including the backward. Unlike the ZM->Cart chain (where inductor gave
0.54x and no fusion, because it is a serial chain with dynamic indexing), this is
dense elementwise + reduction, which is inductor's speciality.

Measured at N=10000 on the packaged examples:

| | intensity fwd | intensity fwd+bwd | whole iteration |
|---|---:|---:|---:|
| Verapamil (SG 2) | 5.2x | 2.4x | **4.15x** (61.4 -> 14.8 ms) |
| Famotidine (SG 14) | 2.8x | 1.9x | **4.84x** (43.5 -> 9.0 ms) |

Agreement: chi2 ~3e-7 relative, gradients ~1e-4 relative. Chaos applies as usual -
trajectories diverge over hundreds of iterations even though per-call results
agree to float32 rounding.

**One-off cost:** ~2 s of Dynamo tracing plus ~0.4 s of Triton compilation on the
first iteration of each process. Per-iteration saving is ~47 ms, so the
break-even is roughly **50-100 local-optimiser iterations**. A test with fewer
than that will look slower, not faster. Mode makes little difference (default
45.0 ms, reduce-overhead 43.2 ms, max-autotune 44.4 ms for fwd+bwd) so `default`
is used; set `GALLOP_COMPILE_MODE` to experiment.

## chi2: an algebraic identity, not a kernel

`calc_int_chisqd` computes `chi2 = d^T A d` with `d = obs - s*X`. Expanding,

```
d^T A d = obs^T A obs  -  2 s (obs^T A X)  +  s^2 (X^T A X)
          ^ scalar        ^ already sum_1_2    ^ already sum_2_2
```

`obs^T A obs` is one dot because `chisqd_scale_sum_1_1` is already `A obs`. So the
second `(N,n)@(n,n)` GEMM and the `(N,n)` diff tensor both disappear. Exact for
any `A`: `sum_1_2` is `X^T A^T obs`, which equals `obs^T A X`.

| | original | identity |
|---|---:|---:|
| chi2 fwd | 0.97 ms | 0.53 ms (1.8x) |
| chi2 fwd+bwd | 4.55 ms | **1.19 ms (3.8x)** |

Agreement: chi2 max relative difference 2.7e-7, gradient max absolute difference
9e-9, and the best-50 particle ranking is **identical** on both datasets. There is
a cancellation risk (the three terms are ~4.9e5 against chi2 ~1.9e3) but it costs
only ~2.4 of the 7 float32 digits.

Inductor on top of the identity gives a further 1.4x (1.19 -> 0.91 ms fwd+bwd),
but that is only ~4% of the iteration, so it is **not** enabled. Note
`GALLOP_COMPILE_MODE=max-autotune` fails on this function with a CUDAGraph
overwrite error - cudagraphs and autograd do not mix here. Keep the default mode.

Toggle: `GALLOP_CHI2_IDENTITY=0`.

## Fused intensity kernels (SG 2 and SG 14)

`gallop/intensities_triton.py`. Both branches share the shape
`A = PREFACTOR * sum_a prefix * prod_t cos(theta_t)`, `I = A**2`, differing only
in the phase argument and the number of terms, so one kernel pair parameterised
by `N_PHASE` covers both:

| | n_phase | prefactor | coef | offset |
|---|---:|---:|---|---|
| SG 2 (P-1) | 1 | 2 | `[[1,1,1]]` | `[[0,0,0]]` |
| SG 14 (P21/c) | 2 | 4 | `[[1,0,1],[0,1,0]]` | `[[0,.25,.25],[0,-.25,-.25]]` |

Why it beats inductor: the eager and compiled forms materialise a
`(n_samples, n_refl, n_atoms)` tensor, and inductor's *backward* materialises it
again (a `triton_poi_fused_clone` at 32-47% of the compiled backward). These
kernels never materialise it - the per-atom terms are reduced inside the kernel -
and the backward is a reduction over reflections, which is what inductor cannot
fuse. `A` is saved by the forward in `(n_refl, n_samples)` layout, and coordinates
are passed as `(n_atoms, 3, n_samples)`, so every access is contiguous.

| | forward | fwd+bwd | backward | vs inductor |
|---|---:|---:|---:|---:|
| Verapamil (SG 2) inductor | 2.97 | 8.68 | 5.71 | 1.00x |
| Verapamil (SG 2) **triton** | **1.13** | **2.83** | **1.70** | **3.07x** |
| Famotidine (SG 14) inductor | 1.02 | 4.36 | 3.35 | 1.00x |
| Famotidine (SG 14) **triton** | 1.32 | **3.35** | **2.03** | **1.30x** |

Agreement: forward 4-6e-5 relative, backward 1.5-2.7e-5, weighted gradients 3-6e-5.
The ~1e-5 floor is `cos` of large phase arguments plus a different summation order.

### Selexipag: the case the original cannot run

Selexipag (SG 14, Z'=2, 70 asymmetric atoms, 556 reflections) is large enough that
a single `(N, n_refl, n_atoms)` tensor is **1485 MB** at N=10000.

| N=10000 | fwd | fwd+bwd | peak memory |
|---|---:|---:|---:|
| torchscript | OOM | OOM | cannot run |
| inductor | 8.02 | 36.63 | 3111 MB |
| **triton** | 8.83 | **23.87** | **168 MB** |

So on a 6 GB card the fused kernels turn a case that **OOMs in both the original
and the compiled path's backward** into one that runs, with **18x less peak
memory**. At N=3000 the comparison is 66 MB vs 3609 MB for torchscript (**55x**)
and 1.47x faster than inductor, with end-to-end `chi2` agreeing to 3.6e-7 and
gradients to ~3e-4.

### Known gap

The SG 14 **forward** is still slightly slower than inductor's (2.93 vs 2.60 ms at
N=3000; 8.83 vs 8.02 at N=10000) - inductor fuses that branch to a single kernel,
while the kernel here loops over atoms with a `(BLOCK_S, BLOCK_R)` tile. Block
sizes are untuned. The backward is where the win is, and it wins on both branches.

Toggle: `GALLOP_TRITON_INTENSITIES=0`.

## Design notes

- Parallelism is over samples. The atom chain is serial; it is hidden by running
  many sample-blocks concurrently.
- Positions live in an atom-major scratch buffer `(n_atoms, n_samples, 3)` so
  every per-atom access made by a sample-block is fully coalesced.
- Parents are reached by **pointer** arithmetic on dynamically loaded indices.
  Register indexing is illegal in Triton; pointer indexing is not. This avoids
  per-topology code generation entirely and removes any fragment-size ceiling.
- D2 is built per atom in registers rather than materialised per sample. The
  reference's pre-division by `cos`/`sin` of the reference torsion is replaced by
  `amp*cos(phi)` / `amp*sin(phi)` with `amp = hypot(D2[1], D2[2])`, which is
  equivalent but avoids a division that is singular when a reference torsion is
  near 90°.
- The backward is a fused reverse sweep. Every Z-matrix connection points to an
  earlier atom, so iterating last-to-first is a valid reverse-topological order
  and gradients accumulate in a scratch buffer **without atomics**.
- Writing the sample-major output directly from the chain kernel is slower than
  writing atom-major scratch plus a separate transpose (0.176 vs 0.132 ms).
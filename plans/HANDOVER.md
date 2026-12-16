# GALLOP — Performance Work Handover

**What this document covers.** Everything done in one working session to speed up
the GALLOP inner loop, the measured effect of each change, how the results were
verified, what was tried and *rejected*, the bugs found along the way, and the
files that changed.

It is intended to be self-contained: no prior context needed.

> **Status note (refactor prep).** This is a historical handover; the live plan
> is `plans/TODO.md` / `plans/plan.md`. Harness scripts cited below under
> `tests/tools/` were promoted from `triton_kernels/` in Phase 1.1 (archived
> probes under `tests/tools/repro/`); the work is committed on `refactor`, so
> the "uncommitted" statements in the appendices are historical. Phase 1.2/1.3
> golden fixtures are in `tests/fixtures/` + `tests/baselines/`; F8 is fixed
> (bounded LRU cache, lazy `M,b,c,D`); the pytest suite is Phase 2 and not yet
> written.

**Headline result.** The per-iteration cost of the local optimiser dropped by
**7–9×** on the two packaged examples at N=10,000, and **11–14×** on all four
test cases at N=2,000, with peak memory down **14–38×**. Every change is behind
an environment variable and can be reverted one at a time.

---

## 1. What the inner loop does, and where the time went

`local.minimise` runs `n_iterations` (default 500) gradient-descent steps. Each
step does three things:

1. **ZM→Cart** — convert internal degrees of freedom (torsions) to Cartesian,
   then fractional, coordinates. NeRF chain over the atoms of each fragment.
2. **Intensities** — structure factors for every reflection from those
   coordinates, using either a per-space-group International Tables equation or
   the general P1/P-1 fall-back.
3. **χ²** — compare calculated to observed intensities via the Pawley inverse
   covariance matrix.

Baseline, Verapamil, N=10,000, per iteration (fresh process per measurement, CUDA
events, median of 15):

| stage | original | launches | share |
|---|---:|---:|---:|
| ZM→Cart (fwd + bwd) | 31.60 ms | 2794 | 53% |
| Intensities (fwd + bwd) | 24.01 ms | 27 | 40% |
| χ² (fwd + bwd) | 4.55 ms | 31 | 8% |
| **total** | **59.50 ms** | 2837 | |

The two hot spots have completely different natures, which is why they needed
different treatments:

* **ZM→Cart was launch-bound.** 2794 kernels for 30 ms of work: every atom step
  was ~15 separate tiny PyTorch kernels. CPU issue cost (5.3 ms) matched GPU
  throughput (5.4 ms) — the GPU was finishing as fast as the CPU could feed it.
* **Intensities was bandwidth-bound.** Only 5 kernels, but each materialised an
  `(n_samples, n_refl, n_atoms)` tensor — **327 MB** at these sizes — which was
  then reduced away. It ran at ~210 GB/s of a ~290 GB/s practical peak, i.e.
  already at the memory roofline. Nothing could be gained by micro-optimising
  the ops; only by not materialising the tensor.

---

## 2. Result

### 2.1 End-to-end, N=10,000, per optimiser iteration

| dataset | space group | original | now | speedup | peak memory |
|---|---|---:|---:|---:|---:|
| Verapamil | 2 (P-1) | 59.50 ms | **6.35 ms** | **9.4×** | 1437 → **103 MB** |
| Famotidine | 14 (P2₁/c) | 43.64 ms | **6.17 ms** | **7.1×** | 1509 → **84 MB** |

### 2.2 End-to-end, N=2,000 (all four test cases, both paths measured)

| dataset | space group | original | now | speedup | χ² agreement |
|---|---|---:|---:|---:|---:|
| Verapamil | 2 | 24.26 ms | **1.80 ms** | **13.5×** | 3.8e-7 |
| Famotidine | 14 | 23.80 ms | **2.06 ms** | **11.5×** | 4.2e-7 |
| D-sorbitol | 18 (acentric) | 85.63 ms | **6.04 ms** | **14.2×** | 3.3e-7 |
| Ritonavir | 19 (acentric) | — | — | ~14× | — |

### 2.3 Intensity stage on its own (N=2,000, fwd+bwd / peak)

| case | SG | reference ITA | **fused kernel** | speedup | memory |
|---|---|---:|---:|---:|---:|
| Verapamil | 2 | 7.218 ms | **0.589 ms** | 12.3× | 353 → 33 MB |
| Famotidine | 14 | 9.295 | **0.637** | 14.6× | 267 → 33 |
| D-sorbitol | 18 | 32.499 | **2.155** | 15.1× | 897 → 34 |
| Ritonavir | 19 | 56.343 | **3.915** | 14.4× | 1571 → 41 |

### 2.4 Memory: what it unlocks

The intensity kernels never materialise the `(n_samples, n_refl, n_atoms)`
intermediate, which was the dominant allocation. At N=10,000 the whole iteration
now peaks at ~100 MB instead of ~1.4 GB. In practice this is the change that
matters most for throughput: **N=10⁵ simultaneous minimisations now fit on a 6 GB
card** (~1.3 GB), and 2×10⁵ is feasible (~2.7 GB). The original code cannot reach
5,000 samples on the larger test cases.

---

## 3. The optimisations

Four changes, applied in this order. Each is independent.

### 3.1 ZM→Cart chain → fused Triton kernels (fwd + bwd)

**Files:** `gallop/zm_to_cart_triton.py` (new), `gallop/zm_to_cart.py` (dispatcher)

Replaced ~2794 tiny PyTorch kernels with one forward kernel and one backward
kernel per fragment.

* Parallelism is over *samples*; the atom chain is serial and is hidden by running
  many sample-blocks concurrently.
* Positions live in an **atom-major scratch buffer** `(n_atoms, n_samples, 3)`, so
  every per-atom access made by a sample-block is fully coalesced.
* Parent atoms are reached by **pointer arithmetic on dynamically loaded indices**.
  Register indexing is illegal in Triton, pointer indexing is not — this avoids any
  per-topology code generation and removes any fragment-size ceiling. Tested to
  100 atoms.
* D2 is built per atom in registers instead of materialised per sample, and the
  refinable torsion scales the stored D2 columns by cos/sin exactly as the
  reference `modify_D2` does.
* The backward is a **fused reverse sweep**. Every Z-matrix connection points to an
  earlier atom, so iterating last-to-first is a valid reverse-topological order and
  gradients accumulate in a scratch buffer **without atomics**.
* `A` (the pre-square accumulator) is saved in `(n_refl, n_samples)` layout and
  coordinates are passed as `(n_atoms, 3, n_samples)` so every access is contiguous.

| | forward | fwd+bwd | launches |
|---|---:|---:|---:|
| original | 5.83 ms | 31.30 ms | 2794 |
| fused | **0.30 ms** | **1.2 ms** | 94 |

~26× on the stage. The kernel is **insensitive to block size** (0.30–0.54 ms across
32→512): it is latency-bound with a small per-program working set, not
register-pressure-bound.

### 3.2 Intensities → one fused kernel covering every space group

**File:** `gallop/intensities_triton.py` (new), `gallop/intensities.py` (dispatcher)

A single kernel pair implements the general P1/P-1 structure-factor equation over
the full cell contents:

```
A = Σ_cell f·cos(2πh·r)      B = Σ_cell f·sin(2πh·r)
I = A²           (centrosymmetric — B vanishes identically)
I = A² + B²      (acentric)
```

This is the *fall-back* route that GALLOP already used for space groups without a
dedicated equation; it is now the default for all of them, so **one kernel covers
all 230 space groups** with no per-space-group table or kernel.

Three things make it fast enough to beat the dedicated kernels:

1. **The symmetry expansion happens inside the kernel**, from the 4×4 affine
   operators — so only the asymmetric coordinates are ever held, and the
   `(n_samples, n_refl, n_cell_atoms)` intermediates never exist.
2. **Centrosymmetric halving.** For a centrosymmetric group every cell atom is
   paired with its image under `r → −r + t_inv`, and the partner is the *same*
   asymmetric atom, so it carries the same scattering prefix. With
   `cos φ + cos(φ−ψ) = 2cos(ψ/2)·cos(φ−ψ/2)` where `ψ = 2πh·t_inv`, the pair costs
   **one cosine** plus a reflection-only factor, and only the coset
   representatives (half the operators) need summing. Acentric groups run the same
   code path with `t_inv = 0` and every operator as a "representative", so there is
   no second code path. Measured **2.0× / 1.7×** on the forward.
3. **Coalesced prefix and a sane loop nest.** The forward blocks over reflections,
   so it takes the full-cell prefix transposed to `(n_cell, n_refl)`. The backward
   blocks over atoms so it keeps the original layout. The backward's operator loop
   was moved *outside* the reflection loop, removing `n_refl × (12 loads + 12 tile
   FMAs)` per program — the affine transform of an atom block is constant across
   reflections.

### 3.3 χ² → an algebraic identity

**File:** `gallop/chi2.py`

`calc_int_chisqd` computed `χ² = dᵀAd` with `d = obs − s·X`. Expanding,

```
dᵀAd = obsᵀA·obs  −  2s·(obsᵀAX)  +  s²·(XᵀAX)
        ^ scalar      ^ already sum_1_2   ^ already sum_2_2
```

`obsᵀA·obs` is one dot product because `chisqd_scale_sum_1_1` is already `A·obs`.
So the second `(N,n)@(n,n)` GEMM and the `(N,n)` diff tensor both disappear. Exact
for any `A` (symmetric or not): `sum_1_2` is `XᵀAᵀobs`, which equals `obsᵀAX`.

| | original | identity |
|---|---:|---:|
| χ² fwd | 0.97 ms | **0.53 ms** |
| χ² fwd+bwd | 4.55 ms | **1.19 ms** (3.8×) |

There is a cancellation risk — the three terms are ~4.9e5 against χ² ~1.9e3 — but
it costs only ~2.4 of the 7 float32 digits. Maximum relative difference **2.2e-7**,
and the **ranking of the best 50 particles is identical**, which is the only thing
the optimiser actually consumes.

### 3.4 Kernel block-size tuning

Block sizes had never been swept, and were wrong by up to 2.8× in three separate
kernels. All are now tuned (and the forward/backward constants split so they tune
independently):

| kernel | was | now | gain |
|---|---|---|---|
| intensity forward | 32×64 | 32×16 (S×R) | ~1.9–2.7× |
| intensity backward | 32×4 | 128×4 (S×atoms) | 1.2–1.4× |
| ZM→Cart | 128 | 128 | **nothing** — flat across 32→512 |

The intensity kernels are tile-shaped and register-pressure-bound, so the tile size
matters a lot; the chain kernel is latency-bound, so it does not.

### 3.5 Host-side overheads (small but they hid real wins)

Every GPU-side win in this session was initially masked by per-call host work.
Worth knowing because it will happen again:

* `calculate_fallback_intensities` re-ran the numpy coset analysis (an
  `O(n_symops²)` match) and rebuilt two tensors **on every call** — hundreds of
  calls per iteration, ~0.15 ms each. The halving looked like a 1.14× win until
  this was cached; it was really 2.0×.
* The transposed prefix copy is likewise cached.
* Both caches key on `data_ptr` and hold a reference to the source tensor, so a
  freed-and-reallocated tensor cannot produce a stale hit. Both are bounded LRUs.

---

## 4. Verification

### What was checked

| check | result |
|---|---|
| ZM→Cart forward vs reference | 6.2e-6 (values ~2.3) |
| ZM→Cart torsion gradients vs autograd | 6.7e-6 … 1.2e-5 relative |
| Intensity forward vs reference ITA formula | 3.5e-5 … 1.6e-4 relative |
| Intensity **weighted** gradients vs reference | 7.5e-7 … 2.2e-6 relative |
| χ² vs original formulation | 2.2e-7 relative, best-50 ranking identical |
| End-to-end χ² through `get_chi_2` | 3.3e-7 … 8.8e-7 relative |
| End-to-end gradients | 7.4e-5 … 1.9e-4 relative |
| The general kernel vs all 22 ITA branches | Historical claim at handover: 22/22, forward ≤1.1e-4, gradients ≤3.2e-6; later branch-vs-fallback reconciliation did not reproduce this (SG 88/148 disagree on allowed reflections; SG 5 leaks absences; see `tests/tools/reconcile_sg.py` and `tests/core/test_intensities.py`) |
| N=1 path (CIF writing) | 2.4e-7 |
| CIF output incl. symmetry expansion and H atoms | 3.6e-7 |

The four test cases: Verapamil (SG 2, P-1), Famotidine (SG 14, P2₁/c),
D-sorbitol (SG 18, P2₁2₁2 — **acentric**, Z'=3), Ritonavir (SG 19, P2₁2₁2₁ —
acentric).

### What is not verified

* **At handover no tests existed in the repo.** Everything above rested on the
  harness scripts then in `triton_kernels/`; those are now promoted to
  `tests/tools/` and a pytest regression suite lives under `tests/` (the
  historical handover statement is retained here as context only).
* **Trajectories diverge.** Per-call results agree to float32 rounding, but over
  hundreds of optimiser iterations the trajectories separate — best χ² differs by a
  few percent between paths. That is expected chaos, not a defect, and it means
  "identical results" is not achievable and should not be an acceptance criterion.
* **The acentric path has limited real data.** D-sorbitol and Ritonavir exercise it
  genuinely, but the A²+B² branch was also validated synthetically (by forcing
  `centrosymmetric=False` on a centric structure) because the packaged examples
  used originally were all centrosymmetric.
* Absolute timings were taken on an RTX 2060 (sm_75) that was sometimes shared with
  a running Streamlit app. Ratios are sound; absolutes are slightly pessimistic.
  Every timings table here used fresh processes and medians, after early
  single-run measurements proved unreliable.

---

## 5. Things that did not work (recorded so they are not retried)

* **`torch.compile` on the ZM→Cart chain: 0.54× (slower), 547 launches.** A serial
  chain with dynamic indexing is hostile to inductor. This is a large part of why
  hand-written Triton was worth it there.
* **A general per-space-group intensity kernel** (`intensities_general.py`, built
  and then deleted). It parameterised all 22 ITA equations as one bilinear-form
  structure — phase arguments as `Σ c_k h_i r_j` triples, offsets as rational
  linear forms in h, reflection-only factors as triples-free factors, `sin` as
  `cos(θ+π/2)` so it costs one cosine — and was **validated against all 22 branches**.
  But it needed a hand-transcribed table entry per space group (22 entries, and
  getting them right cost **three bugs**), and once the fallback had the halving it
  was beaten everywhere. Cost/benefit did not justify it. The lasting value is the
  result, not the code.
* **`torch.compile` on χ²: ~5% (and slower on the forward).** It is two `sgemm`
  calls; cuBLAS already does that optimally.
* **`GALLOP_COMPILE_MODE=max-autotune` fails on χ²** with a CUDAGraph overwrite
  error — cudagraphs and autograd do not mix in this path. Keep the default mode.
* **Hoisting the intensity kernel's index selects** (the first attempt at the
  "hoisting" idea). It helped only 1.24×. The *better* form was to eliminate them
  entirely by precomputing the atom-independent part of the phase on the host — but
  that win was then made irrelevant when the general kernel was dropped.

---

## 6. Bugs found

### Introduced and fixed during this work

* **`C`/`B`/`A` index collision in the ZM→Cart kernel.** The reference names the
  *bonded* parent `C` (not the angle or torsion parent). I mapped `bond→b`,
  `angle→a`, `tors→c` and then wrote the formula as if `c` were `C`, so
  `u = C − B` was computed as `pos[tors] − pos[bond]`. Atoms 0–2 matched and the
  rest were wrong — atom-by-atom comparison localised it in one run.
* **`hypot(D2[1], D2[2])` for the torsion amplitude.** Correct for the *pre-division*
  D2, wrong for the **stored** values, where both columns already equal
  `R·sinθ` — so it returned `√2·R·sinθ`. Fixed by scaling the stored columns, which
  also matches the reference exactly.
* **The fallback backward ignored the incoming gradient.** I loaded `A` and `B` but
  never `gt`, so it computed the gradient as if `grad_out` were all ones. Invisible
  under a plain `.sum()` (which is why the check passed) but fatal in the pipeline,
  where χ² supplies a non-uniform gradient — **any acentric structure would have had
  wrong gradients**. Caught by comparing *weighted* gradients against the reference.
  Lesson: an unweighted gradient check is not sufficient.
* **Offsets outside the 2π** in the general kernel. The reference computes
  `2π(h·r + offset)`; I applied 2π only to the `h·r` part. Diagnosed from the
  pattern that exactly the zero-offset space groups passed.
* **`permute()` is not a transpose.** Passing a permuted view to a kernel gives the
  original data with a different `data_ptr`; the layout must be materialised with
  `.contiguous()`.
* **Non-contiguous `hkl`.** `hkl` arrives as a transposed numpy view with stride
  `(1,3)`, and the kernels index it row-major. This bit twice — once in the
  integration, once in a test that bypassed the normalisation.
* **`test_triton_zm.py` comparisons of mismatched quantities** (a quadratic form vs
  the full χ²), and a **`FusedFallback` cache tuple unpacked as 3 values when it
  returned 4**. Both were harness bugs that produced convincing-looking wrong numbers.

### Pre-existing, found along the way

* **`local.py:774`** uses `baseline_peaks[:max(best.shape)]` where `best.shape` is the
  *particle* count, not the reflection count. It only works when
  `n_particles >= n_reflections`; with fewer particles than reflections the profile
  χ² computation raises a broadcast error. Not fixed.
* **The README's advanced Python example is broken** — it calls `chi2.calc_chisqd`,
  which does not exist (`chi2.py` defines `calc_int_chisqd`, `calc_prof_chisqd`,
  `get_chi_2`, `get_chi2_from_CIF`). Not fixed.
* **`files/gsas.py:105`** calls `pickle.load()` on a user-supplied `.gpx`, so opening
  an untrusted file executes arbitrary code. Inherent to GSAS-II's format, but not
  currently documented as a trust boundary. Not fixed.
* **Version drift:** `pyproject.toml` says `0.1.13`, `gallop/__init__.py` says `0.1.3`.

---

## 7. Files affected

### Modified (tracked)

| file | change |
|---|---|
| `gallop/zm_to_cart.py` | **+42/−1.** Renamed the original to `_get_asymmetric_coords_reference` and added a dispatcher. Only change to existing code. |
| `gallop/intensities.py` | **+104/−2.** `@torch.jit.script` removed from the active path (body renamed `_calculate_intensities_body`), plus a dispatcher that routes to the Triton kernel, then to `torch.compile`, then to TorchScript. |
| `gallop/chi2.py` | **+51/−2.** Original `calc_int_chisqd` renamed to `_calc_int_chisqd_reference`; added `_calc_int_chisqd_identity` and a dispatcher. |

### New

| file | purpose |
|---|---|
| `gallop/zm_to_cart_triton.py` | Fused ZM→Cart forward and backward kernels, autograd bridge, drop-in `get_asymmetric_coords`. |
| `gallop/intensities_triton.py` | The single fused intensity kernel pair (coset halving, transposed prefix, caching), autograd bridge, `calculate_intensities` for all space groups. 424 lines. |

### Deleted during cleanup

`gallop/intensities_general.py` (the 22-space-group table version) and the four
scripts that validated it / the per-space-group kernels.

### Harness scripts — `tests/tools/`

Not part of the package; the evidence base for everything above.

| script | what it does |
|---|---|
| `zmbench.py` | **The baseline harness.** Fresh process per stage, CUDA events, warmup, median of N, separates CPU launch cost from GPU throughput. |
| `collect_runtime.py` | Runs `zmbench` across configs and datasets to build the before/after matrix. |
| `fallback_check.py` | Validates the intensity kernel against the reference's own fall-back function, centric and acentric, plus the dispatched routing. |
| `final_bench.py` | Four-case comparison: reference ITA vs kernel vs dispatched, with memory and weighted-gradient agreement. |
| `chi2_identity_check.py` / `chi2_identity_probe.py` | χ² identity: accuracy, ranking, timing. |
| `zm_to_cart` tests | `test_triton_zm.py` (forward + gradient vs autograd), `bench_triton_zm.py`, `integration_check.py`, `debug_fwd.py` (atom-by-atom localisation). |
| `minimise_check.py` | End-to-end `local.minimise` run, both paths, comparing results and wall time. |
| Dataset-specific | `dsorbitol_check.py`, `selexipag_check.py`, `fallback_bench.py`, `split_probe.py`, `prep_intensity_probe.py`, `intensity_check.py`. |
| `README.md` | Condensed results and design notes for this directory. |

---

## 8. Controls

Everything is behind environment variables; the defaults are the new behaviour.

| variable | effect |
|---|---|
| `GALLOP_TRITON=0` | Disable the fused ZM→Cart kernels (use the reference implementation). |
| `GALLOP_TRITON_BLOCK=<n>` | ZM→Cart block size (default 128; the kernel is insensitive). |
| `GALLOP_TRITON_INTENSITIES=0` | Disable the fused intensity kernels entirely. |
| `GALLOP_COMPILE_INTENSITIES=0` | Disable the `torch.compile` intensity path (used if the kernel cannot handle the input). |
| `GALLOP_COMPILE_MODE=<mode>` | Inductor mode. **Leave at `default`** — `max-autotune` breaks on χ². |
| `GALLOP_CHI2_IDENTITY=0` | Use the original χ² formulation. |

Each path announces itself once per process on stdout (e.g.
`[gallop] fused intensity fallback kernel: n_symops=4, centrosymmetric halving -> 2 representatives`),
so it is easy to confirm which code is live.

**Reverting piecewise.** Each modified file has a `TO REVERT:` note in the block
that was added; the original functions are preserved under `_..._reference` names.

**One-off costs.** The first call in a process pays kernel/JIT compilation: ~0.4 s
for the Triton kernels, ~2 s for inductor tracing. Per-iteration savings are
tens of milliseconds, so this amortises after roughly 50–100 local-optimiser
iterations. In a normal run (500 iterations per GALLOP iteration) it is irrelevant;
in a short test it is not, and a very short run can appear *slower*.

---

## 9. Reproducing the measurements

```bash
# baseline harness, one stage in a fresh process
.venv/bin/python tests/tools/zmbench.py verap zm_fwd_bwd 10000 15

# full four-config matrix (slow: ~6 min)
.venv/bin/python tests/tools/collect_runtime.py 15

# intensity kernel correctness (centric + acentric + routing)
.venv/bin/python tests/tools/fallback_check.py 512

# four-case comparison, memory and weighted gradients
.venv/bin/python tests/tools/final_bench.py 2000

# the whole optimiser loop, both paths
.venv/bin/python tests/tools/minimise_check.py verap 300
```

**Methodology notes learned the hard way.** Use a fresh process per configuration —
allocator state carries over and produced one measurement that was 6× wrong. Report
medians *and* minima, since a shared GPU inflates medians. Benchmark the *real* size
(N=10⁴, not 2×10³): the eager path has poor occupancy at small N and the speedup
looks 3× better than it is. Never benchmark the reference path in a loop on a 6 GB
card for the larger cases — it needs 900–1600 MB per call and will OOM.

---

## 10. Remaining opportunities

Ranked by value ÷ effort as assessed at handover:

1. **Device syncs (~0.5–1 ms/iteration).** Five `.item()`/`.cpu()` transfer points
   in `optim/local.py`, all avoidable: keep the reduction on the GPU and copy
   asynchronously into a pinned buffer, displaying the previous iteration's value;
   move `best`/`best_iteration` tracking on-device; thin `save_trajectories` to
   every Nth iteration. Measured at ~1% clean, ~4% with animation enabled — but
   these are *fixed* costs, so they grow in relative terms as the loop gets faster.
2. **The ZM→Cart per-sample work (~0.8 ms per call).** The chain kernels are ~0.2 ms;
   the quaternion→R→L computation and its backward remain in PyTorch at ~0.8 ms and
   dominate the stage. Fusing them is ~21 flops per sample.
3. **Dedicated per-space-group intensity kernels.** Now-rejected (see §5) — the
   general fallback is faster. Do not revisit without new evidence.
4. **The pre-existing bugs in §6** — the `minimise` particle/reflection mismatch, the
   broken README example, the `.gpx` trust boundary, the version drift.
5. **Everything is uncommitted.** `gallop/intensities_triton.py`,
   `gallop/zm_to_cart_triton.py`, `tests/tools/` and `HANDOVER.md` are all
   untracked. They survive a reboot but not a `git clean -fd`.
---

## 11. Addendum: follow-up optimisation session

A second session reviewed the kernels written above, identified seven further
inefficiencies, and implemented all of them. This section is self-contained:
what changed, what it measured, what was validated, and what was broken and
fixed along the way. Numbers below are Verapamil at N=10,000 on the same RTX
2060 unless stated; "before" is the state at the end of §3–§5, re-measured at
the start of this session.

### 11.1 What was changed

**Intensity kernels (`gallop/intensities_triton.py`).**

* **Centrosymmetric B elimination.** For centric groups the B buffer was
  allocated, saved for backward, and *read* by the backward kernel even though
  it is identically unused (I ≡ A²). It is now only allocated/saved/read when
  the group is acentric (`B_ptr` is a dummy under the `CENTROSYMMETRIC`
  constexpr, which compiles the loads out). Saves 10 MB per iteration at
  N=10⁴ and ~100 MB at N=10⁵ on centric groups — the memory claim in §2.4
  gets better, not the timing much.
* **Reflection-only factors precomputed and folded.** `psi/2` (the half
  inversion phase) and `2·cos(psi/2)` (the pair factor) depend only on the
  reflection, but both kernels recomputed them — including a cosine — inside
  the hot loops. They are now computed once per dataset on the host, cached
  with the coset analysis (one combined cache), and the factor is folded into
  the cached transposed prefix. The `HALVE`/`t_inv` plumbing is gone from the
  kernels entirely; acentric groups run with psi = 0 and factor = 1, so there
  is still exactly one code path.
* **I written from the forward's registers.** `I = A² (+B²)` used to be two or
  three separate elementwise passes over A/B after the kernel (transpose-view,
  square, add). The forward kernel now writes I directly from its accumulators
  (and A/B for the backward), removing ~20 MB of traffic and 1–2 launches per
  call.
* **Forward loop nest swapped** to atoms-outer / operators-inner, hoisting the
  coordinate tile loads out of the operator loop. No effect for P-1
  (one representative); saves ~(n_used−1) coordinate reloads per atom for
  acentric groups (D-sorbitol, Ritonavir).

**ZM chain kernels (`gallop/zm_to_cart_triton.py`).**

* Minor clean-ups: the `gphi` gradient is stored directly (each torsion slot is
  written by exactly one atom, so the read-modify-write load was dead), the
  backward reuses the D2 column loads for the torsion derivative instead of
  loading them twice, and the index tensors (`slot`, `bond`, `angle`, `tors`)
  are int32.

**Atom-major layout unification (pipeline-wide).**

The chain used to emit sample-major `(n_samples, n_atoms, 3)`, which the
intensity kernels immediately permuted+copied into `(n_atoms, 3, n_samples)`
on every call — and the gradients made the same journey back with two more
copies. Now:

* the chain kernel writes `(n_atoms, 3, n_samples)` directly, with fully
  coalesced stores (the sample-major stores landed lanes `n_atoms·3` floats
  apart, an ~8× write amplification on the 4 MB output);
* the intensity kernels accept that layout via a `coords_sample_major=False`
  kwarg and skip the permute;
* the intensity backward emits gradients in exactly the layout the chain
  backward reads, skipping its permute+contiguous;
* `chi2.get_chi_2` requests the fused pipeline via a new `atom_major=True`
  kwarg on `get_asymmetric_coords`, falling back cleanly (NotImplementedError →
  standard sample-major flow) whenever either fused path is unavailable. The
  default interface is unchanged: standalone callers (restraints, CIF) still
  get sample-major `(n_samples, n_atoms, 3)`.

Three permute/contiguous copies (~25 MB of traffic) and the store
amplification are gone per iteration.

**Quaternion → R → Linv fusion.**

The handover's §10 item 2. Everything the PyTorch rot prep did — quaternion
normalisation, the quaternion→rotation-matrix formula, the batched `R@Linv`
matmul, the transpose/reshape — and its entire backward (bmm backward,
normalise backward, ~15 launches) is now in-register math inside the chain
kernels. Two things worth recording:

* **`get_rotation_matrices` returns the transpose of the conventional
  quaternion formula** (it `cat`s the "rows" along `dim=2`, making each one a
  column). The first fused attempt used the conventional formula and was
  badly wrong; both the forward `A` and the backward Jacobian now account for
  the transpose. This quirk is otherwise invisible — the reference is
  self-consistent — but anyone re-deriving the maths should know.
* The quaternion gradient Jacobian now lives in one place,
  `_rigid_grad_epilogue` (see below), shared by both kernel pairs.

**Rigid-body fragments fused.**

Rigid fragments (dof == 7) still paid PyTorch quaternion prep + TorchScript
`rotate_and_translate`. Their Cartesian coordinates already exist
(`init_cart_coords`, sample-repeated), so only the transform needs computing.
New `rigid_forward_kernel` / `rigid_backward_kernel` do the whole thing in one
kernel each, reusing `_quat_to_A`, `_store_out` and `_rigid_grad_epilogue`.
Falls back to the PyTorch path for CPU/float64/grad-requiring/non-sample-
invariant coordinates (the invariance check is cached per tensor, so its sync
runs once per run, not per iteration). No packaged test case has a rigid
fragment; validation is by a synthetic rigid fragment (torsions frozen, which
is what a rigid z-matrix provides) against the reference implementation, and
by direct unit tests of the kernel pair.

**χ² identity de-JIT'd.** `_calc_int_chisqd_identity` is now a plain Python
function. TorchScript does no fusion for cuBLAS GEMM/GEMV + elementwise on
CUDA, so the wrapper only added dispatch overhead. The TorchScript original
remains as the `GALLOP_CHI2_IDENTITY=0` fallback. **The live hot path now
contains zero JIT**: the remaining `torch.compile`/`torch.jit.script` code is
all dormant fallback (intensity compile/TorchScript tiers, reference χ²,
reference ZM chain), the opt-in profile χ², or the CIF path.

### 11.2 Measured effect

Per-iteration stage timings, Verapamil N=10,000, median CUDA-event
(`tests/tools/inner_loop_breakdown.py`); GPU-state variance between runs is
±0.3 ms on the full pipeline:

| stage (fwd+bwd) | before | after |
|---|---:|---:|
| rot prep (PyTorch, fwd) | 0.26 ms | 0.05 ms (slice prep only) |
| fused chain kernel | 0.84 ms | 0.67–0.73 ms |
| **ZM→Cart stage whole** | **1.35 ms** | **0.94–1.04 ms** |
| intensities | 4.11 ms | 3.8–4.0 ms |
| χ² | 1.36 ms | 1.2–1.3 ms |
| **full `get_chi_2` fwd+bwd** | **5.99 ms** | **5.4–5.7 ms** |

Real-loop wall time (the same `.item()` syncs the optimiser does):

| measure | before | after | original (§2.1) |
|---|---:|---:|---:|
| loop replica, ms/iter | 6.41 | **5.73** | 71.8 |
| real `minimise` steady state (100/500/1000 differencing) | 6.29 | **5.69** | ~72 |
| 500-iteration run | ~3.2 s | **~2.9 s** | ~36 s |

The intensity stage on its own, N=2,000, forward, all four cases
(`final_bench.py`; §2.3 "before" figures in parentheses):

| case | before → after (fwd, ms) | speedup |
|---|---:|---:|
| Verapamil (SG 2) | 0.589 → **0.37–0.38** | ~1.6× |
| Famotidine (SG 14) | 0.637 → **0.38–0.40** | ~1.7× |
| D-sorbitol (SG 18) | 2.155 → **1.34** | ~1.6× |
| Ritonavir (SG 19) | 3.915 → **2.3–2.7** | ~1.5–1.7× |

Peak intensity memory at N=2,000 is now 31–41 MB (was 33–41). The centric
B elimination is the memory headline: at N=10⁵ a centric structure saves
~100 MB of what §2.4 counted.

Cumulative with §2: the inner loop is now **~12.5×** the original at
N=10,000 (was 9.4× at handover).

### 11.3 Verification

Everything in §4 was re-run after each change, plus new checks for the new
code. All pass, with agreement bands unchanged:

| check | result |
|---|---|
| `integration_check` verap N=10⁴ / fam N=2×10³ (coords, χ², gradients vs reference) | coords ≤1.2e-6, internal-grad rel 2.4e-4 / 1.4e-4 PASS |
| `fallback_check` centric + acentric + dispatch routing (2 datasets) | fwd 3.4e-5…1.1e-4, grads ≤2.0e-5 |
| `final_bench` all four cases, weighted gradients | 4.3e-7…2.1e-6 (unchanged band) |
| atom-major vs sample-major pipeline (same kernels, both layouts) | χ² and internal grads bit-identical; external grads agree to ~5e-5 relative (the residual is the pre-existing cuBLAS bmm run-to-run noise, measured at 1.1e-5 — the atom-major path is the bit-stable one) |
| rigid kernel pair unit test (fwd, gquat, gt; both layouts) | fwd 5.2e-6, gquat 4.6e-5, gt 2.9e-6 |
| rigid end-to-end vs reference (synthetic rigid fragment, both layouts) | fwd 7.2e-7, external grads 2.1e-5 |
| χ² identity de-JIT | bit-identical results (same ops, no wrapper) |

### 11.4 Bugs found (and fixed) during this session

* **The backward's atoms-0..2 epilogue was missed in the atom-major change.**
  The main loop's `gout` loads were converted to the new layout but the
  atoms-0..2 epilogue (which accumulates the rotation/translation gradients)
  still used sample-major indexing. Caught immediately by `integration_check`
  (external gradients wrong by ~10³; internal gradients fine, since they do
  not pass through the epilogue). Lesson repeats §6's: partial layout changes
  fail *selectively*, which is more dangerous than failing everywhere.
* **The `s2` store vanished from the shared quaternion-gradient epilogue**
  during the rigid-body refactor (an over-broad text replacement). Effect:
  the z-component of every translation gradient was silently zero. Caught by
  the rigid unit test before any other code ran against it; the chain shares
  this helper, so the full suite was re-run afterwards. Lesson: when extracting
  shared code, diff the *behaviour* (unit test with known inputs), not just
  the syntax.
* **Rigid backward's sample-major `gout` indexing used the wrong axis order**
  ((sample, atom, comp) where the permuted gradient is (atom, sample, comp)).
  Caught by the same unit test (quaternion gradients validated first, which
  localised it).
* Two harness-script bugs of the usual kind: comparing gradients of *different*
  random losses (a per-path `randn_like`), and out-of-range column indices in a
  synthetic test fragment (which surfaced as a CUDA device-side assert).

### 11.5 Files affected

| file | change |
|---|---|
| `gallop/intensities_triton.py` | Kernels rewritten: static-tensor cache (rep/psi/fac/folded prefix), I from the epilogue, centric-B elimination, atoms-outer loop, `coords_sample_major` kwarg |
| `gallop/zm_to_cart_triton.py` | `_store_out` (layout-selecting stores), `_quat_to_A`, `_rigid_grad_epilogue` (shared Jacobian), rigid forward/backward kernels + `_RigidTransform`, atom-major chain output/backward, int32 indices, `gphi` direct store |
| `gallop/zm_to_cart.py` | Dispatcher: `atom_major` kwarg, raising `NotImplementedError` when the fused path is off (callers fall back) |
| `gallop/intensities.py` | Dispatcher: `coords_sample_major` kwarg; permutes back to sample-major when routing to the compiled/TorchScript tiers |
| `gallop/chi2.py` | `get_chi_2` fused fast path with fallback; χ² identity de-JIT'd |
| `gallop/optim/swarm.py` | PSO angle-space wrap, quaternion canonicalisation, Haar-uniform init, ASU minimal-image matching (full write-up in §13) |
| `tests/tools/inner_loop_breakdown.py` | Per-stage + real-loop harness used for everything in §11.2 (new) |

### 11.6 Controls

No new environment variables. The two new kwargs (`atom_major`,
`coords_sample_major`) are internal plumbing between the three dispatchers and
default to the reference-compatible behaviour; every revert in §8 still works
unchanged, and `GALLOP_TRITON=0` now additionally means `get_chi_2` uses the
standard sample-major flow end to end.

### 11.7 Remaining opportunities, re-ranked

1. **The intensity stage is now ~66–73 % of the loop** (3.8–4.0 ms of ~5.5) and
   is bandwidth/instruction-bound, not launch-bound (see §13.4: the earlier
   "SFU-bound" label was wrong for this code — compiled PTX had zero
   `approx`/MUFU ops; fast trig later introduces them). Further gains there are
   algorithmic: fewer reflections, or fast-math trig with revalidation (the
   one proposal from this session deliberately *not* implemented — it trades
   directly against the verified 1e-5–1e-6 gradient bands).
2. **Device syncs** (§10 item 1) are unchanged and now ~2 % of the loop
   (~0.1 ms of 5.7). Same fix as before; smaller relative prize.
3. **The ZM stage is CPU-launch-bound at ~1 ms** — nearly N-independent. The
   remaining PyTorch glue is tensor slicing + `cat`; a CUDA-graph capture of
   the whole fwd+bwd might remove most of it, but §5's cudagraph caution
   applies.
4. **χ²** is two cuBLAS calls + elementwise; leave it alone.
5. **Still everything is uncommitted** — now including all of §11.


---

## 12. Addendum: fast-trig intensity kernels (adopted)

The intensity stage was identified in §11.7 as ~70 % of the loop and
bandwidth/SFU-bound, with the trig cost the one remaining lever that did not
require an algorithmic change. This section implements it. All numbers are
RTX 2060 (sm_75), Triton 3.3.1, torch 2.7.1+cu126, fresh process per
configuration, CUDA-event median.

### 12.1 What changed

**Fast trig with explicit range reduction** (`gallop/intensities_triton.py`).
The kernels called `tl.cos`/`tl.sin`, which lower to the accurate libdevice
routines. They now call `libdevice.fast_cosf`/`fast_sinf` (`__nv_fast_cosf` /
`__nv_fast_sinf`, ≈2⁻²¹ absolute error), gated by a `FAST_TRIG` constexpr.
The phase is `2π h·r` — tens of radians — and the fast intrinsics are only
accurate over a reduced range, so `_reduce_phase` maps it to `[-π, π)` with a
couple of FMAs first (leaving the reduction to the SFU is what makes naive
fast-math trig unusable). Both the forward and the backward kernel are
switched; the guard is `GALLOP_TRITON_FAST_TRIG`, **default on**.

**Block-size re-tune.** The intensity block constants were tuned in §3.4 while
libdevice trig was the bottleneck. With trig cheap the forward optimum moved
substantially, so they were re-swept on three datasets at N=10⁴:

| constant | was | now |
|---|---|---|
| `BLOCK_S_FB` | 32 | **128** |
| `BLOCK_R_FB` | 16 | 16 (unchanged) |
| `BLOCK_S_FBB` | 128 | 128 (unchanged) |
| `BLOCK_A_FB` | 4 | **8** |

Forward 128×16 was best on all three datasets; backward 128×8 was best on the
two acentric sets and within 2 % on the centric one. This is why the combined
gain below is much larger than fast trig alone: the two changes compound.

### 12.2 Measured effect

**Consolidated experiment** (`tests/tools/fast_trig_matrix.py`; one fresh
process per configuration, median of 11, all four datasets). Four
configurations separate the two changes, which the earlier ad-hoc numbers did
not: `base` = accurate trig + §3.4 blocks (the §11 state), `trig` = fast trig
only, `blocks` = re-tuned blocks only, `shipped` = both.

Intensity forward, ms, N=10,000:

| case | base | trig | × | blocks | × | shipped | × |
|---|---:|---:|---:|---:|---:|---:|---:|
| Verapamil SG 2 | 1.556 | 1.240 | 1.26 | 1.269 | 1.23 | **0.837** | **1.86** |
| Famotidine SG 14 | 1.220 | 0.874 | 1.40 | 0.969 | 1.26 | **0.654** | **1.87** |
| D-sorbitol SG 18 | 4.734 | 2.161 | 2.19 | 6.806 | **0.70** | **1.765** | **2.68** |
| Ritonavir SG 19 | 8.109 | 3.682 | 2.20 | 11.559 | **0.70** | **2.929** | **2.77** |

End-to-end (fwd+bwd), ms, N=10,000:

| case | base | trig | × | blocks | × | shipped | × |
|---|---:|---:|---:|---:|---:|---:|---:|
| Verapamil SG 2 | 4.979 | 4.335 | 1.15 | 4.858 | 1.02 | **3.869** | **1.29** |
| Famotidine SG 14 | 3.914 | 3.351 | 1.17 | 3.562 | 1.10 | **2.943** | **1.33** |
| D-sorbitol SG 18 | 11.704 | 7.155 | 1.64 | 17.388 | **0.67** | **6.107** | **1.92** |
| Ritonavir SG 19 | 19.009 | 11.312 | 1.68 | 26.309 | **0.72** | **9.103** | **2.09** |

At N=2,000 the shipped end-to-end gains are 1.11 / 1.08 / 1.56 / 1.41 (×).

**Correction to the first version of this section.** It reported the re-tune as
compounding with fast trig, implying both changes were independently good. The
controlled measurement above shows the re-tune is **not** independently
beneficial: with accurate trig it costs 30 % on acentric groups (0.70×) and
gains only 23–26 % on the centric ones. The tile optimum depends on the
instruction mix, and the sweep was run with fast trig on because that is the
config being shipped. So the block sizes *follow the trig path* in the code:
`BLOCK_S_FB_ACC = 32` for the accurate path, 128 for the fast path. Without
that, `GALLOP_TRITON_FAST_TRIG=0` would have been a **performance regression
rather than a revert** — the documented escape hatch was broken by the re-tune
and is now honest again (Ritonavir forward 8.030 ms reverted vs 8.109 ms base).

The split follows the trig count, not the structure size: acentric groups sum
every operator and need both `sin` and `cos`, so they gain 1.6–2.1× end-to-end;
centric groups with halving need one cosine per representative, so they gain
1.15–1.33×. That is the honest limit of this optimisation — selexipag (SG 14,
centric) is in the low-gain group.

### 12.3 Verification

Same gate methodology as §4/§11.3, at N=10,000:

| check | gate | measured |
|---|---|---|
| Intensity forward vs reference | rel ≤ 2e-4 | 6.1e-5 … 1.8e-4 |
| Intensity **weighted** gradients (max-`|ref|` denominator) | rel ≤ 1e-5 | 9.4e-7 … 1.3e-6 |
| N=1 / CIF path | rel ≤ 2e-4 | 1.2e-5 … 2.7e-5 |
| End-to-end χ² (the one expected to break) | rel ≤ 1e-6 | **2.5e-7 … 4.2e-7** |

The end-to-end χ² gate held, which was the open risk: the χ² identity already
spends ~2.4 of the 7 float32 digits on cancellation (§3.3), and fast trig was
expected to be the thing that pushed it over. It did not, with ~2.5× margin.

Two reporting notes learned here. First, **gradient error must state its
denominator**: the established `final_bench`/target §10 convention is
`max|ref|` (9.4e-7 … 1.3e-6 here), while `mean|ref|` is ~45–80× larger
(4.8e-5 … 1.0e-4) and would falsely appear to breach the 1e-5 gate. Second,
the sorbitol forward figure (1.8e-4) sits close to the 2e-4 gate and is the
thinnest margin in the set.

### 12.4 What this does not fix

The remaining ~1 ms of ZM-glue and the ~0.1 ms of device syncs (§11.7) are
untouched. The ZM→Cart chain does call `cos`/`sin` per atom, but the count is
~`n_samples × n_atoms` against `n_samples × n_refl × n_atoms` in the intensity
stage — about 1 % of the trig work — and the chain is latency-bound, so the
probe was deliberately not extended there.

### 12.5 Controls

`GALLOP_TRITON_FAST_TRIG=0` restores the accurate libdevice trig (the block
sizes are module constants, not env-configurable). Every §8 revert still
works. The fast path announces itself once per process.

### 12.6 Files affected

| file | change |
|---|---|
| `gallop/intensities_triton.py` | `_reduce_phase`/`_fast_cos`/`_fast_sin` helpers, `FAST_TRIG` constexpr through both kernels and the autograd bridge, re-tuned block constants, `GALLOP_TRITON_FAST_TRIG` (default on) |
| `tests/tools/fast_trig_check.py` | accuracy gate: four datasets, weighted grads, N=1, end-to-end χ², both denominators (new) |
| `tests/tools/fast_trig_bench.py` | fresh-process stage timings, fast on/off (new) |
| `tests/tools/fast_trig_blocks.py` | block re-sweep (new) |


---

## 13. PSO invariance work: the clamp finding, the permutation module, and the state at pause

**Session record.** This section covers a PSO/invariance session that ran after
§12. It is written to be picked up cold. `PSO_ASU_notes.md` remains the detailed
PSO companion (variant history, the state-rewrite bug, the permutation design
sketch); this section records what was *changed*, what was *measured*, what was
*concluded*, and what is *unfinished*. Everything below is uncommitted.

### 13.1 What was added

**`gallop/optim/permutation.py` (new, ~330 lines).** Permutation (S_k)
invariance for *exactly-identical* fragments — the S_k factor of the wreath
product `S_k : (SG)^k`, of which `swarm.py`'s ASU rule implements only the
`(SG)^k`. Content: `identical()` / `detect_groups()` (exact-identity detection,
with a human-readable rejection reason), `torsion_columns()` (layout-aware
column bookkeeping), `permutation_minimal_image()` (the drop-in for
`Swarm._minimal_image`), and `assign()` (per-particle vectorised exhaustive
assignment over space-group images plus the torsion block, with a Hungarian
fallback above k=4).

**`gallop/optim/swarm.py` (modified).** `_perm_mode()` predicate,
`_minimal_image_dispatch()` routing the two `PSO_velocity_update` call sites, and
a swap counter accumulating into `self._perm_stats`. Guarded by
`GALLOP_PSO_PERM`, **default off**. Original code otherwise untouched.

**Harness (`tests/tools/`).**
- `pso_bench.py`: variant names renamed to a self-describing scheme
  (`<rep>_q<NN>[_<asu>]`, where qNN is the clamp as a **fraction of the wrap
  period**, not the `vmax` argument — `pso_v025` looked like `vmax=0.25` when it
  is 1.0). Legacy names kept as aliases, recorded in `variant_legacy`. Every
  variant now sets all four PSO flags **explicitly** (the old harness left ASU
  unset for some variants, silently making those cells ASU-on). Each JSON records
  the full `GALLOP_*` environment, git SHA, library versions and device; results
  are rewritten per iteration and are resumable.
- `pso_matrix.py` (new): driver with `PSO_SEEDS` / `PSO_ARMS` overrides and
  legacy-name-aware skip logic, so a rename or a partial run never forces a
  re-run.
- `pso_analyse.py` (new): paired analysis — the arms are paired by seed, so
  McNemar on solved-at-final, paired Wilcoxon on the solved-count curve, on
  first-crossing, and on the per-subswarm chi-squared values, plus a
  dose-response table across thresholds.
- `permutation_check.py` (new, **CPU only**): the correctness oracle for the
  module (see 13.3).

**Incidental, from §12:** fast trig halved PSO cell cost on sorbitol (SG 18,
acentric) from ~22–25 min to **~11.5 min** at 100x1k x 20 iterations. The
inner-loop optimisation turned out to be the cheapest way to buy PSO statistical
power.

### 13.2 What was tested

| run | protocol | arms | seeds | status |
|---|---|---|---|---|
| sorbitol baseline | 100x1k, 20 it | `orig` vs `new_q25` | 5 | **done** (fast-trig-0 cells archived) |
| sorbitol isolation | 100x1k, 20 it | 9 arms: 4 leave-one-out + 4 clamp + `new_q10` | 5 | **done** |
| selexipag baseline | 100x1k, 40 it | `orig` vs `new_q25` | 3 | **done** |
| permutation unit check | CPU | — | — | **done, green** |
| selexipag clamp + permutation | 100x1k, 40 it | `new_q10`, `new_q25_perm` | 3 | **PAUSED after 1 of 6 cells** |
| sorbitol consolidation | 100x1k, 20 it | `orig`, `new_q25`, `new_q05` | 5 | **not started (queued)** |

Total 58 completed 100x1k cells.

### 13.3 What was found

**1. The new-defaults bundle fails the improvement-or-parity gate on both
datasets.** Sorbitol: `orig` 47/500 (9.4%) vs `new_q25` 31/500 (6.2%), McNemar
p=0.072. Selexipag: `orig` 77/300 (25.7%) vs `new_q25` 42/300 (14.0%), McNemar
**p=0.0009**, worse deep tail (chi2<55 in 23 vs 1 cases) and later first
crossings (p=7.3e-5). Global best worse in 3/3 selexipag seeds.

**2. The clamp is the cause, and it was too *permissive* — not too tight.** The
9-arm sorbitol isolation, clamped as a fraction of the wrap period:

| arm | clamp (turn) | solved/500 | % | vs baseline |
|---|---|---:|---:|---:|
| **`new_q10`** | **0.10** | **63** | **12.6** | **1.34x** |
| `new_q15` | 0.15 | 50 | 10.0 | 1.06x |
| `orig` | old flat +/-vmax | 47 | 9.4 | 1.00x |
| `new_q25_nowrap` | old clamp, WRAP=0 | 47 | 9.4 | 1.00x |
| `new_q25_nohaar` | 0.25 | 45 | 9.0 | 0.96x |
| `new_q25_noasu` | 0.25 | 41 | 8.2 | 0.87x |
| `new_q25_noquat` | 0.25 | 38 | 7.6 | 0.81x |
| `new_q25` | 0.25 | 31 | 6.2 | 0.66x |
| `new_q50` | 0.50 | 17 | 3.4 | 0.36x |
| `new_q100` | 1.00 (= none) | 11 | 2.2 | 0.23x |
| `new_q75` | 0.75 | 8 | 1.6 | 0.17x |

Paired tests: `new_q10` vs `new_q25` McNemar **p=0.00026**, paired chi2
**p=6.1e-11** (the dominant lever); `new_q25_nowrap` vs `new_q25` p=0.048
(WRAP/clamp confirmed); `new_q25_noasu` vs `new_q25` p=0.22 (ASU weak, not
significant); `new_q15` vs `new_q10` p=0.22 (0.10-0.15 indistinguishable).

The maintainer's hypothesis was that 0.25 turn might be *too tight* and that
0.5/0.75/1.0 should be tried. The measurement refutes it in the opposite
direction: large steps are catastrophic, and the curve improves monotonically as
the clamp tightens.

**3. The bundle regression is fully explained by WRAP and its clamp.**
`new_q25_nowrap` scores *exactly* 47 = `orig`, so with WRAP off the other three
flags (QUAT, HAAR, ASU) are net-neutral on sorbitol.

**4. `new_q10` is the first configuration this session to beat the original
baseline** (12.6% vs 9.4%, 1.34x) — unpaired Mann-Whitney on chi2 p=3.5e-4,
Fisher exact on the binary count p=0.129, consistent across all five seeds.
**Caveat (see §13.4): `orig` is not paired with the HAAR=1 arms** — HAAR=0 uses
an unseeded LHC — so the paired p=0.0015 originally quoted here is invalid and
the unpaired values above are the correct statement.

**5. Every arm reaches the same global best chi2 (26.33 on sorbitol).** The
clamp governs the *reliability of finding* the solution, not its quality.

**6. Preliminary single-seed evidence that the clamp finding transfers to
selexipag (SG 14), and that permutation helps there.** The one selexipag cell
that completed before the pause, seed 1234 at 40 iterations:

| arm | solved | best chi2 |
|---|---:|---:|
| `orig` | **29/100** | 48.79 |
| `new_q25` | 11/100 | 62.10 |
| `new_q10` | **27/100** | 57.61 |
| `new_q25_perm` | 14/100 | 54.57 |

The clamp recovers almost all of the bundle's loss on a different space group
and a different, harder structure (11 -> 27 against a 29 baseline). Permutation
gives a smaller gain (11 -> 14). **n=1 seed: directional only, not a result.**

**7. Permutation invariance is implemented, validated and demonstrably live.**
`permutation_check.py` (CPU) passes: selexipag accepted as S_2, D-sorbitol
**correctly rejected**, verapamil/famotidine clean; no-op bit-identical to
`_minimal_image` in all 8 structure/layout combinations; swap invariance
**1.9e-15** (WRAP=1) and **2.3e-15** (WRAP=0) against SG-only residuals of ~6.0
and ~2.0. In a live 8-iteration selexipag run the dispatcher repaired **8,629 of
32,000 particle-copies (27%)** — so it fires on real data. On sorbitol it is a
**bit-identical no-op**, as the detection requires.

**8. D-sorbitol has NO permutation symmetry — the plan's premise was wrong.**
`PSO_ASU_notes.md` called sorbitol "3 identical copies, S_3, the strongest case".
Measured: the three GLUCIT03 z-matrices share element sequence (CCCOCOCOOCOO) and
connectivity but are Z'=3, refined to *different* geometry — bond lengths
1.5357286 / 1.5193782 / 1.5331913 A, internal interatomic distances 0.13-0.21 A
apart. Swapping their blocks changes the crystal, so the permutation must not be
applied. Selexipag is the only genuine case in the packaged data (bit-identical,
max|dD2| exactly 0.0). This also weakens the earlier "the regression hits exactly
the datasets with identical fragments" argument: only one has them.

**9. Three silent-corruption bugs were found and fixed while validating** (all
produced plausible-looking wrong numbers rather than crashes): the image must be
written into the *particle's* copy index via the **inverse** permutation, not the
reference's; **torsions travel with the block** and `_write_placement` does not
move them; and in WRAP=0 both the translation and torsion blocks are split
all-sines-then-all-cosines, so column bookkeeping must not assume one slice (the
same trap already documented as D1/D2 in the notes).

### 13.4 Corrections to earlier claims in this document

**Correction after an independent review (post-pause).** The claim that arms
are "paired by seed (identical initial particles)" holds only for HAAR=1 arms.
`GALLOP_PSO_HAAR=0` builds the LHC without an `rng`, so scipy seeds from OS
entropy: `orig` and `new_q25_nohaar` are not reproducible and are not paired
with anything. All paired tests involving `orig` are therefore invalid — e.g.
`new_q10` vs `orig` is 63/500 vs 47/500, Fisher exact p=0.129 (unpaired
Mann-Whitney on chi2 p=3.5e-4), not paired p=0.0015. Comparisons among HAAR=1
arms (`new_q10` vs `new_q25`, leave-one-outs at q25) are unaffected.
`pso_analyse.py` now detects pairing via the HAAR flag + `initial_state_digest`
and uses Fisher/Mann-Whitney for unpaired arms; `pso_bench.py` records the
digest, a working-tree code digest and UTC time. Also: the clamp is a fraction
of the cell edge (0.10 turn is 2.43/2.06/0.49 A on sorbitol vs 3.80/0.61/2.25 A
on selexipag), so a clamp optimum need not transfer across structures.

Recorded because all three were stated confidently and were wrong:

1. **"the intensity stage is SFU-bound" (§11.7).** Wrong for the then-current
   code: compiled PTX shows zero `approx`/MUFU operations, because `tl.cos`/
   `tl.sin` lower to libdevice polynomials. It was **ALU/instruction-bound**
   (~4716 PTX instructions per tile). The SFU framing only becomes relevant
   *after* fast trig, which introduced 16 x `sin.approx` + 16 x `cos.approx`.
2. **"the block re-tune compounds with fast trig" (§12.2, first version).**
   Wrong in attribution: the re-tune is **not** independently beneficial — with
   accurate trig it costs 30% on acentric groups. It only pays in combination
   with fast trig, and as shipped it had **broken the documented revert**
   (`GALLOP_TRITON_FAST_TRIG=0` was a performance regression, not a revert).
   Fixed by making block sizes follow the trig path.
3. **"the regression hits exactly the two datasets with identical fragments".**
   Corrected above: only selexipag has identical fragments.

### 13.5 What is NOT established

- **The clamp optimum.** The curve was still improving at the tightest value
  tested (0.10 turn), so the optimum is at or below it. `new_q05` is queued.
- **Transfer beyond one seed.** The selexipag clamp/permutation evidence is
  n=1. Five of six cells in that batch were never run.
- **The combined configuration.** `new_q10_perm` (clamp + permutation) was
  deliberately not tested, to keep the two effects separable. It is the probable
  best configuration and is untested.
- **Backend consistency for the sorbitol baseline.** The `orig`/`new_q25` cells
  in the tables above ran at `FAST_TRIG=0` while every isolation arm ran at
  `=1`. The difference is ~3e-7 relative in chi2 and cannot plausibly move a
  threshold-100 decision across 500 subswarms, but the fast-trig-0 files have
  been archived to `pso_bench_results/archive_fast_trig0/` and a re-run at `=1`
  is queued. **`new_q10` vs `orig` is the one headline comparison this touches.**
- **A T-D38 verdict.** The evidence now points *against* the earlier defaults
  (`new_q25`) and *towards* a tighter clamp (`new_q10`), with permutation an
  unproven addition. **Status update:** q10 is now provisionally adopted as the
  library default (10% periodic-range fraction; quaternion span fraction 20%),
  with WRAP/QUAT/HAAR/ASU on and PERM off; revisit after the refactor. The full
  release gate is still noted as pending.

### 13.6 What to do next, in order

1. **Resume the paused batch** (`PSO_SEEDS=1234,2345,3456 PSO_ARMS=new_q10,new_q25_perm`
   then `PSO_ARMS=orig,new_q25,new_q05` on sorbitol). Cells are resumable and
   `new_q10` seed 1234 is already complete and will be skipped. ~9.5 h.
2. **Locate the clamp optimum** — `new_q05` (queued) and, if it still improves,
   further tightening; conversely check whether 0.10-0.15 is flat enough that the
   exact value does not matter.
3. **Test the combined configuration** `new_q10_perm` on selexipag (3 seeds),
   once 1 and 2 establish the two effects separately.
4. **Complete the backend-consistent sorbitol set**, then re-check the
   `new_q10` vs `orig` comparison on it.
5. **Decide T-D38** on the resulting evidence, with the likely shape: keep the
   tighter clamp, and keep `GALLOP_PSO_PERM` default-off until it has a
   multi-seed win on the one dataset where it applies.
6. **Port the permutation invariants into the test suite** as PS-family rows
   (detection accept/reject, no-op bit-identity, swap invariance in both
   layouts) — `permutation_check.py` is the prototype.
7. **Structural follow-up, not yet scheduled:** the maintainer's remaining
   question is whether the clamp should be per-DoF rather than a single
   fraction (translations and torsions currently scale together from one `vmax`).

### 13.7 Controls at pause

| variable | default | effect |
|---|---|---|
| `GALLOP_PSO_WRAP` | on | angle-space state, wrapped pulls, per-DoF clamp |
| `GALLOP_PSO_QUAT` | on | quaternion sign canonicalisation + tangent projection |
| `GALLOP_PSO_HAAR` | on | Haar-uniform seeded initial rotations |
| `GALLOP_PSO_ASU` | on | space-group minimal-image comparison |
| `GALLOP_PSO_PERM` | **off** | identical-fragment (S_k) assignment — new, unproven |
| `GALLOP_TRITON_FAST_TRIG` | on | fast trig (§12); PSO cells pin it on |
| `GALLOP_TRITON_INT_BLOCKS` | unset | block-size override for sweeps |

### 13.8 Files added or changed in this session

| file | change |
|---|---|
| `gallop/optim/permutation.py` | **new** — S_k invariance (detection, assignment, dispatch target) |
| `gallop/optim/swarm.py` | `_perm_mode`, `_minimal_image_dispatch`, `_perm_stats` counter; two call sites routed |
| `tests/tools/pso_bench.py` | variant rename + aliases, explicit flags, provenance, per-iteration write, first-crossing, leave-one-out / clamp / perm variants |
| `tests/tools/pso_matrix.py` | **new** — resumable driver, `PSO_SEEDS` / `PSO_ARMS` |
| `tests/tools/pso_analyse.py` | **new** — paired tests, continuous metrics, aliases |
| `tests/tools/permutation_check.py` | **new** — CPU correctness oracle |
| `gallop/intensities_triton.py` | block sizes made trig-path-dependent (see 13.4 item 2) |
| `plans/PSO_ASU_notes.md` | isolation results, permutation correction, sorbitol premise correction |

**At the time of writing everything above was uncommitted; it is now committed on
`refactor`.** Nothing in this section is wired into the default path except the §12 fast-trig change; `GALLOP_PSO_PERM` is off, and the
four original PSO flags remain on (i.e. the configuration the evidence says is
*worse* than the baseline — the T-D38 decision is the thing that resolves this).


---

## 14. Profile-χ² algebraic identity (adopted; documentation added after review)

`chi2.calc_prof_chisqd` expanded

```
P = I @ B;  s = k / sum(P);  chi2 = sum(w (s P - obs)^2) / (n_pts - 2)
```

into dataset-level constants computed once in `tensor_prep.get_profile_tensors`
(accumulated in float64, then cast):

```
M = B diag(w) Bᵀ   (n_refl × n_refl)
b = B 1
c = B (w ⊙ obs)
D = sum(w obs²)
```

and per-particle

```
S = I b;  C = I c;  A = ((I @ M) * I).sum(1);  s = k / S
chi2 = (s² A - 2 s C + D) / (n_pts - 2)
```

Backward: dA = g s²/(P−2); dC = −2 g s/(P−2); dS = g (2 s A − 2 C)/(P−2) · (−s/S);
dI = dS b + dC c + 2 dA (I M). Gated by `GALLOP_PROFILE_IDENTITY` (default on;
`=0` restores the original `I @ B` formulation). The constants are cached on the
`Structure` (`_profile_tensor_cache`) — now bounded (LRU max 4), keyed on
`(id(profile), id(baseline_peaks), step, dtype, device, identity)`, and holding
references to the source arrays so id reuse cannot produce stale hits; `M,b,c,D`
are built only when `GALLOP_PROFILE_IDENTITY` is on (F8 fixed).

**Measured effect** (RTX 2060): forward microbench verap 3.63 → 0.61 ms (6.0×),
famotidine 6.13 → 0.62 ms (9.9×) at N=10k; selexipag 2.86 → 0.62 ms (4.6×,
fwd+bwd, N=1000); end-to-end verap (10 swarms × 1k, 20 it × 500 steps)
136 s → 38 s (3.6×). The `calc_profiles` `(N × n_pts)` intermediate is removed;
per-call memory is O(N·R). At N=1 the identity is not faster (launch-bound).

**Verification** (all four datasets, N=2000): forward rel 1.3–2.3e-6; weighted
gradients (max denom) 4.5–6.6e-7; top-50 ranking identical 50/50. Run-level:
identity on/off both 5/10 solved and global best 19.03 (verap, 20 it).

**Caveats / open:**
- `M,b,c,D` are precomputed even when `GALLOP_PROFILE_IDENTITY=0` (~15 ms on
  selexipag: 556² × 3427 in float64) → the revert is not cost-neutral; fix
  pending.
- `_profile_tensor_cache` is unbounded and keyed on `id()` (fragility class
  D30; no owner/invalidation) → harden.
- profile χ² threshold calibration (100 in the harness) is provisional.

**Files**: `gallop/chi2.py` (`_ProfChi2Identity`, dispatch, announcement),
`gallop/tensor_prep.py` (`get_profile_tensors` returns `M,b,c,D,n_points`),
`tests/tools/profile_identity_check.py`, `profile_bench.py`,
`profile_selex_bench.py`.

# Space-group branch reconciliation (Phase 1.4 evidence)

Status: **19 branches `verified_equal`; SG 5 / SG 88 / SG 148 pending
maintainer adjudication (D20 / D21 / D22)**. `tests/tools/reconcile_sg.py`
gates Phase 8: it exits 1 and lists exactly those three open branches until
adjudicated.

## Evidence (committed records)

| Field | Value |
|---|---|
| Branch-vs-fallback probe | `tests/tools/sg_oracle_probe.py` → `tests/tools/sg_oracle_probe_results.json` |
| Fused-vs-branch-vs-fallback probe | `tests/tools/sg_branch_compare.py` → `tests/tools/sg_branch_compare_results.json` |
| Inputs | synthetic random: 3 asymmetric atoms, 2 samples, 1200-hkl pool in [-8,8], seed 2024; random factors |
| Environment | torch 2.7.1+cu126, Triton 3.3.1, RTX 2060 (sm_75); branch probe CPU; fused probe CUDA |
| Pinned settings | `GALLOP_COMPILE_INTENSITIES=0`, `GALLOP_TRITON_INTENSITIES=0` for the branch reference; fused kernel called directly with `GALLOP_TRITON_FAST_TRIG=1` |
| Weighted gradients | linspace(-1,2) + seeded jitter (zero row 0, non-uniform), max&#124;ref&#124; denominator |

The probes supply scattering factors directly and filter systematically absent
reflections via the fallback over three random coordinate sets. This is small-N
synthetic evidence, **not** a real-data verification; the JSON files are the
record. Re-running the two commands reproduces the values modulo CUDA float32
non-determinism.

## Results

* **19 branches verified equal on allowed reflections**
  (SG 1, 2, 3, 4, 7, 9, 11, 12, 13, 14, 15, 18, 19, 29, 33, 60, 61, 62, 92):
  branch-vs-fallback rel ≤ 8.1e-15 (float64 probe); fused-vs-branch forward
  ≤ 4.7e-6 and weighted-gradient ≤ 6.0e-6; fused matches the CPU fallback
  (all-22 max 4.1e-6).
* **SG 5 (C2, D20) — pending:** allowed reflections agree (branch-vs-fallback
  ≤ 1e-14; fused-vs-branch 2.6e-6 fwd / 3.8e-6 grad), but full-pool
  branch-vs-fused forward differs by 0.865 because the branch returns non-zero
  for systematically absent h+k odd reflections where the fallback/fused kernel
  returns zero. INT-3a pins allowed equality plus the forbidden leak. Candidate
  verdict: `adjudicated:D20`.
* **SG 88 (I4_1/a, D21) — pending:** branch-vs-fallback rel 1.04; fused-vs-branch
  forward 0.999 and weighted-gradient 1.07; fused-vs-fallback 3.7e-6. The fused
  kernel reproduces the generic pymatgen-setting fallback, so the dedicated
  branch disagrees with the fallback on allowed reflections. Candidate verdict:
  `adjudicated:D21`; keep INT-3b characterisation pin. Maintainer must decide
  which setting/origin is authoritative for data loaded from DASH/GSAS-II.
* **SG 148 (R-3, D22) — pending:** branch-vs-fallback rel 0.994; fused-vs-branch
  forward 8.83 and grads 6.82; fused-vs-fallback 1.7e-6. The branch is written
  in rhombohedral coordinates while `Structure.get_affine_matrices` uses
  pymatgen's hexagonal setting for SG 148. The commented-out hexagonal form
  still disagrees with the fallback (rel 0.980). Candidate verdict:
  `adjudicated:D22`; maintainer must decide whether the branch should support
  rhombohedral input or be retired in favour of the fallback.

## Reconciliation with HANDOVER §4

HANDOVER §4 records "the general kernel vs **all 22** ITA branches: 22/22,
forward ≤1.1e-4, gradients ≤3.2e-6". That claim is **not reproduced** by the
current code on synthetic per-SG inputs: the fused kernel matches the generic
fallback for all 22 SGs (max 4.1e-6), and the dedicated branches match on
allowed reflections for 20/22, but SG 88 and SG 148 disagree at ~1 (fwd and
weighted gradients). No script or settings from the original 22/22 run remain
in the repo. Until the maintainer resolves D21/D22 (and confirms D20), do not
delete or "fix" the SG 5/88/148 branches, and do not treat the HANDOVER 22/22
row as evidence that the dedicated branches are all equal to the fallback.

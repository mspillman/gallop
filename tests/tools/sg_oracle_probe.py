# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""Audit probe comparing the hard-coded space-group branches with the generic
symmetry-expansion fallback in `gallop.core.intensities`.

Run from the repository root:
    .venv/bin/python tests/tools/sg_oracle_probe.py

Method
------
For each space group:
  * affine matrices come from pymatgen SpaceGroup.from_int_number(n) — the same
    source Crystal.get_affine_matrices() uses;
  * asymmetric coordinates and scattering factors are random (3 atoms), so the
    International Tables equations are isolated from prefix generation;
  * the full-cell prefix is built in the op-major / atom-minor order that
    Crystal.get_expanded() and get_symmetry_equivalent_points() produce;
  * systematically-absent reflections are identified by the fallback itself over
    three random coordinate sets (hand-written parity rules are incomplete —
    e.g. I4_1/a has 00l conditions beyond h+k+l even);
  * calculate_intensities() is compared with get_symmetry_equivalent_points() +
    intensities_from_full_cell_contents() on the allowed reflection set.

Observed behaviour
------------------
  * 20 of the 22 hard-coded branches agree to <= ~1e-14 on allowed reflections.
  * SG 5  (C2)    agrees on allowed h+k even reflections, but returns non-zero
                  intensities for systematically absent h+k odd reflections.
  * SG 88 (I4_1/a) disagrees on allowed reflections (relative deviation ~ 1).
  * SG 148 (R-3)  disagrees on allowed reflections (relative deviation ~ 1): the
                  branch is rhombohedral, the fallback uses pymatgen's hexagonal
                  setting. The commented-out hexagonal expression does not
                  reproduce the fallback either.

These behaviours are pinned in `tests/core/test_intensities.py`; the verdict
table this probe informs lives in `tests/tools/reconcile_sg.py`.
"""

import argparse
import datetime
import json
import os
import platform
import sys
from pathlib import Path

# Pin the dispatch tier: the probe must compare against the branch body, not a
# torch.compile'd copy of it (compile is the production tier for these 22 SGs
# on CPU too). Set before importing gallop.core.intensities.
os.environ["GALLOP_COMPILE_INTENSITIES"] = "0"
os.environ["GALLOP_TRITON_INTENSITIES"] = "0"

import numpy as np
import torch
from pymatgen.symmetry import groups

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "src"))

import gallop.core.intensities as I

LAUE = ["-1", "2/m", "mmm", "4/m", "4/mmm", "-3", "-3m", "6/m", "6/mmm", "m-3", "m-3m"]
HARD_CODED = [
    1,
    2,
    3,
    4,
    5,
    7,
    9,
    11,
    12,
    13,
    14,
    15,
    18,
    19,
    29,
    33,
    60,
    61,
    62,
    88,
    92,
    148,
]
FALLBACK_ONLY = [167, 194, 225]  # no hard-coded branch -> sanity check
N_ATOMS = 3
N_SAMPLES = 2


def _t(array: np.ndarray) -> torch.Tensor:
    """Convert an array to a float torch tensor."""
    return torch.from_numpy(np.asarray(array, dtype=float))


def _allowed_reflections(
    sg_number: int, hkl: np.ndarray, space_group: groups.SpaceGroup
) -> np.ndarray:
    """Reflections that are not systematically absent, according to the
    symmetry-expansion fallback evaluated over three random coordinate sets."""
    n_ops = len(space_group.symmetry_ops)
    affine = np.array([op.affine_matrix for op in space_group.symmetry_ops])
    centrosymmetric = space_group.point_group in LAUE
    ones = np.ones((1, N_ATOMS, 1))
    strengths = np.zeros(len(hkl))
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        coords = rng.random((N_ATOMS, 3))
        factors = rng.random(N_ATOMS) + 0.5
        full_prefix = np.tile(np.tile(factors, n_ops), (len(hkl), 1))
        frac_all = I.get_symmetry_equivalent_points(
            _t(coords[None]), _t(ones), _t(affine)
        )
        values = I.intensities_from_full_cell_contents(
            frac_all, _t(hkl.T), _t(full_prefix), centrosymmetric
        )
        strengths = np.maximum(
            strengths, np.asarray(values.numpy()).reshape(-1)[: len(hkl)]
        )
    return strengths > 1e-8 * (strengths.max() or 1.0)


def compare_branch(
    sg_number: int, hkl_pool: np.ndarray, rng: np.random.Generator
) -> tuple[float | None, int]:
    """Compare one hard-coded branch against the fallback on allowed reflections."""
    space_group = groups.SpaceGroup.from_int_number(sg_number)
    n_ops = len(space_group.symmetry_ops)
    affine = np.array([op.affine_matrix for op in space_group.symmetry_ops])
    centrosymmetric = space_group.point_group in LAUE

    allowed = _allowed_reflections(sg_number, hkl_pool, space_group)
    hkl = hkl_pool[allowed]
    if len(hkl) < 3:
        return None, 0

    coords = rng.random((N_ATOMS, 3))
    factors = rng.random(N_ATOMS) + 0.5
    ones = np.ones((N_SAMPLES, N_ATOMS, 1))
    asymmetric_prefix = np.tile(factors, (len(hkl), 1))
    full_prefix = np.tile(np.tile(factors, n_ops), (len(hkl), 1))
    batched_coords = np.tile(coords, (N_SAMPLES, 1, 1))

    hard = I.calculate_intensities(
        _t(batched_coords),
        _t(hkl.T),
        _t(full_prefix),
        _t(asymmetric_prefix),
        _t(ones),
        _t(affine),
        centrosymmetric,
        sg_number,
    )
    frac_all = I.get_symmetry_equivalent_points(
        _t(batched_coords), _t(ones), _t(affine)
    )
    fallback = I.intensities_from_full_cell_contents(
        frac_all, _t(hkl.T), _t(full_prefix), centrosymmetric
    )

    deviation = float(torch.abs(hard - fallback).max())
    scale = float(fallback.abs().max()) or 1.0
    return deviation / scale, len(hkl)


def probe_hexagonal_form_for_R3(
    hkl_pool: np.ndarray, rng: np.random.Generator
) -> tuple[float, int]:
    """SG 148: implement the commented-out hexagonal expression verbatim and
    compare it with the fallback on allowed reflections."""
    sg_number = 148
    space_group = groups.SpaceGroup.from_int_number(sg_number)
    n_ops = len(space_group.symmetry_ops)
    affine = np.array([op.affine_matrix for op in space_group.symmetry_ops])
    hkl = hkl_pool[_allowed_reflections(sg_number, hkl_pool, space_group)]

    coords = rng.random((N_ATOMS, 3))
    factors = rng.random(N_ATOMS) + 0.5
    h, k, l = hkl[:, 0], hkl[:, 1], hkl[:, 2]
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    i_index = -1.0 * (h + k)
    pi = np.pi
    chkl = np.cos(2 * pi * (k + l - h) / 3)[:, None]
    hxkylz = 2 * pi * (h[:, None] * x + k[:, None] * y + l[:, None] * z)
    kxiyhz = 2 * pi * (k[:, None] * x + i_index[:, None] * y + l[:, None] * z)
    ixhylz = 2 * pi * (i_index[:, None] * x + h[:, None] * y + l[:, None] * z)
    a_term = 2 * (1 + 2 * chkl) * np.cos(hxkylz) * np.cos(kxiyhz) * np.cos(ixhylz)
    hex_intensities = (
        np.einsum("pa,pa->p", np.tile(factors, (len(hkl), 1)), a_term) ** 2
    )

    full_prefix = np.tile(np.tile(factors, n_ops), (len(hkl), 1))
    frac_all = I.get_symmetry_equivalent_points(
        _t(coords[None]), _t(np.ones((1, N_ATOMS, 1))), _t(affine)
    )
    fallback = I.intensities_from_full_cell_contents(
        frac_all, _t(hkl.T), _t(full_prefix), True
    ).numpy()

    deviation = np.abs(hex_intensities - fallback).max() / (
        np.abs(fallback).max() or 1.0
    )
    return deviation, len(hkl)


def main(argv: list[str] | None = None) -> int:
    """Compare hard-coded branches with the fallback and optionally write JSON."""
    parser = argparse.ArgumentParser(
        description="Compare the 22 hard-coded SG branches against the generic fallback."
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="write structured results JSON to this path",
    )
    args = parser.parse_args(argv)

    rng = np.random.default_rng(2024)
    hkl_pool = rng.integers(-8, 9, size=(1200, 3)).astype(float)
    hkl_pool = hkl_pool[~np.all(hkl_pool == 0, axis=1)]

    agreeing, disagreeing = [], []
    rows = []
    print(
        f"{'SG':>4} {'symbol':<10} {'n_ops':>5} {'n_allowed':>9} {'rel dev':>10}  status"
    )
    for sg_number in HARD_CODED + FALLBACK_ONLY:
        relative, n_allowed = compare_branch(sg_number, hkl_pool, rng)
        symbol = groups.SpaceGroup.from_int_number(sg_number).symbol
        n_ops = len(groups.SpaceGroup.from_int_number(sg_number).symmetry_ops)
        if relative is None:
            print(
                f"{sg_number:>4} {symbol:<10} {'-':>5} {n_allowed:>9} {'-':>10}  too few allowed reflections"
            )
            rows.append(
                dict(
                    sg=sg_number,
                    symbol=symbol,
                    n_ops=n_ops,
                    n_allowed=n_allowed,
                    rel_dev=None,
                    status="too few allowed reflections",
                    fallback_only=sg_number in FALLBACK_ONLY,
                )
            )
            continue
        if sg_number in FALLBACK_ONLY:
            status = "fallback-only (sanity)"
        else:
            status = "hard-coded MATCH" if relative < 1e-10 else "*** MISMATCH ***"
            (agreeing if relative < 1e-10 else disagreeing).append(sg_number)
        print(
            f"{sg_number:>4} {symbol:<10} "
            f"{n_ops:>5} {n_allowed:>9} {relative:>10.3e}  {status}"
        )
        rows.append(
            dict(
                sg=sg_number,
                symbol=symbol,
                n_ops=n_ops,
                n_allowed=n_allowed,
                rel_dev=relative,
                status=status,
                fallback_only=sg_number in FALLBACK_ONLY,
            )
        )

    print(f"\nhard-coded branches agreeing with the fallback : {sorted(agreeing)}")
    print(f"hard-coded branches disagreeing               : {sorted(disagreeing)}")

    relative_hex, n_allowed_hex = probe_hexagonal_form_for_R3(hkl_pool, rng)
    print(
        f"\nSG 148 commented hexagonal expression vs fallback: "
        f"{n_allowed_hex} allowed reflections, rel dev {relative_hex:.3e} -> "
        f"{'MATCH' if relative_hex < 1e-10 else 'MISMATCH'}"
    )

    payload = dict(
        probe="sg_oracle_probe",
        generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        parameters=dict(
            seed=2024,
            n_atoms=N_ATOMS,
            n_samples=N_SAMPLES,
            hkl_pool=1200,
            hkl_range=[-8, 8],
        ),
        settings=dict(
            GALLOP_COMPILE_INTENSITIES=os.environ.get("GALLOP_COMPILE_INTENSITIES"),
            GALLOP_TRITON_INTENSITIES=os.environ.get("GALLOP_TRITON_INTENSITIES"),
        ),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=torch.__version__,
        ),
        rows=rows,
        agreeing_hard_coded=sorted(agreeing),
        disagreeing_hard_coded=sorted(disagreeing),
        sg148_commented_hexagonal=dict(
            n_allowed=n_allowed_hex,
            rel_dev=relative_hex,
            matches=bool(relative_hex < 1e-10),
        ),
    )
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nwrote {args.json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

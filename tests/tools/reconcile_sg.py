#!/usr/bin/env python3
"""Space-group branch reconciliation gate.

The 22 hard-coded space-group branches in `gallop.core.intensities` and the generic
symmetry-expansion fallback must either agree (within the measured masks and
tolerances) or have a documented accepted disagreement. SG 5 returns non-zero
for systematically absent reflections, SG 88 disagrees on allowed reflections,
and SG 148 uses rhombohedral coordinates while the fallback uses pymatgen's
hexagonal setting.

This file owns the verdict table. By design it **fails loudly** on any branch
whose status is neither:

  * ``verified_equal`` — branch and fallback agree on allowed reflections;
  * ``known_discrepancy:sg5`` / ``sg88`` / ``sg148`` — discrepancy documented.

A branch-vs-fallback probe with `GALLOP_COMPILE_INTENSITIES=0` confirmed 19
branches agree exactly on allowed reflections and are recorded
`verified_equal`. SG 5, 88 and 148 are pinned in
`tests/core/test_intensities.py` and remain pending a maintainer decision.
`tests/tools/sg_oracle_probe.py` reproduces the branch-vs-fallback comparison.

Usage:
    .venv/bin/python tests/tools/reconcile_sg.py [--list]
"""
from typing import Any
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from gallop.core.intensities import _COMPILED_SGS  # noqa: E402  (22 branch space groups)

KNOWN_DISCREPANCIES = {"sg5", "sg88", "sg148"}

# sg_number -> "verified_equal" | "known_discrepancy:<sg>" | "pending"
# SG 5, 88 and 148 deliberately stay pending until a decision is recorded.
VERDICTS: dict[int, str] = {
    1: "verified_equal",
    2: "verified_equal",
    3: "verified_equal",
    4: "verified_equal",
    # 5: pending -- allowed reflections agree; non-zero on systematically absent
    7: "verified_equal",
    9: "verified_equal",
    11: "verified_equal",
    12: "verified_equal",
    13: "verified_equal",
    14: "verified_equal",
    15: "verified_equal",
    18: "verified_equal",
    19: "verified_equal",
    29: "verified_equal",
    33: "verified_equal",
    60: "verified_equal",
    61: "verified_equal",
    62: "verified_equal",
    # 88: pending -- disagrees on allowed reflections
    92: "verified_equal",
    # 148: pending -- rhombohedral branch vs hexagonal fallback setting
}


def is_resolved(status: str | None) -> bool:
    """Return whether a branch status is an accepted verdict."""
    if status == "verified_equal":
        return True
    if isinstance(status, str) and status.startswith("known_discrepancy:"):
        return status.split(":", 1)[1] in KNOWN_DISCREPANCIES
    return False


def main(argv: list[str]) -> int:
    """Print the verdict list or fail with the unresolved branch list."""
    if "--list" in argv:
        for sg in sorted(_COMPILED_SGS):
            print(f"SG {sg:3d}: {VERDICTS.get(sg, 'pending')}")
        return 0

    problems = [
        f"SG {sg:3d}: {VERDICTS.get(sg, 'pending')}"
        for sg in sorted(_COMPILED_SGS)
        if not is_resolved(VERDICTS.get(sg))
    ]
    if problems:
        print(
            "reconcile_sg: FAIL — space-group branches without a resolved "
            "verdict:\n  " + "\n  ".join(problems)
            + "\nRecord 'verified_equal' or a known-discrepancy verdict per "
              "branch; see sg_oracle_probe.py and tests/core/test_intensities.py.",
            file=sys.stderr,
        )
        return 1

    print(f"reconcile_sg: PASS — {len(_COMPILED_SGS)} branches resolved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

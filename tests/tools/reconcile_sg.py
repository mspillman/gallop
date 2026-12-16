#!/usr/bin/env python3
"""Space-group branch reconciliation gate (Phase 1.4).

The 22 hard-coded space-group branches in `gallop.intensities` and the generic
symmetry-expansion fallback must either agree (within the adjudicated masks and
tolerances) or have a documented, adjudicated disagreement (D20, D21, D22 —
see `plans/testing_addendum.md` A.1 and `plans/testing_plan.md` §9).

This file owns the verdict table. By design it **fails loudly** on any branch
whose status is neither:

  * ``verified_equal``               — branch and fallback agree;
  * ``adjudicated:D20`` / ``:D21`` / ``:D22`` — disagreement is documented.

Phase 1.1: skeleton + gate. Phase 1.4: fill `VERDICTS` after running the
probe (`sg_oracle_probe.py`) for each branch and reviewing the adjudication.

Usage:
    .venv/bin/python tests/tools/reconcile_sg.py [--list]
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from gallop.intensities import _COMPILED_SGS  # noqa: E402  (22 branch space groups)

ADJUDICATED = {"D20", "D21", "D22"}

# sg_number -> "verified_equal" | "adjudicated:D2x" | "pending"
# Phase 1.4 fills this from the probe + maintainer review. Left empty on
# purpose: an empty/unrecognised status is an unadjudicated branch.
VERDICTS: dict[int, str] = {}


def is_adjudicated(status: str | None) -> bool:
    if status == "verified_equal":
        return True
    if isinstance(status, str) and status.startswith("adjudicated:"):
        return status.split(":", 1)[1] in ADJUDICATED
    return False


def main(argv: list[str]) -> int:
    if "--list" in argv:
        for sg in sorted(_COMPILED_SGS):
            print(f"SG {sg:3d}: {VERDICTS.get(sg, 'pending')}")
        return 0

    problems = [
        f"SG {sg:3d}: {VERDICTS.get(sg, 'pending')}"
        for sg in sorted(_COMPILED_SGS)
        if not is_adjudicated(VERDICTS.get(sg))
    ]
    if problems:
        print(
            "reconcile_sg: FAIL — space-group branches without an adjudicated "
            "verdict:\n  " + "\n  ".join(problems)
            + "\nRecord 'verified_equal' or 'adjudicated:D2x' per branch after "
              "the Phase 1.4 probe; see plans/testing_addendum.md A.1.",
            file=sys.stderr,
        )
        return 1

    print(f"reconcile_sg: PASS — {len(_COMPILED_SGS)} branches adjudicated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""Consolidated fast-trig experiment: one fresh process per configuration.

    .venv/bin/python tests/tools/fast_trig_matrix.py

Four configurations, at N=2,000 and N=10,000, on available repo-owned and
locally present external datasets (missing external datasets are skipped):

  base      accurate trig, pre-fast-trig blocks (32,16,128,4) -> baseline configuration
  trig      fast trig,     pre-fast-trig blocks                -> trig only
  blocks    accurate trig, re-tuned blocks (128,16,128,8)      -> blocks only
  shipped   fast trig,     re-tuned blocks                     -> both enabled (current defaults)

Every cell is a fresh process, so allocator state and JIT caching cannot leak
between configurations.
"""

from typing import Any
import json
import os
import subprocess
import sys

from tool_data import case_available

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PY = sys.executable or ".venv/bin/python"
OLD_BLOCKS = "32,16,128,4"
NEW_BLOCKS = "128,16,128,8"
REPS = 11
NS = [2000, 10000]
CASE_FILES = {
    "verap": (
        "src/gallop/example_data/Verap.sdi",
        [
            "src/gallop/example_data/CURHOM_1.zmatrix",
            "src/gallop/example_data/CURHOM_2_13_tors.zmatrix",
        ],
    ),
    "fam": (
        "src/gallop/example_data/Famotidine.sdi",
        ["src/gallop/example_data/FOGVIG03_1.zmatrix"],
    ),
    "sorb": (
        "src/gallop/example_data/100_d-sorbitol/GLUCIT03_refit.sdi",
        [
            f"src/gallop/example_data/100_d-sorbitol/GLUCIT03_{i}.zmatrix"
            for i in (1, 2, 3)
        ],
    ),
    "riton": (
        "src/gallop/example_data/6_Ritonavir/ritonavir_refit.sdi",
        ["src/gallop/example_data/6_Ritonavir/YIGPIO01_1.zmatrix"],
    ),
}
CASES = [case for case, (sdi, zms) in CASE_FILES.items() if case_available(sdi, zms)]
for _case, (_sdi, _zms) in CASE_FILES.items():
    if _case not in CASES:
        print(f"SKIP {_case}: local-only external dataset is not present")
if not CASES:
    raise SystemExit("No datasets are available locally")
CONFIGS = [
    ("base", "0", OLD_BLOCKS),
    ("trig", "1", OLD_BLOCKS),
    ("blocks", "0", NEW_BLOCKS),
    ("shipped", "1", NEW_BLOCKS),
]


def run(case_set: str, n: int, fast: str, blocks: str) -> dict[str, dict[str, Any]]:
    """Run one timing cell in a fresh subprocess and load its result."""
    env = dict(os.environ)
    env["GALLOP_TRITON_FAST_TRIG"] = fast
    env["GALLOP_TRITON_INT_BLOCKS"] = blocks
    r = subprocess.run(
        [PY, os.path.join(HERE, "fast_trig_bench.py"), case_set, str(n), str(REPS)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in r.stdout.splitlines():
        if line.startswith("JSON "):
            rows.append(json.loads(line[5:]))
    if not rows:
        print(f"  !! no output for n={n} fast={fast} blocks={blocks}")
        print("  stderr tail:", r.stderr.strip().splitlines()[-3:])
    return {d["case"]: d for d in rows}


results = {}
for name, fast, blocks in CONFIGS:
    for n in NS:
        print(f"--- {name}: N={n} fast_trig={fast} blocks={blocks} ---", flush=True)
        results[(name, n)] = run("all", n, fast, blocks)

# persist raw results
out = {
    f"{k[0]}|{k[1]}|{case}": v
    for k, rows in results.items()
    for case, v in rows.items()
}
with open(os.path.join(HERE, "fast_trig_matrix_results.json"), "w") as f:
    json.dump(out, f, indent=1)


def cell(name: str, n: int, case: str, field: str) -> float | None:
    """Read one named field from a matrix result cell."""
    r = results.get((name, n), {}).get(case)
    return None if r is None else r[field]


def ratio(a: float | None, b: float | None) -> str:
    """Format a timing ratio between two cells."""
    if not a or not b:
        return "  n/a"
    return f"{a / b:.2f}x"


print("\n" + "=" * 78)
print(f"Consolidated fast-trig experiment (fresh process per config, median of {REPS})")
print("=" * 78)

for n in NS:
    for field, label in (
        ("int_fwd", "intensity fwd"),
        ("int_fwb", "intensity fwd+bwd"),
        ("e2e", "end-to-end"),
    ):
        print(f"\nN={n}  {label} (ms; ratios vs base)")
        print(
            f"  {'case':<8}{'base':>9}{'trig':>9}{'trig x':>8}"
            f"{'blocks':>9}{'blk x':>7}{'shipped':>10}{'ship x':>8}"
        )
        for case in CASES:
            b = cell("base", n, case, field)
            t = cell("trig", n, case, field)
            k = cell("blocks", n, case, field)
            s = cell("shipped", n, case, field)
            if b is None:
                continue
            print(
                f"  {case:<8}{b:9.3f}{(t or 0):9.3f}{ratio(b, t):>8}"
                f"{(k or 0):9.3f}{ratio(b, k):>7}{(s or 0):10.3f}"
                f"{ratio(b, s):>8}"
            )

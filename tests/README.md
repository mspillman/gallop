# GALLOP test suite

Pytest is the test framework. Tests mirror the source tree:
`src/gallop/<area>/<module>.py` is tested by `tests/<area>/test_<module>.py`.
Package-root modules (`__init__.py`) get top-level tests; the Streamlit app
launcher is tested at `tests/app/test_launcher.py`. Shared infrastructure is deliberately **not** mirrored:
`tests/data/` (synthetic inputs), `tests/fixtures/` (golden `.npz` arrays),
`tests/baselines/` (golden metadata JSON) and `tests/tools/` (harness scripts).

`tests/tools/` is **not** collected by pytest: it contains benchmark/analysis
tools and historical probes, including `tests/tools/repro/test_triton_zm.py`.
The canonical local/CI CPU command is:

```bash
uv run pytest -m "not cuda and not slow"
```

The combined CPU+UI coverage run used by CI installs the `ui` extra and
measures the whole `src/gallop` package, including the Streamlit app and
`report/viz`:

```bash
uv run --extra ui pytest -m "not cuda and not slow" --cov=src/gallop --cov-report=term-missing
```

`pyproject.toml` enforces a package-level 80% coverage floor
(`[tool.coverage.report] fail_under`). The measured non-CUDA/non-slow baseline
is about 83%; GPU/Triton and slow paths are not exercised by that job. Raise
the floor as coverage grows rather than adding brittle per-file gates.

The scaffold uses `--import-mode=importlib`, so mirrored directories may repeat
basenames (for example `tests/core/test_restraints.py` and
`tests/optim/test_restraints.py`) without import-module collisions.
`tests/conftest.py` inserts this checkout's `src/` at `sys.path[0]` and fails
loudly if `gallop` resolves outside the repository, so tests always exercise
the worktree under test. `norecursedirs` and `collect_ignore` exclude
`tests/tools`.

## Markers

All markers are registered in `pyproject.toml` and enforced with
`--strict-markers`.

| Marker | Meaning | Auto-skip |
|---|---|---|
| `cuda` | Requires a CUDA device | Skipped if `torch.cuda.is_available()` is False |
| `triton` | Fused Triton backend test (needs Triton **and** CUDA) | Skipped if Triton is absent or CUDA is unavailable (reason recorded) |
| `slow` | More than a couple of seconds, or large counts | Not auto-skipped; excluded by the canonical command |
| `characterisation` | Pins current behaviour, including known quirks | No |
| `xfail_bug` | Descriptive tag for a suspected-defect pin | No — pair with `@pytest.mark.xfail(..., strict=True)` |
| `ui` | Drives the Streamlit app via `AppTest` or widget stubs | Skipped if Streamlit is absent |

Use `triton` for fused-path tests. A test marked `triton` is also treated as
`cuda` so `-m "not cuda"` excludes all GPU-bound tests on CPU-only runs. Prefer
one small, focused test per behaviour; use `@pytest.mark.parametrize` over
backend/dataset/flag modes instead of loops.

## Naming and documentation

* File: `test_<module>.py` (mirrors `src/gallop/<area>/<module>.py`).
* Test: `test_<behaviour>[_<condition>]` — e.g.
  `test_chisqd_identity_matches_original`, `test_restraint_pull_zero_at_target`.
* **Every function and method has a substantive docstring and full type
  annotations**, including tests, fixtures, helpers, and nested functions.
  Annotate every parameter and return value (`-> None` when nothing is
  returned; precise domain types where practical, `typing.Any` or
  `collections.abc.Callable` only when genuinely dynamic). New code is
  annotated as written; existing active code is backfilled. Docstrings
  describe the purpose, contract, and domain behaviour so the code is
  understandable without `plans/`.
* **Use plain domain language only.** Do not put internal plan IDs, defect
  numbers, or phase/workstream labels in test names, docstrings, comments,
  or READMEs. Refer to the actual crystal/optimiser behaviour (e.g. "SG 5
  systematic-absence leakage") instead.
* The historical archive `tests/tools/repro/` is exempt from the
  docstring/language rule: it is unmaintained reproduction material and is not
  collected by pytest.
* Pin suspected defects with both `@pytest.mark.xfail(..., strict=True)` and
  `@pytest.mark.xfail_bug`; `strict=True` turns an unexpected pass into a
  failure once the defect is fixed.

## Fixtures and data

`tests/conftest.py` exposes:

| Name | Scope | Purpose |
|---|---|---|
| `repo_root` | session | Repository/worktree root |
| `data_dir` / `DATA_DIR` constant | session | Shipped repo-owned example data (`src/gallop/example_data/`), resolved from `gallop.__file__` |
| `test_data_dir` / `TEST_DATA_DIR` constant | session | Synthetic inputs under `tests/data/` (CIFs, parser fixtures) |
| `fixtures_dir` / `FIXTURES_DIR` constant | session | Golden `.npz` arrays under `tests/fixtures/` |
| `baselines_dir` / `BASELINES_DIR` constant | session | Golden metadata under `tests/baselines/` |
| `app_cwd` | function | `tmp_path` + `monkeypatch.chdir` guard for UI tests (uploads, zips, plots, settings JSON land in CWD) |

**Data policy: repo-owned data only.** Committed tests, fixtures and baselines
may use only data already in this repository: the original Verapamil (SG 2) /
Famotidine (SG 14) examples under `src/gallop/example_data/` and synthetic inputs
under `tests/data/`. The external datasets used during local performance/PSO
work (D-sorbitol, Ritonavir, Selexipag, CT-DMF2) and their reference CIFs are
not part of the repository and must never be committed, packaged, or embedded
in tests. See `tests/data/README.md` and `tests/tools/README.md`.

Golden fixtures are **per-backend tolerance references**, not timings. Never
re-capture a baseline to make a failing test pass: re-baselining is a reviewed,
explicit commit for a deliberately changed contract, with the diff explained.
Do not silently widen a tolerance gate.

## Banned and mandatory assertions

1. **Unweighted gradient checks are banned.** Every gradient test must supply a
   non-uniform upstream gradient, e.g. seeded random values plus a zero row and
   a negative row. A `.sum()` gradient check can pass while a backward bug
   ignores `grad_out`; always supply a non-uniform upstream gradient.
2. **No bitwise equality across backends, devices, or runs.** CUDA reduction
   and GEMM ordering is non-deterministic; compare per-backend goldens with the
   documented maximum-relative-error tolerances. The only bitwise assertions
   are pure layout permutations and exact reorderings of identical inputs.
3. **No trajectory-equality assertions for long optimiser runs.** Trajectories
   diverge over many iterations (expected chaos). `minimise` tests assert
   improvement/distributions, not exact trajectory matches.
4. **Ranking gates need a boundary gap.** For best-50 ranking preservation,
   require the score gap across the rank boundary to exceed the tolerance;
   otherwise compare the tied set as a collection.
5. **Behavioural changes are improvement/parity-gated, not equivalence-gated.**
   Numerical kernel changes are tolerance-equivalence-gated. Never relax a
   gate without maintainer sign-off.
6. **Tolerance convention.** Report gradient error with both denominators:
   `max|ref|` is the documented maximum-relative-error convention;
   `mean|ref|` is typically much larger.

## Fixture reuse rules

* Never share a mutable `Crystal` across tests (random exploration and
  `minimise` mutate it in place).
* Any test touching CIF-output helpers or any UI code must use `app_cwd` (or
  `monkeypatch.chdir(tmp_path)`) because those paths write/delete in the CWD.
* Any test of the DASH `.sdi` reader must pass an absolute path or chdir to the
  data directory (the reader joins relative paths with the CWD).

## Harness tools

`tests/tools/` retains the promoted benchmark/analysis scripts (not pytest
tests), with shared helpers in `tests/tools/tool_bundle.py` and
`tests/tools/tool_data.py`. `tests/tools/repro/` contains archived probes and
superseded experiments. See `tests/tools/README.md` for the tool inventory,
baseline regeneration instructions, and data-policy notes.

# Test data

`tests/data/` holds small, purpose-built pytest fixtures (minimal CIF files,
synthetic inputs). Tests read it through the `test_data_dir` fixture (or the
`TEST_DATA_DIR` constant) defined in `tests/conftest.py`. Shipped example data
(`src/gallop/example_data/`) is exposed separately as `DATA_DIR` / `data_dir`.

`.gitignore` ignores `*.cif` globally; `tests/data/**/*.cif` is explicitly
un-ignored so CIF fixtures can be committed. Validate with
`git check-ignore -q tests/data/example.cif` (exit status 1 = not ignored) or
by checking that `git status` lists the file.

## Data policy: repo-owned data only

Only data that is **already part of this repository** may be committed,
packaged, or used as the basis for committed fixtures/baselines. That means
the original `src/gallop/example_data/` examples (Verapamil SG 2, Famotidine
SG 14; provenance in `src/gallop/example_data/Reference for datasets.txt`) plus
synthetic fixtures created in the test suite.

The external datasets used locally during the PSO/performance work
(D-sorbitol, Ritonavir, Selexipag, CT-DMF2) are **not** part of this
repository and must not be committed, packaged, or pushed. They are listed in
`.gitignore` so an accidental local copy is not staged; they were never
committed. Local-only tools may point at
them when they exist on disk (e.g. in another checkout), but committed tests
and fixtures must not depend on them or embed derived data from them —
benchmark/timing result JSONs derived from local-only external datasets are
ignored and kept local-only —
use the repo-owned examples or synthetic inputs.

Synthetic fixtures currently present:
- `cif/synthetic_verap.cif` and `cif/synthetic_famotidine.cif` — two-atom CIFs
  with the respective cell/space-group settings, used for the CIF-path baselines
  (coordinates are synthetic; no external data).

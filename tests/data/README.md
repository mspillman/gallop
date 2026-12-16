# Test data

`tests/data/` holds small, purpose-built pytest fixtures (minimal CIF files,
synthetic inputs). The pytest suite will read them through `DATA_DIR` (see the
`tests/conftest.py` scaffold, Phase 2.0).

`.gitignore` ignores `*.cif` globally. Both `tests/data/**/*.cif` and
`gallop/example_data/**/*.cif` are explicitly un-ignored so CIF fixtures and
packaged reference structures can be committed. Validate with
`git check-ignore -q tests/data/example.cif` (exit status 1 = not ignored) or
by checking that `git status` lists the file.

## Packaged example datasets (`gallop/example_data/`)

Curated in Phase 0.2 (refactor prep). Each dataset keeps **one** canonical
Pawley-refit/measurement set (`sdi`, `dsl`, `hcv`, `pik`, `tic`, `xye`), the
Z-matrix files used by the reference tools, and (where available) the
reference CIF structuress. Provenance: powderdata.net (see
`gallop/example_data/Reference for datasets.txt`) and the original repo
examples; CSD refcodes are in the file names.

| dataset | SG | kept | notes |
|---|---|---|---|
| `100_d-sorbitol/` | 18 | `GLUCIT03_refit.*`, `GLUCIT03_wav0.49957.xye`, `GLUCIT03_{1,2,3}.zmatrix`, `GLUCIT03.cif`, `GLUCIT03_HeqF.cif`, `TargetValues.txt` | refit is the canonical set (`GLUCIT03_refit.sdi`); Z' = 3 |
| `6_Ritonavir/` | 19 | `ritonavir_refit.*`, `ritonavir.xye`, `YIGPIO01_1.zmatrix`, `YIGPIO01.cif` | refit is the canonical set |
| `Selexipag/` | 14 | `Selexipag.*`, `selexipag_{1,2}.zmatrix` | Z' = 2 |
| `CT-DMF2/` | 14 | `CT-DMF2.*`, `CT-DMF2_{1..6}.zmatrix` | all files kept (0.7 MB) |
| `Verap.*`, `Famotidine.*` | 2, 14 | original packaged examples | unchanged |

Dropped during curation (not needed to load/refine): zip archives
(`Refit 1 results/`), the PDF, DASH DBF/refit artefacts (`.dash`, `.grd`),
duplicate refits/measurements (`GLUCIT03.*`, `D-sorbitol.*`, `Disordered/`,
`ritonavir_refit2.*`, `Ritonavir.*`, `ritonavir_recent.*`,
`in718jj_SLX-YC-189_026B.*`), conformer-generator outputs
(`*.mol2`, `*.xyz`, `*.npy`, `*.out`, `*.qf`), the raw instrument file, logs,
and the 6.4 MB GSAS `.gpx` file. Example data shrank from ~20 MB to ~3.4 MB
(the four curated datasets); the remaining tracked data are the original
packaged examples.

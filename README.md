![GALLOP banner](https://raw.githubusercontent.com/mspillman/gallop/main/GALLOP_banner.png)

# **_GALLOP_**

**GPU Accelerated Local Optimisation and Particle Swarm: fast crystal structure determination from powder diffraction data.**

GALLOP 0.2.0 is the current release. If you have comments, suggestions, bugs to report or ideas for improvement or new features, please submit an issue on the [GitHub issue tracker](https://github.com/mspillman/gallop/issues), contact the maintainer directly (markspillman _at_ gmail _dot_ com) or submit a pull request. Release notes and breaking changes are documented in [CHANGELOG.md](CHANGELOG.md), and blog posts and tutorials can be found [here](https://mspillman.github.io/blog).

Contents:
1. [Introduction](#introduction)
2. [Try _GALLOP_ on a free cloud GPU](#try-gallop-on-a-free-cloud-gpu)
3. [Migration from 0.1.x to 0.2.0](#migration-from-01x-to-020)
4. [Local Installation](#local-installation)
5. [References and Resources](#references-and-resources)

## **Introduction**

An article describing the approach taken by this code is available from [CrystEngComm](https://pubs.rsc.org/en/content/articlelanding/2021/CE/D1CE00978H). If you do not have access to RSC journals, you can also download a copy of the accepted manuscript [here](https://raw.githubusercontent.com/mspillman/gallop/main/CEC_Communication_GALLOP.pdf). If you find _GALLOP_ useful in your work, please consider citing this article:

[_CrystEngComm_, 2021, **23**, 6481 - 6485](https://pubs.rsc.org/en/content/articlelanding/2021/CE/D1CE00978H)

_GALLOP_ is a recently developed hybrid algorithm for crystal structure determination from powder diffraction data (SDPD), which combines fast local optimisation with a particle swarm optimiser. An introduction to the algorithm can be found in [this blog post](https://mspillman.github.io/blog/posts/2021-10-30-introduction-to-gallop.html). We have also published [an article](https://pubs.rsc.org/en/content/articlelanding/2022/ce/d2ce00520d) showing how _GALLOP_ can be used to efficiently solve the conformations of rings. This is also covered in a [blog post](https://mspillman.github.io/blog/gallop/pxrd/python/restraints/2022/05/30/Restraints-for-rings-and-stereochemistry.html).

This repository provides an implementation of _GALLOP_ that is capable of running on graphics processing units (GPUs). The use of hardware accelerators provides significant performance advantages over CPU-based methods, allowing complex crystal structures to be solved rapidly. GALLOP has also been tested on TPUs, though at this point there is no significant advantage, and it entails some additional complexity. If you require TPU acceleration, please contact me for more information.

Other software is required for PXRD data indexing and intensity extraction via Pawley refinement. _GALLOP_ currently accepts as input files produced by [_DASH_](https://github.com/ccdc-opensource/dash), [_GSAS-II_](https://subversion.xray.aps.anl.gov/trac/pyGSAS) and [_TOPAS_](http://www.topas-academic.net/) (experimental). Z-matrices of the molecular fragments of interest are also required, which can be automatically generated in the correct format using _DASH_.

Once all data is prepared, _GALLOP_ can be used via a convenient browser-based GUI or as part of a Python program.


------------------------------
## **Try _GALLOP_ on a free cloud GPU**
You will need a Google/Kaggle account to run the notebooks linked below. These notebooks allow you to try the _GALLOP_ Python interface for free without installing anything locally or needing local GPU hardware. The current browser UI (`gallop-ui`) is a local FastAPI/React application; see [ui/README.md](ui/README.md) for installation and usage.

| Notebook | Description |
|---------|--------|
|[Colab - Python mode](https://colab.research.google.com/drive/1P4VHNtDGuxNztYP17CiIyhgwEHBHHbrL?usp=sharing) | Try _GALLOP_ as part of a Python program |
|[Kaggle - Python mode](https://www.kaggle.com/mspillman/gallop-python-mode-example) | Try _GALLOP_ as part of a Python program (in general, kaggle offers faster GPUs than colab for free use) |

An overview of how to use the Python interface can be found in [this blog post](https://mspillman.github.io/blog/posts/2021-11-03-solving-structures-with-gallop-python-api.html).


### **Data preparation**
_GALLOP_ is able to read Pawley fitting output files produced by _DASH_, GSAS-II and TOPAS. It can also read SHELX HKLF4 format single crystal data. 

Space groups are read with their setting metadata (for example the DASH `IT:setting` value or CIF setting/symmetry operations); standard and non-standard settings are both supported.

- _DASH_: follow the Pawley fitting procedure as normal, and ensure that the resultant ```.sdi, .dsl, .hcv, .pik``` and ```.tic``` files are available.

- GSAS-II: Pawley fit the data as normal. Once satisfied with the fit, unflag **all** parameters apart from the intensities (i.e. peak shape, unit cell, background etc should all be fixed). Reset the intensity values (via Pawley create), then ensure that for this final refinement, the optimisation algorithm is set to ```analytic Jacobian```. This is _essential_, as the default ```analytic Hessian``` optimiser modifies the covariance matrix in ways that produce errors in _GALLOP_. After saving, _GALLOP_ will read in the ```.gpx``` file.

- TOPAS (experimental): Pawley fit the data as normal. Once satisfied with the fit, unflag **all** refined parameters in the ```.inp``` (i.e. peak shape, unit cell, background etc should all be fixed), and delete the intensities (if present). Add the key word ```do_errors``` before the ```hkl_Is``` term, and add the key word ```C_matrix``` to the end of the ```.inp``` file. _GALLOP_ will read in the resultant ```.out``` file.

- SHELX (experimental): as well as a ```.hkl``` file conforming to the HKLF4 format, GALLOP also expects a ```.ins``` or ```.cif``` file to supply the unit cell and space group information. If using a ```.ins``` file, then the space group should be included as the last item that follows the TITL keyword. For example:
```TITL Famotidine in P121/c1```

### **Z-matrices**
_GALLOP_ is able to read Z-matrices that have been produced by the ```MakeZmatrix.exe``` program that is included with _DASH_.

An example Z-matrix is below, showing the expected format. Lines 1-3 are ignored by _GALLOP_ (but should still be present in the file), line 4 onwards contains information about the atoms. The columns have the following format:

1. Element symbol
2. Bond length
3. Bond length refinement flag (1 = refine*)
4. Angle
5. Angle refinement flag (1 = refine*)
6. Torsion angle
7. Torsion angle refinement flag (1 = refine)
8. Atom index for bond
9. Atom index for angle
10. Atom index for torsion
11. Debye-Waller factor for atom
12. Occupancy of atom
13. Atom index in file used to generate Z-matrix
14. to 17. Atom labels in file used to generate Z-matrix. 14 = current atom, 15-17 linked to indices in columns 8-10. The index for an atom is equivalent to the zero-indexed order in which it appears in the Z-matrix, i.e. for a Z-matrix with _N_ atoms, the first atom in the ZM = index 0, the last atom in the ZM = index _N_-1.

\* refinement of bond lengths and angles in _GALLOP_ is not yet supported
```
Z-matrix generated by ToolKit
1.0 1.0 1.0 90.0 90.0 90.0
  35   0
  S      0.0000000  0     0.000000  0     0.000000  0    0    0    0  3.0  1.0    2 S2
  C      1.8177016  0     0.000000  0     0.000000  0    1    0    0  3.0  1.0   15 C3 S2
  C      1.8283979  0    99.579820  0     0.000000  0    1    2    0  3.0  1.0   16 C4 S2 C3
  C      1.5232339  0   109.911257  0  -170.684290  1    2    1    3  3.0  1.0   14 C2 C3 S2 C4
  H      0.9813685  0   109.693939  0   121.095906  0    2    1    4  6.0  1.0   27 H7 C3 S2 C2
  H      0.9572320  0   110.549365  0  -121.387389  0    2    1    4  6.0  1.0   28 H8 C3 S2 C2
  C      1.4927147  0   114.065887  0    62.653100  1    3    1    2  3.0  1.0   17 C5 C4 S2 C3
  H      0.9759911  0   100.970584  0   122.204015  0    3    1    7  6.0  1.0   29 H9 C4 S2 C5
  H      0.9855786  0   108.004016  0  -124.221958  0    3    1    7  6.0  1.0   30 H10 C4 S2 C5
  C      1.5152129  0   112.786930  0    67.443801  1    4    2    1  3.0  1.0   13 C1 C2 C3 S2
  H      0.9472479  0   110.310184  0  -122.665750  0    4    2   10  6.0  1.0   25 H5 C2 C3 C1
  H      0.9803862  0   108.741344  0   117.500021  0    4    2   10  6.0  1.0   26 H6 C2 C3 C1
  N      1.3817147  0   118.733461  0    56.911575  1    7    3    1  3.0  1.0    9 N4 C5 C4 S2
  C      1.3502925  0   125.467914  0   178.519478  0    7    3   13  3.0  1.0   18 C6 C5 C4 N4
  N      1.3219948  0   114.720410  0    51.385586  1   10    4    2  3.0  1.0    7 N2 C1 C2 C3
  N      1.3239387  0   116.701385  0   179.823818  0   10    4   15  3.0  1.0    8 N3 C1 C2 N2
  C      1.3159161  0   111.226477  0   178.885305  0   13    7    3  3.0  1.0   19 C7 N4 C5 C4
  S      1.7276900  0   110.235809  0  -177.494170  0   14    7    3  3.0  1.0    3 S3 C6 C5 C4
  H      0.8888039  0   127.959634  0  -179.218947  0   14    7   18  6.0  1.0   31 H11 C6 C5 S3
  S      1.6099792  0   124.015478  0   177.152771  0   15   10    4  3.0  1.0    1 S1 N2 C1 C2
  H      0.8407330  0   121.656021  0  -179.639174  0   16   10    4  6.0  1.0   23 H3 N3 C1 C2
  H      0.8916929  0   118.440482  0   177.399416  0   16   10   21  6.0  1.0   24 H4 N3 C1 H3
  N      1.3675353  0   128.791480  0   177.813567  0   17   13    7  3.0  1.0   10 N5 C7 N4 C5
  O      1.4401296  0   104.153339  0   176.990530  1   20   15   10  3.0  1.0    4 O1 S1 N2 C1
  O      1.4495729  0   111.428796  0   126.708421  0   20   15   24  3.0  1.0    5 O2 S1 N2 O1
  N      1.6102226  0   112.985425  0  -115.367010  0   20   15   24  3.0  1.0    6 N1 S1 N2 O1
  C      1.3330201  0   119.009846  0    -2.944580  1   23   17   13  3.0  1.0   20 C8 N5 C7 N4
  H      0.7875800  0   111.997720  0    59.603967  0   26   20   15  6.0  1.0   21 H1 N1 S1 N2
  H      0.8628448  0   115.250209  0  -141.557264  0   26   20   28  6.0  1.0   22 H2 N1 S1 H1
  N      1.3393007  0   125.228760  0    -1.576341  0   27   23   17  3.0  1.0   11 N6 C8 N5 C7
  N      1.3393308  0   118.202264  0  -179.624495  0   27   23   30  3.0  1.0   12 N7 C8 N5 N6
  H      0.8683326  0   116.238032  0     7.990260  0   30   27   23  6.0  1.0   32 H12 N6 C8 N5
  H      0.8584227  0   119.641148  0   160.980386  0   30   27   32  6.0  1.0   33 H13 N6 C8 H12
  H      0.8440167  0   123.549148  0   177.005037  0   31   27   23  6.0  1.0   34 H14 N7 C8 N5
  H      0.8335209  0   114.791543  0  -157.863738  0   31   27   34  6.0  1.0   35 H15 N7 C8 H14

```

#### **Troubleshooting Z-matrices**
In the browser UI, rigid ring-closing bonds inferred from the Z-matrix geometry can be highlighted from the
Structure & restraints preview, selected from the ring-bond list, and opened with **Break ring bond**. This marks one non-hydrogen ring torsion as refinable (increasing internal degrees of freedom by one) and
stores the opened result as a derived draft Z-matrix while preserving the original uploaded file (the fragment row
shows **Ring opened** with a **Restore original** action). An optional distance restraint between the selected ring-bond
atoms at their current separation can be added at the same time to help keep the ring closed. Uploaded Z-matrices with
duplicate atom labels are auto-renamed to unique labels with an on-page warning. General bond deletion or topology
editing is not supported.

A commonly encountered error in _GALLOP_ is when a Z-matrix has torsion angles to be refined that are defined in terms of one or more hydrogen atoms. This error is also encountered when using Mogul or MDB for torsion angle restraints in _DASH_. To fix this issue, use the following steps:
1. Produce a CIF of the structure from which the Z-matrix is being generated
2. Reorder the atoms in the CIF such that all hydrogen atoms are listed *after* all non-hydrogen atoms.
3. Regenerate the Z-matrices with _DASH_ / MakeZmatrix.exe

Other programs can in principle be used to produce Z-matrices suitable for _GALLOP_. For more information, see the ```gallop.io.zmatrix``` module documentation.

### **Run _GALLOP_ via the browser interface**

#### **Local operation:**
Once _GALLOP_ has been installed successfully, Windows users can double click on the supplied ```run-gallop.bat``` file, or start the browser interface from a terminal with:
```
gallop-ui
```
This starts a local FastAPI server on `127.0.0.1` and opens the browser UI unless `--no-browser` is given. The browser is only opened automatically for loopback hosts; remote access is documented in [ui/README.md](ui/README.md) (SSH tunnel recommended; token authentication for non-loopback binding is not implemented).

See **[ui/README.md](ui/README.md)** for the current interface guide, screens, workspace layout, command-line flags, development setup and remote-access notes.

#### **Performance tuning: particles and CUDA kernel blocks in the browser UI**

Search & hardware exposes a Standard-level master switch, **Performance tuning:
Auto (recommended)**, which is on by default and controls both particle-count
auto-tuning and CUDA kernel block auto-tuning. Individual overrides live under
Advanced/Expert; mixed modes show a **Custom** status and the master switch can
re-enable all Auto or turn all off. Manual/default overrides always win.

- `pso.particle_count_mode = auto_throughput` (the default; `manual` remains
  selectable) optimises per-local-optimiser-step throughput
  (`candidate_particles / median_step_seconds`) for the current structure,
  settings and single CUDA device. It probes a fixed whole-swarm grid
  independent of the hidden manual `n_swarms`, keeps particles per swarm
  (`swarm_size`) fixed, repeats the measured candidate sequence across three
  alternating-order passes by default (combining timed samples per candidate)
  and selects the candidate with the highest combined per-local-step throughput
  (argmax; equal-throughput ties prefer the smaller candidate). In Auto mode the manual `n_swarms`
  field is hidden and ignored for candidates, cache keys and selection; Plan,
  the readiness rail and Review display the effective population as
  `total particles (n swarms × particles per swarm)` (or `Auto — pending
  (<size> per swarm)` before an estimate exists or while a stored estimate is
  stale; the run monitor shows `Auto — resolving…` until a resolution or
  fallback is recorded, or `Auto — not resolved (run ended before tuning
  completed)` if the run reaches a terminal status first). On CPU, multi-GPU or
  unsupported contexts, and on any probe/runtime failure, it falls back to the
  configured counts, clamped to a positive `auto_max_particles` cap when one is
  set, with a non-blocking warning and fallback provenance. v1 does not add
  internal local-step chunking or multi-GPU tuning.
- `backend.triton_block_mode = auto` and
  `backend.intensity_triton_blocks = auto` are the defaults and tune fused
  CUDA kernel block sizes for this structure and device. Manual sample blocks
  and tested-default intensity blocks remain selectable; on CPU, reference
  backends or unsupported hardware auto falls back to tested defaults with
  warnings. User-facing labels say “CUDA kernel block sizes”; `triton_*`
  remains an internal technical identifier.

The **Performance check** panel resolves the current draft without launching a
run, changing the draft or running automatically when Review opens. **Estimate**
reuses cached probe results when available; **Recompute ignoring cache** forces a
fresh probe. Particle probing uses a best-effort `pso.auto_probe_seconds` budget
(30 s by default) checked between probe steps and candidates; it does not
preempt a prepare, compile or single timed step. CUDA kernel block tuning may
additionally probe and cache on first use with separate per-family budgets
(candidate timeout, per-family time budget, warm-up and repeats), so the whole
estimate is not promised to complete within the particle budget. Only one
estimate probe runs at a time. **Stop waiting** only stops waiting for the
estimate in this panel: a server-side probe already in flight may finish and
fill the tuning cache, and a later estimate may wait behind it. Both actions are
disabled while blocking validation issues remain or while a run is active or
queued anywhere on this host (the server also rejects a racing estimate with a
structured 409). Launching or rerunning while an estimate probe is in flight is
rejected with a structured 409 (`code: estimate_in_progress`) until the probe
finishes. The summary shows effective particles, throughput per local step,
estimated local-optimisation time per iteration (`n_LO_iters × median local
step`), total estimated local-optimisation time with the local-phase caveat,
peak memory, source/cache age, stopping reason, sample count/dispersion
(MAD/range), and the measured candidate/family tables behind a disclosure. When
CUDA kernel auto-tuning resolves blocks that differ from the initial particle
probe configuration, the particle probe is repeated with the resolved run blocks
so predicted timings match the launched configuration; a mismatch warning is
only recorded if an inconsistent/fallback configuration remains. The last estimate stays visible in
the Performance check panel and is marked stale when performance-relevant
settings change; shared effective summaries ignore stale values and show the
current Manual counts or `Auto — pending`, and stale total LO time is marked
stale rather than presented as effective. The stored estimate is cleared when
the draft is reset or replaced by an example/duplicate; harmless edits such as
structure name, seed or run/iteration counts do not invalidate it. Probe results
are cached under the workspace
`tuning_cache/` using content-only structure fingerprints, deterministic
backend metadata and all backend/CUDA kernel settings, so an estimate is
reusable by the actual run when settings match and any backend/kernel setting
change invalidates it. Resolved effective values and provenance are frozen into
the run snapshot at preparation/launch; the particle probe is measured with the
configured sample block and default intensity blocks, so when automatic CUDA
kernel block resolution later selects different blocks both configurations are
recorded and compared (`triton_config_matches_run`). The run monitor shows a
tuning preparation phase (also in the active-run pill) and a **Performance
tuning** card that is collapsed to a summary line by default, opens
automatically on fallback/warnings and is suppressed when no tuning work
occurred. A terminal run with Auto modes and no recorded resolution states that
automatic tuning was not resolved instead of showing a resolving banner.

Presets store full settings documents. Saving a preset while the draft has
restraints and/or a collection temperature set warns and lets you exclude
either or both from the saved preset (without changing the draft); the structure
name is excluded unless explicitly opted in and non-default launch options can
also be excluded when saving. Applying a preset from either Setup or the Presets
screen previews fields the preset sets, fields that will be reset to defaults,
launch-option changes, and warnings before removing restraints, collection
temperature or automatic tuning modes or replacing a structure name; applying
can be undone from the toast.

### **Run _GALLOP_ via Python scripts / Jupyter notebooks**

#### **Cloud operation:**
Use this [Colab Notebook to try _GALLOP_ in Python mode for free](https://colab.research.google.com/drive/1P4VHNtDGuxNztYP17CiIyhgwEHBHHbrL?usp=sharing).
You will need a Google account to run the notebook.
You can save a copy of the notebook to your own Google drive for easy access in the future.
#### **Local operation:**
In general, the script or notebook should:
1. Import the libraries needed
2. Create a _GALLOP_ Crystal object
3. Add data and Z-matrices to the Crystal
4. Create a _GALLOP_ Swarm object, and generate the initial positions of the particles
5. Define the settings needed for the local optimisation
6. Optionally find an appropriate ```learning_rate``` for the local optimiser
7. Have a loop that performs some number of local optimisation steps, followed by a swarm update step.

The supported programmatic entry point is `gallop.api.Runner` with a typed
`RunRequest`; it owns the run loop, reporting, backend selection and per-run
caches, and writes best-result CIFs through the IO boundary:
```python
from gallop.api import Runner
from gallop.config import RunRequest, RunSettings

request = RunRequest(
    data_file="./src/gallop/example_data/Famotidine.sdi",
    source="DASH",
    zmatrices=["./src/gallop/example_data/FOGVIG03_1.zmatrix"],
    settings=RunSettings(
        run={"n_GALLOP_iters": 10},
        optimiser={"n_LO_iters": 500, "loss": "xlogx", "lr": 0.05},
    ),
)
result = Runner(request).run()
```

A lower-level manual loop over `Swarm` and `local.minimise` is also available
for custom workflows. It is shown below and writes a CIF of the best structure
found after each iteration:
```python
import time
from gallop.core.crystal import Crystal
from gallop.optim import local
from gallop.optim import Swarm
from gallop.optim.settings import Settings

# Create a Crystal object, then add data and Z-matrices
mystructure = Crystal(name="Famotidine", ignore_H_atoms=True)
mystructure.add_data("./src/gallop/example_data/Famotidine.sdi", source="DASH")
from gallop.io.zmatrix import add_zmatrix

add_zmatrix(mystructure, "./src/gallop/example_data/FOGVIG03_1.zmatrix")

# Create swarm object and get the initial particle positions.
# This will initialise 10k particles, split into
# 10 independent swarms.
settings = Settings(loss="xlogx", lr=0.05)
swarm = Swarm(mystructure, settings=settings, n_particles=10000, n_swarms=10)
external, internal = swarm.get_initial_positions()

# Automatically set the learning rate (aka step size) for the local optimiser
lr = local.find_learning_rate(
    mystructure,
    external=external,
    internal=internal,
    settings=settings,
    n_reflections=len(mystructure.hkl),
)
learning_rate = lr.learning_rate

# Set the total number of iterations for the GALLOP run
gallop_iters = 10

# The main GALLOP loop
start_time = time.time()
for i in range(gallop_iters):
    # Local optimisation of particle positions
    result = local.minimise(
        mystructure,
        external=external,
        internal=internal,
        settings=settings,
        learning_rate=learning_rate,
        n_iterations=500,
        save_cif=True,
        run=i,
        start_time=start_time,
    )
    # Particle swarm update generates new positions to be optimised
    external, internal = swarm.update_position(result=result)
    # Inspect the best chi-squared value found by each subswarm
    print(swarm.best_subswarm_chisqd)
```
Throughout the Python API, `chisqd` denotes the chi-squared agreement factor (χ²) between observed and calculated intensities.

For more sophisticated control of the optimisation, add the following imports:

```python
import torch
from gallop.api import RunResult
from gallop.core import chisqd, chisqd_inputs, geometry, intensities
from gallop.io.results import write_best_result_cif
```
Then replace the main GALLOP loop with something like:

```python
# The main GALLOP loop
start_time = time.time()
for i in range(gallop_iters):
    inputs = chisqd_inputs.build_chisqd_inputs(
        mystructure, external=external, internal=internal
    )

    optimizer = torch.optim.Adam(
        [inputs.external, inputs.internal],
        lr=learning_rate,
        betas=[0.9, 0.9],
    )
    local_iters = range(500)

    for j in local_iters:
        # Zero the gradients before each iteration otherwise they accumulate
        optimizer.zero_grad()

        asymmetric_frac_coords = geometry.asymmetric_coords(inputs)

        calculated_intensities = intensities.calculate_intensities(
            inputs, asymmetric_frac_coords
        )

        chisquared = chisqd.calc_int_chisqd(
            calculated_intensities,
            inputs.inv_cov,
            inputs.observed,
            inputs.chisqd_scale_sum_1_1,
        )

        # pytorch needs a scalar from which to calculate the gradients, here use
        # the sum of all values - as all of the chisqd values are independent,
        # the gradients will be correctly propagated to the relevant DoFs.
        L = torch.sum(chisquared)

        # For the last iteration, don't step the optimiser, otherwise the chisqd
        # value won't correspond to the DoFs
        if j != 499:
            # Backwards pass through computational graph gives the gradients
            L.backward()
            optimizer.step()
        # Print out some info during the runs
        if j == 0 or (j + 1) % 10 == 0:
            print(i, j, chisquared.min().item())
    # Save the results in the typed RunResult expected by the files and swarm
    # functions. The tensors should be converted to CPU-based numpy arrays.
    result = RunResult(
        external=inputs.external.detach().cpu().numpy(),
        internal=inputs.internal.detach().cpu().numpy(),
        chisqd=chisquared.detach().cpu().numpy(),
        iteration=i,
    )
    # Output a CIF of the best result
    write_best_result_cif(mystructure, result, start_time)
    # Swarm update step
    external, internal = swarm.update_position(result=result, verbose=False)
```
The local optimiser can be replaced with any pytorch-compatible optimiser. _GALLOP_ includes as a dependency [_torch-optimizer_](https://github.com/jettify/pytorch-optimizer), which provides a wide variety of recently developed optimisers for use in machine learning applications. To try a different algorithm, simply replace the definition of optimizer. For example, to use the DiffGrad optimiser, add an import for torch-optimizer:
```python
import torch_optimizer
```
And then define the optimiser:

```python
optimizer = torch_optimizer.DiffGrad(
    [inputs.external, inputs.internal],
    lr=learning_rate,
    betas=[0.9, 0.9],
)
```
Swarm behaviour can also be modified by creating a new swarm class which inherits from the _GALLOP_ Swarm. Then replace the relevant methods to obtain the behaviour desired. Most likely to be of interest is ```pso_velocity_update(...)```. See the `pso_velocity_update` docstring for more information.

It is also trivial to replace the swarm element of GALLOP with another optimiser which can return numpy arrays for the external and internal degrees of freedom. For example, the [ask-and-tell interface](http://cma.gforge.inria.fr/apidocs-pycma/cma.evolution_strategy.CMAEvolutionStrategy.html) of the [_pycma_](https://github.com/CMA-ES/pycma) implementation of CMA-ES could be used as an alternative to the particle swarm:

```python
while not es.stop():
    solutions = es.ask()
    external = solutions[:, : mystructure.total_external_degrees_of_freedom]
    internal = solutions[:, mystructure.total_external_degrees_of_freedom :]
    result = local.minimise(
        mystructure,
        external=external,
        internal=internal,
        settings=settings,
        learning_rate=learning_rate,
        run=i,
        start_time=start_time,
    )
    # Optionally overwrite the starting positions
    # solutions = np.hstack([result.external, result.internal])
    es.tell(solutions, result.chisqd)
    es.disp()
es.result_pretty()
```

### **TPU use**

TPU support is experimental; please contact the maintainer for guidance.

------------------------------
## **Migration from 0.1.x to 0.2.0**

Version 0.2.0 is a hard-break release: old module paths, settings, result keys
and parser adapters from 0.1.x were removed rather than aliased. See
[CHANGELOG.md](CHANGELOG.md) for the full release notes and update imports and
configuration using the tables below.

### Module and type paths

| 0.1.x | 0.2.0 | Notes |
|---|---|---|
| `gallop.structure` (`Structure`) | `gallop.core.crystal` (`Crystal`) | `Structure.add_zmatrix` becomes `gallop.io.zmatrix.add_zmatrix(crystal, filename)`. |
| `gallop.z_matrix` (`Z_matrix`) | `gallop.core.fragments` (`Fragment`) | Z-matrix readers/writers live in `gallop.io.zmatrix`. |
| `gallop.chi2` | `gallop.core.chisqd` | `get_chi_2` becomes `get_chisqd`; `get_chi2_from_cif` becomes `get_chisqd_from_cif`; `calc_int_chisqd` and `calc_prof_chisqd` keep their names. |
| `gallop.tensor_prep` | `gallop.core.chisqd_inputs` | `get_all_required_tensors` becomes `build_chisqd_inputs` (returns `ChisqdInputs`); `normalise_chisqd_inputs` validates an existing input container. `get_restraint_tensors` returns a frozen `RestraintInputs` container. |
| `gallop.zm_to_cart` | `gallop.core.geometry` | `get_asymmetric_coords` becomes `asymmetric_coords` (takes `ChisqdInputs`); `get_asymmetric_coords_from_numpy` remains. `zm_to_cart_writer` and `unrolled_module_writer` were removed. |
| `gallop.intensities` | `gallop.core.intensities` | `calculate_intensities(inputs, asymmetric_frac_coords, ...)` takes a `ChisqdInputs` container. |
| `gallop.optim.restraints` | `gallop.core.restraints` | `get_restraint_penalties(asymmetric_frac_coords, RestraintInputs, ...)`; the old multi-tensor dictionary signature was removed. |
| `gallop.intensities_triton`, `gallop.zm_to_cart_triton` | `gallop.core.backends.intensities_triton`, `gallop.core.backends.zmchain_triton` | Optional Triton kernels; backend selection and `Backend` live in `gallop.core.backends.selector`. |
| `gallop.multiGPU` | `gallop.api.multigpu` | `MultiGpuBackend`; the old module-level `multiGPU`/`minimise` functions were removed. |
| `gallop.files.dash`, `gsas`, `topas`, `shelx` | `gallop.io.dash`, `gsas`, `topas`, `shelx` | Parser classes and registry live in `gallop.io.registry`; old `get_data_from_*` and `get_shelx_data` wrappers were removed. |
| `gallop.files` (`get_CIF_atomic_coords_and_species`, `DASHCifWriter`, result/trajectory/animation helpers) | `gallop.io.cif` (`get_cif_atomic_coords_and_species`), `gallop.io.cif_writer`, `gallop.io.results`, `gallop.report.viz` | `save_CIF_of_best_result` becomes `gallop.io.results.write_best_result_cif`; `get_multiple_CIFs_from_trajectory` becomes `gallop.io.results.trajectory_cif_frames`; `save_animation_from_trajectory` moves to `gallop.report.viz`. |
| `gallop.gallop_streamlit` | `gallop.ui.server` | The Streamlit interface was replaced by the FastAPI/React browser UI; `gallop-ui` starts the server. |
| `gallop.streamlit_utils.*` | `gallop.ui.*` | Browser UI backend lives in `gallop.ui`; frontend source is in `ui/frontend/`. |
| `gallop.cli` | `gallop.ui.server` | The `gallop-ui` console entry point starts the browser UI server; `python -m gallop.cli` is removed. |
| `CrystalData` | `PxrdData` | Pydantic IO model; parse files through `gallop.io.registry.parse_pxrd_data`; raw-dict parser adapters were removed. |
| `Structure` / `Z_matrix` type names | `Crystal` / `Fragment` | All public signatures use the new names. |
| `gallop/` source layout | `src/gallop/` source layout | Install/import from the packaged `gallop` package; there is no top-level source `gallop/` directory. |

### Renamed data, settings and result APIs

| 0.1.x | 0.2.0 | Notes |
|---|---|---|
| `chi2` / `chi_2` identifiers and result keys | `chisqd` | Examples: `best_subswarm_chisqd`, `profile_chisqd`, `min_chisqd`, `chisqd_solved`; canonical `chisqd` spelling throughout. |
| `get_asymmetric_coords(...)` | `asymmetric_coords(...)` | Consumes a `ChisqdInputs` container. |
| `get_chi_2(...)`, `get_chi2_from_cif(...)` | `get_chisqd(...)`, `get_chisqd_from_cif(...)` | Use `calc_int_chisqd` / `calc_prof_chisqd` for direct intensity/profile terms. |
| `DASHCifWriter(significant_figures=...)` | `DASHCifWriter(decimal_places=...)` | Precision keyword renamed; still writes fixed decimal places (default 8). |
| `save_animation_from_trajectory(Crystal=...)` | `save_animation_from_trajectory(crystal=...)` | Crystal argument is lowercase and optional when `cifs` are supplied. |
| `Structure.get_expanded`, `get_coords_occus_elements`, `get_coeffs_dwfactors_occus`, `generate_intensity_calculation_prefix` | `gallop.core.scattering` helpers | The corresponding `Crystal` methods moved to the scattering module. |
| `get_minimiser_settings`, `load_settings_file`, `split_settings_mapping`, flat settings JSON | `RunSettings` sections + `UIState`; `load_settings_document` / `save_settings_document` | `RunSettings` composes `run`, `structure`, `calculation`, `optimiser`, `pso` and `backend`; `UIState` is separate. |
| `RunResult` legacy dictionary API (`LEGACY_KEY_MAP`, `from_legacy_dict`, `to_legacy_dict`) | `RunResult` dataclass fields and `RunSummary` | Results are typed; consume attributes directly. |
| `GALLOP_TRITON`, `GALLOP_TRITON_INTENSITIES` | `GALLOP_BACKEND`, `GALLOP_GEOMETRY_BACKEND`, `GALLOP_INTENSITIES_BACKEND` | Backend selection is explicit; `auto` falls back per capability. |
| `GALLOP_TRITON_BLOCK` | `GALLOP_TRITON_BLOCK_S` | Validated positive block size. |
| `GALLOP_COMPILE_INTENSITIES` | `GALLOP_ALLOW_COMPILE` (`allow_compile`) | Old `0` disabled compilation; new boolean field controls the compile tier. |
| `GALLOP_COMPILE_MODE` | `GALLOP_COMPILE_MODE` (`compile_mode`) | Allowed values are `"default"` and `"reduce-overhead"`. |
| `GALLOP_CHI2_IDENTITY`, `GALLOP_PROFILE_IDENTITY` | removed | The canonical chisqd/profile identity is always used. |
| `GALLOP_PSO_WRAP`, `GALLOP_PSO_QUAT`, `GALLOP_PSO_HAAR`, `GALLOP_PSO_ASU`, `GALLOP_PSO_PERM` | `RunSettings.pso` fields: `pso_representation`, `pso_quat_correct`, `pso_haar_init`, `pso_asu`, `pso_perm` | `GALLOP_PSO_WRAP=0` maps to `pso_representation="sincos"`. |
| `GALLOP_TRITON_FAST_TRIG`, `GALLOP_TRITON_INT_BLOCKS` | removed | Internal kernel configuration; tests use `configure_kernel_options`. |
| 22 dedicated space-group intensity branches | Generic full-cell symmetry expansion | All space groups and settings use one generic expansion path; `compile` compiles that body for every space group. |

------------------------------
## **Local Installation**
Some users may wish to make use of _GALLOP_ locally. Whilst these instructions are specific to Windows, the libraries used are cross-platform and should also work on Linux or macOS - the colab notebooks linked above run on a Linux virtual machine for example. The main platform difference is the C++ build tools. Administrator privileges may be required.

**Hardware requirements:**
For optimal performance, an Nvidia GPU is recommended. However, it may be possible to use some AMD GPUs, provided that [ROCm](https://pytorch.org/blog/pytorch-for-amd-rocm-platform-now-available-as-python-package/) is compatible with the GPU. This has not been tested - if using ROCm, please get in touch!

A GPU with compute capability 7.5 or higher (Turing or newer, such as the RTX 20-series/GTX 16-series and later) is recommended for the Triton-accelerated CUDA path; older NVIDIA GPUs can still use the CPU/reference path, or a manually selected older PyTorch/CUDA stack. See [here](https://developer.nvidia.com/cuda-gpus) to check your GPU. It is _recommended_ that your GPU have a large amount of on-board memory (> 6 GB) in order to be able to tackle high-complexity structures in a reasonable time. You do not need to install the CUDA toolkit separately: the CUDA runtime is supplied by the PyTorch wheel selected below.

### **Choosing PyTorch, Triton and CUDA versions**

GALLOP deliberately keeps its GPU dependency ranges open (`torch>=2.6,<3`, `triton>=3.2,<4`, and `triton-windows>=3.2,<4` on Windows) so users can install a stack compatible with their GPU, driver and Python version. GALLOP detects the available CUDA/Triton capability at runtime and falls back to the CPU/reference backend when the CUDA stack is unavailable.

The default installation resolves the latest documented stack. If you have older hardware, an older driver, or need CUDA 12/11.8 wheels, install the corresponding PyTorch and Triton versions manually as shown in the table.

| Profile | PyTorch | Triton (Linux/macOS) | Triton (Windows) | CUDA wheel index | Python | Notes |
|---|---|---|---|---|---|---|
| **Latest / default** | 2.16.0 | 3.9.0 | `triton-windows 3.9.0.post30` | `cu132` (CUDA 13.2) | 3.11-3.15 | Turing or newer; requires NVIDIA driver 580+. Triton upstream lists Ampere+ since 3.3, but GALLOP's kernels do not use `tl.dot`; Turing remains supported in practice outside Triton's official list. |
| **Latest CUDA 12.6** | 2.14.1 | 3.8.0 | `triton-windows 3.8.0.post29` | `cu126` | 3.11-3.14 | Last PyTorch release with CUDA 12.x wheels; use when a CUDA 13.2 driver is not available. |
| **Official Turing stack** | 2.6.0 | 3.2.0 | `triton-windows 3.2.0.post21` | `cu118`, `cu124` or `cu126` | 3.11-3.13 | Last Triton line officially listing Compute Capability 7.0+ (Turing/Volta); best choice for older Turing/Volta drivers. Python 3.14+ is not supported by these wheels. |
| **CPU-only** | any supported version | not installed | not installed | n/a | 3.11+ | Base install without the `cuda` extra; uses the reference CPU path. |

The CUDA wheel indexes are listed at `https://download.pytorch.org/whl/` (for example `.../cu132`, `.../cu126`, `.../cu118`, `.../cu124`). Choose the wheel that matches your NVIDIA driver: CUDA 13.2 requires driver 580 or newer, while CUDA 12.x and 11.8 wheels work with older drivers. Install the CUDA runtime only through the PyTorch wheel index; do not install a separate system CUDA toolkit unless you need it for other software.

**Windows (64-bit) + NVIDIA GPU:**

The simplest way to get started with _GALLOP_ is to use the [uv package management system](https://docs.astral.sh/uv/getting-started/installation/). Please follow the instructions on the UV website to install it to your machine. You do not need to download and install CUDA separately. You will need approximately 10 GB of disk space available to proceed, and ideally local administrator privileges. Also make sure that you have C++ build tools installed - on Windows, this will be the visual C++ build tools which you can obtain from [here](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

1. Install uv according to the powershell instructions [here](https://docs.astral.sh/uv/getting-started/installation/).
2. Install git from [here](https://git-scm.com/downloads/win) (do not use the 'thumbdrive edition').
3. Once uv and git are installed, download the GALLOP [installer.bat](https://github.com/mspillman/gallop/blob/development/installer.bat) and [run-gallop.bat](https://github.com/mspillman/gallop/blob/development/run-gallop.bat) files to your machine.
4. Create a folder called "gallop" in a sensible location, e.g. C:\Users\username\gallop and copy the installer.bat and run-gallop.bat files to the new folder.
5. The first time you want to use gallop, you need to run the installer file. Simply double click the installer.bat file. If this is the first time you have used it on your machine, a Windows defender dialog may appear. To allow the script to run, click "more info" then "Run anyway".
6. Once the installer has finished running, you can then run gallop by double clicking the run-gallop.bat file.
7. Confirm it works by running one of the example datasets. If GALLOP runs, and it makes use of your GPU (check your system monitor to confirm) then everything should be running smoothly.

The bundled installer uses the latest default stack and installs the base package; to install the optional Triton kernels or to use older GPU/CUDA stacks, follow the manual commands below.

**Manual install (any platform, including older CUDA/Turing):**

Clone the repository and create a virtual environment with a supported Python version (Python 3.13 is a good choice because it is supported by all three GPU profiles; Python 3.14-3.15 require the latest or CUDA 12.6 profile):

```bash
git clone https://github.com/mspillman/gallop.git
cd gallop
uv venv --python 3.13 .venv
```

Activate the virtual environment (Windows: `.venv\Scripts\activate`; Linux/macOS: `source .venv/bin/activate`), then install the desired profile. These examples use `uv pip install`; the same versions can be installed with `pip` and the corresponding `--index-url`/`--extra-index-url`.

```bash
# Latest/default stack (CUDA 13.2, Torch 2.16, Triton 3.9; Turing+, driver 580+)
uv pip install ".[cuda]"

# Latest CUDA 12.6 stack (Torch 2.14.1, Triton 3.8; older drivers)
# Windows:
uv pip install --no-sources --index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match "torch==2.14.1" "triton-windows==3.8.0.post29" ".[cuda]"
# Linux/macOS: replace triton-windows with "triton==3.8.0"

# Official Turing stack (Torch 2.6, Triton 3.2; CUDA 11.8/12.4/12.6 wheels)
# Windows (Python 3.11-3.13):
uv pip install --no-sources --index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match "torch==2.6.0" "triton-windows==3.2.0.post21" ".[cuda]"
# Linux/macOS: replace triton-windows with "triton==3.2.0"
```

`--no-sources` tells uv to ignore the default Windows `cu132` wheel source in `pyproject.toml` so the explicit `cu126` index can be used. On Windows, `cu118`, `cu124` and `cu126` all have PyTorch 2.6 wheels; change the `--index` URL to `.../cu118` or `.../cu124` if your driver only supports those CUDA versions. On Linux/macOS, replace `triton-windows` with `triton` in the commands above. If you use plain `pip`, install the exact PyTorch and Triton wheels first with the appropriate `--index-url`, then run `pip install ".[cuda]"`.

For CPU-only use, omit the `cuda` extra (`uv pip install .`), or install the base package without Triton. The base install includes the FastAPI/Uvicorn browser backend and visualization dependencies; the prebuilt frontend assets are included in the package, so Node is not needed at runtime.

Regardless of platform, if C++ build tools are not available, attempting installation is likely to result in an error.

------------------------------

## **References and resources**
If you make use of _GALLOP_ in your work, please consider citing the following article:
- [_CrystEngComm_, 2021, **23**, 6481 - 6485](https://pubs.rsc.org/en/content/articlelanding/2021/CE/D1CE00978H)

### **Other Relevant articles**
[Internal to Cartesian](https://pubmed.ncbi.nlm.nih.gov/15898109/) - _GALLOP_ uses the Natural Extension Reference Frame method for converting internal to Cartesian coordinates.

[Correlated Integrated Intensity &chi;<sup>2</sup>](https://scripts.iucr.org/cgi-bin/paper?ks5013) - This is faster to calculate than *R<sub>wp</sub>* and other goodness of fit metrics, but requires the inverse of the covariance matrix obtained from a Pawley refinement performed with one of the following programs:

- [_DASH_](https://scripts.iucr.org/cgi-bin/paper?ks5103)

- [_GSAS-II_](https://scripts.iucr.org/cgi-bin/paper?aj5212)

- [_TOPAS_ (experimental)](https://scripts.iucr.org/cgi-bin/paper?jo5037)
### **Python Libraries**
_GALLOP_ makes use of a number of libraries, without which its development would have been significantly more challenging. In particular:

- [PyMatGen](https://pymatgen.org/) - the PyMatGen PXRD pattern calculator was used as the inspiration for what eventually became _GALLOP_. _GALLOP_ still makes use of a number of PyMatGen features to handle things like space group symmetries.

- [PyTorch](https://pytorch.org/) - the original code that eventually became _GALLOP_ was originally written using numpy. PyTorch served as a near drop-in replacement that allowed automatic differentiation and running on GPUs/TPUs.

- [FastAPI](https://fastapi.tiangolo.com/) and [React](https://react.dev/) - the browser UI backend uses typed FastAPI contracts and a React/Vite frontend served locally by Uvicorn.

### **Free and cheap GPU/TPU Resources**
- [Kaggle](https://www.kaggle.com/) - free access to GPUs and TPUs, run time capped at 30 hours / week. GPUs = Nvidia Tesla P100 (better than most of the free tier on colab)

- [Google Colaboratory](https://colab.research.google.com) offers free/cheap access to GPUs and TPUs. Colab Pro is ~$10 per month which gives priority access to more powerful GPU resources amongst other benefits.

- [Amazon SageMaker](https://studiolab.sagemaker.aws/) - free access to GPUs. Session time limited to 4 hours, but as far as I can see at the moment, there isn't a cap on the number of sessions you can run in a week. GPUs = Nvidia Tesla T4 (slightly faster than P100 for some workloads, but with a slightly lower memory of ~15 GB)

- [Paperspace](https://www.paperspace.com/) - free access to some GPUs, plus various paid options for more powerful GPUs

- [Runpod.io](https://runpod.io/) - cheap access to high-end GPUs, with both community and data-centre cloud options available.

- [Vast.ai](https://vast.ai/) - cheap access to a wide variety of GPUs not offered by other services. Free trial credit is available to new users.

A wide variety of bigger commercial providers (e.g. AWS, GCP, Azure, Lambda Labs) are also available.

"""Schema-derived settings metadata, defaults, diffs and built-in presets.

The canonical defaults are loaded from the packaged ``Default.json`` document
rather than duplicated here. Field labels, help text, units and disclosure
levels are curated metadata over the typed ``RunSettings`` model; tests enforce
that every settings field is covered, including the expert-level torsion
shadowing fields.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import gallop
from gallop.config import DW_ANNEALING_MAX_SIGMA, RunSettings

from .models import LaunchOptions, Preset, PresetCreate

SECTION_META: dict[str, dict[str, str]] = {
    "run": {
        "title": "Run plan",
        "description": "How many independent GALLOP runs and iterations to execute, seeding and device placement.",
    },
    "structure": {
        "title": "Structure",
        "description": "Structure identity, hydrogen handling and data-collection temperature.",
    },
    "calculation": {
        "title": "Calculation & data",
        "description": "Reflection selection, preferred orientation and Debye-Waller options.",
    },
    "optimiser": {
        "title": "Local optimiser",
        "description": "Local optimisation steps, learning rate, loss and restraint weighting.",
    },
    "pso": {
        "title": "Particle swarm",
        "description": "Swarm size, communication, inertia, velocity limits and representation flags.",
    },
    "backend": {
        "title": "Backend & compilation",
        "description": "Kernel backend selection, CUDA kernel block size and compilation policy.",
    },
}

# Leaf metadata keyed by dotted path. ``kind`` drives the frontend control.
FIELD_META: dict[str, dict[str, Any]] = {
    "run.n_GALLOP_runs": {
        "label": "Independent runs",
        "description": "Number of independent full optimisation runs, each with a fresh swarm and initial positions; the best result is kept.",
        "level": "standard",
        "kind": "int",
        "min": 1,
        "step": 1,
    },
    "run.n_GALLOP_iters": {
        "label": "Iterations per GALLOP run",
        "description": "Outer-loop iterations performed in each GALLOP run. Each outer iteration updates the particle swarms; this is separate from the local-optimiser (LO) steps executed per iteration.",
        "level": "standard",
        "kind": "int",
        "min": 1,
        "step": 1,
    },
    "run.seed": {
        "label": "Random seed",
        "description": "Use -1 to randomise, or a non-negative integer to seed. Seeded CUDA runs may still be non-deterministic.",
        "level": "standard",
        "kind": "int",
        "min": -1,
        "step": 1,
    },
    "run.device": {
        "label": "Device",
        "description": "Auto uses CUDA when available and otherwise CPU. Explicit GPUs and multi-GPU splits are validated against this host.",
        "level": "standard",
        "kind": "device",
    },
    "run.particle_division": {
        "label": "Multi-GPU particle split",
        "description": "Selected CUDA GPUs and the percentage of particles assigned to each. Percentages must total 100%.",
        "level": "advanced",
        "kind": "particle_division",
    },
    "structure.temperature": {
        "label": "Data collection temperature",
        "description": "Optional data-collection temperature, used only to fill output CIF metadata. Use 0 when the temperature is unknown.",
        "level": "advanced",
        "kind": "float",
        "unit": "K",
        "min": 0,
        "step": 0.1,
    },
    "structure.ignore_H_atoms": {
        "label": "Remove H atoms for speed",
        "description": "Exclude hydrogen atoms from refinement where the Z-matrix allows. H-defined torsions require an explicit choice.",
        "level": "standard",
        "kind": "bool",
    },
    "calculation.include_PO": {
        "label": "Include preferred orientation correction",
        "description": "Refine a preferred-orientation correction along a Miller axis.",
        "level": "standard",
        "kind": "bool",
    },
    "calculation.PO_axis": {
        "label": "PO axis (h, k, l)",
        "description": "Three integer Miller indices for the preferred-orientation axis, for example 0, 0, 1.",
        "level": "standard",
        "kind": "int_tuple",
        "unit": "h k l",
    },
    "calculation.reflection_percentage": {
        "label": "Reflections used",
        "description": "Percentage of available reflections included in χ² calculations.",
        "level": "standard",
        "kind": "float",
        "unit": "%",
        "min": 0.1,
        "max": 100,
        "step": 1,
    },
    "calculation.include_dw_factors": {
        "label": "Include Debye-Waller factors",
        "description": "Include Debye-Waller factors in χ² calculations.",
        "level": "standard",
        "kind": "bool",
    },
    "calculation.dw_annealing_enabled": {
        "label": "Enable global DW annealing",
        "description": "Apply a fixed global Gaussian positional-error schedule across outer GALLOP iterations. Experimental; off by default.",
        "level": "standard",
        "kind": "bool",
    },
    "calculation.dw_annealing_schedule": {
        "label": "DW annealing schedule",
        "description": "Shape of the global Gaussian positional-error decay over outer GALLOP iterations.",
        "level": "standard",
        "kind": "enum",
        "options": ["linear", "cosine"],
        "option_labels": {"linear": "Linear", "cosine": "Cosine"},
    },
    "calculation.dw_annealing_start_sigma": {
        "label": "DW annealing start positional error σ",
        "description": "Initial per-axis Gaussian RMS positional error σ at outer iteration zero, in Å; 0 disables the contribution. Equivalent additive boost B = 8π²σ² (0.50 Å ≈ 19.7 Å²).",
        "level": "standard",
        "kind": "float",
        "unit": "Å",
        "min": 0,
        "max": DW_ANNEALING_MAX_SIGMA,
        "step": 0.01,
    },
    "calculation.dw_annealing_end_sigma": {
        "label": "DW annealing end positional error σ",
        "description": "Final per-axis Gaussian RMS positional error σ at the last outer iteration, in Å; must not exceed the start σ. Equivalent additive boost B = 8π²σ².",
        "level": "standard",
        "kind": "float",
        "unit": "Å",
        "min": 0,
        "max": DW_ANNEALING_MAX_SIGMA,
        "step": 0.01,
    },
    "calculation.percentage_cutoff": {
        "label": "Correlation cutoff",
        "description": "Ignore reflection correlations below this percentage in the inverse covariance matrix.",
        "level": "standard",
        "kind": "float",
        "unit": "%",
        "min": 0,
        "max": 100,
        "step": 1,
    },
    "optimiser.optim": {
        "label": "Local optimiser",
        "description": "Gradient-based local optimiser applied to each particle.",
        "level": "standard",
        "kind": "enum",
        "options": ["Adam", "DiffGrad", "Yogi"],
        "option_labels": {"Adam": "Adam", "DiffGrad": "DiffGrad", "Yogi": "Yogi"},
    },
    "optimiser.n_LO_iters": {
        "label": "LO steps per iteration",
        "description": "Local-optimisation steps performed for each GALLOP iteration.",
        "level": "standard",
        "kind": "int",
        "min": 1,
        "step": 1,
    },
    "optimiser.find_lr": {
        "label": "Find learning rate",
        "description": "Run a learning-rate search before optimisation instead of using the manual learning rate.",
        "level": "standard",
        "kind": "bool",
    },
    "optimiser.find_lr_auto_mult": {
        "label": "Auto multiplication factor",
        "description": "Let the learning-rate search choose the multiplication factor.",
        "level": "advanced",
        "kind": "bool",
    },
    "optimiser.mult": {
        "label": "Manual multiplication factor",
        "description": "Multiplication factor used when automatic selection is off.",
        "level": "advanced",
        "kind": "float",
        "min": 0.001,
        "step": 0.05,
    },
    "optimiser.lr": {
        "label": "Manual learning rate",
        "description": "Learning rate used when Find learning rate is off.",
        "level": "standard",
        "kind": "float",
        "min": 0.0001,
        "step": 0.005,
    },
    "optimiser.learning_rate_schedule": {
        "label": "LR schedule",
        "description": "Learning-rate schedule applied across local-optimisation steps. The per-trial array schedule is reserved for the internal learning-rate search and cannot be persisted here.",
        "level": "advanced",
        "kind": "enum",
        "options": ["1cycle", "sqrt", "constant"],
        "option_labels": {
            "1cycle": "1-cycle",
            "sqrt": "Square root",
            "constant": "Constant",
        },
    },
    "optimiser.n_cooldown": {
        "label": "Cooldown iterations",
        "description": "Cooldown steps for the 1cycle schedule. Must be at least 1 and leave at least 2 steps for the main cycle.",
        "level": "advanced",
        "kind": "int",
        "min": 1,
        "step": 1,
    },
    "optimiser.loss": {
        "label": "Loss function",
        "description": "How particle χ² values are aggregated for optimisation.",
        "level": "advanced",
        "kind": "enum",
        "options": ["sum", "sse", "xlogx", "log_sum", "log_mean"],
        "option_labels": {
            "sum": "Sum",
            "sse": "Sum of squares",
            "xlogx": "x log x",
            "log_sum": "Log sum",
            "log_mean": "Log mean",
        },
    },
    "optimiser.restraint_weight_type": {
        "label": "Restraint weight type",
        "description": "How restraint penalties are weighted relative to χ².",
        "level": "standard",
        "kind": "enum",
        "options": ["min_chisqd", "chisqd", "constant"],
        "option_labels": {
            "min_chisqd": "Best-particle χ²",
            "chisqd": "Particle χ²",
            "constant": "Constant",
        },
    },
    "optimiser.restraints": {
        "label": "Restraints",
        "description": "Typed distance, angle and torsion restraints applied when the structure is built.",
        "level": "standard",
        "kind": "restraints",
    },
    "optimiser.torsion_shadowing": {
        "label": "Torsion shadowing",
        "description": "Initialise Z'>1 structures with a shared block of torsion angles so symmetry-independent copies refine under the same torsion model; after shadow_iters the torsions are perturbed and the full torsion set is freed.",
        "level": "expert",
        "kind": "bool",
    },
    "optimiser.Z_prime": {
        "label": "Z' (torsion shadowing)",
        "description": "Number of symmetry-independent formula units used by torsion shadowing. The number of internal torsion angles per particle must be divisible by Z'.",
        "level": "expert",
        "kind": "int",
        "min": 1,
        "step": 1,
    },
    "optimiser.shadow_iters": {
        "label": "Torsion shadowing iterations",
        "description": "Number of outer iterations during which torsion shadowing stays active before the shadowed torsions are perturbed and released.",
        "level": "expert",
        "kind": "int",
        "min": 0,
        "step": 1,
    },
    "pso.n_swarms": {
        "label": "Swarms",
        "description": "Number of independent particle sub-swarms in Manual particle-count mode and as the fallback count. Ignored and hidden in Auto mode, which resolves the swarm count automatically while keeping particles per swarm fixed.",
        "level": "standard",
        "kind": "int",
        "min": 1,
        "step": 1,
    },
    "pso.swarm_size": {
        "label": "Particles per swarm",
        "description": "Particles in each sub-swarm. Total particles = swarms × particles per swarm. Automatic particle-count mode keeps this value fixed and chooses the number of whole swarms.",
        "level": "standard",
        "kind": "int",
        "min": 1,
        "step": 1,
    },
    "pso.global_update": {
        "label": "Periodic all-swarm global update",
        "description": "Periodically allow information exchange across all sub-swarms.",
        "level": "advanced",
        "kind": "bool",
    },
    "pso.global_update_freq": {
        "label": "Global update frequency",
        "description": "Iterations between all-swarm global updates.",
        "level": "advanced",
        "kind": "int",
        "min": 1,
        "step": 1,
    },
    "pso.randomise_worst": {
        "label": "Randomise worst particles",
        "description": "Periodically re-randomise the worst-performing percentage of particles.",
        "level": "advanced",
        "kind": "bool",
    },
    "pso.randomise_percentage": {
        "label": "Randomise percentage",
        "description": "Percentage of the worst particles re-randomised when the event triggers.",
        "level": "advanced",
        "kind": "float",
        "unit": "%",
        "min": 0,
        "max": 100,
        "step": 1,
    },
    "pso.randomise_freq": {
        "label": "Randomise frequency",
        "description": "Iterations between worst-particle randomisation events.",
        "level": "advanced",
        "kind": "int",
        "min": 1,
        "step": 1,
    },
    "pso.c1": {
        "label": "c1 (social)",
        "description": "Social attraction coefficient in the PSO velocity update.",
        "level": "advanced",
        "kind": "float",
        "min": 0,
        "step": 0.1,
    },
    "pso.c2": {
        "label": "c2 (cognitive)",
        "description": "Cognitive attraction coefficient in the PSO velocity update.",
        "level": "advanced",
        "kind": "float",
        "min": 0,
        "step": 0.1,
    },
    "pso.inertia_type": {
        "label": "Inertia type",
        "description": "How the inertia weight is selected each iteration.",
        "level": "advanced",
        "kind": "enum",
        "options": ["ranked", "random", "constant"],
        "option_labels": {
            "ranked": "Ranked",
            "random": "Random",
            "constant": "Constant",
        },
    },
    "pso.inertia": {
        "label": "Constant inertia",
        "description": "Inertia weight used when the inertia type is constant.",
        "level": "advanced",
        "kind": "float",
        "min": 0,
        "step": 0.05,
    },
    "pso.inertia_bounds": {
        "label": "Inertia bounds",
        "description": "Lower and upper bounds for ranked or random inertia. Must satisfy 0 ≤ lower ≤ upper.",
        "level": "advanced",
        "kind": "float_tuple",
    },
    "pso.limit_velocity": {
        "label": "Limit velocity",
        "description": "Clamp particle velocities to the configured maximum.",
        "level": "advanced",
        "kind": "bool",
    },
    "pso.vmax": {
        "label": "Maximum velocity scale",
        "description": "Scale factor applied by velocity limiting.",
        "level": "advanced",
        "kind": "float",
        "min": 0.01,
        "step": 0.1,
    },
    "pso.pso_representation": {
        "label": "Internal representation",
        "description": "Representation of internal torsions: wrapped angles or sine/cosine pairs.",
        "level": "expert",
        "kind": "enum",
        "options": ["angles", "sincos"],
        "option_labels": {"angles": "Wrapped angles", "sincos": "Sine/cosine pairs"},
    },
    "pso.pso_quat_correct": {
        "label": "Quaternion correction",
        "description": "Canonicalise quaternion signs to avoid double-cover drift.",
        "level": "expert",
        "kind": "bool",
    },
    "pso.pso_haar_init": {
        "label": "Haar initialisation",
        "description": "Initialise fragment rotations from a Haar-uniform distribution.",
        "level": "expert",
        "kind": "bool",
    },
    "pso.pso_asu": {
        "label": "ASU placement",
        "description": "Place fragments using minimal-image ASU geometry rules.",
        "level": "expert",
        "kind": "bool",
    },
    "pso.pso_perm": {
        "label": "PERM symmetry assignment",
        "description": "Assign identical-copy permutation groups during placement.",
        "level": "expert",
        "kind": "bool",
    },
    "pso.pso_clamp_frac": {
        "label": "Clamp fraction",
        "description": "Maximum wrapped coordinate displacement fraction when limiting velocity, in (0, 1].",
        "level": "expert",
        "kind": "float",
        "min": 0.001,
        "max": 1,
        "step": 0.01,
    },
    "pso.particle_count_mode": {
        "label": "Particle count mode",
        "description": "How the particle population is chosen. Auto (the default) measures per-local-step throughput for this structure and device, keeps particles per swarm fixed and selects the number of swarms; if a single CUDA device is unavailable it falls back to the configured counts with a warning. Manual always uses the configured swarms and particles per swarm.",
        "level": "advanced",
        "kind": "enum",
        "options": ["manual", "auto_throughput"],
        "option_labels": {"manual": "Manual", "auto_throughput": "Auto"},
    },
    "pso.auto_max_particles": {
        "label": "Maximum particles for auto mode",
        "description": "Upper bound on total particles when the particle count mode is automatic; automatic selection stays on the whole-swarm grid and memory and probe-time budgets still bound growth. Use 0 for no explicit user limit.",
        "level": "advanced",
        "kind": "int",
        "min": 0,
        "step": 1,
    },
    "pso.auto_memory_fraction": {
        "label": "Memory fraction limit",
        "description": "Fraction of available device memory that automatic particle-count selection may use, in (0, 1].",
        "level": "advanced",
        "kind": "float",
        "min": 0.01,
        "max": 1,
        "step": 0.05,
    },
    "pso.auto_probe_seconds": {
        "label": "Probe time budget",
        "description": "Maximum time in seconds spent measuring throughput when automatic particle-count selection runs.",
        "level": "advanced",
        "kind": "float",
        "unit": "s",
        "min": 0.1,
        "step": 1,
    },
    "backend.backend": {
        "label": "Backend",
        "description": "Auto selects the best available tier. Explicit requests are validated against this host before launch.",
        "level": "expert",
        "kind": "enum",
        "options": ["auto", "fused", "compile", "reference"],
        "option_labels": {
            "auto": "Auto",
            "fused": "Fused CUDA kernels",
            "compile": "Compiled",
            "reference": "Reference",
        },
    },
    "backend.geometry_backend": {
        "label": "Geometry backend override",
        "description": "Optional explicit ZM→Cartesian backend; compile is not available for geometry.",
        "level": "expert",
        "kind": "nullable_enum",
        "options": [None, "fused", "compile", "reference"],
        "option_labels": {
            "null": "Auto",
            "fused": "Fused CUDA kernels",
            "reference": "Reference",
        },
    },
    "backend.intensities_backend": {
        "label": "Intensities backend override",
        "description": "Optional explicit intensity backend override.",
        "level": "expert",
        "kind": "nullable_enum",
        "options": [None, "fused", "compile", "reference"],
        "option_labels": {
            "null": "Auto",
            "fused": "Fused CUDA kernels",
            "compile": "Compiled",
            "reference": "Reference",
        },
    },
    "backend.triton_block_s": {
        "label": "CUDA kernel block size",
        "description": "Sample block size for fused CUDA kernels when the block-size mode is Manual.",
        "level": "expert",
        "kind": "int",
        "min": 1,
        "step": 1,
    },
    "backend.triton_block_mode": {
        "label": "CUDA kernel block size mode",
        "description": "How the sample block size for fused geometry, restraint and Z-matrix CUDA kernels is set: Auto selects a block size for this structure and device and is the default; Manual uses the configured CUDA kernel block size.",
        "level": "expert",
        "kind": "enum",
        "options": ["manual", "auto"],
        "option_labels": {"manual": "Manual", "auto": "Auto"},
    },
    "backend.intensity_triton_blocks": {
        "label": "Intensity CUDA kernel block sizes",
        "description": "How tile block sizes for intensity CUDA kernels are set: Auto selects block sizes for this structure and device and is the default; Default uses the tested constants.",
        "level": "expert",
        "kind": "enum",
        "options": ["default", "auto"],
        "option_labels": {"default": "Tested defaults", "auto": "Auto"},
    },
    "backend.allow_compile": {
        "label": "Allow compilation",
        "description": "Permit the compile intensity tier. Compilation speeds up long runs but has a start-up cost.",
        "level": "expert",
        "kind": "bool",
    },
    "backend.compile_mode": {
        "label": "Compile mode",
        "description": "torch.compile mode used by the compile intensity tier.",
        "level": "expert",
        "kind": "enum",
        "options": ["default", "reduce-overhead"],
        "option_labels": {"default": "Default", "reduce-overhead": "Reduce overhead"},
    },
}

FIELD_ORDER: list[str] = list(FIELD_META)


def packaged_default_path() -> Path:
    """Return the path of the shipped read-only Default.json document."""
    return Path(gallop.__file__).resolve().parent / "user_settings" / "Default.json"


@lru_cache(maxsize=1)
def _load_defaults_cached() -> tuple[RunSettings, LaunchOptions]:
    """Read and validate the packaged defaults once per process."""
    raw = json.loads(packaged_default_path().read_text(encoding="utf-8"))
    settings = RunSettings.model_validate(copy.deepcopy(raw["run_settings"]))
    launch = LaunchOptions.model_validate(raw.get("launch_options", {}))
    return settings, launch


def load_defaults() -> tuple[RunSettings, LaunchOptions]:
    """Return detached copies of the cached canonical defaults."""
    settings, launch = _load_defaults_cached()
    return settings.model_copy(deep=True), launch.model_copy(deep=True)


def default_settings_dict() -> dict[str, Any]:
    """Return canonical defaults as a JSON-compatible dictionary."""
    settings, _launch = load_defaults()
    return settings.model_dump(mode="json")


def default_launch_dict() -> dict[str, Any]:
    """Return canonical launch options as a JSON-compatible dictionary."""
    _settings, launch = load_defaults()
    return launch.model_dump(mode="json")


def settings_schema() -> dict[str, Any]:
    """Return section/field metadata plus canonical defaults for the frontend."""
    defaults = default_settings_dict()
    sections: list[dict[str, Any]] = []
    for section_id, section_info in SECTION_META.items():
        fields: list[dict[str, Any]] = []
        prefix = f"{section_id}."
        for path in FIELD_ORDER:
            if not path.startswith(prefix):
                continue
            key = path[len(prefix) :]
            meta = FIELD_META[path]
            fields.append(
                {
                    "path": path,
                    "section": section_id,
                    "key": key,
                    "label": meta["label"],
                    "description": meta["description"],
                    "level": meta["level"],
                    "kind": meta["kind"],
                    "unit": meta.get("unit"),
                    "min": meta.get("min"),
                    "max": meta.get("max"),
                    "step": meta.get("step"),
                    "options": meta.get("options"),
                    "option_labels": meta.get("option_labels"),
                    "default": copy.deepcopy(defaults[section_id][key]),
                }
            )
        sections.append(
            {
                "id": section_id,
                "title": section_info["title"],
                "description": section_info["description"],
                "fields": fields,
            }
        )
    return {
        "sections": sections,
        "defaults": defaults,
        "launch_defaults": default_launch_dict(),
        "field_order": FIELD_ORDER,
    }


def compose_settings(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``base`` with dotted-path or nested updates applied."""
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if "." in key:
            section, field = key.split(".", 1)
            result.setdefault(section, {})[field] = copy.deepcopy(value)
        elif (
            key in result and isinstance(result[key], dict) and isinstance(value, dict)
        ):
            result[key].update(copy.deepcopy(value))
        else:
            result[key] = copy.deepcopy(value)
    return result


def flatten_settings(settings: RunSettings | dict[str, Any]) -> dict[str, Any]:
    """Flatten a RunSettings object or dict into dotted-path leaf values."""
    raw = (
        settings.model_dump(mode="json")
        if isinstance(settings, RunSettings)
        else copy.deepcopy(settings)
    )
    flat: dict[str, Any] = {}
    for section, values in raw.items():
        if not isinstance(values, dict):
            flat[section] = values
            continue
        for key, value in values.items():
            flat[f"{section}.{key}"] = value
    return flat


def values_equal(left: Any, right: Any) -> bool:
    """Compare two JSON-like setting values with numeric tolerance for floats."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) < 1e-9
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            values_equal(a, b) for a, b in zip(left, right)
        )
    return bool(left == right)


def changed_from_default(
    settings: RunSettings | dict[str, Any],
    defaults: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return metadata entries for fields whose effective value differs from default."""
    base = default_settings_dict() if defaults is None else defaults
    current_flat = flatten_settings(settings)
    default_flat = flatten_settings(base)
    changed: list[dict[str, Any]] = []
    for path in FIELD_ORDER:
        if not values_equal(current_flat.get(path), default_flat.get(path)):
            meta = FIELD_META[path]
            changed.append(
                {
                    "path": path,
                    "label": meta["label"],
                    "section": path.split(".")[0],
                    "value": current_flat.get(path),
                    "default": default_flat.get(path),
                }
            )
    return changed


def settings_diff(
    settings_list: Sequence[RunSettings | dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return fields that differ across two or more settings snapshots."""
    flats = [flatten_settings(item) for item in settings_list]
    default_flat = flatten_settings(default_settings_dict())
    rows: list[dict[str, Any]] = []
    for path in FIELD_ORDER:
        values = [flat.get(path) for flat in flats]
        if all(values_equal(values[0], value) for value in values[1:]):
            continue
        meta = FIELD_META[path]
        rows.append(
            {
                "path": path,
                "section": path.split(".")[0],
                "label": meta["label"],
                "values": values,
                "default": default_flat.get(path),
            }
        )
    return rows


def builtin_presets() -> list[Preset]:
    """Return the built-in preset cards available in the Library."""
    defaults = default_settings_dict()
    default_launch = default_launch_dict()

    def make(
        preset_id: str,
        name: str,
        description: str,
        updates: dict[str, Any],
        launch_updates: dict[str, Any] | None = None,
        illustrative: bool = False,
    ) -> Preset:
        """Build one built-in preset from its metadata and update dictionaries."""
        settings = RunSettings.model_validate(compose_settings(defaults, updates))
        launch = LaunchOptions.model_validate(
            {**default_launch, **(launch_updates or {})}
        )
        changed = changed_from_default(settings)
        return Preset(
            id=preset_id,
            name=name,
            description=description,
            source="builtin",
            settings=settings,
            launch=launch,
            changed_count=len(changed),
            changed_fields=[item["path"] for item in changed],
            illustrative=illustrative,
        )

    return [
        make(
            "library-default",
            "Library default",
            "Canonical defaults from the packaged Default.json. Full 10,000-particle, 100-iteration solve.",
            {},
        ),
        make(
            "quick-trial",
            "Quick trial",
            "Illustrative preset: a short low-cost check of inputs and trend. Not for production results.",
            {
                "run.n_GALLOP_runs": 1,
                "run.n_GALLOP_iters": 3,
                "optimiser.n_LO_iters": 25,
                "optimiser.n_cooldown": 10,
                "optimiser.find_lr": False,
                "optimiser.lr": 0.02,
                "pso.n_swarms": 2,
                "pso.swarm_size": 20,
            },
            illustrative=True,
        ),
        make(
            "memory-friendly",
            "Memory-friendly check",
            "Illustrative preset: fewer particles and reflections with the memory warm-up enabled.",
            {
                "run.n_GALLOP_iters": 10,
                "optimiser.n_LO_iters": 100,
                "optimiser.n_cooldown": 20,
                "optimiser.find_lr": False,
                "optimiser.lr": 0.02,
                "calculation.reflection_percentage": 50.0,
                "pso.n_swarms": 5,
                "pso.swarm_size": 100,
            },
            {"memory_opt": True},
            illustrative=True,
        ),
    ]


def build_user_preset(preset_id: str, payload: PresetCreate) -> Preset:
    """Build a validated user Preset from a create payload."""
    settings = RunSettings.model_validate(payload.settings.model_dump(mode="json"))
    changed = changed_from_default(settings)
    return Preset(
        id=preset_id,
        name=payload.name.strip(),
        description=payload.description.strip(),
        source="user",
        settings=settings,
        launch=payload.launch,
        changed_count=len(changed),
        changed_fields=[item["path"] for item in changed],
        illustrative=False,
    )

"""Typed run settings, composed section models and application UI state.

Persisted settings keys retain the historical DASH-era casing used by the
packaged ``Default.json`` and user settings files, including ``n_GALLOP_runs``,
``n_GALLOP_iters``, ``n_LO_iters``, ``include_PO``, ``PO_axis`` and ``Z_prime``.
Python code should treat those names as the serialized schema rather than
renaming individual fields.
"""

from __future__ import annotations

import json
import math
import re
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from gallop.config.restraints import Restraint
from gallop.core.backends.selector import Backend
from gallop.optim.dw_annealing import DW_ANNEALING_MAX_SIGMA as DW_ANNEALING_MAX_SIGMA
from gallop.optim.schedules import validate_one_cycle_window

ENV_PREFIX = "GALLOP_"


class Loss(StrEnum):
    """Loss aggregation applied to particle chi-squared values."""

    SUM = "sum"
    SSE = "sse"
    XLOGX = "xlogx"
    LOG_SUM = "log_sum"
    LOG_MEAN = "log_mean"


class LearningRateSchedule(StrEnum):
    """Learning-rate schedule names accepted by the local optimiser."""

    ONE_CYCLE = "1cycle"
    SQRT = "sqrt"
    CONSTANT = "constant"
    ARRAY = "array"


class Optimizer(StrEnum):
    """Local optimiser algorithm names."""

    ADAM = "Adam"
    DIFFGRAD = "DiffGrad"
    YOGI = "Yogi"


class InertiaType(StrEnum):
    """Particle-swarm inertia strategies exposed through configuration.

    Programmatic ``Swarm`` strategies ``r_ranked`` and ``ranked_all`` are not
    selectable through this enum.
    """

    RANKED = "ranked"
    RANDOM = "random"
    CONSTANT = "constant"


class RestraintWeightType(StrEnum):
    """How restraint penalties are weighted relative to chi-squared."""

    MIN_CHISQD = "min_chisqd"
    CHISQD = "chisqd"
    CONSTANT = "constant"


def packaged_default_settings_path() -> Path:
    """Return the path of the read-only shipped default settings document."""
    return Path(__file__).resolve().parent.parent / "user_settings" / "Default.json"


def _normalise_device(value: Any) -> str:
    """Normalise a user-facing device label to auto, cpu, multi or cuda:N."""
    if isinstance(value, str):
        text = value.strip()
        folded = text.lower()
        if folded in {"auto", ""}:
            return "auto"
        if folded == "cpu":
            return "cpu"
        if folded in {"multiple gpus", "multi"}:
            return "multi"
        if re.fullmatch(r"cuda:\d+", folded):
            return folded
        if re.fullmatch(r"\d+", folded):
            return f"cuda:{folded}"
    raise ValueError(
        "device must be 'auto', 'cpu', 'multi', 'cuda:<index>', or a GPU index"
    )


def normalise_po_axis(value: Any) -> tuple[int, int, int]:
    """Coerce a comma-separated or sequence Miller index into a three-integer tuple."""
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
        if len(parts) != 3:
            raise ValueError("PO_axis must contain exactly three Miller indices")
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return (int(value[0]), int(value[1]), int(value[2]))
    raise ValueError("PO_axis must contain exactly three Miller indices")


class _TypedSection(BaseModel):
    """Base for configuration sections with strict extra-field rejection."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class RunControlSettings(_TypedSection):
    """Run count, iteration count, random seed, device and particle split."""

    n_GALLOP_runs: int = Field(default=1, gt=0)
    n_GALLOP_iters: int = Field(default=100, gt=0)
    seed: int = Field(default=-1, ge=-1)
    device: str = "auto"
    particle_division: list[tuple[int, float]] | None = None

    @field_validator("device", mode="before")
    @classmethod
    def _validate_device(cls, value: Any) -> str:
        """Normalise device labels through the shared validator."""
        return _normalise_device(value)

    @field_validator("particle_division")
    @classmethod
    def _validate_particle_division(
        cls, value: list[tuple[int, float]] | None
    ) -> list[tuple[int, float]] | None:
        """Validate that particle percentages are positive and sum to 100."""
        if value is None:
            return None
        if not value:
            raise ValueError("particle_division must not be empty when supplied")
        if any(not math.isfinite(weight) or weight <= 0.0 for _gpu, weight in value):
            raise ValueError(
                "particle_division percentages must be finite and positive"
            )
        if abs(sum(weight for _gpu, weight in value) - 100.0) > 1e-6:
            raise ValueError("particle_division percentages must sum to 100")
        return value


class StructureSettings(_TypedSection):
    """Structure-level options: hydrogen handling and collection temperature."""

    temperature: float = Field(default=0.0, ge=0.0)
    ignore_H_atoms: bool = True


class CalculationSettings(_TypedSection):
    """Reflection selection, preferred orientation and Debye-Waller options."""

    include_PO: bool = Field(
        default=False,
        description="Apply March-Dollase preferred-orientation correction.",
    )
    PO_axis: Annotated[tuple[int, int, int], NoDecode] = Field(
        default=(0, 0, 1),
        description="Miller indices of the preferred-orientation axis.",
    )
    reflection_percentage: float = Field(default=100.0, gt=0.0, le=100.0)
    include_dw_factors: bool = True
    dw_annealing_enabled: bool = Field(
        default=False,
        description=(
            "Apply a fixed global Gaussian positional-error schedule that anneals "
            "the Debye-Waller contribution over outer GALLOP iterations."
        ),
    )
    dw_annealing_schedule: Literal["linear", "cosine"] = Field(
        default="linear",
        description="Annealing curve used for the global Gaussian positional error.",
    )
    dw_annealing_start_sigma: float = Field(
        default=0.5,
        ge=0.0,
        le=DW_ANNEALING_MAX_SIGMA,
        description=(
            "Per-axis Gaussian RMS positional error σ at outer iteration zero, "
            "in Å; equivalent additive DW boost is 8π²σ² Å²."
        ),
    )
    dw_annealing_end_sigma: float = Field(
        default=0.0,
        ge=0.0,
        le=DW_ANNEALING_MAX_SIGMA,
        description=(
            "Per-axis Gaussian RMS positional error σ at the final outer "
            "iteration, in Å; equivalent additive DW boost is 8π²σ² Å²."
        ),
    )
    percentage_cutoff: float = Field(default=20.0, ge=0.0, le=100.0)

    @field_validator("PO_axis", mode="before")
    @classmethod
    def _validate_po_axis(cls, value: Any) -> tuple[int, int, int]:
        """Coerce Miller indices supplied as a list, tuple or comma-separated string."""
        return normalise_po_axis(value)

    @model_validator(mode="after")
    def _validate_dw_annealing(self) -> CalculationSettings:
        """Validate finite Gaussian sigma bounds and their annealing order."""
        for name in ("dw_annealing_start_sigma", "dw_annealing_end_sigma"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.dw_annealing_end_sigma > self.dw_annealing_start_sigma:
            raise ValueError(
                "dw_annealing_end_sigma must not exceed dw_annealing_start_sigma"
            )
        return self


class LocalOptimiserSettings(_TypedSection):
    """Local optimiser, learning-rate, loss, shadowing and restraint options."""

    optim: Optimizer = Optimizer.ADAM
    n_LO_iters: int = Field(
        default=500,
        gt=0,
        description="Local-optimisation steps per GALLOP iteration.",
    )
    find_lr: bool = True
    find_lr_auto_mult: bool = Field(
        default=True,
        description="Automatically choose the learning-rate multiplier after a search.",
    )
    mult: float = Field(default=0.75, gt=0.0)
    lr: float = Field(default=0.05, gt=0.0)
    learning_rate_schedule: LearningRateSchedule = LearningRateSchedule.ONE_CYCLE
    n_cooldown: int = Field(default=100, ge=0)
    loss: Loss = Loss.SUM
    torsion_shadowing: bool = False
    Z_prime: int = Field(
        default=1,
        ge=1,
        description="Number of symmetry-independent formula units (for torsion shadowing).",
    )
    shadow_iters: int = Field(default=10, ge=0)
    restraint_weight_type: RestraintWeightType = RestraintWeightType.CHISQD
    restraints: list[Restraint] = Field(default_factory=list)

    @field_validator("optim", mode="before")
    @classmethod
    def _normalise_optimizer(cls, value: Any) -> Any:
        """Accept optimiser names case-insensitively while storing canonical enum values."""
        if isinstance(value, str):
            for member in Optimizer:
                if member.value.lower() == value.strip().lower():
                    return member
        return value

    @field_validator("learning_rate_schedule")
    @classmethod
    def _reject_internal_array_schedule(
        cls, value: LearningRateSchedule
    ) -> LearningRateSchedule:
        """Reject the internal-only per-trial array schedule in persisted settings."""
        if value is LearningRateSchedule.ARRAY:
            raise ValueError(
                "learning_rate_schedule 'array' is reserved for the internal "
                "learning-rate sweep; choose '1cycle', 'sqrt' or 'constant'"
            )
        return value


class ParticleSwarmSettings(_TypedSection):
    """Particle-swarm size, communication, inertia and representation options."""

    n_swarms: int = Field(default=10, gt=0)
    swarm_size: int = Field(default=1000, gt=0)
    global_update: bool = False
    global_update_freq: int = Field(default=100, gt=0)
    randomise_worst: bool = False
    randomise_percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    randomise_freq: int = Field(default=101, gt=0)
    c1: float = Field(default=1.5, ge=0.0)
    c2: float = Field(default=1.5, ge=0.0)
    inertia_type: InertiaType = InertiaType.RANKED
    inertia: float = Field(default=0.7, ge=0.0)
    inertia_bounds: tuple[float, float] = (0.4, 0.9)
    limit_velocity: bool = True
    vmax: float = Field(default=1.0, gt=0.0)
    pso_representation: Literal["angles", "sincos"] = Field(
        default="angles",
        description="Swarm coordinate representation: native angle layout or sine/cosine-pair layout.",
    )
    pso_quat_correct: bool = Field(
        default=True,
        description="Canonicalise quaternion signs and project velocity onto the tangent space.",
    )
    pso_haar_init: bool = Field(
        default=True,
        description="Use Haar-uniform quaternion initialisation with Latin hypercube sampling.",
    )
    pso_asu: bool = Field(
        default=True,
        description="Canonicalise fragment placements by the closest space-group image (ASU).",
    )
    pso_perm: bool = Field(
        default=False,
        description="Enable identical-fragment S_k permutation matching.",
    )
    pso_clamp_frac: float = Field(
        default=0.10,
        gt=0.0,
        le=1.0,
        description=(
            "Velocity clamp as a fraction of each periodic range; quaternion "
            "components use twice this fraction."
        ),
    )
    particle_count_mode: Literal["manual", "auto_throughput"] = Field(
        default="auto_throughput",
        description=(
            "Particle-count selection mode: auto_throughput measures per-local-step "
            "throughput and selects the number of swarms while keeping particles per "
            "swarm fixed (falling back to the configured counts when no single CUDA "
            "device is available); manual uses the configured swarms and particles "
            "per swarm."
        ),
    )
    auto_max_particles: int = Field(
        default=0,
        ge=0,
        description=(
            "Maximum total particles allowed during automatic throughput "
            "selection; 0 means no limit."
        ),
    )
    auto_memory_fraction: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Fraction of available device memory that automatic throughput "
            "selection may use, in (0, 1]."
        ),
    )
    auto_probe_seconds: float = Field(
        default=30.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Time budget in seconds for an automatic throughput probe.",
    )

    @model_validator(mode="after")
    def _validate_auto_max_particles(self) -> ParticleSwarmSettings:
        """Require a positive automatic particle cap to fit at least one swarm."""
        if 0 < self.auto_max_particles < self.swarm_size:
            raise ValueError(
                "pso.auto_max_particles must be 0 or at least pso.swarm_size "
                f"({self.auto_max_particles} < {self.swarm_size})"
            )
        return self

    @field_validator("inertia_bounds")
    @classmethod
    def _validate_inertia_bounds(
        cls, value: tuple[float, float]
    ) -> tuple[float, float]:
        """Validate that inertia bounds are ordered and non-negative."""
        lower, upper = value
        if lower < 0.0 or upper < lower:
            raise ValueError("inertia_bounds must satisfy 0 <= lower <= upper")
        return value


class BackendSettings(_TypedSection):
    """Backend selection, kernel block size and compilation policy."""

    backend: Backend | Literal["auto"] = "auto"
    geometry_backend: Backend | None = None
    intensities_backend: Backend | None = None
    triton_block_s: int = Field(default=128, gt=0)
    triton_block_mode: Literal["manual", "auto"] = Field(
        default="auto",
        description=(
            "Block-size selection for fused geometry, restraint and Z-matrix CUDA "
            "kernels: auto selects a block size for this structure and device, "
            "while manual uses triton_block_s."
        ),
    )
    intensity_triton_blocks: Literal["default", "auto"] = Field(
        default="auto",
        description=(
            "Block-size selection for intensity CUDA kernels: auto selects block "
            "sizes for this structure and device, while default uses the tested "
            "constants."
        ),
    )
    allow_compile: bool = True
    compile_mode: Literal["default", "reduce-overhead"] = "default"


class _SectionEnvSource(PydanticBaseSettingsSource):
    """Read flat GALLOP_<FIELD> environment variables into section mappings."""

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        """Return no direct root value; section values are resolved in __call__."""
        del field, field_name
        return None, "", False

    def __call__(self) -> dict[str, Any]:
        """Collect flat environment variables for each nested settings section."""
        data: dict[str, Any] = {}
        settings_cls = self.settings_cls
        config = settings_cls.model_config
        prefix = str(config.get("env_prefix", ENV_PREFIX))
        case_sensitive = bool(config.get("case_sensitive", False))
        for section_name, section_field in settings_cls.model_fields.items():
            section_type = section_field.annotation
            if not isinstance(section_type, type) or not issubclass(
                section_type, BaseModel
            ):
                continue
            section_values = EnvSettingsSource(
                cast(type[BaseSettings], section_type),
                case_sensitive=case_sensitive,
                env_prefix=prefix,
            )()
            if section_values:
                data[section_name] = section_values
        return data


class RunSettings(BaseSettings):
    """Validated scientific configuration composed from six section models.

    JSON settings group fields under ``run``, ``structure``, ``calculation``,
    ``optimiser``, ``pso`` and ``backend``. Environment variables use the
    flat ``GALLOP_<FIELD>`` names (for example ``GALLOP_BACKEND`` or
    ``GALLOP_TRITON_BLOCK_S``), mapped into the owning section.
    """

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        extra="forbid",
        case_sensitive=False,
        validate_default=True,
        validate_assignment=True,
    )

    run: RunControlSettings = Field(default_factory=RunControlSettings)
    structure: StructureSettings = Field(default_factory=StructureSettings)
    calculation: CalculationSettings = Field(default_factory=CalculationSettings)
    optimiser: LocalOptimiserSettings = Field(default_factory=LocalOptimiserSettings)
    pso: ParticleSwarmSettings = Field(default_factory=ParticleSwarmSettings)
    backend: BackendSettings = Field(default_factory=BackendSettings)

    @model_validator(mode="after")
    def _validate_cross_section_constraints(self) -> RunSettings:
        """Validate constraints that span the run and optimiser sections."""
        if self.optimiser.n_cooldown > self.optimiser.n_LO_iters:
            raise ValueError("optimiser.n_cooldown cannot exceed optimiser.n_LO_iters")
        validate_one_cycle_window(
            self.optimiser.learning_rate_schedule.value,
            self.optimiser.n_LO_iters,
            self.optimiser.n_cooldown,
        )
        if self.run.device == "multi" and not self.run.particle_division:
            raise ValueError("run.device 'multi' requires run.particle_division")
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Use flat section-aware environment binding instead of nested root env keys."""
        del env_settings
        return (
            init_settings,
            _SectionEnvSource(settings_cls),
            dotenv_settings,
            file_secret_settings,
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> RunSettings:
        """Load and validate grouped run settings from a JSON document."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("settings file must contain a JSON object")
        return cls.model_validate(raw)

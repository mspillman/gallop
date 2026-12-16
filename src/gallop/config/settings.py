"""Typed run settings and application UI state models."""

from __future__ import annotations

import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from gallop.config.restraints import Restraint
from gallop.core.backends.selector import Backend


class Loss(StrEnum):
    """Loss aggregation applied to particle chi-squared values."""

    SUM = "sum"
    SSE = "sse"
    XLOGX = "xlogx"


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
    """Particle-swarm inertia strategies."""

    RANKED = "ranked"
    RANDOM = "random"
    CONSTANT = "constant"


class RestraintWeightType(StrEnum):
    """How restraint penalties are weighted relative to chi-squared."""

    MIN_CHI2 = "min_chi2"
    CHI2 = "chi2"
    CONSTANT = "constant"


def _normalise_device(value: Any) -> str:
    """Normalise a user-facing device label to auto, cpu, multi or cuda:N."""
    if isinstance(value, str):
        text = value.strip()
        folded = text.lower()
        if folded in {"auto", ""}:
            return "auto"
        if folded in {"cpu"}:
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


def _normalise_po_axis(value: Any) -> tuple[int, int, int]:
    """Coerce a comma-separated or sequence Miller index into a three-integer tuple."""
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
        if len(parts) != 3:
            raise ValueError("PO_axis must contain exactly three Miller indices")
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return (int(value[0]), int(value[1]), int(value[2]))
    raise ValueError("PO_axis must contain exactly three Miller indices")


class RunSettings(BaseSettings):
    """Validated scientific configuration for one GALLOP run.

    Environment variables use the ``GALLOP_`` prefix with the field name in
    upper case (for example ``GALLOP_BACKEND`` or ``GALLOP_TRITON_BLOCK_S``).
    Unknown keys are rejected so misspelled options fail loudly.
    """

    model_config = SettingsConfigDict(
        env_prefix="GALLOP_",
        extra="forbid",
        case_sensitive=False,
        validate_default=True,
    )

    n_GALLOP_runs: int = Field(default=1, gt=0)
    n_GALLOP_iters: int = Field(default=100, gt=0)
    seed: int = Field(default=-1, ge=-1)
    temperature: float = Field(default=0.0, ge=0.0)
    optim: Optimizer = Optimizer.ADAM
    n_LO_iters: int = Field(default=500, gt=0)
    ignore_H_atoms: bool = True
    device: str = "auto"
    particle_division: list[tuple[int, float]] | None = None
    include_PO: bool = False
    PO_axis: tuple[int, int, int] = (0, 0, 1)
    find_lr: bool = True
    find_lr_auto_mult: bool = True
    mult: float = Field(default=0.75, gt=0.0)
    lr: float = Field(default=0.05, gt=0.0)
    learning_rate_schedule: LearningRateSchedule = LearningRateSchedule.ONE_CYCLE
    n_cooldown: int = Field(default=100, ge=0)
    loss: Loss = Loss.SUM
    reflection_percentage: float = Field(default=100.0, gt=0.0, le=100.0)
    include_dw_factors: bool = True
    percentage_cutoff: float = Field(default=20.0, ge=0.0, le=100.0)
    torsion_shadowing: bool = False
    Z_prime: int = Field(default=1, ge=1)
    shadow_iters: int = Field(default=10, ge=0)
    restraint_weight_type: RestraintWeightType = RestraintWeightType.CHI2
    restraints: list[Restraint] = Field(default_factory=list)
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
    backend: Backend | Literal["auto"] = "auto"
    geometry_backend: Backend | None = None
    intensities_backend: Backend | None = None
    triton_block_s: int = Field(default=128, gt=0)
    allow_compile: bool = True
    compile_mode: Literal["default", "reduce-overhead"] = "default"
    pso_representation: Literal["angles", "sincos"] = "angles"
    pso_quat_correct: bool = True
    pso_haar_init: bool = True
    pso_asu: bool = True
    pso_perm: bool = False
    pso_clamp_frac: float = Field(default=0.10, gt=0.0, le=1.0)

    @field_validator("optim", mode="before")
    @classmethod
    def _normalise_optimizer(cls, value: Any) -> Any:
        """Accept optimiser names case-insensitively while storing canonical enum values."""
        if isinstance(value, str):
            for member in Optimizer:
                if member.value.lower() == value.strip().lower():
                    return member
        return value

    @field_validator("device", mode="before")
    @classmethod
    def _validate_device(cls, value: Any) -> str:
        """Normalise device labels through the shared validator."""
        return _normalise_device(value)

    @field_validator("PO_axis", mode="before")
    @classmethod
    def _validate_po_axis(cls, value: Any) -> tuple[int, int, int]:
        """Coerce Miller indices supplied as a list, tuple or comma-separated string."""
        return _normalise_po_axis(value)

    @field_validator("particle_division")
    @classmethod
    def _validate_particle_division(
        cls, value: list[tuple[int, float]] | None
    ) -> list[tuple[int, float]] | None:
        """Validate that multi-GPU particle percentages are non-negative and sum to 100."""
        if value is None:
            return None
        if not value:
            raise ValueError("particle_division must not be empty when supplied")
        if any(weight < 0.0 for _gpu, weight in value):
            raise ValueError("particle_division percentages must be non-negative")
        if abs(sum(weight for _gpu, weight in value) - 100.0) > 1e-6:
            raise ValueError("particle_division percentages must sum to 100")
        return value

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

    @classmethod
    def from_json_file(cls, path: str | Path) -> RunSettings:
        """Load and validate run settings from a JSON document."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("settings file must contain a JSON object")
        return cls.model_validate(raw)


class UIState(BaseModel):
    """Streamlit-only widget state kept separate from scientific run settings."""

    model_config = ConfigDict(extra="forbid")

    animate_structure: bool = False
    structure_name: str = ""
    memory_opt: bool = False
    use_distance_restraints: bool = False
    n_distance_restraints: int = Field(default=0, ge=0)
    distance_restraints: dict[str, str] | None = None
    use_angle_restraints: bool = False
    n_angle_restraints: int = Field(default=0, ge=0)
    angle_restraints: dict[str, str] | None = None
    use_torsion_restraints: bool = False
    n_torsion_restraints: int = Field(default=0, ge=0)
    torsion_restraints: dict[str, str] | None = None


def split_settings_mapping(
    raw: dict[str, Any],
) -> tuple[RunSettings, UIState]:
    """Split a legacy combined settings mapping into scientific settings and UI state."""
    ui_fields = set(UIState.model_fields)
    ui_data = {key: value for key, value in raw.items() if key in ui_fields}
    run_data = {key: value for key, value in raw.items() if key not in ui_fields}
    return RunSettings.model_validate(run_data), UIState.model_validate(ui_data)


def load_settings_file(path: str | Path) -> tuple[RunSettings, UIState]:
    """Load a combined settings JSON file and return its run settings and UI state."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("settings file must contain a JSON object")
    return split_settings_mapping(raw)

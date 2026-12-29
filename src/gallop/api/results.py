"""Run results and configuration conversion for the public API."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, cast

from gallop.config.request import RunSummary
from gallop.config.settings import RunSettings
from gallop.optim.settings import Settings
from gallop.result import RunResult


def run_settings_to_settings(run_settings: RunSettings) -> Settings:
    """Convert validated RunSettings into the frozen pydantic-free optimiser Settings."""
    sections = (
        run_settings.run,
        run_settings.structure,
        run_settings.calculation,
        run_settings.optimiser,
        run_settings.pso,
        run_settings.backend,
    )
    values: dict[str, object] = {}
    for section in sections:
        for field_name in type(section).model_fields:
            value = getattr(section, field_name)
            if field_name == "particle_division":
                if value is not None:
                    value = tuple((int(gpu), float(weight)) for gpu, weight in value)
            elif field_name == "restraints":
                value = tuple(
                    restraint.model_dump(exclude_none=True)
                    for restraint in run_settings.optimiser.restraints
                )
            elif isinstance(value, StrEnum) and field_name not in {
                "backend",
                "geometry_backend",
                "intensities_backend",
            }:
                value = value.value
            values[field_name] = value
    expected = set(Settings.__dataclass_fields__)
    if set(values) != expected:
        missing = sorted(expected - set(values))
        extra = sorted(set(values) - expected)
        raise RuntimeError(
            f"settings conversion field mismatch: missing={missing}, extra={extra}"
        )
    return Settings(**cast(dict[str, Any], values))


__all__ = ["RunResult", "RunSummary", "run_settings_to_settings"]

"""Run request and summary contracts for the configuration boundary."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from gallop.config.settings import RunSettings


class RunRequest(BaseModel):
    """Programmatic description of one structure-solution run."""

    model_config = ConfigDict(extra="forbid")

    settings: RunSettings = Field(default_factory=RunSettings)
    data_file: str
    source: str = "DASH"
    zmatrices: list[str] = Field(default_factory=list)
    hkl_file: str | None = None
    name: str | None = None
    percentage_cutoff: float | None = Field(default=None, ge=0.0, le=100.0)
    profile: bool = False
    step: int = Field(default=1, ge=1)
    save_trajectories: bool = False
    save_cif: bool = True
    mdb_file: str | None = None
    use_progress_bar: bool = False
    verbose: bool = False


class RunSummary(BaseModel):
    """Small scalar summary of a completed run for UI, logs and JSON reports."""

    model_config = ConfigDict(extra="forbid")

    iteration: int
    best_chisqd: float
    mean_chisqd: float
    elapsed_seconds: float
    cif_path: str | None = None
    md_factor: float | None = None
    best_chisqd_with_h: float | None = None
    profile_chisqd: float | None = None
    resolved_backend: str | None = None

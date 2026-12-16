"""Pydantic-free run result carrier shared by optimiser, IO and API layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from gallop.config.request import RunSummary


@dataclass
class RunResult:
    """Heavy numerical result of one local optimisation or run iteration."""

    external: np.ndarray
    internal: np.ndarray
    chisqd: np.ndarray
    iteration: int
    best_chisqd_with_h: float | None = None
    profile_chisqd: float | None = None
    calculated_profile: np.ndarray | None = None
    trajectories: list[Any] | None = None
    losses: np.ndarray | None = None
    gradients: list[Any] | None = None
    md_factor: np.ndarray | None = None
    po_axis: tuple[int, int, int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary(
        self,
        *,
        elapsed_seconds: float = 0.0,
        cif_path: str | None = None,
    ) -> "RunSummary":
        """Build a small scalar RunSummary from this run result."""
        from gallop.config.request import RunSummary

        md_factor = None if self.md_factor is None else float(np.mean(self.md_factor))
        return RunSummary(
            iteration=self.iteration,
            best_chisqd=float(np.min(self.chisqd)),
            mean_chisqd=float(np.mean(self.chisqd)),
            elapsed_seconds=float(elapsed_seconds),
            cif_path=cif_path,
            md_factor=md_factor,
            best_chisqd_with_h=self.best_chisqd_with_h,
            profile_chisqd=self.profile_chisqd,
            resolved_backend=self.metadata.get("resolved_backend"),
        )

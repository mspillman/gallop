"""Typed progress payloads, reporter protocols and failure helpers for Runner."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from gallop.api.results import RunResult
from gallop.optim.local.entrypoints import LearningRateSweep as LearningRateSweep

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProgressUpdate:
    """Progress payload sent to a Reporter before and after one optimisation iteration."""

    run_index: int
    total_runs: int
    iteration: int
    total_iterations: int
    message: str
    result: RunResult | None = None
    elapsed_seconds: float = 0.0


@runtime_checkable
class Reporter(Protocol):
    """Progress and warning callbacks for Runner.

    Reporters may additionally implement the optional
    ``phase(name)``, ``local_progress(iteration, total_iterations, min_chisqd)``
    and ``learning_rate(result: LearningRateSweep)`` hooks; Runner calls those
    hooks only when they exist on the supplied reporter object.
    """

    def progress(self, update: ProgressUpdate) -> None:
        """Receive a progress or iteration-completion update."""

    def warn(self, message: str) -> None:
        """Receive a non-fatal warning message."""


class NullReporter:
    """Default reporter that logs warnings and ignores progress updates."""

    def progress(self, update: ProgressUpdate) -> None:
        """Ignore a progress update."""
        del update

    def warn(self, message: str) -> None:
        """Log a warning message."""
        logger.warning("%s", message)

    def phase(self, name: str) -> None:
        """Ignore a Runner phase transition."""
        del name

    def local_progress(
        self, iteration: int, total_iterations: int, min_chisqd: float
    ) -> None:
        """Ignore a local-optimiser progress update."""
        del iteration, total_iterations, min_chisqd

    def learning_rate(self, result: LearningRateSweep) -> None:
        """Ignore a completed learning-rate search."""
        del result


def is_out_of_memory_error(exc: BaseException) -> bool:
    """Return whether an exception represents a CUDA or GPU out-of-memory failure.

    Native ``torch.cuda.OutOfMemoryError`` instances are classified directly;
    the message check keeps older ``RuntimeError`` messages from CUDA drivers
    and user code classified as memory guidance rather than unknown errors.
    """
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        "out of memory" in str(exc).lower()
    )

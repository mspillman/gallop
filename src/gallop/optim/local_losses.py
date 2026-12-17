"""Objective composition for the local minimiser.

Combines per-particle chi-squared values with weighted restraint penalties
using either a named scalar loss or a caller-supplied callable.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import torch

from gallop.optim.local_config import LossSpec


def weighted_restraint_penalty(
    chisqd: torch.Tensor,
    restraint_penalty: torch.Tensor | int,
    restraint_weight_type: str,
) -> torch.Tensor | int:
    """Scale restraint weights relative to the detached chi-squared when requested.

    Raises:
        ValueError: If ``restraint_weight_type`` is not one of the canonical
            values ``chisqd``, ``min_chisqd`` or ``constant``.
    """
    if restraint_weight_type == "constant":
        return restraint_penalty
    if restraint_weight_type not in {"chisqd", "min_chisqd"}:
        raise ValueError(
            f"unknown restraint weight type {restraint_weight_type!r}; "
            "choose one of: chisqd, min_chisqd, constant"
        )
    with torch.no_grad():
        if restraint_weight_type == "min_chisqd":
            scale = chisqd.min()
        else:
            scale = chisqd.clone().detach()
    return scale * restraint_penalty


def call_custom_loss(
    loss: Callable[..., torch.Tensor],
    chisqd: torch.Tensor,
    weighted_penalty: torch.Tensor | int,
) -> torch.Tensor:
    """Invoke a custom loss callable with two arguments when it accepts them.

    Args:
        loss: Callable loss accepting ``(chisqd, weighted_penalty)`` or
            ``(chisqd,)``.
        chisqd: Chi-squared tensor for the current structures.
        weighted_penalty: Weighted restraint penalty tensor or zero.

    Returns:
        Scalar loss tensor returned by the callable.
    """
    try:
        signature = inspect.signature(loss)
    except (TypeError, ValueError):
        return loss(chisqd, weighted_penalty)
    parameters = list(signature.parameters.values())
    has_var_positional = any(
        parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters
    )
    positional_count = sum(
        1
        for parameter in parameters
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    )
    if has_var_positional or positional_count >= 2:
        return loss(chisqd, weighted_penalty)
    return loss(chisqd)


def get_loss(
    chisqd: torch.Tensor,
    restraint_penalty: torch.Tensor | int,
    loss: LossSpec | None,
    restraint_weight_type: str,
) -> torch.Tensor:
    """Calculate the scalar objective optimised by the local minimiser.

    Args:
        chisqd: Chi-squared tensor for the current crystal structures.
        restraint_penalty: Restraint penalty tensor (if used) or zero.
        loss: How to combine chi-squared values and weighted restraint penalties
            into a single scalar; ``None`` defaults to the sum loss. A callable
            receives ``(chisqd, weighted_penalty)`` when it accepts two
            arguments, or ``(chisqd,)`` when it accepts one.
        restraint_weight_type: How to weight the restraint penalties.

    Returns:
        Scalar loss combining chi-squared and any restraint penalty.

    Raises:
        ValueError: If the loss or restraint weight name is not recognised.
    """
    # PyTorch expects a single value for the backward pass.
    weighted_penalty = weighted_restraint_penalty(
        chisqd, restraint_penalty, restraint_weight_type
    )
    if isinstance(loss, str):
        loss_key = loss.lower()
        if loss_key == "sse":
            return ((chisqd + weighted_penalty) ** 2).sum()
        if loss_key == "sum":
            return (chisqd + weighted_penalty).sum()
        if loss_key == "xlogx":
            return ((torch.log(chisqd) * chisqd) + weighted_penalty).sum()
        raise ValueError(f"unknown loss {loss!r}; choose one of: sum, sse, xlogx")
    if loss is None:
        return (chisqd + weighted_penalty).sum()
    return call_custom_loss(loss, chisqd, weighted_penalty)

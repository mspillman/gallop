"""Preparation stages for one local-minimisation run.

Builds torsion-shadowing permutations, the frozen chisqd input container,
restraint/profile tensors, preferred-orientation tensors and the optimiser.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch_optimizer as t_optim

import gallop.core.backends.selector as backends
from gallop.core import chisqd_inputs, geometry, restraints
from gallop.optim.local.config import MinimiseConfig

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal


@dataclass(frozen=True, slots=True)
class POTensors:
    """Precomputed March-Dollase preferred-orientation tensors."""

    cos_p: torch.Tensor
    sin_p: torch.Tensor
    factor: torch.Tensor


@dataclass(frozen=True, slots=True)
class GeometryInputs:
    """Per-iteration inputs prepared for the geometry calculation."""

    tensors: chisqd_inputs.ChisqdInputs
    expanded_internal: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class PreparedRun:
    """Forward-run state produced by one-time tensor and optimiser setup."""

    tensors: chisqd_inputs.ChisqdInputs
    torsion_permutations: torch.Tensor | None
    profile_tensors: dict[str, Any] | None
    restraint_inputs: restraints.RestraintInputs | None
    prefer_atom_major: bool
    po_tensors: POTensors | None
    optimizer: Any


def build_torsion_permutations(
    crystal: Crystal,
    internal: Any,
    z_prime: int,
    mapping: bool,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Build the torsion sign permutations used to shadow Z'>1 fragments.

    Raises:
        ValueError: If the torsion count is not divisible by ``z_prime``.
    """
    torsion_count = int(internal.shape[1])
    if z_prime < 1 or torsion_count % z_prime != 0:
        raise ValueError(
            f"torsion shadowing requires the internal torsion count ({torsion_count}) "
            f"to be divisible by Z_prime ({z_prime})"
        )
    permutations = np.ones((internal.shape[0], z_prime))
    if not crystal.centrosymmetric or mapping:
        for block in range(z_prime - 1):
            for offset in range(2**block):
                permutations[offset + (2**block) :: 2 ** (block + 1), -block - 1] *= -1
    return torch.from_numpy(permutations).type(dtype).to(device)


def initial_learning_rate(
    learning_rate: float | np.ndarray | Sequence[float], learning_rate_schedule: str
) -> float:
    """Return the initial learning rate for a scalar or array schedule.

    Raises:
        ValueError: If the ``array`` schedule is given a non-sequence rate or an
            empty sequence.
    """
    if learning_rate_schedule.lower() == "array":
        if isinstance(learning_rate, np.ndarray):
            if learning_rate.ndim != 1:
                raise ValueError(
                    "learning-rate schedule 'array' requires a sequence of rates "
                    f"as a 1-D numpy array, got {learning_rate.ndim}-D array with "
                    f"shape {learning_rate.shape}"
                )
        elif isinstance(learning_rate, (str, bytes, bytearray)) or not isinstance(
            learning_rate, Sequence
        ):
            raise ValueError(
                "learning-rate schedule 'array' requires a sequence of rates "
                f"(list, tuple or 1-D numpy array), got {type(learning_rate).__name__}"
            )
        if len(learning_rate) == 0:
            raise ValueError("Learning-rate array must not be empty")
        return float(learning_rate[0])
    return float(cast(float, learning_rate))


def build_optimizer(
    config: MinimiseConfig,
    tensors: chisqd_inputs.ChisqdInputs,
    po_factor: torch.Tensor | None,
) -> Any:
    """Construct or configure the torch-compatible optimiser for this run.

    Raises:
        ValueError: If coordinates are missing, the optimiser name is unknown or
            a custom optimiser does not expose ``param_groups``.
    """
    if tensors.external is None or tensors.internal is None:
        raise ValueError("optimisation requires external and internal coordinates")
    trainable = [tensors.external, tensors.internal]
    policy = config.optimiser
    requested = policy.optimizer
    optimizer: Any
    if isinstance(requested, str):
        initial_lr = initial_learning_rate(
            policy.learning_rate, policy.learning_rate_schedule
        )
        betas = (float(policy.betas[0]), float(policy.betas[1]))
        name = requested.lower()
        if name == "adam":
            optimizer = torch.optim.Adam(
                trainable,
                lr=initial_lr,
                betas=betas,
                eps=policy.eps,
            )
        elif name == "yogi":
            optimizer = t_optim.Yogi(
                trainable,
                lr=initial_lr,
                betas=betas,
                eps=policy.eps,
            )
        elif name == "diffgrad":
            optimizer = t_optim.DiffGrad(
                trainable,
                lr=initial_lr,
                betas=betas,
                eps=policy.eps,
            )
        else:
            raise ValueError(
                'Only supported optimizers are "Adam", "DiffGrad" or "Yogi".'
            )
    else:
        # Ensure that the optimizer is a torch compatible optimizer that
        # accepts learning rate changes.
        optimizer = requested
        if not hasattr(optimizer, "param_groups"):
            raise ValueError("Optimizer not compatible")
        optimizer.param_groups[0]["params"] = trainable
        for param_group in optimizer.param_groups:
            param_group["lr"] = initial_learning_rate(
                policy.learning_rate, policy.learning_rate_schedule
            )
    if po_factor is not None:
        optimizer.add_param_group({"params": [po_factor]})
    return optimizer


def make_po_tensors(
    crystal: Crystal, config: MinimiseConfig, n_samples: int
) -> POTensors:
    """Build the preferred-orientation tensors for this run."""
    model = config.model
    cos_p, sin_p, factor = chisqd_inputs.get_po_tensors(
        crystal,
        model.po_axis,
        model.n_reflections,
        n_samples,
        model.device,
        model.dtype,
    )
    return POTensors(cos_p=cos_p, sin_p=sin_p, factor=factor)


def prepare_run(
    crystal: Crystal,
    config: MinimiseConfig,
    external: Any,
    internal: Any,
    n_samples: int,
) -> PreparedRun:
    """Prepare torsion permutations, calculation tensors, PO parameters and optimiser.

    Raises:
        RuntimeError: If torsion shadowing is requested without internal
            coordinates.
    """
    model = config.model
    torsion_permutations: torch.Tensor | None = None
    effective_internal = internal
    if model.torsion_shadowing:
        # Only pay attention to the first block of torsions accounting for Z'>1.
        # This assumes that all of the fragments have similar torsion angles.
        # This can significantly speed up solving Z'>1 structures where this
        # assumption is valid.
        # To use this, the ZMs supplied must be in blocks that correspond to the
        # unique fragments in Z', for example, a structure with two flexible
        # fragments and two ions would need to be entered into the structure as
        # ion1 fragment1 ion2 fragment2
        # This is different to the way DASH converts ZMs by default, where ions
        # tend to come as zm1 and zm2, then the flex fragments as zm3 and zm4.
        if internal is None:
            raise RuntimeError(
                "You must supply the internal coordinates if using torsion shadowing"
            )
        torsion_permutations = build_torsion_permutations(
            crystal,
            internal,
            model.Z_prime,
            model.mapping,
            model.dtype,
            model.device,
        )
        effective_internal = internal[:, : int(internal.shape[1] / model.Z_prime)]

    restraint_inputs = (
        chisqd_inputs.get_restraint_tensors(crystal, model.dtype, model.device)
        if model.use_restraints
        else None
    )
    profile_tensors = (
        chisqd_inputs.get_profile_tensors(
            crystal,
            model.step,
            model.dtype,
            model.device,
            n_reflections=model.n_reflections,
        )
        if model.profile
        else None
    )
    tensors = chisqd_inputs.build_chisqd_inputs(
        crystal,
        external=external,
        internal=effective_internal,
        n_samples=n_samples,
        device=model.device,
        dtype=model.dtype,
        n_reflections=model.n_reflections,
        verbose=config.output.verbose,
        include_dw_factors=model.include_dw_factors,
        dw_annealing_boost=model.dw_annealing_boost,
    )
    po_tensors = (
        make_po_tensors(crystal, config, tensors.n_samples)
        if model.include_PO
        else None
    )
    optimizer = build_optimizer(
        config, tensors, po_tensors.factor if po_tensors is not None else None
    )
    return PreparedRun(
        tensors=tensors,
        torsion_permutations=torsion_permutations,
        profile_tensors=profile_tensors,
        restraint_inputs=restraint_inputs,
        prefer_atom_major=prefer_atom_major_layout(tensors, config, profile_tensors),
        po_tensors=po_tensors,
        optimizer=optimizer,
    )


def iteration_geometry_inputs(
    tensors: chisqd_inputs.ChisqdInputs,
    torsion_permutations: torch.Tensor | None,
    z_prime: int,
) -> GeometryInputs:
    """Expand shadowed torsions into per-sample inputs for one iteration.

    Raises:
        ValueError: If torsion shadowing is requested without internal
            coordinates.
    """
    if torsion_permutations is None:
        return GeometryInputs(tensors=tensors, expanded_internal=None)
    if tensors.internal is None:
        raise ValueError("torsion shadowing requires internal coordinates")
    internal = tensors.internal
    # Output axis order (sample, copy, torsion) puts each Z' copy in one
    # contiguous block: [t0, t1, p*t0, p*t1] for two torsions and two copies.
    expanded_internal = torch.einsum(
        "ij,ik->ikj", internal, torsion_permutations
    ).reshape(internal.shape[0], internal.shape[1] * z_prime)
    return GeometryInputs(
        tensors=replace(tensors, internal=expanded_internal),
        expanded_internal=expanded_internal,
    )


def prefer_atom_major_layout(
    tensors: chisqd_inputs.ChisqdInputs,
    config: MinimiseConfig,
    profile_tensors: dict[str, Any] | None,
) -> bool:
    """Return whether this forward pass can request the fused atom-major layout."""
    model = config.model
    if profile_tensors is not None or model.include_PO or model.torsion_shadowing:
        return False
    if tensors.external is None or tensors.internal is None:
        return False
    unavailable_reason = backends.chain_unavailable_reason(tensors)
    resolved = backends.resolve_chain_capability(
        config.backend.geometry_backend,
        unavailable_reason,
        fused_disabled=geometry.fused_disabled(),
    )
    return resolved is backends.Backend.FUSED

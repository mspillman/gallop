"""Build complete chisqd inputs and preferred-orientation tensors."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable, TypeVar

import numpy as np
import torch
from torch import Tensor

from gallop.core import scattering
from gallop.core.backends.cache import backend_cache
from gallop.core.chisqd_inputs.models import (
    ChisqdInputs,
    ReflectionTensors,
    ZmTensors,
)
from gallop.core.chisqd_inputs.normalise import normalise_chisqd_inputs
from gallop.core.chisqd_inputs.reflections import get_data_related_tensors
from gallop.core.chisqd_inputs.zm import get_dw_factors, get_zm_related_tensors
from gallop.core.device import resolve_device

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal

_T = TypeVar("_T")


def _convert_coordinate_input(
    value: Any,
    field: str,
    dtype: torch.dtype,
    device: torch.device,
    requires_grad: bool,
) -> Tensor:
    """Convert a NumPy/Torch coordinate array into a normalised tensor."""
    if isinstance(value, Tensor):
        tensor = value.detach().to(device=device, dtype=dtype).contiguous().clone()
    elif isinstance(value, np.ndarray):
        tensor = (
            torch.from_numpy(value).to(device=device, dtype=dtype).contiguous().clone()
        )
    else:
        raise ValueError(
            f"{field}: expected a numpy.ndarray or torch.Tensor, got {type(value).__name__}"
        )
    if requires_grad:
        tensor.requires_grad_(True)
    else:
        tensor.requires_grad_(False)
    return tensor


_STATIC_CRYSTAL_ATTRIBUTES = (
    "hkl",
    "intensities",
    "inverse_covariance_matrix",
    "affine_matrices",
    "lattice",
    "cif_frac_coords",
    "cif_frac_coords_no_H",
    "cif_species",
    "cif_species_no_H",
    "cif_dw_factors",
    "cif_occus",
    "cif_occus_no_H",
    "space_group",
)
_ZMAT_ARRAY_ATTRIBUTES = (
    "initial_D2",
    "initial_D2_no_H",
    "initial_cartesian",
    "initial_cartesian_no_H",
    "bond_connection",
    "angle_connection",
    "torsion_connection",
    "bond_connection_no_H",
    "angle_connection_no_H",
    "torsion_connection_no_H",
    "torsion_refinable_indices",
    "torsion_refinable_indices_no_H",
)


def _static_input_key(
    crystal: Crystal,
) -> tuple[Any, ...]:
    """Return a stable cache key for immutable per-run crystal inputs.

    Arrays are treated as immutable snapshots: replace them rather than
    editing in place, because the key is based on object identity while the
    cache retains those objects.
    """
    zmat_ids = tuple(
        (
            id(zmat),
            *(id(getattr(zmat, name, None)) for name in _ZMAT_ARRAY_ATTRIBUTES),
        )
        for zmat in crystal.zmatrices
    )
    return (
        zmat_ids,
        bool(getattr(crystal, "ignore_H_atoms", True)),
        bool(getattr(crystal, "absorb_H_Z_increase", False)),
        bool(getattr(crystal, "absorb_H_occu_increase", False)),
        str(getattr(crystal, "radiation", "")),
        *(id(getattr(crystal, name, None)) for name in _STATIC_CRYSTAL_ATTRIBUTES),
    )


def _static_input_keepalive(crystal: Crystal) -> tuple[Any, ...]:
    """Return references to every array whose identity participates in cache keys."""
    objects: list[Any] = [crystal, *crystal.zmatrices]
    for zmat in crystal.zmatrices:
        objects.extend(getattr(zmat, name, None) for name in _ZMAT_ARRAY_ATTRIBUTES)
    objects.extend(getattr(crystal, name, None) for name in _STATIC_CRYSTAL_ATTRIBUTES)
    return tuple(objects)


def _cached_static_value(
    key: tuple[Any, ...],
    crystal: Crystal,
    keepalive: tuple[Any, ...],
    compute: Callable[[], _T],
) -> _T:
    """Return one cached static tensor value, retaining all identity-keyed inputs."""
    cache = backend_cache("chisqd_static")
    hit: tuple[_T, Crystal, tuple[Any, ...]] | None = cache.get(key)
    if hit is not None:
        return hit[0]
    value = compute()
    cache[key] = (value, crystal, keepalive)
    return value


def _cached_zm_tensors(
    crystal: Crystal,
    n_samples: int,
    dtype: torch.dtype,
    device: torch.device,
) -> ZmTensors:
    """Return cached fragment topology/reference tensors for a run."""
    key = (
        "zm",
        _static_input_key(crystal),
        n_samples,
        str(dtype),
        str(device),
    )
    return _cached_static_value(
        key,
        crystal,
        _static_input_keepalive(crystal),
        lambda: get_zm_related_tensors(crystal, n_samples, dtype, device),
    )


def _cached_reflection_tensors(
    crystal: Crystal,
    n_reflections: int | None,
    dtype: torch.dtype,
    device: torch.device,
) -> ReflectionTensors:
    """Return cached reflection/symmetry tensors for a run."""
    key = (
        "reflection",
        _static_input_key(crystal),
        n_reflections,
        str(dtype),
        str(device),
    )
    return _cached_static_value(
        key,
        crystal,
        _static_input_keepalive(crystal),
        lambda: get_data_related_tensors(
            crystal,
            n_reflections,
            dtype,
            device,
            verbose=False,
        ),
    )


def _cached_reflection_s2_tensor(
    crystal: Crystal,
    n_reflections: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Return a cached reflection ``s²`` tensor matching the selected slice."""
    key = (
        "reflection_s2",
        _static_input_key(crystal),
        n_reflections,
        str(dtype),
        str(device),
    )

    def compute_s2() -> Tensor:
        """Build the uncached reflection s² tensor from crystal scattering data."""
        s2_np = scattering.reflection_s2(
            np.asarray(crystal.hkl)[:n_reflections], crystal.lattice
        )
        return (
            torch.from_numpy(np.ascontiguousarray(s2_np))
            .type(dtype)
            .to(device)
            .contiguous()
        )

    return _cached_static_value(
        key, crystal, _static_input_keepalive(crystal), compute_s2
    )


def _normalise_dw_annealing_boost(value: float) -> float:
    """Validate and convert a global additive Debye-Waller boost to float."""
    if isinstance(value, bool):
        raise ValueError("dw_annealing_boost must be a finite non-negative number")
    try:
        boost = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "dw_annealing_boost must be a finite non-negative number"
        ) from exc
    if (
        not math.isfinite(boost)
        or boost < 0.0
        or boost > scattering.DW_ANNEALING_MAX_BOOST
    ):
        raise ValueError(
            "dw_annealing_boost must be finite and between 0 and "
            f"{scattering.DW_ANNEALING_MAX_BOOST:g} Å²"
        )
    return boost


def _cached_prefix_tensor(
    crystal: Crystal,
    dw_factors: dict[str, float],
    *,
    include_dw_factors: bool,
    from_cif: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Return a cached full-cell scattering prefix tensor for a run."""
    key = (
        "prefix",
        _static_input_key(crystal),
        tuple(sorted(dw_factors.items())),
        include_dw_factors,
        from_cif,
        str(dtype),
        str(device),
    )

    def compute_prefix() -> Tensor:
        """Build the uncached full-cell scattering prefix tensor."""
        full_prefix: np.ndarray | None
        if from_cif:
            asymm_prefix = scattering.generate_intensity_calculation_prefix(
                crystal,
                debye_waller_factors=dw_factors,
                just_asymmetric=True,
                from_cif=True,
            )
            if asymm_prefix is None:
                raise ValueError("intensity calculation prefix could not be generated")
            n_ops = int(np.asarray(crystal.affine_matrices).shape[0])
            full_prefix = np.tile(asymm_prefix, (1, n_ops))
        else:
            full_prefix = scattering.generate_intensity_calculation_prefix(
                crystal,
                debye_waller_factors=dw_factors,
                just_asymmetric=False,
                from_cif=False,
            )
            if full_prefix is None:
                raise ValueError("intensity calculation prefix could not be generated")
        return (
            torch.from_numpy(np.ascontiguousarray(full_prefix))
            .type(dtype)
            .to(device)
            .contiguous()
        )

    return _cached_static_value(
        key, crystal, _static_input_keepalive(crystal), compute_prefix
    )


def build_chisqd_inputs(
    crystal: Crystal,
    external: Any = None,
    internal: Any = None,
    n_samples: int = 10000,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    n_reflections: int | None = None,
    verbose: bool = False,
    include_dw_factors: bool = True,
    dw_annealing_boost: float = 0.0,
    requires_grad: bool = True,
    from_cif: bool = False,
) -> ChisqdInputs:
    """Build a normalised :class:`ChisqdInputs` container for a crystal.

    Args:
        crystal: Class containing the PXRD data and Z-matrices.
        external: External DoF array/tensor, or ``None`` to sample randomly.
        internal: Internal DoF array/tensor, or ``None`` to sample randomly.
        n_samples: Sample count used when random coordinates are generated.
        device: Device specification resolved through
            :func:`gallop.core.device.resolve_device`; ``None`` selects CUDA
            when available and CPU otherwise.
        dtype: Working floating-point dtype; defaults to ``torch.float32``.
        n_reflections: Number of reflections to include; ``None`` uses all.
        verbose: Whether to log reflection-slice information.
        include_dw_factors: Whether to include Debye-Waller factors in the
            atomic scattering prefix.
        dw_annealing_boost: Optional non-negative global additive Debye-Waller
            boost in Å² applied as ``exp(-boost * s²)`` to the scattering
            prefix; ignored when ``include_dw_factors`` is false.
        requires_grad: Whether coordinate tensors require gradients.
        from_cif: If ``True``, use asymmetric fractional coordinates read from
            a CIF instead of Z-matrix degrees of freedom.

    Returns:
        A validated :class:`ChisqdInputs` ready for geometry/intensity
        calculations.

    Raises:
        ValueError: If no Z-matrices are present on the Z-matrix path, or if
            coordinate inputs have invalid types or mismatched sample counts.
    """
    if len(crystal.zmatrices) == 0 and not from_cif:
        raise ValueError("No Z-matrices have been added!")
    resolved_device = resolve_device(device)
    resolved_dtype = torch.float32 if dtype is None else dtype
    resolved_dw_boost = _normalise_dw_annealing_boost(dw_annealing_boost)

    external_tensor: Tensor | None = None
    internal_tensor: Tensor | None = None
    zm_tensors: ZmTensors | None = None

    if not from_cif:
        if crystal.total_external_degrees_of_freedom is None:
            crystal.get_total_degrees_of_freedom()
        n_position = crystal.total_position_degrees_of_freedom
        n_rotation = crystal.total_rotation_degrees_of_freedom
        n_internal = crystal.total_internal_degrees_of_freedom
        if n_position is None or n_rotation is None or n_internal is None:
            raise ValueError("could not determine crystal degrees of freedom")
        if external is None:
            pos = torch.rand((n_samples, n_position))
            rot = torch.rand((n_samples, n_rotation))
            rot -= 0.5
            rot *= 2
            external_tensor = (
                torch.cat([pos, rot], dim=1)
                .type(resolved_dtype)
                .to(resolved_device)
                .contiguous()
            )
            if requires_grad:
                external_tensor.requires_grad_(True)
        else:
            external_tensor = _convert_coordinate_input(
                external,
                "external",
                resolved_dtype,
                resolved_device,
                requires_grad,
            )
            n_samples = int(external_tensor.shape[0])

        if internal is None:
            tor = torch.rand((n_samples, n_internal))
            tor -= 0.5
            tor *= 2 * np.pi
            internal_tensor = tor.type(resolved_dtype).to(resolved_device).contiguous()
            if requires_grad:
                internal_tensor.requires_grad_(True)
        else:
            internal_tensor = _convert_coordinate_input(
                internal,
                "internal",
                resolved_dtype,
                resolved_device,
                requires_grad,
            )
            if int(internal_tensor.shape[0]) != n_samples:
                raise ValueError(
                    "internal: sample count must match external "
                    f"({internal_tensor.shape[0]} != {n_samples})"
                )

        zm_tensors = _cached_zm_tensors(
            crystal, n_samples, resolved_dtype, resolved_device
        )

    if include_dw_factors:
        if from_cif:
            dw_factors = crystal.cif_dw_factors or {}
        else:
            dw_factors = get_dw_factors(crystal)
    else:
        dw_factors = {}

    if verbose:
        reflection_tensors = get_data_related_tensors(
            crystal,
            n_reflections,
            resolved_dtype,
            resolved_device,
            verbose=True,
        )
    else:
        reflection_tensors = _cached_reflection_tensors(
            crystal,
            n_reflections,
            resolved_dtype,
            resolved_device,
        )
    n_reflections_resolved = int(reflection_tensors.hkl.shape[1])

    asymmetric_frac_coords: Tensor | None = None
    if from_cif:
        if crystal.ignore_H_atoms:
            frac_cif = crystal.cif_frac_coords_no_H
        else:
            frac_cif = crystal.cif_frac_coords
        if not isinstance(frac_cif, np.ndarray):
            raise ValueError("CIF path requires fractional atomic coordinates")
        n_atoms_asymmetric = int(frac_cif.shape[0])
        asymmetric_np = frac_cif.reshape(1, n_atoms_asymmetric, 3)
        asymmetric_frac_coords = (
            torch.from_numpy(np.ascontiguousarray(asymmetric_np))
            .type(resolved_dtype)
            .to(resolved_device)
            .contiguous()
        )

    full_prefix_tensor = _cached_prefix_tensor(
        crystal,
        dw_factors,
        include_dw_factors=include_dw_factors,
        from_cif=from_cif,
        dtype=resolved_dtype,
        device=resolved_device,
    )
    prefix_full = full_prefix_tensor[:n_reflections_resolved].contiguous()
    if resolved_dw_boost > 0.0 and include_dw_factors:
        s2_tensor = _cached_reflection_s2_tensor(
            crystal,
            n_reflections_resolved,
            resolved_dtype,
            resolved_device,
        )
        boost_factor = torch.exp(-resolved_dw_boost * s2_tensor).reshape(-1, 1)
        prefix_full = (prefix_full * boost_factor).contiguous()

    empty_tuple: tuple[Tensor, ...] = ()
    empty_dof: tuple[int, ...] = ()
    if zm_tensors is None:
        position = rotation = torsion = empty_tuple
        initial_D2 = bond_connection = angle_connection = empty_tuple
        torsion_connection = torsion_refinable_indices = empty_tuple
        init_cart_coords: tuple[Tensor | None, ...] = ()
        zmatrices_degrees_of_freedom = empty_dof
    else:
        position = zm_tensors.position
        rotation = zm_tensors.rotation
        torsion = zm_tensors.torsion
        initial_D2 = zm_tensors.initial_D2
        zmatrices_degrees_of_freedom = zm_tensors.zmatrices_degrees_of_freedom
        bond_connection = zm_tensors.bond_connection
        angle_connection = zm_tensors.angle_connection
        torsion_connection = zm_tensors.torsion_connection
        torsion_refinable_indices = zm_tensors.torsion_refinable_indices
        init_cart_coords = zm_tensors.init_cart_coords

    space_group = getattr(crystal, "space_group", None)
    intensity_centrosymmetric = False
    if space_group is not None:
        intensity_centrosymmetric = bool(
            getattr(space_group, "has_origin_centered_inversion", False)
        )
    inputs = ChisqdInputs(
        external=external_tensor,
        internal=internal_tensor,
        hkl=reflection_tensors.hkl,
        prefix_full=prefix_full,
        affine=reflection_tensors.affine,
        lattice_inv=reflection_tensors.lattice_inv,
        observed=reflection_tensors.observed,
        inv_cov=reflection_tensors.inv_cov,
        chisqd_scale_sum_1_1=reflection_tensors.chisqd_scale_sum_1_1,
        centrosymmetric=intensity_centrosymmetric,
        position=position,
        rotation=rotation,
        torsion=torsion,
        initial_D2=initial_D2,
        zmatrices_degrees_of_freedom=zmatrices_degrees_of_freedom,
        bond_connection=bond_connection,
        angle_connection=angle_connection,
        torsion_connection=torsion_connection,
        torsion_refinable_indices=torsion_refinable_indices,
        init_cart_coords=init_cart_coords,
        asymmetric_frac_coords=asymmetric_frac_coords,
    )
    return normalise_chisqd_inputs(inputs, dtype=resolved_dtype, device=resolved_device)


def get_po_tensors(
    crystal: Crystal,
    po_axis: tuple[int, int, int],
    n_reflections: int | None,
    n_samples: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pre-calculate tensors for the preferred-orientation correction.

    Adapted from GSAS-II ``GSASIIstrMath.py > GetPrefOri``.

    Args:
        crystal: GALLOP crystal object.
        po_axis: Miller indices for the orientation axis.
        n_reflections: Reflection count; ``None`` uses all and oversized values
            are clamped.
        n_samples: Number of independent samples.
        device: Target device specification.
        dtype: Floating-point dtype for returned tensors.

    Returns:
        Tuple of ``(cosP, sinP, factor)`` where ``cosP`` and ``sinP`` have one
        entry per reflection and ``factor`` has shape ``(n_samples, 1)`` with
        ``requires_grad=True``.
    """
    device = resolve_device(device)
    if crystal.hkl is None or crystal.lattice is None:
        raise ValueError("crystal must contain hkl and lattice data")
    total_reflections = len(crystal.hkl)
    if n_reflections is not None:
        if n_reflections <= 0:
            raise ValueError("Cannot optimise with <= 0 reflections")
        if n_reflections > total_reflections:
            n_reflections = total_reflections
    else:
        n_reflections = total_reflections
    axis_array = np.asarray(po_axis, dtype=np.float64)
    if axis_array.shape != (3,):
        raise ValueError("PO axis must contain three Miller indices")
    hkl = crystal.hkl[:n_reflections]
    metric = crystal.lattice.reciprocal_lattice.metric_tensor
    reciprocal_norms = np.sqrt(
        np.einsum("kj,kj->k", hkl, np.einsum("ij,kj->ki", metric, hkl))
    )
    if np.any(reciprocal_norms <= 0.0):
        raise ValueError("reflection reciprocal vectors must have positive length")
    u = hkl / reciprocal_norms.reshape(-1, 1)
    axis_vector = metric @ axis_array
    axis_norm = float(np.sqrt(axis_array @ axis_vector))
    if not np.isfinite(axis_norm) or axis_norm <= 0.0:
        raise ValueError("PO axis must have positive reciprocal length")
    cosP = np.einsum("ij,j->i", u, axis_vector) / axis_norm
    cosP = np.clip(cosP, -1.0, 1.0)
    one_minus_cosPsqd = 1.0 - cosP**2
    one_minus_cosPsqd = np.maximum(one_minus_cosPsqd, 0.0)
    sinP = np.sqrt(one_minus_cosPsqd)
    cosP_t = torch.from_numpy(cosP).type(dtype).to(device)
    sinP_t = torch.from_numpy(sinP).type(dtype).to(device)
    factor = torch.from_numpy(np.ones(n_samples).reshape(-1, 1)).type(dtype).to(device)
    factor.requires_grad_(True)
    return cosP_t, sinP_t, factor

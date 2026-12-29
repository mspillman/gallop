"""Normalisation and field-level validation of chisqd inputs."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch import Tensor

from gallop.core.chisqd_inputs.models import ChisqdInputs
from gallop.core.device import resolve_device


def _require(condition: bool, field: str, message: str) -> None:
    """Raise a field-level ValueError when an input container invariant fails."""
    if not condition:
        raise ValueError(f"{field}: {message}")


def _normalise_float_tensor(
    tensor: Any, field: str, dtype: torch.dtype, device: torch.device
) -> Tensor:
    """Validate and coerce a floating-point tensor to contiguous dtype/device."""
    _require(isinstance(tensor, Tensor), field, "expected a torch.Tensor")
    assert isinstance(tensor, Tensor)
    _require(tensor.is_floating_point(), field, "expected a floating-point tensor")
    _require(bool(torch.isfinite(tensor).all()), field, "values must be finite")
    needs_grad = bool(tensor.requires_grad)
    out = tensor.detach().to(device=device, dtype=dtype).contiguous()
    if needs_grad:
        out.requires_grad_(True)
    return out


def _normalise_index_tensor(tensor: Any, field: str, device: torch.device) -> Tensor:
    """Validate and coerce an integer index tensor to contiguous long/device."""
    _require(isinstance(tensor, Tensor), field, "expected a torch.Tensor")
    assert isinstance(tensor, Tensor)
    _require(
        tensor.dtype in {torch.int8, torch.int16, torch.int32, torch.int64},
        field,
        "expected an integer index tensor",
    )
    return tensor.to(device=device, dtype=torch.long).contiguous()


def normalise_chisqd_inputs(
    inputs: ChisqdInputs,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> ChisqdInputs:
    """Validate and normalise a chisqd input container.

    Args:
        inputs: Input container constructed by :func:`build_chisqd_inputs` or assembled
            by a caller.
        dtype: Optional working floating-point dtype. When omitted the dtype
            of the input container's reference tensors is retained.
        device: Optional concrete target device. ``None`` retains the current
            tensor device; strings are resolved through
            :func:`gallop.core.device.resolve_device`.

    Returns:
        A new :class:`ChisqdInputs` with contiguous tensors on one device and
        floating-point dtype, consistent shapes, and field-level validation.

    Raises:
        ValueError: If any field has an unsupported type, shape, dtype class or
            incompatible batch/reflection dimension.
    """
    _require(
        isinstance(inputs.centrosymmetric, bool),
        "centrosymmetric",
        "must be a boolean",
    )
    _require(isinstance(inputs.hkl, Tensor), "hkl", "expected a torch.Tensor")
    reference = inputs.hkl
    target_device = (
        resolve_device(device)
        if device is not None
        else resolve_device(reference.device)
    )
    target_dtype = dtype if dtype is not None else reference.dtype
    _require(
        target_dtype.is_floating_point,
        "dtype",
        "working dtype must be floating point",
    )

    external = (
        None
        if inputs.external is None
        else _normalise_float_tensor(
            inputs.external, "external", target_dtype, target_device
        )
    )
    internal = (
        None
        if inputs.internal is None
        else _normalise_float_tensor(
            inputs.internal, "internal", target_dtype, target_device
        )
    )
    _require(
        (external is None) == (internal is None),
        "external/internal",
        "must either both be present or both be absent",
    )
    if external is not None and internal is not None:
        _require(external.ndim == 2, "external", "must be two-dimensional")
        _require(internal.ndim == 2, "internal", "must be two-dimensional")
        _require(
            external.shape[0] == internal.shape[0],
            "internal",
            "sample count must match external",
        )

    hkl = _normalise_float_tensor(inputs.hkl, "hkl", target_dtype, target_device)
    _require(
        hkl.ndim == 2 and hkl.shape[0] == 3, "hkl", "must have shape (3, n_reflections)"
    )
    n_reflections = int(hkl.shape[1])

    prefix_full = _normalise_float_tensor(
        inputs.prefix_full, "prefix_full", target_dtype, target_device
    )
    _require(prefix_full.ndim == 2, "prefix_full", "must be two-dimensional")
    _require(
        prefix_full.shape[0] == n_reflections,
        "prefix_full",
        "reflection count must match hkl",
    )
    affine = _normalise_float_tensor(
        inputs.affine, "affine", target_dtype, target_device
    )
    _require(affine.ndim == 3, "affine", "must have shape (n_ops, 4, 4)")
    _require(affine.shape[1:] == (4, 4), "affine", "last two dimensions must be (4, 4)")

    lattice_inv = _normalise_float_tensor(
        inputs.lattice_inv, "lattice_inv", target_dtype, target_device
    )
    _require(lattice_inv.shape == (3, 3), "lattice_inv", "must have shape (3, 3)")

    observed = _normalise_float_tensor(
        inputs.observed, "observed", target_dtype, target_device
    )
    _require(observed.shape == (n_reflections,), "observed", "shape must match hkl")
    inv_cov = _normalise_float_tensor(
        inputs.inv_cov, "inv_cov", target_dtype, target_device
    )
    _require(
        inv_cov.shape == (n_reflections, n_reflections),
        "inv_cov",
        "shape must be (n_reflections, n_reflections)",
    )
    scale_sum = _normalise_float_tensor(
        inputs.chisqd_scale_sum_1_1,
        "chisqd_scale_sum_1_1",
        target_dtype,
        target_device,
    )
    _require(
        scale_sum.shape == (n_reflections,),
        "chisqd_scale_sum_1_1",
        "shape must match hkl",
    )

    asymmetric_frac_coords = (
        None
        if inputs.asymmetric_frac_coords is None
        else _normalise_float_tensor(
            inputs.asymmetric_frac_coords,
            "asymmetric_frac_coords",
            target_dtype,
            target_device,
        )
    )
    if asymmetric_frac_coords is not None:
        _require(
            asymmetric_frac_coords.ndim == 3 and asymmetric_frac_coords.shape[2] == 3,
            "asymmetric_frac_coords",
            "must have shape (n_samples, n_atoms, 3)",
        )
    else:
        _require(
            external is not None and internal is not None,
            "external/internal",
            "required for the Z-matrix path",
        )

    def _index_tuple(name: str, values: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        """Normalise a tuple of fragment index tensors."""
        return tuple(
            _normalise_index_tensor(item, f"{name}[{i}]", target_device)
            for i, item in enumerate(values)
        )

    def _tensor_tuple(
        name: str, values: tuple[Tensor, ...], *, floating: bool = True
    ) -> tuple[Tensor, ...]:
        """Normalise a tuple of fragment float/index tensors."""
        if floating:
            return tuple(
                _normalise_float_tensor(
                    item, f"{name}[{i}]", target_dtype, target_device
                )
                for i, item in enumerate(values)
            )
        return _index_tuple(name, values)

    position = _index_tuple("position", inputs.position)
    rotation = _index_tuple("rotation", inputs.rotation)
    torsion = _index_tuple("torsion", inputs.torsion)
    initial_D2 = _tensor_tuple("initial_D2", inputs.initial_D2)
    bond_connection = _tensor_tuple(
        "bond_connection", inputs.bond_connection, floating=False
    )
    angle_connection = _tensor_tuple(
        "angle_connection", inputs.angle_connection, floating=False
    )
    torsion_connection = _tensor_tuple(
        "torsion_connection", inputs.torsion_connection, floating=False
    )
    torsion_refinable_indices = _tensor_tuple(
        "torsion_refinable_indices", inputs.torsion_refinable_indices, floating=False
    )
    init_cart_coords: list[Tensor | None] = []
    for i, item in enumerate(inputs.init_cart_coords):
        if item is None:
            init_cart_coords.append(None)
        else:
            init_cart_coords.append(
                _normalise_float_tensor(
                    item, f"init_cart_coords[{i}]", target_dtype, target_device
                )
            )

    dof = tuple(int(value) for value in inputs.zmatrices_degrees_of_freedom)
    n_fragments = len(dof)
    for name, values in (
        ("position", position),
        ("rotation", rotation),
        ("torsion", torsion),
        ("initial_D2", initial_D2),
        ("bond_connection", bond_connection),
        ("angle_connection", angle_connection),
        ("torsion_connection", torsion_connection),
        ("torsion_refinable_indices", torsion_refinable_indices),
        ("init_cart_coords", tuple(init_cart_coords)),
    ):
        _require(
            len(values) == n_fragments,
            name,
            "fragment count must match zmatrices_degrees_of_freedom",
        )
    return replace(
        inputs,
        external=external,
        internal=internal,
        hkl=hkl,
        prefix_full=prefix_full,
        affine=affine,
        lattice_inv=lattice_inv,
        observed=observed,
        inv_cov=inv_cov,
        chisqd_scale_sum_1_1=scale_sum,
        position=position,
        rotation=rotation,
        torsion=torsion,
        initial_D2=initial_D2,
        zmatrices_degrees_of_freedom=dof,
        bond_connection=bond_connection,
        angle_connection=angle_connection,
        torsion_connection=torsion_connection,
        torsion_refinable_indices=torsion_refinable_indices,
        init_cart_coords=tuple(init_cart_coords),
        asymmetric_frac_coords=asymmetric_frac_coords,
    )

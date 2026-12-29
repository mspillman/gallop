"""Build and normalise the tensor input container used by GALLOP's chisqd pipeline.

The public :class:`ChisqdInputs` record is the single typed hand-off between
the crystal/data description and the geometry, intensity and chi-squared
computations.  :func:`build_chisqd_inputs` constructs the input container from a
:class:`~gallop.core.crystal.Crystal` and :func:`normalise_chisqd_inputs`
validates and normalises an existing input container once per run.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

import numpy as np
import torch
from torch import Tensor

from gallop.core import restraints, scattering
from gallop.core.device import resolve_device

logger = logging.getLogger(__name__)


class Layout(StrEnum):
    """Declared memory layout for atomic coordinate tensors."""

    SAMPLE_MAJOR = "sample_major"
    ATOM_MAJOR = "atom_major"


@dataclass(frozen=True, slots=True)
class ZmTensors:
    """Index blocks and reference tensors describing the Z-matrix fragments."""

    position: tuple[Tensor, ...]
    rotation: tuple[Tensor, ...]
    torsion: tuple[Tensor, ...]
    initial_D2: tuple[Tensor, ...]
    zmatrices_degrees_of_freedom: tuple[int, ...]
    bond_connection: tuple[Tensor, ...]
    angle_connection: tuple[Tensor, ...]
    torsion_connection: tuple[Tensor, ...]
    torsion_refinable_indices: tuple[Tensor, ...]
    init_cart_coords: tuple[Tensor | None, ...]


@dataclass(frozen=True, slots=True)
class ReflectionTensors:
    """Reflection, symmetry and chi-squared tensors derived from PXRD data."""

    hkl: Tensor
    affine: Tensor
    lattice_inv: Tensor
    observed: Tensor
    inv_cov: Tensor
    chisqd_scale_sum_1_1: Tensor


@dataclass(frozen=True, slots=True)
class ChisqdInputs:
    """Frozen typed inputs for the geometry, intensity and chi-squared pipeline.

    Args:
        external: External degrees of freedom, shape ``(n_samples, n_ext)``.
            ``None`` for the direct-from-CIF path.
        internal: Internal torsion degrees of freedom, shape
            ``(n_samples, n_int)``. ``None`` for the direct-from-CIF path.
        hkl: Reflection indices as a contiguous tensor of shape
            ``(3, n_reflections)`` on the working device/dtype.
        prefix_full: Full-cell atomic scattering prefix of shape
            ``(n_reflections, n_cell_atoms)``.
        affine: Space-group affine matrices of shape ``(n_ops, 4, 4)``.
        lattice_inv: Inverse lattice matrix of shape ``(3, 3)``.
        observed: Observed intensities of shape ``(n_reflections,)``.
        inv_cov: Inverse covariance matrix of shape
            ``(n_reflections, n_reflections)``.
        chisqd_scale_sum_1_1: Cached ``inv_cov @ observed`` vector of shape
            ``(n_reflections,)``.
        centrosymmetric: Whether the resolved space group has an
            origin-centered inversion (inversion translation integral modulo
            the unit cell), so the full-cell sine structure-factor sum vanishes
            identically.  Crystallographic centrosymmetry alone is not enough:
            origin-choice settings with a fractional inversion translation must
            pass ``False`` so both cosine and sine terms are evaluated.
        position: Per-fragment position index tensors into ``external``.
        rotation: Per-fragment quaternion index tensors into ``external``.
        torsion: Per-fragment torsion index tensors into ``internal``.
        initial_D2: Per-fragment NeRF reference matrices.
        zmatrices_degrees_of_freedom: Degree-of-freedom count per fragment.
        bond_connection: Per-fragment NeRF bond index tensors.
        angle_connection: Per-fragment NeRF angle index tensors.
        torsion_connection: Per-fragment NeRF torsion index tensors.
        torsion_refinable_indices: Per-fragment refinable torsion indices.
        init_cart_coords: Per-fragment initial Cartesian coordinates for rigid
            fragments, or ``None`` for non-rigid fragments.
        asymmetric_frac_coords: Direct asymmetric-unit fractional coordinates
            for the CIF path, or ``None`` for the Z-matrix path.
        layout: Declared coordinate layout for downstream consumers.
    """

    external: Tensor | None
    internal: Tensor | None
    hkl: Tensor
    prefix_full: Tensor
    affine: Tensor
    lattice_inv: Tensor
    observed: Tensor
    inv_cov: Tensor
    chisqd_scale_sum_1_1: Tensor
    centrosymmetric: bool
    position: tuple[Tensor, ...]
    rotation: tuple[Tensor, ...]
    torsion: tuple[Tensor, ...]
    initial_D2: tuple[Tensor, ...]
    zmatrices_degrees_of_freedom: tuple[int, ...]
    bond_connection: tuple[Tensor, ...]
    angle_connection: tuple[Tensor, ...]
    torsion_connection: tuple[Tensor, ...]
    torsion_refinable_indices: tuple[Tensor, ...]
    init_cart_coords: tuple[Tensor | None, ...]
    asymmetric_frac_coords: Tensor | None = None
    layout: Layout = Layout.SAMPLE_MAJOR

    @property
    def from_cif(self) -> bool:
        """Return whether this input container represents the direct-from-CIF path."""
        return self.asymmetric_frac_coords is not None

    @property
    def n_reflections(self) -> int:
        """Return the number of reflections represented by the input container."""
        return int(self.hkl.shape[1])

    @property
    def n_samples(self) -> int:
        """Return the batch size represented by the input container."""
        if self.external is not None:
            return int(self.external.shape[0])
        if self.asymmetric_frac_coords is not None:
            return int(self.asymmetric_frac_coords.shape[0])
        raise ValueError(
            "chisqd inputs must carry external or asymmetric fractional coordinates"
        )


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


def _block_max(blocks: list[np.ndarray]) -> int:
    """Return the largest index across non-empty index blocks, or -1 if none."""
    non_empty = [block for block in blocks if block.size > 0]
    if not non_empty:
        return -1
    return int(np.hstack(non_empty).max())


def get_zm_related_tensors(
    Crystal: Any, n_samples: int, dtype: torch.dtype, device: torch.device | str
) -> ZmTensors:
    """Build fragment index blocks and NeRF reference tensors for a crystal.

    The external and internal DoF tensors may contain information pertaining to
    multiple fragments. The information is indexed so that positions,
    rotations and torsions are assigned consistently across fragments::
        position_indices = [[0, 1, 2], [3, 4, 5]]
        rotation_indices = [[6, 7, 8, 9], [10, 11, 12, 13]]
        torsion_indices = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]]

    Args:
        Crystal: GALLOP structure object carrying ``zmatrices``.
        n_samples: Number of simultaneous samples to load.
        dtype: Floating-point dtype for returned tensors.
        device: Target device specification resolved through
            :func:`gallop.core.device.resolve_device`.

    Returns:
        A :class:`ZmTensors` input container of index blocks, connectivity tensors and
        reference coordinates.
    """
    device = resolve_device(device)
    position_indices: list[np.ndarray] = []
    rotation_indices: list[np.ndarray] = []
    torsion_indices: list[np.ndarray] = []
    zm_degrees_of_freedom: list[int] = []
    init_D2: list[Tensor] = []
    torsion_refinable_indices: list[Tensor] = []
    bond_connection: list[Tensor] = []
    angle_connection: list[Tensor] = []
    torsion_connection: list[Tensor] = []
    init_cart_coords: list[Tensor | None] = []

    for i, zm in enumerate(Crystal.zmatrices):
        if i == 0:
            position_indices.append(np.arange(zm.position_degrees_of_freedom))
            rotation_indices.append(np.arange(zm.rotation_degrees_of_freedom))
            torsion_indices.append(np.arange(zm.internal_degrees_of_freedom))
        else:
            max_pos = _block_max(position_indices)
            max_rot = _block_max(rotation_indices)
            max_tor = _block_max(torsion_indices)
            position_indices.append(
                np.arange(zm.position_degrees_of_freedom) + max_pos + 1
            )
            rotation_indices.append(
                np.arange(zm.rotation_degrees_of_freedom) + max_rot + 1
            )
            torsion_indices.append(
                np.arange(zm.internal_degrees_of_freedom) + max_tor + 1
            )
        zm_degrees_of_freedom.append(int(zm.degrees_of_freedom))

        if Crystal.ignore_H_atoms:
            init_D2_stacked = zm.initial_D2_no_H.reshape(
                1, zm.initial_D2_no_H.shape[0], zm.initial_D2_no_H.shape[1]
            ).repeat(n_samples, axis=0)
            torsion_refinable_indices.append(
                torch.from_numpy(zm.torsion_refinable_indices_no_H)
                .type(torch.long)
                .to(device)
            )
            if zm.degrees_of_freedom == 7:
                init_cart_coords.append(
                    torch.from_numpy(
                        zm.initial_cartesian_no_H.reshape(
                            1,
                            zm.initial_cartesian_no_H.shape[0],
                            zm.initial_cartesian_no_H.shape[1],
                        ).repeat(n_samples, axis=0)
                    )
                    .type(dtype)
                    .to(device)
                )
            else:
                init_cart_coords.append(None)
        else:
            init_D2_stacked = zm.initial_D2.reshape(
                1, zm.initial_D2.shape[0], zm.initial_D2.shape[1]
            ).repeat(n_samples, axis=0)
            torsion_refinable_indices.append(
                torch.from_numpy(zm.torsion_refinable_indices)
                .type(torch.long)
                .to(device)
            )
            if zm.degrees_of_freedom == 7:
                init_cart_coords.append(
                    torch.from_numpy(
                        zm.initial_cartesian.reshape(
                            1,
                            zm.initial_cartesian.shape[0],
                            zm.initial_cartesian.shape[1],
                        ).repeat(n_samples, axis=0)
                    )
                    .type(dtype)
                    .to(device)
                )
            else:
                init_cart_coords.append(None)

        init_D2.append(torch.from_numpy(init_D2_stacked).type(dtype).to(device))

        if Crystal.ignore_H_atoms:
            bond_connection.append(
                torch.from_numpy(zm.bond_connection_no_H).type(torch.long).to(device)
            )
            angle_connection.append(
                torch.from_numpy(zm.angle_connection_no_H).type(torch.long).to(device)
            )
            torsion_connection.append(
                torch.from_numpy(zm.torsion_connection_no_H).type(torch.long).to(device)
            )
        else:
            bond_connection.append(
                torch.from_numpy(zm.bond_connection).type(torch.long).to(device)
            )
            angle_connection.append(
                torch.from_numpy(zm.angle_connection).type(torch.long).to(device)
            )
            torsion_connection.append(
                torch.from_numpy(zm.torsion_connection).type(torch.long).to(device)
            )

    # The external input layout is pos_zm_1..pos_zm_n, rot_zm_1..rot_zm_n.
    max_position = _block_max(position_indices)
    for r in rotation_indices:
        r += max_position + 1

    zm_position_indices = [
        torch.from_numpy(p).type(torch.long).to(device) for p in position_indices
    ]
    zm_rotation_indices = [
        torch.from_numpy(r).type(torch.long).to(device) for r in rotation_indices
    ]
    zm_torsion_indices = [
        torch.from_numpy(t).type(torch.long).to(device) for t in torsion_indices
    ]

    return ZmTensors(
        position=tuple(zm_position_indices),
        rotation=tuple(zm_rotation_indices),
        torsion=tuple(zm_torsion_indices),
        initial_D2=tuple(init_D2),
        zmatrices_degrees_of_freedom=tuple(zm_degrees_of_freedom),
        bond_connection=tuple(bond_connection),
        angle_connection=tuple(angle_connection),
        torsion_connection=tuple(torsion_connection),
        torsion_refinable_indices=tuple(torsion_refinable_indices),
        init_cart_coords=tuple(init_cart_coords),
    )


def get_dw_factors(Crystal: Any) -> dict[str, float]:
    """Return merged Debye-Waller factors for all atoms in the Z-matrices.

    Later fragments overwrite earlier entries on element-key collisions.

    Args:
        Crystal: GALLOP structure object carrying ``zmatrices``.

    Returns:
        Mapping of atom label to Debye-Waller factor.
    """
    dw_factors: dict[str, float] = {}
    for zm in Crystal.zmatrices:
        dw_factors.update(zm.dw_factors)
    return dw_factors


def get_data_related_tensors(
    Crystal: Any,
    n_reflections: int | None,
    dtype: torch.dtype,
    device: torch.device | str,
    verbose: bool = True,
) -> ReflectionTensors:
    """Build reflection, symmetry and chi-squared tensors from PXRD data.

    Args:
        Crystal: GALLOP structure object with hkl, lattice and intensity data.
        n_reflections: Number of reflections to include; ``None`` uses all
            available reflections and values larger than the data are clamped.
        dtype: Floating-point dtype for returned tensors.
        device: Target device specification resolved through
            :func:`gallop.core.device.resolve_device`.
        verbose: Whether to log the selected reflection count and resolution.

    Returns:
        A :class:`ReflectionTensors` input container of contiguous tensors.

    Raises:
        ValueError: If ``n_reflections`` is non-positive.
    """
    device = resolve_device(device)
    total_reflections = len(Crystal.hkl)
    if n_reflections is not None:
        if n_reflections <= 0:
            raise ValueError("Cannot optimise with <= 0 reflections")
        if n_reflections > total_reflections:
            n_reflections = total_reflections
    else:
        n_reflections = total_reflections
    if verbose:
        res: Any = None
        try:
            res = Crystal.get_resolution(Crystal.twotheta[n_reflections - 1])
        except IndexError:
            try:
                res = Crystal.dspacing[n_reflections - 1]
            except IndexError:
                logger.warning("List index out of range!")
        logger.info(
            "Using %s of %s available reflections.", n_reflections, total_reflections
        )
        logger.info("Resolution with %s reflections: %s", n_reflections, res)

    affine = torch.from_numpy(Crystal.affine_matrices).type(dtype).to(device)
    hkl_np = np.ascontiguousarray(Crystal.hkl[:n_reflections].T)
    hkl = torch.from_numpy(hkl_np).type(dtype).to(device)
    lattice_inv = (
        torch.from_numpy(np.copy(Crystal.lattice.inv_matrix)).type(dtype).to(device)
    )
    inverse_covariance_matrix = Crystal.inverse_covariance_matrix[
        :n_reflections, :n_reflections
    ]
    inv_cov = torch.from_numpy(inverse_covariance_matrix).type(dtype).to(device)
    observed = (
        torch.from_numpy(Crystal.intensities[:n_reflections]).type(dtype).to(device)
    )
    # mv requires a contiguous covariance; the slice above may be non-contiguous.
    inv_cov = inv_cov.contiguous()
    observed = observed.contiguous()
    scale_sum = torch.mv(inv_cov, observed)

    return ReflectionTensors(
        hkl=hkl,
        affine=affine,
        lattice_inv=lattice_inv,
        observed=observed,
        inv_cov=inv_cov,
        chisqd_scale_sum_1_1=scale_sum,
    )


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


def build_chisqd_inputs(
    Crystal: Any,
    external: Any = None,
    internal: Any = None,
    n_samples: int = 10000,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    n_reflections: int | None = None,
    verbose: bool = False,
    include_dw_factors: bool = True,
    requires_grad: bool = True,
    from_CIF: bool = False,
) -> ChisqdInputs:
    """Build a normalised :class:`ChisqdInputs` container for a crystal.

    Args:
        Crystal: Class containing the PXRD data and Z-matrices.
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
        requires_grad: Whether coordinate tensors require gradients.
        from_CIF: If ``True``, use asymmetric fractional coordinates read from
            a CIF instead of Z-matrix degrees of freedom.

    Returns:
        A validated :class:`ChisqdInputs` ready for geometry/intensity
        calculations.

    Raises:
        ValueError: If no Z-matrices are present on the Z-matrix path, or if
            coordinate inputs have invalid types or mismatched sample counts.
    """
    if len(Crystal.zmatrices) == 0 and not from_CIF:
        raise ValueError("No Z-matrices have been added!")
    if Crystal.total_external_degrees_of_freedom is None:
        Crystal.get_total_degrees_of_freedom()

    resolved_device = resolve_device(device)
    resolved_dtype = torch.float32 if dtype is None else dtype

    external_tensor: Tensor | None = None
    internal_tensor: Tensor | None = None
    zm_tensors: ZmTensors | None = None

    if not from_CIF:
        if external is None:
            pos = torch.rand((n_samples, Crystal.total_position_degrees_of_freedom))
            rot = torch.rand((n_samples, Crystal.total_rotation_degrees_of_freedom))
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
            tor = torch.rand((n_samples, Crystal.total_internal_degrees_of_freedom))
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

        zm_tensors = get_zm_related_tensors(
            Crystal, n_samples, resolved_dtype, resolved_device
        )

    if include_dw_factors:
        if from_CIF:
            dw_factors = Crystal.CIF_dw_factors or {}
        else:
            dw_factors = get_dw_factors(Crystal)
    else:
        dw_factors = {}

    reflection_tensors = get_data_related_tensors(
        Crystal,
        n_reflections,
        resolved_dtype,
        resolved_device,
        verbose=verbose,
    )
    n_reflections_resolved = int(reflection_tensors.hkl.shape[1])

    asymmetric_frac_coords: Tensor | None = None
    if from_CIF:
        if Crystal.ignore_H_atoms:
            n_atoms_asymmetric = int(Crystal.cif_frac_coords_no_H.shape[0])
            asymmetric_np = Crystal.cif_frac_coords_no_H.reshape(
                1, n_atoms_asymmetric, 3
            )
        else:
            n_atoms_asymmetric = int(Crystal.cif_frac_coords.shape[0])
            asymmetric_np = Crystal.cif_frac_coords.reshape(1, n_atoms_asymmetric, 3)
        asymmetric_frac_coords = (
            torch.from_numpy(np.ascontiguousarray(asymmetric_np))
            .type(resolved_dtype)
            .to(resolved_device)
            .contiguous()
        )

    if from_CIF:
        # The CIF prefix builder returns the asymmetric-unit columns; expand
        # them over the setting's affine operations in the same op-major order
        # used by the symmetry expansion for the full-cell prefix.
        asymm_prefix = scattering.generate_intensity_calculation_prefix(
            Crystal,
            debye_waller_factors=dw_factors,
            just_asymmetric=True,
            from_cif=True,
        )
        if asymm_prefix is None:
            raise ValueError("intensity calculation prefix could not be generated")
        n_ops = int(np.asarray(Crystal.affine_matrices).shape[0])
        full_prefix = np.tile(asymm_prefix, (1, n_ops))
    else:
        generated_prefix = scattering.generate_intensity_calculation_prefix(
            Crystal,
            debye_waller_factors=dw_factors,
            just_asymmetric=False,
            from_cif=False,
        )
        if generated_prefix is None:
            raise ValueError("intensity calculation prefix could not be generated")
        full_prefix = generated_prefix
    full_prefix = full_prefix[:n_reflections_resolved]
    prefix_full = (
        torch.from_numpy(np.ascontiguousarray(full_prefix))
        .type(resolved_dtype)
        .to(resolved_device)
        .contiguous()
    )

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

    space_group = getattr(Crystal, "space_group", None)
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


def get_PO_tensors(
    Crystal: Any,
    PO_axis: tuple[int, int, int],
    n_reflections: int | None,
    n_samples: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pre-calculate tensors for the preferred-orientation correction.

    Adapted from GSAS-II ``GSASIIstrMath.py > GetPrefOri``.

    Args:
        Crystal: GALLOP Crystal object.
        PO_axis: Miller indices for the orientation axis.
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
    total_reflections = len(Crystal.hkl)
    if n_reflections is not None:
        if n_reflections <= 0:
            raise ValueError("Cannot optimise with <= 0 reflections")
        if n_reflections > total_reflections:
            n_reflections = total_reflections
    else:
        n_reflections = total_reflections
    PO_axis_array = np.array(PO_axis)
    hkl = Crystal.hkl[:n_reflections]
    metric = Crystal.lattice.reciprocal_lattice.metric_tensor
    u = hkl / np.sqrt(
        np.einsum("kj,kj->k", hkl, np.einsum("ij,kj->ki", metric, hkl))
    ).reshape(-1, 1)
    cosP = np.einsum("ij,j->i", u, np.inner(metric, PO_axis_array))
    one_minus_cosPsqd = 1.0 - cosP**2
    one_minus_cosPsqd[one_minus_cosPsqd < 0.0] *= 0.0
    sinP = np.sqrt(one_minus_cosPsqd)
    cosP_t = torch.from_numpy(cosP).type(dtype).to(device)
    sinP_t = torch.from_numpy(sinP).type(dtype).to(device)
    factor = torch.from_numpy(np.ones(n_samples).reshape(-1, 1)).type(dtype).to(device)
    factor.requires_grad_(True)
    return cosP_t, sinP_t, factor


def _restraint_rows(
    restraints_list: list[list[float]],
    columns: int,
    field: str,
) -> np.ndarray:
    """Convert one restraint list to a rectangular float64 array, allowing emptiness."""
    if len(restraints_list) == 0:
        return np.empty((0, columns), dtype=np.float64)
    rows = np.asarray(restraints_list, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != columns:
        raise ValueError(f"{field} rows must have {columns} columns")
    return rows


def _restraint_index_tensor(array: np.ndarray, device: torch.device) -> Tensor:
    """Copy an integer restraint index array into a contiguous long tensor."""
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.int64)).to(
        device=device, dtype=torch.long
    )


def _restraint_value_tensor(
    array: np.ndarray, dtype: torch.dtype, device: torch.device
) -> Tensor:
    """Copy a floating-point restraint array into a contiguous tensor."""
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float64)).to(
        device=device, dtype=dtype
    )


def _restraint_atom_count(Crystal: Any) -> int:
    """Return the atom count addressed by the crystal's restraint index tables."""
    if Crystal.zmatrices:
        names_attr = "atom_names_no_H" if Crystal.ignore_H_atoms else "atom_names"
        return sum(len(getattr(zmat, names_attr)) for zmat in Crystal.zmatrices)
    if Crystal.ignore_H_atoms and Crystal.cif_frac_coords_no_H is not None:
        return int(Crystal.cif_frac_coords_no_H.shape[0])
    if Crystal.cif_frac_coords is not None:
        return int(Crystal.cif_frac_coords.shape[0])
    return 0


def get_restraint_tensors(
    Crystal: Any, dtype: torch.dtype, device: torch.device | str
) -> restraints.RestraintInputs:
    """Build the frozen restraint input container for one run.

    Topology and target values are read from the crystal once, filtered for
    hydrogen atoms when ``Crystal.ignore_H_atoms`` is set, converted to the
    requested dtype/device, and stored with canonical active-type flags.

    Args:
        Crystal: GALLOP structure carrying restraint lists and the lattice.
        dtype: Floating-point dtype for restraint values and weights.
        device: Target device specification.

    Returns:
        Frozen :class:`~gallop.core.restraints.RestraintInputs` input container with
        well-shaped empty blocks when a restraint family has no rows.
    """
    resolved_device = resolve_device(device)
    if Crystal.ignore_H_atoms:
        distance_list = Crystal.distance_restraints_no_H
        angle_list = Crystal.angle_restraints_no_H
        torsion_list = Crystal.torsion_restraints_no_H
    else:
        distance_list = Crystal.distance_restraints
        angle_list = Crystal.angle_restraints
        torsion_list = Crystal.torsion_restraints
    distance_rows = _restraint_rows(distance_list, 4, "distance_restraints")
    angle_rows = _restraint_rows(angle_list, 6, "angle_restraints")
    torsion_rows = _restraint_rows(torsion_list, 6, "torsion_restraints")

    lattice_matrix = torch.from_numpy(
        np.array(Crystal.lattice.matrix, dtype=np.float64, copy=True)
    ).to(device=resolved_device, dtype=dtype)
    distance_atoms = _restraint_index_tensor(
        distance_rows[:, :2] if len(distance_rows) else np.empty((0, 2)),
        resolved_device,
    )
    distances = _restraint_value_tensor(
        distance_rows[:, 2] if len(distance_rows) else np.empty((0,)),
        dtype,
        resolved_device,
    )
    distance_weights = _restraint_value_tensor(
        distance_rows[:, 3] if len(distance_rows) else np.empty((0,)),
        dtype,
        resolved_device,
    )
    angle_atoms = _restraint_index_tensor(
        angle_rows[:, :4] if len(angle_rows) else np.empty((0, 4)),
        resolved_device,
    )
    if len(angle_rows):
        angle_radians = np.deg2rad(angle_rows[:, 4])
        cos_angles_values = np.cos(angle_radians)
        angle_weights_values = angle_rows[:, 5]
    else:
        cos_angles_values = np.empty((0,))
        angle_weights_values = np.empty((0,))
    cos_angles = _restraint_value_tensor(cos_angles_values, dtype, resolved_device)
    angle_weights = _restraint_value_tensor(
        angle_weights_values, dtype, resolved_device
    )
    torsion_atoms = _restraint_index_tensor(
        torsion_rows[:, :4] if len(torsion_rows) else np.empty((0, 4)),
        resolved_device,
    )
    if len(torsion_rows):
        torsion_radians = np.deg2rad(torsion_rows[:, 4])
        cos_torsions_values = np.cos(torsion_radians)
        sin_torsions_values = np.sin(torsion_radians)
        torsion_weights_values = torsion_rows[:, 5]
    else:
        cos_torsions_values = np.empty((0,))
        sin_torsions_values = np.empty((0,))
        torsion_weights_values = np.empty((0,))
    cos_torsions = _restraint_value_tensor(cos_torsions_values, dtype, resolved_device)
    sin_torsions = _restraint_value_tensor(sin_torsions_values, dtype, resolved_device)
    torsion_weights = _restraint_value_tensor(
        torsion_weights_values, dtype, resolved_device
    )
    active_types = frozenset(
        kind
        for kind, count in (
            (restraints.RestraintType.DISTANCE, len(distance_rows)),
            (restraints.RestraintType.ANGLE, len(angle_rows)),
            (restraints.RestraintType.TORSION, len(torsion_rows)),
        )
        if count > 0
    )
    inputs = restraints.RestraintInputs(
        lattice_matrix=lattice_matrix,
        active_types=active_types,
        distance_atoms=distance_atoms,
        distances=distances,
        distance_weights=distance_weights,
        angle_atoms=angle_atoms,
        cos_angles=cos_angles,
        angle_weights=angle_weights,
        torsion_atoms=torsion_atoms,
        sin_torsions=sin_torsions,
        cos_torsions=cos_torsions,
        torsion_weights=torsion_weights,
    )
    restraints.validate_atom_indices(inputs, _restraint_atom_count(Crystal))
    return inputs


_PROFILE_TENSOR_CACHE_MAX = 4


def get_profile_tensors(
    Crystal: Any, step: int, dtype: torch.dtype, device: torch.device | str
) -> dict[str, Any]:
    """Build or retrieve cached tensors and constants for profile chi-squared.

    The cache lives on the crystal, is bounded (LRU, evicting the oldest
    entry), and holds references to the source NumPy arrays whose ids are in
    the key so a replaced profile array cannot produce a stale hit.

    Args:
        Crystal: GALLOP structure carrying profile, baseline and contributing
            peak arrays.
        step: Stride applied to profile points.
        dtype: Floating-point dtype for returned tensors.
        device: Target device specification.

    Returns:
        Dictionary of profile tensors, weights and algebraic identity constants.
    """
    device = resolve_device(device)
    profile_np = Crystal.profile
    baseline_np = Crystal.baseline_peaks
    contributing_np = Crystal.n_contributing_peaks
    key = (
        id(profile_np),
        id(baseline_np),
        id(contributing_np),
        int(step),
        str(dtype),
        str(device),
    )
    cache = getattr(Crystal, "_profile_tensor_cache", None)
    if cache is None:
        cache = {}
        Crystal._profile_tensor_cache = cache
    if key in cache:
        cached = cache.pop(key)
        cached_out: dict[str, Any] = cached[0]
        cache[key] = (cached_out, profile_np, baseline_np, contributing_np)
        return cached_out
    subset = Crystal.n_contributing_peaks > 0
    baseline_peaks = (
        torch.from_numpy(Crystal.baseline_peaks[:, subset][:, ::step])
        .type(dtype)
        .to(device)
    )
    profile = torch.from_numpy(Crystal.profile[subset][::step]).type(dtype).to(device)
    scale_numerator = profile[:, 1].sum()
    weights = profile[:, 2] ** (-2)

    out = {
        "baseline_peaks": baseline_peaks,
        "profile": profile,
        "scale_numerator": scale_numerator,
        "weights": weights,
        "n_points": profile.shape[0],
    }
    B64 = baseline_peaks.to(torch.float64)
    w64 = weights.to(torch.float64)
    obs64 = profile[:, 1].to(torch.float64)
    out["M"] = (B64 @ (w64[:, None] * B64.T)).to(dtype)
    out["b"] = (
        B64 @ torch.ones(B64.shape[1], device=B64.device, dtype=torch.float64)
    ).to(dtype)
    out["c"] = (B64 @ (w64 * obs64)).to(dtype)
    out["D"] = (w64 * obs64 * obs64).sum().to(dtype)

    while len(cache) >= _PROFILE_TENSOR_CACHE_MAX:
        cache.pop(next(iter(cache)))
    cache[key] = (out, profile_np, baseline_np, contributing_np)
    return out

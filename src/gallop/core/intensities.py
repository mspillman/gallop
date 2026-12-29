"""
Calculates PXRD intensities given fractional atomic coordinates.
"""

import logging
import math
from typing import Any, cast

import torch
from torch import Tensor

import gallop.core.backends.selector as backends
import gallop.core.chisqd_inputs as chisqd_inputs
from gallop.core.backends import state as backend_state
from gallop.core.backends.state import BackendDomain

logger = logging.getLogger(__name__)


def get_symmetry_equivalent_points(
    frac_coords: Tensor, affine_matrices: Tensor
) -> Tensor:
    """
    Find all symmetry related positions in the unit cell from the affine
    matrices of the space group's resolved setting. This generic expansion
    serves every space group without space-group-specific equations.

    Args:
        frac_coords (Tensor): Fractional coordinates for the asymmetric unit,
            with shape N_samples, Number of atoms in asymmetric unit, 3
        affine_matrices (Tensor): The affine matrices for the space group

    Returns:
        Tensor: The coordinates of all atoms in the unit cell. Tensor with shape
            N_samples, Number of atoms in unit cell, 3
    """

    ones = torch.ones_like(frac_coords[..., :1])
    wxyz = torch.cat((frac_coords, ones), dim=-1)
    frac_all = torch.einsum("bij,nkj->nbik", wxyz, affine_matrices)[:, :, :, :3]
    n_samples = frac_coords.shape[0]
    n_atoms = frac_coords.shape[1] * affine_matrices.shape[0]
    return frac_all.permute(1, 0, 2, 3).reshape(n_samples, n_atoms, 3)


def intensities_from_full_cell_contents(
    frac_all: Tensor,
    hkl: Tensor,
    intensity_calc_prefix_fs: Tensor,
    centrosymmetric: bool,
) -> Tensor:
    """
    Calculate full-cell intensities from expanded atomic coordinates.

    Args:
        frac_all (Tensor): Coordinates of all atoms in the unit cell
        hkl (Tensor): Miller indices
        intensity_calc_prefix_fs (Tensor): Per-reflection, per-cell-atom
            scattering prefix (``f * occupancy * Debye-Waller``), shape
            ``(n_reflections, n_cell_atoms)``
        centrosymmetric (bool): True only when the space group has an
            origin-centered inversion (integral inversion translation modulo
            the unit cell), which makes the full-cell sine sum vanish
            identically.  Fractional-translation origin choices must pass
            False so both cosine and sine terms contribute.

    Returns:
        Tensor: Calculated intensities
    """
    hxkylz = 2.0 * math.pi * torch.einsum("ji,klj->kil", hkl, frac_all)
    Asqd = (
        torch.einsum("ij,bij->bij", intensity_calc_prefix_fs, torch.cos(hxkylz)).sum(
            dim=2
        )
        ** 2
    )
    if centrosymmetric:
        return Asqd
    else:
        Bsqd = (
            torch.einsum(
                "ij,bij->bij", intensity_calc_prefix_fs, torch.sin(hxkylz)
            ).sum(dim=2)
            ** 2
        )
        return Asqd + Bsqd


def _intensities_from_symmetry_expansion(
    asymmetric_frac_coords: Tensor,
    hkl: Tensor,
    intensity_calc_prefix_fs: Tensor,
    affine_matrices: Tensor,
    centrosymmetric: bool,
) -> Tensor:
    """Expand the asymmetric unit and evaluate intensities from the full cell.

    Args:
        asymmetric_frac_coords: Asymmetric-unit fractional coordinates.
        hkl: Miller indices of the observed reflections.
        intensity_calc_prefix_fs: Full-cell scattering prefix.
        affine_matrices: Setting-specific space-group affine matrices.
        centrosymmetric: Whether inversion is centered on the origin modulo
            lattice translations, so the sine structure-factor sum is zero.

    Returns:
        Calculated intensities of shape ``(n_samples, n_reflections)``.
    """
    frac_all = get_symmetry_equivalent_points(asymmetric_frac_coords, affine_matrices)
    return intensities_from_full_cell_contents(
        frac_all, hkl, intensity_calc_prefix_fs, centrosymmetric
    )


def apply_MD_PO_correction(
    calculated_intensities: Tensor,
    cosP: Tensor,
    sinP: Tensor,
    factor: Tensor,
    eps: float = 1e-12,
) -> Tensor:
    """
    An implementation of March-Dollase preferred orientation correction, adapted
    from the GSAS-II source code.

    Original code can be found in:
    GSASIIstrMath.py > GetPrefOri

    For original source code, see here:
        https://subversion.xray.aps.anl.gov/pyGSAS/trunk/GSASIIstrMath.py

    Args:
        calculated_intensities (Tensor): Calculated intensities
        cosP (Tensor): cosP, calculated in advance - see :mod:`gallop.core.chisqd_inputs`
        sinP (Tensor): sinP, calculated in advance - see :mod:`gallop.core.chisqd_inputs`
        factor (Tensor): The (sqrt of the) March-Dollase factor. Sqrt used to
            avoid negative numbers.
        eps (float): A small number to prevent numerical errors when using loss
            functions such as X*log(X). Defaults to 1e-12

    Returns:
        Tensor: Modified intensities, with PO correction applied
    """
    A_all = (
        1.0
        / torch.sqrt(
            (((factor + eps) ** 2) * cosP) ** 2 + sinP**2 / ((factor + eps) ** 2)
        )
    ) ** 3
    return cast(Tensor, calculated_intensities * A_all)


# ---------------------------------------------------------------------------
# Intensity reference body and compiled tier.
#
# The reference body expands the asymmetric unit with the setting-aware affine
# matrices and evaluates the full-cell structure factor. It has no
# space-group-specific branches: the same traceable PyTorch operations serve
# every space group and every setting. On non-Triton CUDA the compiled body is
# substantially faster than the eager reference (measured warm compile/reference
# ratio ~0.35 on the packaged Famotidine example), so automatic selection
# chooses the compile tier for CUDA inputs. On CPU the compiled body is also
# faster once warm (~8-13x, ratio ~0.08-0.12), but the first compiled call costs
# several seconds (~6 s), a break-even of a few hundred calls (~200-260) against
# ~50,000 intensity calls in a default 100-iteration x 500-local-iteration run;
# automatic CPU compilation would impose that multi-second first call and a
# C++/Inductor toolchain dependency on every CPU install and single-call use, so
# CPU auto-selection stays on the eager reference while explicit
# backend="compile" remains available for long CPU runs. Compilation is
# controlled by the explicit allow_compile and compile_mode arguments resolved
# from Settings; the measurements live in
# tests/baselines/compile_vs_reference.json.
# ---------------------------------------------------------------------------

_COMPILE_MODES = frozenset({"default", "reduce-overhead"})


def calculate_intensities(
    inputs: chisqd_inputs.ChisqdInputs,
    asymmetric_frac_coords: Tensor,
    *,
    coords_sample_major: bool = True,
    backend: str | None = None,
    allow_compile: bool = True,
    compile_mode: str = "default",
) -> Tensor:
    """Calculate PXRD intensities for a typed input container and coordinates.

    Dispatches to the fused Triton kernel when the capability predicate holds,
    then the torch.compile'd generic symmetry-expansion body, and finally the
    eager symmetry-expansion body. An explicit backend requests one tier: an
    incapable explicit request raises BackendUnavailableError naming the unmet
    condition, while automatic selection falls back to the next tier.

    Args:
        inputs: Frozen chisqd input container carrying reflections, scattering
            prefixes, affine matrices and symmetry flags.
        asymmetric_frac_coords: Atomic fractional coordinates in either the
            sample-major (n_samples, n_atoms, 3) layout or, when
            ``coords_sample_major`` is False, the atom-major
            (n_atoms, 3, n_samples) layout.
        coords_sample_major: Declares which coordinate layout is supplied.
            Non-sample-major coordinates are consumed directly only by the
            fused Triton path; lower tiers receive a contiguous permuted copy.
        backend: Explicit backend name or ``None``/"auto" for automatic
            selection. Automatic selection only chooses the compile tier for
            CUDA inputs: on CPU the compiled body is ~8-13x faster once warm
            but the first call costs ~6 s (break-even of a few hundred calls,
            ~200-260, against ~50,000 intensity calls in a default run) and adds
            a C++/Inductor toolchain dependency to every install and single-call
            use, whereas an explicit ``"compile"`` request remains available on
            CPU for long runs. On non-Triton CUDA the measured warm
            compile/reference ratio is ~0.35.
        allow_compile: Whether the compile tier may be used.
        compile_mode: ``torch.compile`` mode for the compile tier.

    Returns:
        Tensor of calculated intensities with shape
        ``(n_samples, n_reflections)``.

    Raises:
        ValueError: If ``compile_mode`` is not recognised.
        backends.BackendUnavailableError: If an explicitly requested backend
            cannot handle the input.
    """
    hkl = inputs.hkl
    intensity_calc_prefix_fs = inputs.prefix_full
    affine_matrices = inputs.affine
    centrosymmetric = inputs.centrosymmetric

    if compile_mode not in _COMPILE_MODES:
        allowed = ", ".join(sorted(_COMPILE_MODES))
        raise ValueError(
            f"unsupported compile_mode {compile_mode!r}; choose one of: {allowed}"
        )
    requested_backend = backends.parse_backend(backend)
    is_cuda_input = backends.is_cuda_tensor(asymmetric_frac_coords)
    fused_reason = backends.intensities_unavailable_reason(
        asymmetric_frac_coords,
        hkl,
        intensity_calc_prefix_fs,
        affine_matrices,
        coords_sample_major=coords_sample_major,
    )
    compile_reason = backends.compile_unavailable_reason(allow_compile=allow_compile)
    if requested_backend is None and backend_state.fused_disabled(
        BackendDomain.INTENSITIES
    ):
        fused_reason = fused_reason or "fused kernels disabled after an earlier failure"
    compile_state = backend_state.compiled_intensities_state()
    resolved = backends.resolve_intensity_backend(
        backend,
        fused_reason,
        compile_reason,
        compile_available=not compile_state.disabled,
        is_cuda=is_cuda_input,
    )
    want_triton = resolved is backends.Backend.FUSED
    want_compile = resolved is backends.Backend.COMPILE

    # Fused Triton intensity kernels cover every space group via the generic
    # symmetry-expansion fallback with cosine/sine coset halving. These
    # avoid materialising the (n_samples, n_refl, n_atoms) tensor at all, which
    # is what limits the compiled backward in particular.
    if want_triton:
        _ti: Any = None
        try:
            from gallop.core.backends import intensities_triton as _ti
        except Exception as _exc:
            if requested_backend is backends.Backend.FUSED:
                raise backends.BackendUnavailableError(
                    f"fused intensity backend unavailable: {_exc}"
                ) from _exc
            if backend_state.mark_fused_disabled(BackendDomain.INTENSITIES):
                logger.warning(
                    "fused intensity kernels unavailable (%s); using the next tier",
                    _exc,
                )
            _ti = None
            want_triton = False
        if _ti is not None:
            try:
                return cast(
                    Tensor,
                    _ti.calculate_intensities(
                        asymmetric_frac_coords,
                        hkl,
                        intensity_calc_prefix_fs,
                        affine_matrices,
                        centrosymmetric,
                        coords_sample_major=coords_sample_major,
                    ),
                )
            except _ti.Unsupported as _exc:
                if requested_backend is backends.Backend.FUSED:
                    raise backends.BackendUnavailableError(
                        f"fused intensity backend unavailable: {_exc}"
                    ) from _exc
                want_triton = False
            except Exception as _exc:
                if requested_backend is backends.Backend.FUSED:
                    raise
                want_triton = False
                if backend_state.mark_fused_disabled(BackendDomain.INTENSITIES):
                    logger.warning(
                        "fused intensity kernels failed (%s: %s); "
                        "using the next tier for the rest of this process",
                        type(_exc).__name__,
                        _exc,
                    )

    if (
        resolved is backends.Backend.FUSED
        and requested_backend is None
        and not want_triton
    ):
        want_compile = (
            is_cuda_input
            and compile_reason is None
            and not backend_state.compilation_disabled()
        )

    if coords_sample_major:
        coords = asymmetric_frac_coords
    else:
        # the compiled/eager implementations expect (n_samples, n_atoms, 3)
        coords = asymmetric_frac_coords.permute(2, 0, 1).contiguous()

    if want_compile:
        body_args = (
            coords,
            hkl,
            intensity_calc_prefix_fs,
            affine_matrices,
            centrosymmetric,
        )
        # Construction, tracing, warm calls and forwards are guarded: any
        # failure disables compilation for the rest of the process and falls
        # back to the eager reference rather than failing a live run. The
        # central state guard serialises concurrent threads so only one trace
        # and warm-up runs; the disabled flag is re-checked inside the guard
        # because another thread may disable compilation between resolution and
        # entry. An explicit compile request then reports the unavailable tier,
        # while automatic selection falls through to the eager reference.
        with backend_state.compiled_intensities_guard():
            compile_state = backend_state.compiled_intensities_state()
            if compile_state.disabled:
                if requested_backend is backends.Backend.COMPILE:
                    raise backends.BackendUnavailableError(
                        "compile intensity backend unavailable: compilation is disabled"
                    )
            else:
                recompiled = False
                constructing = (
                    compile_state.callable is None or compile_state.mode != compile_mode
                )
                compiled = compile_state.callable
                try:
                    if constructing:
                        compiled = torch.compile(
                            _intensities_from_symmetry_expansion,
                            mode=compile_mode,
                            dynamic=False,
                        )
                        backend_state.set_compiled_intensities(compiled, compile_mode)
                        recompiled = True
                    assert compiled is not None
                    out = compiled(*body_args)
                except Exception as exc:
                    backend_state.disable_compilation()
                    if constructing and not recompiled:
                        stage = "construct"
                        backend_state.clear_compiled_intensities()
                    elif recompiled or not compile_state.warmed:
                        stage = "trace"
                        backend_state.clear_compiled_intensities()
                    else:
                        stage = "run"
                    logger.warning(
                        "torch.compile for intensities failed to %s (%s: %s); "
                        "using the eager reference implementation",
                        stage,
                        type(exc).__name__,
                        str(exc)[:200],
                    )
                else:
                    if backend_state.mark_compiled_warmed():
                        logger.info(
                            "using torch.compile for the intensity calculation "
                            "(mode %s)",
                            compile_mode,
                        )
                    return out

    return _intensities_from_symmetry_expansion(
        coords,
        hkl,
        intensity_calc_prefix_fs,
        affine_matrices,
        centrosymmetric,
    )


def compilation_disabled() -> bool:
    """Return whether the compile intensity tier has been disabled for this process."""
    return backend_state.compilation_disabled()


def fused_disabled() -> bool:
    """Return whether the fused intensity tier has been disabled for this process."""
    return backend_state.fused_disabled(BackendDomain.INTENSITIES)

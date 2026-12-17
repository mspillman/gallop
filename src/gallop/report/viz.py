"""py3Dmol HTML animations for trajectory CIF frames."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from gallop.io.results import trajectory_cif_frames
from gallop.result import RunResult

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal


def _add_animation_frames(
    view: Any,
    cifs: list[str],
    *,
    assembly: bool,
    viewer: tuple[int, int] | None = None,
) -> None:
    """Add CIF frames to one py3Dmol viewer panel.

    Args:
        view: py3Dmol view receiving the frames.
        cifs: CIF text strings, one per trajectory frame.
        assembly: Whether py3Dmol should expand crystal symmetry into the full cell.
        viewer: Optional ``(row, column)`` panel when ``view`` uses a viewer grid.
    """
    options = {
        "doAssembly": assembly,
        "normalizeAssembly": True,
        "duplicateAssemblyAtoms": True,
    }
    if viewer is None:
        view.addModelsAsFrames("\n".join(cifs), "cif", options)
    else:
        view.addModelsAsFrames("\n".join(cifs), "cif", options, viewer=viewer)


def _finish_animation_view(
    view: Any,
    *,
    interval: int,
    add_unit_cell: bool,
    unit_cell_viewer: tuple[int, int] | None = None,
) -> None:
    """Apply shared animation, atom styling and unit-cell settings to a view.

    Args:
        view: py3Dmol view to configure.
        interval: Animation interval in milliseconds.
        add_unit_cell: Whether to draw a unit cell.
        unit_cell_viewer: Optional panel receiving the unit cell in a grid view.
    """
    view.animate({"loop": "forward", "interval": interval})
    view.setStyle({"model": 0}, {"sphere": {"scale": 0.15}, "stick": {"radius": 0.25}})
    if add_unit_cell:
        if unit_cell_viewer is None:
            view.addUnitCell()
        else:
            view.addUnitCell(viewer=unit_cell_viewer)
    view.zoomTo()


def _build_animation_view(
    cifs: list[str],
    *,
    just_full_cell: bool,
    just_asymmetric_unit: bool,
    interval: int,
    height: int,
    width: int,
) -> tuple[Any, str]:
    """Build the py3Dmol animation view for the selected display mode.

    Args:
        cifs: CIF text strings, one per trajectory frame.
        just_full_cell: Render a single full-cell view.
        just_asymmetric_unit: Render a single asymmetric-unit view.
        interval: Animation interval in milliseconds.
        height: Viewer height in pixels.
        width: Viewer width in pixels.

    Returns:
        A tuple of the configured py3Dmol view and its filename mode suffix.
    """
    import py3Dmol

    if just_full_cell:
        view = py3Dmol.view(height=height, width=width)
        _add_animation_frames(view, cifs, assembly=True)
        _finish_animation_view(view, interval=interval, add_unit_cell=True)
        return view, "cell"
    if just_asymmetric_unit:
        view = py3Dmol.view(height=height, width=width)
        _add_animation_frames(view, cifs, assembly=False)
        _finish_animation_view(view, interval=interval, add_unit_cell=False)
        return view, "asym"
    view = py3Dmol.view(linked=False, viewergrid=(1, 2), height=height, width=width)
    _add_animation_frames(view, cifs, assembly=True, viewer=(0, 0))
    _add_animation_frames(view, cifs, assembly=False, viewer=(0, 1))
    _finish_animation_view(
        view, interval=interval, add_unit_cell=True, unit_cell_viewer=(0, 0)
    )
    return view, "both"


def _animation_path(
    filename_root: str | Path | None, iteration: int, mode: str
) -> Path:
    """Return the HTML output path for one animation mode."""
    root = Path("animation") if filename_root is None else Path(filename_root)
    return Path(f"{root}_iter_{iteration}_{mode}_anim.html")


def _write_animation_html(path: Path, view: Any) -> None:
    """Write one py3Dmol view as a standalone HTML fragment."""
    script = view.js()
    with path.open("w", encoding="utf-8") as handle:
        handle.write(script.startjs)
        handle.write(script.endjs)


def save_animation_from_trajectory(
    result: RunResult,
    crystal: Crystal | None,
    cifs: list[str] | None = None,
    just_full_cell: bool = False,
    just_asymmetric_unit: bool = False,
    filename_root: str | Path | None = "animation",
    interval: int = 30,
    return_view: bool = False,
    height: int = 420,
    width: int = 680,
) -> Any:
    """Write py3Dmol HTML animations of the best-particle trajectory.

    Requires the optional ``ui`` extra (``py3Dmol``).

    Args:
        result: Run result supplying the iteration number.
        crystal: Crystal used to build trajectory CIF frames when ``cifs`` is
            not supplied; may be ``None`` when ``cifs`` is provided.
        cifs: Optional pre-built CIF text strings, one per trajectory frame.
        just_full_cell: Write only the full-cell animation.
        just_asymmetric_unit: Write only the asymmetric-unit animation when
            ``just_full_cell`` is false.
        filename_root: Output filename stem; ``Path`` values are accepted and
            ``None`` uses ``"animation"``.
        interval: Animation interval in milliseconds.
        return_view: Return the configured py3Dmol view in addition to writing
            the HTML file.
        height: Viewer height in pixels.
        width: Viewer width in pixels.

    Returns:
        The py3Dmol view when ``return_view`` is true, otherwise ``None``.

    Raises:
        ValueError: If ``cifs`` is omitted and no ``crystal`` is supplied.
    """
    if cifs is None:
        if crystal is None:
            raise ValueError("crystal is required when cifs are not supplied")
        cifs = trajectory_cif_frames(crystal, result)
    view, mode = _build_animation_view(
        cifs,
        just_full_cell=just_full_cell,
        just_asymmetric_unit=just_asymmetric_unit,
        interval=interval,
        height=height,
        width=width,
    )
    _write_animation_html(
        _animation_path(filename_root, result.iteration + 1, mode), view
    )
    if return_view:
        return view.zoomTo()
    return None

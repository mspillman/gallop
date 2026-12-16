"""
py3Dmol HTML animations for trajectory CIF frames.
"""

from typing import TYPE_CHECKING, Any

from gallop.io.results import trajectory_cif_frames
from gallop.result import RunResult

if TYPE_CHECKING:
    from gallop.core.crystal import Crystal


def save_animation_from_trajectory(
    result: RunResult,
    Crystal: "Crystal",
    cifs: list[Any] | None = None,
    just_full_cell: bool = False,
    just_asymmetric_unit: bool = False,
    filename_root: str | None = "animation",
    interval: int = 30,
    return_view: bool = False,
    height: int = 420,
    width: int = 680,
) -> Any:
    """Write py3Dmol HTML animations of the best-particle trajectory.

    Requires the optional ``ui`` extra (``py3Dmol``).
    """
    import py3Dmol

    if cifs is None:
        cifs = trajectory_cif_frames(Crystal, result)
    if just_full_cell:
        view = py3Dmol.view(height=height, width=width)
        view.addModelsAsFrames(
            "\n".join(cifs),
            "cif",
            {
                "doAssembly": True,
                "normalizeAssembly": True,
                "duplicateAssemblyAtoms": True,
            },
        )
        view.animate({"loop": "forward", "interval": interval})
        view.setStyle(
            {"model": 0}, {"sphere": {"scale": 0.15}, "stick": {"radius": 0.25}}
        )
        view.addUnitCell()
        view.zoomTo()
        t = view.js()
        f = open(filename_root + f"_iter_{result.iteration + 1}_cell_anim.html", "w")
        f.write(t.startjs)
        f.write(t.endjs)
        f.close()
    elif just_asymmetric_unit:
        view = py3Dmol.view(height=height, width=width)
        view.addModelsAsFrames(
            "\n".join(cifs),
            "cif",
            {
                "doAssembly": False,
                "normalizeAssembly": True,
                "duplicateAssemblyAtoms": True,
            },
        )
        view.animate({"loop": "forward", "interval": interval})
        view.setStyle(
            {"model": 0}, {"sphere": {"scale": 0.15}, "stick": {"radius": 0.25}}
        )
        view.zoomTo()
        t = view.js()
        f = open(filename_root + f"_iter_{result.iteration + 1}_asym_anim.html", "w")
        f.write(t.startjs)
        f.write(t.endjs)
        f.close()
    else:
        view = py3Dmol.view(linked=False, viewergrid=(1, 2), height=height, width=width)
        view.addModelsAsFrames(
            "\n".join(cifs),
            "cif",
            {
                "doAssembly": True,
                "normalizeAssembly": True,
                "duplicateAssemblyAtoms": True,
            },
            viewer=(0, 0),
        )
        view.addModelsAsFrames(
            "\n".join(cifs),
            "cif",
            {
                "doAssembly": False,
                "normalizeAssembly": True,
                "duplicateAssemblyAtoms": True,
            },
            viewer=(0, 1),
        )
        view.animate({"loop": "forward", "interval": interval})
        view.setStyle(
            {"model": 0}, {"sphere": {"scale": 0.15}, "stick": {"radius": 0.25}}
        )
        view.addUnitCell(viewer=(0, 0))
        view.zoomTo()
        t = view.js()
        f = open(filename_root + f"_iter_{result.iteration + 1}_both_anim.html", "w")
        f.write(t.startjs)
        f.write(t.endjs)
        f.close()
    if return_view:
        return view.zoomTo()

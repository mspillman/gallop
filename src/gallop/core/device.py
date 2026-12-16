"""Device resolution policy for GALLOP tensor computations.

All production code resolves concrete PyTorch devices through
:func:`resolve_device`; this keeps CUDA availability checks and error
messages consistent and avoids ad-hoc ``torch.device`` construction scattered
through the core, optimiser and application layers.
"""

from __future__ import annotations

import torch


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve a requested device specification into a concrete torch device.

    Args:
        device: A concrete :class:`torch.device`, a device string such as
            ``"cpu"``, ``"cuda"`` or ``"cuda:1"``, or ``None``/``"auto"`` to
            choose CUDA when an available device exists and CPU otherwise.
            The multi-GPU placeholder ``"multi"`` is not a concrete device and
            is rejected; callers must select the device index they evaluate on.

    Returns:
        A concrete CPU or CUDA :class:`torch.device`.

    Raises:
        ValueError: If the specification is not a supported device type, names
            CUDA when CUDA is unavailable, names an out-of-range CUDA index, or
            passes the non-concrete ``"multi"`` placeholder.
    """
    if isinstance(device, torch.device):
        resolved = device
    elif device is None or device == "auto":
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device == "multi":
        raise ValueError(
            "resolve_device requires a concrete device; 'multi' is a dispatch mode"
        )
    elif isinstance(device, str):
        try:
            resolved = torch.device(device)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid device specification {device!r}") from exc
    else:
        raise ValueError(f"invalid device specification {device!r}")

    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                f"CUDA device {str(resolved)!r} requested but CUDA is unavailable"
            )
        if resolved.index is not None:
            count = torch.cuda.device_count()
            if resolved.index < 0 or resolved.index >= count:
                raise ValueError(
                    f"CUDA device {str(resolved)!r} is out of range; "
                    f"{count} CUDA device(s) available"
                )
    elif resolved.type != "cpu":
        raise ValueError(
            f"unsupported device type {resolved.type!r}; expected 'cpu' or 'cuda'"
        )
    return resolved

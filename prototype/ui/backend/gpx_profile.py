"""Serialize the observed/calculated powder profile stored in a GSAS-II .gpx file."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_gpx_profile_series(gpx_path: Path, programme: str = "GSAS-II") -> dict[str, Any] | None:
    """Return a ProfileSeries payload extracted from a GSAS-II project pickle."""
    try:
        from gallop.io.gsas import extract_gpx_profile

        profile = extract_gpx_profile(str(gpx_path))
    except Exception:
        return None
    if not profile:
        return None
    xs = [round(float(value), 5) for value in profile["x"]]
    observed = [round(float(value), 6) for value in profile["observed"]]
    calculated = (
        [round(float(value), 6) for value in profile["calculated"]]
        if profile.get("calculated") is not None
        else [0.0] * len(observed)
    )
    residual = (
        [round(float(value), 5) for value in profile["residual"]]
        if profile.get("residual") is not None
        else [0.0] * len(observed)
    )
    return {
        "iteration_index": 0,
        "programme": programme,
        "source": "gpx",
        "x": xs,
        "observed": observed,
        "calculated": calculated,
        "residual": residual,
        "downsampled": False,
        "stride": 1,
        "x_label": "2θ (°)",
        "stats": {
            "chisqd_int": None,
            "profile_chisqd": None,
            "pawley_chisqd": None,
            "ratio": None,
        },
    }


def write_gpx_profile_series(
    run_dir: Path, series_dir: Path, programme: str
) -> str | None:
    """Write ``profile_gpx.json`` for a GSAS-II run and return its filename."""
    if programme != "GSAS-II":
        return None
    inputs_dir = run_dir / "inputs"
    if not inputs_dir.is_dir():
        return None
    gpx_path = next(iter(sorted(inputs_dir.glob("*.gpx"))), None)
    if gpx_path is None:
        return None
    payload = build_gpx_profile_series(gpx_path, programme)
    if payload is None:
        return None
    series_dir.mkdir(parents=True, exist_ok=True)
    destination = series_dir / "profile_gpx.json"
    import json

    destination.write_text(json.dumps(payload), encoding="utf-8")
    return destination.name

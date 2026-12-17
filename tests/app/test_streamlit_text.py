"""Iteration status text helper tests."""

from __future__ import annotations

import pytest

from gallop.config import RunSettings

pytest.importorskip("streamlit")

from gallop.app.streamlit import text  # noqa: E402


pytestmark = pytest.mark.ui


def test_get_itertext_base_text_and_global_update_suffix() -> None:
    """Global-update suffixes appear only on matching non-first iterations."""
    assert text.get_itertext(0, RunSettings()) == "GALLOP iteration 1"
    settings = RunSettings(
        pso={"global_update": True, "global_update_freq": 2},
    )
    assert text.get_itertext(0, settings) == "GALLOP iteration 1"
    assert (
        text.get_itertext(1, settings)
        == "GALLOP iteration 2 Global update after this iter"
    )
    every_iteration = RunSettings(
        pso={"global_update": True, "global_update_freq": 1},
    )
    assert text.get_itertext(0, every_iteration) == "GALLOP iteration 1"
    assert (
        text.get_itertext(1, every_iteration)
        == "GALLOP iteration 2 Global update after this iter"
    )


def test_get_itertext_shadow_and_randomise_suffixes() -> None:
    """Torsion-shadow removal and worst-particle randomisation match their schedules."""
    shadow = RunSettings(
        optimiser={"torsion_shadowing": True, "shadow_iters": 3},
    )
    assert text.get_itertext(1, shadow) == "GALLOP iteration 2"
    assert (
        text.get_itertext(2, shadow)
        == "GALLOP iteration 3 Removing torsion shadowing after this iter"
    )
    randomise = RunSettings(
        pso={
            "randomise_worst": True,
            "randomise_freq": 2,
            "randomise_percentage": 25.0,
        },
    )
    assert (
        text.get_itertext(1, randomise)
        == "GALLOP iteration 2 Randomising worst 25.0 % of particles"
    )
    assert text.get_itertext(2, randomise) == "GALLOP iteration 3"


def test_get_itertext_combines_suffixes_in_fixed_order() -> None:
    """Combined global-update, shadow and randomise notices appear in a stable order."""
    settings = RunSettings(
        pso={
            "global_update": True,
            "global_update_freq": 1,
            "randomise_worst": True,
            "randomise_freq": 2,
            "randomise_percentage": 25.0,
        },
        optimiser={"torsion_shadowing": True, "shadow_iters": 3},
    )
    assert text.get_itertext(2, settings) == (
        "GALLOP iteration 3 Global update after this iter "
        "Removing torsion shadowing after this iter"
    )
    assert text.get_itertext(1, settings) == (
        "GALLOP iteration 2 Global update after this iter "
        "Randomising worst 25.0 % of particles"
    )

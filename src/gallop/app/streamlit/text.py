"""
Help text and iteration status labels for the Streamlit app.
"""

import streamlit as st

from gallop.config import RunSettings


def instructions() -> None:
    """Render the help page and tutorial video."""
    with open("./help.md") as readme:
        lines = readme.readlines()
    readme.close()
    lines = "".join(lines)
    st.video("https://www.youtube.com/watch?v=n0aovGUS4JU")
    st.markdown(lines, unsafe_allow_html=True)


def get_itertext(i: int, run_settings: RunSettings) -> str:
    """Build the status text describing special actions scheduled for iteration i."""
    itertext = "GALLOP iteration " + str(i + 1)
    pso = run_settings.pso
    optimiser = run_settings.optimiser
    if (i + 1) % pso.global_update_freq == 0 and i != 0 and pso.global_update:
        itertext += " Global update after this iter"
    if (i + 1) == optimiser.shadow_iters and optimiser.torsion_shadowing:
        itertext += " Removing torsion shadowing after this iter"
    if pso.randomise_worst:
        if (i + 1) % pso.randomise_freq == 0:
            pcnt = pso.randomise_percentage
            itertext += f" Randomising worst {pcnt} % of particles"
    return itertext

"""
Help text and iteration status labels for the Streamlit app.
"""

from typing import Any

import streamlit as st


def instructions() -> None:
    """Render the help page and tutorial video."""
    with open("./help.md") as readme:
        lines = readme.readlines()
    readme.close()
    lines = "".join(lines)
    st.video('https://www.youtube.com/watch?v=n0aovGUS4JU')
    st.markdown(lines, unsafe_allow_html=True)


def get_itertext(i: int, all_settings: dict[str, Any]) -> str:
    """Build the status text describing special actions scheduled for iteration i."""
    itertext = "GALLOP iteration " + str(i+1)
    if ((i+1)%all_settings["global_update_freq"] == 0
            and i != 0 and all_settings["global_update"]):
        itertext += " Global update after this iter"
    if ((i+1)==all_settings["shadow_iters"] and
                                all_settings["torsion_shadowing"]):
        itertext += " Removing torsion shadowing after this iter"
    if all_settings["randomise_worst"]:
        if (i+1) % all_settings["randomise_freq"] == 0:
            pcnt = all_settings["randomise_percentage"]
            itertext += f" Randomising worst {pcnt} % of particles"
    return itertext
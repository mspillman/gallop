"""
Streamlit browser for solved result archives.
"""

import base64
import datetime
import glob
import os
from collections import OrderedDict

import streamlit as st


def _valid_archive_dates(results_root: str) -> list[str]:
    """Return valid archive date directory names sorted newest first."""
    dates: list[datetime.datetime] = []
    for entry in os.listdir(results_root):
        if not os.path.isdir(os.path.join(results_root, entry)):
            continue
        try:
            dates.append(datetime.datetime.strptime(entry, "%Y-%b-%d"))
        except ValueError:
            continue
    dates.sort(reverse=True)
    return [datetime.datetime.strftime(date, "%Y-%b-%d") for date in dates]


def browse_solved_zips() -> None:
    """List and offer downloads for solved result archives under GALLOP_results."""
    # Very basic file browser, limited to zips in the "GALLOP_results" directory
    # into which all result CIFs are placed.
    # Gives download links, and displays the time the file was last modified.
    st.sidebar.markdown("**Files**")
    if not os.path.exists("GALLOP_results"):
        st.sidebar.write("No results directory found!")
    else:
        folders = []
        st.sidebar.write("Show results from:")
        sorteddates = _valid_archive_dates("GALLOP_results")
        yearmonths = OrderedDict()
        for i, s in enumerate(sorteddates):
            yearmonth = "-".join(s.split("-")[:2])
            if yearmonth not in yearmonths:
                yearmonths[yearmonth] = [s]
            else:
                yearmonths[yearmonth].append(s)
        all_vals = 0
        for i, item in enumerate(yearmonths.items()):
            k, v = item
            with st.sidebar.expander(label=k, expanded=i == 0):
                for j, s in enumerate(v):
                    folders.append(
                        st.checkbox(s, value=(i == 0 and j == 0), key=str(all_vals))
                    )
                    all_vals += 1

        for i, d in enumerate(zip(sorteddates, folders)):
            if d[1]:
                with st.expander(label=d[0], expanded=True):
                    col1, col2 = st.columns([1, 3])
                    archive_entries: list[tuple[str, float]] = []
                    for archive_path in glob.iglob(
                        os.path.join("GALLOP_results", d[0], "*.zip")
                    ):
                        archive_entries.append(
                            (archive_path, os.path.getmtime(archive_path))
                        )
                    zipnames = [
                        path
                        for path, _ in sorted(
                            archive_entries,
                            reverse=True,
                            key=lambda entry: str(entry[1]),
                        )
                    ]
                    for zipname in zipnames:
                        with col2:
                            filename = zipname.split(d[0])[1].strip("\\").strip("/")
                            with open(zipname, "rb") as f:
                                file_bytes = f.read()
                                b64 = base64.b64encode(file_bytes).decode()
                                href = f"<a href=\"data:file/zip;base64,{b64}\
                                    \" download='{filename}'>{filename}</a>"
                                st.markdown(href, unsafe_allow_html=True)
                        with col1:
                            st.write(
                                datetime.datetime.fromtimestamp(
                                    os.path.getmtime(zipname)
                                )
                                .time()
                                .strftime("%H:%M")
                            )

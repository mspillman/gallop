"""
GALLOP web app, built with Streamlit.
"""

import streamlit as st

from gallop.api.runner import Runner, is_out_of_memory_error
from gallop.app import streamlit as su
from gallop.app.streamlit.settings import MEMORY_OPT_LABEL

st.set_page_config(
    page_title="GALLOP Web App",
    page_icon=":gem:",
    layout="centered",
    initial_sidebar_state="auto",
)

# Top section
st.title("GALLOP")
st.sidebar.title("Options")
function = st.sidebar.radio(
    "Choose function",
    [
        "GALLOP",
        "View previous results",
    ],
    key="function",
)

if "View" in function:
    su.browse_solved_zips()

elif function == "GALLOP":
    # First get the settings for the runs
    st.sidebar.markdown("**Settings**")
    run_settings, ui_state, _filename = su.sidebar()

    # Now we upload the files needed for GALLOP - DASH fit files and Z-matrices
    file_selection = su.files.get_files()
    uploaded_files = file_selection.uploaded_files
    sdi = file_selection.sdi
    gpx = file_selection.gpx
    out = file_selection.out
    hkl = file_selection.hkl
    ins = file_selection.ins
    cif = file_selection.cif
    json_settings = file_selection.json_settings
    zms = file_selection.zms
    dbf = file_selection.dbf
    load_settings_from_file = file_selection.load_settings_from_file
    pawley_program = file_selection.pawley_program
    clear_files = file_selection.clear_files
    use_profile = file_selection.use_profile
    step = file_selection.step

    st.text("")
    st.text("")
    all_files = st.button("Solve")

    if all_files and len(zms) == 0:
        st.write("No files uploaded. Upload files or select from examples")
    elif all_files and len(zms) > 0:
        if load_settings_from_file and json_settings is not None:
            uploaded_run, uploaded_ui, selection = json_settings
            run_settings, ui_state = su.files.apply_selected_settings(
                run_settings, ui_state, uploaded_run, uploaded_ui, selection
            )

        st.text("")
        st.text("")
        try:
            request = su.structure.build_run_request(
                run_settings,
                ui_state,
                pawley_program,
                sdi,
                gpx,
                out,
                cif,
                ins,
                hkl,
                zms,
                use_profile=use_profile,
                step=step,
                dbf=dbf,
            )
            if request.name is not None:
                ui_state.structure_name = request.name
            reporter = su.reporter.StreamlitReporter(run_settings, ui_state)
            runner = Runner(request, reporter=reporter)
            reporter.attach_runner(runner)
        except (OSError, ValueError) as exc:
            st.error("A configuration error occurred:")
            st.text(str(exc))
            st.stop()
        try:
            su.structure.apply_ui_restraints(runner.structure, ui_state)
        except ValueError as exc:
            st.error(f"Invalid restraint: {exc}")
            st.stop()
        su.files.remove_uploaded_files(clear_files, uploaded_files)
        if ui_state.memory_opt:
            su.improve_GPU_memory_use(runner)
            st.write("Running a one-sample kernel warm-up before the run")
        su.display_info(
            runner.structure, run_settings, runner.n_reflections, pawley_program
        )
        st.write("")
        st.write("")
        st.markdown("**Progress**")
        reporter.prepare_learning_rate()
        try:
            runner.run()
        except RuntimeError as exc:
            if is_out_of_memory_error(exc):
                st.error("GPU memory error! Reset GALLOP, then:")
                st.write(
                    "Try reducing number of particles, the number of reflections "
                    f"or use the '{MEMORY_OPT_LABEL}' option in Local "
                    "optimiser settings."
                )
                st.write("Error code below:")
                st.write("")
                st.text(str(exc))
            else:
                st.error("An unknown error occurred:")
                st.text(str(exc))
        except ValueError as exc:
            st.error("A configuration error occurred:")
            st.text(str(exc))

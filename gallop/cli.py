# gallop/cli.py
import subprocess
import sys
from importlib.resources import files

def main() -> None:
    """Launches the Streamlit app from within the package."""
    try:
        script_path = files('gallop').joinpath('gallop_streamlit.py')

    except (ModuleNotFoundError, FileNotFoundError):
        print("Error: Could not find the gallop_streamlit.py script inside the gallop package.", file=sys.stderr)
        print("Please ensure 'gallop' is installed correctly and the file was included.", file=sys.stderr)
        sys.exit(1)

    command = [sys.executable, "-m", "streamlit", "run", str(script_path)]
    print(f"Starting Gallop UI... (running: {' '.join(command)})")

    try:
        subprocess.run(command, check=True)
    except FileNotFoundError:
        print("Error: 'streamlit' command not found.", file=sys.stderr)
        print("Please make sure Streamlit is installed in your environment (`pip install streamlit`).", file=sys.stderr)
        sys.exit(1)
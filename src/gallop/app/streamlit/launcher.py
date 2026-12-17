"""Console launcher for the packaged GALLOP Streamlit application."""

import logging
import subprocess
import sys
from importlib.resources import files

logger = logging.getLogger(__name__)


def main() -> None:
    """Launch the packaged Streamlit application in a subprocess."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        script_path = files("gallop").joinpath("app/streamlit/main.py")
    except (ModuleNotFoundError, FileNotFoundError):
        logger.error(
            "Error: Could not find the Streamlit app main.py script inside the "
            "gallop package."
        )
        logger.error(
            "Please ensure 'gallop' is installed correctly and the file was included."
        )
        sys.exit(1)

    command = [sys.executable, "-m", "streamlit", "run", str(script_path)]
    logger.info("Starting Gallop UI... (running: %s)", " ".join(command))

    try:
        subprocess.run(command, check=True)
    except FileNotFoundError:
        logger.error("Error: 'streamlit' command not found.")
        logger.error(
            "Please make sure Streamlit is installed in your environment "
            "(`pip install streamlit`)."
        )
        sys.exit(1)
    except subprocess.CalledProcessError as exc:
        logger.error(
            "Error: Streamlit app launch failed with return code %s.", exc.returncode
        )
        sys.exit(1)

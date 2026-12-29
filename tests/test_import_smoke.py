"""Import-layout smoke tests."""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

CORE_MODULES = [
    "gallop",
    "gallop.core",
    "gallop.config",
    "gallop.config.request",
    "gallop.config.restraints",
    "gallop.config.settings",
    "gallop.errors",
    "gallop.api.results",
    "gallop.api.metadata",
    "gallop.optim.settings",
    "gallop.io.models",
    "gallop.io.registry",
    "gallop.core.chisqd",
    "gallop.core.intensities",
    "gallop.api.multigpu",
    "gallop.api.runner",
    "gallop.core.chisqd_inputs",
    "gallop.core.fragments",
    "gallop.core.geometry",
    "gallop.core.crystal",
    "gallop.core.restraints",
    "gallop.core.backends",
    "gallop.core.backends.cache",
    "gallop.core.backends.selector",
    "gallop.io",
    "gallop.io.cif",
    "gallop.io.dash",
    "gallop.io.gsas",
    "gallop.io.results",
    "gallop.io.shelx",
    "gallop.io.topas",
    "gallop.io.zmatrix",
    "gallop.report",
    "gallop.report.viz",
    "gallop.optim",
    "gallop.optim.local",
    "gallop.optim.permutation",
    "gallop.optim.schedules",
    "gallop.optim.seeding",
    "gallop.optim.swarm",
]


@pytest.mark.parametrize("module_name", CORE_MODULES)
def test_import_smoke_core_module(module_name: str, repo_root: Path) -> None:
    """Every non-UI core module imports and resolves inside this checkout."""
    module = importlib.import_module(module_name)
    module_file = getattr(module, "__file__", None)
    assert module_file is not None
    assert Path(module_file).resolve().is_relative_to(repo_root)


def test_import_smoke_gallop_resolves_inside_repo(repo_root: Path) -> None:
    """The shared venv's editable install must not shadow the checkout."""
    import gallop

    assert Path(gallop.__file__).resolve().is_relative_to(repo_root)
    assert gallop.__version__


def test_import_smoke_shipped_example_data_present(data_dir: Path) -> None:
    """`DATA_DIR` resolves from `gallop.__file__`, independent of the CWD."""
    assert (data_dir / "Verap.sdi").is_file()
    assert (data_dir / "Famotidine.sdi").is_file()
    assert (data_dir / "CURHOM_1.zmatrix").is_file()
    assert (data_dir / "FOGVIG03_1.zmatrix").is_file()


def test_import_smoke_synthetic_cifs_present(test_data_dir: Path) -> None:
    """Synthetic CIF fixtures are available and repo-owned."""
    assert (test_data_dir / "cif" / "synthetic_verap.cif").is_file()
    assert (test_data_dir / "cif" / "synthetic_famotidine.cif").is_file()


def test_import_gallop_is_headless_and_lazy(repo_root: Path) -> None:
    """Importing gallop stays lazy and core imports need no UI or Triton packages."""
    script = textwrap.dedent(
        """
        import sys
        from importlib.abc import MetaPathFinder

        BLOCKED = {
            "altair", "matplotlib", "mpld3", "pandas", "py3Dmol",
            "streamlit", "triton", "triton_windows",
        }

        class BlockOptionalDependencies(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in BLOCKED:
                    raise ModuleNotFoundError(f"blocked optional dependency: {fullname}")
                return None

        sys.meta_path.insert(0, BlockOptionalDependencies())
        sys.path.insert(0, "src")
        import gallop

        assert gallop.__version__
        assert "core" in dir(gallop)
        assert not any(name.startswith("gallop.") for name in sys.modules)

        from gallop import config, core, optim, report
        from gallop.config import RunSettings
        from gallop.core import chisqd, chisqd_inputs, geometry, intensities
        from gallop.core.backends import selector
        from gallop.core.crystal import Crystal
        from gallop.core.fragments import Fragment

        assert Crystal.__name__ == "Crystal"
        assert Fragment.__name__ == "Fragment"
        assert RunSettings().backend.backend == "auto"
        assert not any(name.split(".")[0] in BLOCKED for name in sys.modules)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_import_gallop_app_streamlit_is_headless_and_lazy(repo_root: Path) -> None:
    """Importing the Streamlit package and launcher needs no UI packages."""
    script = textwrap.dedent(
        """
        import sys
        from importlib.abc import MetaPathFinder

        BLOCKED = {
            "altair", "matplotlib", "mpld3", "pandas", "py3Dmol", "streamlit",
        }

        class BlockUIDependencies(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in BLOCKED:
                    raise ModuleNotFoundError(
                        f"blocked optional UI dependency: {fullname}"
                    )
                return None

        sys.meta_path.insert(0, BlockUIDependencies())
        sys.path.insert(0, "src")
        import gallop.app.streamlit as su
        from gallop.app.streamlit import launcher

        assert callable(launcher.main)
        assert {"results", "text", "sidebar", "sidebar_ui"} <= set(su.__all__)
        assert set(su.__all__) <= set(dir(su))
        assert "gallop.app.streamlit.sidebar_ui" not in sys.modules
        assert not any(name.split(".")[0] in BLOCKED for name in sys.modules)
        try:
            su.sidebar
        except ModuleNotFoundError:
            pass
        else:
            raise AssertionError("sidebar export should require Streamlit")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_optim_and_core_imports_avoid_pydantic_and_config(repo_root: Path) -> None:
    """Importing numerical core and optimiser modules neither loads pydantic nor config."""
    script = textwrap.dedent(
        """
        import sys
        from importlib.abc import MetaPathFinder

        BLOCKED = {"pydantic", "pydantic_settings", "gallop.config"}

        class BlockBoundary(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname in BLOCKED or fullname.startswith("pydantic."):
                    raise ModuleNotFoundError(f"blocked boundary import: {fullname}")
                return None

        sys.meta_path.insert(0, BlockBoundary())
        sys.path.insert(0, "src")
        from gallop.core import (
            chisqd,
            chisqd_inputs,
            crystal,
            fragments,
            geometry,
            intensities,
            restraints,
        )
        from gallop.optim import local, permutation, schedules, seeding, swarm

        assert callable(local.minimise)
        assert callable(local.find_learning_rate)
        assert callable(local.get_loss)
        assert "pydantic" not in sys.modules
        assert "gallop.config" not in sys.modules
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

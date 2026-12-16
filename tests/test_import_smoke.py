"""Phase 2.0 import-layout smoke tests."""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest

CORE_MODULES = [
    "gallop",
    "gallop.chi2",
    "gallop.intensities",
    "gallop.multiGPU",
    "gallop.tensor_prep",
    "gallop.z_matrix",
    "gallop.zm_to_cart",
    "gallop.structure",
    "gallop.files",
    "gallop.files.dash",
    "gallop.files.gsas",
    "gallop.files.shelx",
    "gallop.files.topas",
    "gallop.optim",
    "gallop.optim.local",
    "gallop.optim.permutation",
    "gallop.optim.restraints",
    "gallop.optim.swarm",
    "gallop.cli",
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

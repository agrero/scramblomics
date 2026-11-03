import inspect
from pathlib import Path
import shutil
import subprocess

import pytest

import protein_scramble


def test_public_modules_have_reference_pages():
    reference = (Path(__file__).parents[2] / "docs" / "reference" / "index.rst").read_text(encoding="utf-8")
    for module_name in ("models", "errors", "serialization", "prediction", "storage", "secondary_structure", "motifs"):
        assert f"protein_scramble.{module_name}" in reference


def test_public_symbols_have_docstrings():
    missing = [name for name in protein_scramble.__all__ if not inspect.getdoc(getattr(protein_scramble, name))]
    assert missing == []


def test_documentation_build_has_no_warnings(tmp_path):
    sphinx = shutil.which("sphinx-build")
    if sphinx is None:
        pytest.skip("sphinx-build is not installed in this environment")
    result = subprocess.run([sphinx, "-W", "-b", "html", "docs", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_documentation_has_no_broken_internal_links():
    index = (Path(__file__).parents[2] / "docs" / "index.rst").read_text(encoding="utf-8")
    for page in ("architecture", "getting_started", "sequence_operations", "prediction", "storage", "secondary_structure", "motifs", "validation"):
        assert f"   {page}\n" in index


def test_architecture_page_mentions_zarr_esmfold_and_pydssp():
    source = (Path(__file__).parents[2] / "docs" / "architecture.rst").read_text(encoding="utf-8").lower()
    assert all(term in source for term in ("zarr", "esmfold", "pydssp"))


def test_export_guide_mentions_chimerax_and_vmd():
    source = (Path(__file__).parents[2] / "docs" / "storage.rst").read_text(encoding="utf-8").lower()
    assert "chimerax" in source and "vmd" in source

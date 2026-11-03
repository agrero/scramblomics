import pytest

pytest.importorskip("pydssp", reason="install pydssp for real secondary-structure integration tests")

from tests.fixtures.pydssp_known import ALPHA_HELIX, BETA_SHEET
from protein_scramble.secondary_structure import annotate_backbone_batch


def test_pydssp_assigns_known_alpha_helix_fixture():
    result = annotate_backbone_batch(("alpha-helix",), ALPHA_HELIX[None, ...])[0]
    assert result.labels == "-HHHHHHHHHH-"


def test_pydssp_assigns_known_beta_sheet_fixture():
    result = annotate_backbone_batch(("beta-sheet",), BETA_SHEET[None, ...])[0]
    assert result.labels == "--E-------E-"

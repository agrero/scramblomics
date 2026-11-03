from pathlib import Path
import runpy


def test_documentation_examples_execute():
    runpy.run_path(str(Path(__file__).parents[2] / "docs" / "examples" / "basic.py"))


def test_documentation_examples_use_small_fixtures():
    source = (Path(__file__).parents[2] / "docs" / "examples" / "basic.py").read_text(encoding="utf-8")
    assert 'SequenceRecord("example", "ACDE")' in source
    assert "large" not in source.lower()

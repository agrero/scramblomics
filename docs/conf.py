from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

project = "protein-scramble"
author = "protein-scramble contributors"
release = "0.1.0"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
    "myst_parser",
    "sphinx_copybutton",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
html_theme = "furo"
nitpicky = True
nitpick_ignore = [
    ("py:data", "typing.Any"),
    ("py:data", "Ellipsis"),
    ("py:class", "numpy.ndarray"),
]
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True

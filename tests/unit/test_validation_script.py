import importlib.util
from pathlib import Path


_SCRIPT = Path(__file__).parents[2] / "scripts" / "validate_esmfold.py"
_SPEC = importlib.util.spec_from_file_location("validate_esmfold", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
parser = _MODULE.parser
validation_panel = _MODULE.validation_panel


def test_validation_panel_is_deterministic_and_spans_lengths():
    records = validation_panel((4, 9))
    assert [(record.sequence_id, len(record.sequence)) for record in records] == [
        ("validation-00-4", 4),
        ("validation-01-9", 9),
    ]
    assert records == validation_panel((4, 9))


def test_validation_parser_defaults_to_pinned_float32_settings():
    args = parser().parse_args([])
    assert args.devices == "auto"
    assert args.max_tokens == 512
    assert args.precision == "float32"
    assert args.num_recycles == 1
    assert args.chunk_size == 64

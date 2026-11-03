"""Stable, JSON-compatible serialization helpers for domain records."""

from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any, Mapping, TypeVar

T = TypeVar("T")


def to_dict(value: Any) -> Any:
    """Convert records and nested values to JSON-compatible Python values."""

    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {key: to_dict(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {key: to_dict(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_dict(item) for item in value]
    return value


def from_dict(record_type: type[T], value: dict[str, Any]) -> T:
    """Reconstruct a record from the output of :func:`to_dict`."""

    return record_type(**value)

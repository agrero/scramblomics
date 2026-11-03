"""Explicit comparison categories for retiring legacy behavior."""

from collections.abc import Mapping


def compare_legacy_behavior(
    legacy: Mapping[str, object], rewritten: Mapping[str, object]
) -> dict[str, tuple[str, ...]]:
    """Classify missing, added, unchanged, and changed record identifiers."""

    legacy_ids, rewritten_ids = set(legacy), set(rewritten)
    return {
        "missing_from_rewrite": tuple(sorted(legacy_ids - rewritten_ids)),
        "added_by_rewrite": tuple(sorted(rewritten_ids - legacy_ids)),
        "unchanged": tuple(sorted(identifier for identifier in legacy_ids & rewritten_ids if legacy[identifier] == rewritten[identifier])),
        "changed": tuple(sorted(identifier for identifier in legacy_ids & rewritten_ids if legacy[identifier] != rewritten[identifier])),
    }

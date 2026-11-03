"""Append-only JSON prediction manifest with resume semantics."""

import json
from pathlib import Path
from typing import Iterable

from .models import PredictionManifestEntry, PredictionStatus
from .serialization import from_dict, to_dict


class PredictionManifest:
    """Persist prediction statuses and model settings as JSON lines."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def entries(self) -> dict[str, PredictionManifestEntry]:
        """Read the latest entry for each record ID."""

        if not self.path.exists():
            return {}
        latest: dict[str, PredictionManifestEntry] = {}
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    entry = from_dict(PredictionManifestEntry, json.loads(line))
                    latest[entry.record_id] = entry
        return latest

    def pending(self, record_ids: Iterable[str]) -> tuple[str, ...]:
        """Return IDs not already recorded as successful."""

        latest = self.entries()
        return tuple(record_id for record_id in record_ids if latest.get(record_id, None) is None or latest[record_id].status is not PredictionStatus.SUCCESS)

    def append(self, entry: PredictionManifestEntry) -> None:
        """Append an entry, refusing to overwrite an existing success."""

        current = self.entries().get(entry.record_id)
        if current and current.status is PredictionStatus.SUCCESS:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(to_dict(entry), sort_keys=True) + "\n")

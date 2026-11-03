"""Small predictor benchmark summaries with optional GPU telemetry hooks."""

from time import perf_counter
from typing import Callable, Mapping

from .models import SequenceRecord
from .prediction import BatchPredictor, PredictionWorker


def benchmark_predictor(
    records: list[SequenceRecord] | tuple[SequenceRecord, ...],
    predictor_factory: Callable[[], BatchPredictor],
    *,
    device: str,
    max_tokens: int,
    telemetry: Mapping[str, float] | None = None,
) -> dict[str, float | None]:
    """Run a worker and return throughput, failure rate, and telemetry fields."""

    started = perf_counter()
    results = PredictionWorker(predictor_factory, device=device, max_tokens=max_tokens).predict(records)
    elapsed = max(perf_counter() - started, 1e-12)
    failures = sum(result.status.value == "failure" for result in results)
    telemetry = telemetry or {}
    return {
        "sequences_per_hour": len(records) / elapsed * 3600,
        "elapsed_seconds": elapsed,
        "failure_rate": failures / len(records) if records else 0.0,
        "gpu_utilization_percent": telemetry.get("gpu_utilization_percent"),
        "peak_vram_mb": telemetry.get("peak_vram_mb"),
    }

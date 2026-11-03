from protein_scramble import MockPredictor, SequenceRecord
from protein_scramble.benchmark import benchmark_predictor


def test_benchmark_records_throughput_vram_and_failure_metrics():
    metrics = benchmark_predictor(
        (SequenceRecord("s", "ACD"),), lambda: MockPredictor(), device="cpu", max_tokens=20,
        telemetry={"gpu_utilization_percent": 0.0, "peak_vram_mb": 0.0},
    )
    assert metrics["sequences_per_hour"] > 0
    assert metrics["failure_rate"] == 0.0
    assert metrics["peak_vram_mb"] == 0.0

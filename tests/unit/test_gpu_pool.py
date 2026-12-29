import time

import pytest

from protein_scramble import GPUWorkerPool, MockPredictor, PredictionStatus, SequenceRecord


def predictor_factory(device):
    return MockPredictor()


def slow_predictor_factory(device):
    class SlowPredictor:
        def predict_batch(self, records, requested_device):
            time.sleep(60)
            return MockPredictor().predict_batch(records, requested_device)

    return SlowPredictor()


def broken_predictor_factory(device):
    raise RuntimeError("intentional startup failure")


def test_gpu_worker_pool_uses_one_persistent_worker_for_a_device():
    records = (SequenceRecord("a", "ACD"), SequenceRecord("b", "EFG"))
    with GPUWorkerPool(("cpu",), predictor_factory, max_tokens=20) as pool:
        first = pool.predict(records[:1])
        second = pool.predict(records[1:])
    assert first[0].status is PredictionStatus.SUCCESS
    assert second[0].status is PredictionStatus.SUCCESS


def test_gpu_worker_pool_shards_one_request_across_all_devices():
    records = tuple(SequenceRecord(str(index), "ACD") for index in range(4))
    with GPUWorkerPool(("gpu0", "gpu1"), predictor_factory, max_tokens=20) as pool:
        results = pool.predict(records)
    assert [result.record_id for result in results] == [str(index) for index in range(4)]
    assert {result.metadata["device"] for result in results} == {"gpu0", "gpu1"}


def test_gpu_worker_pool_prediction_timeout_terminates_child():
    pool = GPUWorkerPool(("cpu",), slow_predictor_factory, max_tokens=20)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="remaining job time"):
            pool.predict_with_structures((SequenceRecord("slow", "ACD"),), timeout_seconds=0.2)
    finally:
        pool.close()
    assert time.monotonic() - started < 10
    assert all(not process.is_alive() for process in pool.processes)


def test_gpu_worker_pool_reports_worker_startup_failure():
    pool = GPUWorkerPool(("cpu",), broken_predictor_factory, max_tokens=20)
    try:
        with pytest.raises(RuntimeError, match="exited before returning"):
            pool.predict((SequenceRecord("broken", "ACD"),))
    finally:
        pool.close()

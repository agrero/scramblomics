from protein_scramble import GPUWorkerPool, MockPredictor, PredictionStatus, SequenceRecord


def predictor_factory(device):
    return MockPredictor()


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

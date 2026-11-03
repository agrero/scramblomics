from protein_scramble import MockPredictor, PredictionStatus, PredictionWorker, SequenceRecord


def test_worker_loads_model_once():
    calls = []
    predictor = MockPredictor()
    worker = PredictionWorker(lambda: (calls.append("loaded") or predictor), device="cpu", max_tokens=20)
    worker.predict([SequenceRecord("a", "ACD"), SequenceRecord("b", "EFG")])
    assert calls == ["loaded"]


def test_worker_routes_batch_to_requested_device():
    predictor = MockPredictor()
    PredictionWorker(lambda: predictor, device="cuda:2", max_tokens=20).predict([SequenceRecord("a", "ACD")])
    assert predictor.calls[0][0] == "cuda:2"


def test_worker_preserves_input_order_in_results():
    predictor = MockPredictor()
    records = [SequenceRecord("long", "A" * 8), SequenceRecord("short", "A" * 3)]
    results = PredictionWorker(lambda: predictor, device="cpu", max_tokens=8).predict(records)
    assert [result.record_id for result in results] == ["long", "short"]


class OOMPredictor(MockPredictor):
    def predict_batch(self, records, device):
        if len(records) > 1:
            raise RuntimeError("CUDA out of memory")
        return super().predict_batch(records, device)


def test_worker_retries_oom_with_smaller_batch():
    predictor = OOMPredictor()
    results = PredictionWorker(lambda: predictor, device="cuda:0", max_tokens=20).predict(
        [SequenceRecord("a", "ACD"), SequenceRecord("b", "EFG")]
    )
    assert all(result.status is PredictionStatus.SUCCESS for result in results)


class FailingPredictor(MockPredictor):
    def predict_batch(self, records, device):
        raise RuntimeError("bad input")


def test_worker_records_per_sequence_failure():
    results = PredictionWorker(lambda: FailingPredictor(), device="cpu", max_tokens=20).predict([SequenceRecord("a", "ACD")])
    assert results[0].status is PredictionStatus.FAILURE
    assert results[0].record_id == "a"


def test_mock_predictor_matches_predictor_interface():
    predictor = MockPredictor()
    result = predictor.predict_batch((SequenceRecord("a", "ACD"),), "cpu")
    assert result["a"].sequence_id == "a"

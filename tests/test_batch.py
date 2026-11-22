"""Protect paid batch runs from implicit retries and lost failure records."""

import json

from legal_doc_analyzer import batch
from legal_doc_analyzer.dataset import load_contracts
from legal_doc_analyzer.llm_baseline import LLMConfig
from legal_doc_analyzer.schema import Prediction, empty_fields, text_hash


def fake_limits():
    return {
        "parallel_limit": 3,
        "chat": {
            "session": {"remaining": 100},
            "week": {"remaining": 100},
            "rpm": {"limit": 1000000},
        },
        "daily_capacity": {"exhausted": False},
        "can_request": True,
    }


def fake_processor(calls):
    def process(contract, config, run_dir):
        calls.append(contract.document_id)
        prediction = Prediction(
            document_id=contract.document_id,
            input_sha256=text_hash(contract.text),
            backend="llm",
            fields=empty_fields(),
            model=config.model,
            prompt_sha256=batch.PROMPT_SHA256,
            implementation_sha256=batch.IMPLEMENTATION_HASH,
            error="example failure" if len(calls) == 1 else None,
        )
        record = {"prediction": prediction.model_dump(), "diagnostics": {}}
        batch._write_json(run_dir / "results" / f"{contract.document_id}.json", record)
        return record

    return process


def test_resume_never_resends_successes_or_failures(tiny_cuad, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(batch, "_limits", lambda config: fake_limits())
    monkeypatch.setattr(batch, "_process", fake_processor(calls))
    config = LLMConfig(api_key="not-a-real-key", model="test-model")
    run_dir = tmp_path / "run"
    first = batch.run_batch(tiny_cuad, run_dir, config, workers=1, rpm=1000000)
    assert first["processed"] == 3
    assert first["failed"] == 1
    assert first["status"] == "complete"
    assert len(json.loads((run_dir / "failures.json").read_text())) == 1
    second = batch.run_batch(tiny_cuad, run_dir, config, workers=1, rpm=1000000)
    assert len(calls) == 3
    assert second == first
    assert "not-a-real-key" not in (run_dir / "config.json").read_text()


def test_interrupted_request_is_remembered_instead_of_resent(
    tiny_cuad, tmp_path, monkeypatch
):
    calls = []
    run_dir = tmp_path / "run"
    (run_dir / "started").mkdir(parents=True)
    interrupted = load_contracts(tiny_cuad, "dev")[0].document_id
    batch._write_json(run_dir / "started" / f"{interrupted}.json", {})
    monkeypatch.setattr(batch, "_limits", lambda config: fake_limits())
    monkeypatch.setattr(batch, "_process", fake_processor(calls))
    result = batch.run_batch(
        tiny_cuad,
        run_dir,
        LLMConfig(api_key="test", model="test-model"),
        workers=1,
        rpm=1000000,
    )
    assert result["processed"] == 3
    assert interrupted not in calls
    records = batch._load_saved(run_dir)
    assert records[interrupted]["prediction"]["error"] == "interrupted_unknown_result"


def test_failed_generation_preserves_usage_for_budget_accounting(
    tiny_cuad, tmp_path, monkeypatch
):
    class FakeTransport:
        def __init__(self, path):
            self.diagnostics = {
                "finish_reason": "length",
                "usage": {"total_tokens": 123},
            }

    def fail(*args, **kwargs):
        raise ValueError("incomplete output")

    monkeypatch.setattr(batch, "_ObservedTransport", FakeTransport)
    monkeypatch.setattr(batch, "predict_llm", fail)
    (tmp_path / "results").mkdir()
    contract = load_contracts(tiny_cuad, "dev")[0]
    record = batch._process(
        contract, LLMConfig(api_key="test", model="test-model"), tmp_path
    )
    assert record["prediction"]["usage"]["total_tokens"] == 123
    assert "output_limit" in record["prediction"]["error"]

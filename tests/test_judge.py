"""Offline tests for LLM-as-a-Judge scoring, failures, checkpoints, and CLI."""

import hashlib
import json

import docx
import httpx
import pytest

from legal_doc_analyzer.judge import (
    JUDGE_PROMPT_SHA256,
    evaluate_with_judge,
    judge_config_from_environment,
)
from legal_doc_analyzer.llm_baseline import LLMConfig
from legal_doc_analyzer.pipeline.llm_client import (
    StructuredLLMClient,
    ground_quote_in_clause,
)
from legal_doc_analyzer.pipeline.models import (
    SUMMARY_FIELDS,
    AnalysisResult,
    ChatAnswer,
    ContractSummary,
    ExtractedField,
)
from legal_doc_analyzer.pipeline.parser import parse_contract
from legal_doc_analyzer.pipeline.segmenter import segment_contract
from legal_doc_analyzer.validation import PilotManifest
from legal_doc_analyzer.validation import main as validation_main


def _mock_judge_response(
    *,
    correctness: int = 5,
    completeness: int = 4,
    faithfulness: int = 5,
    passed: bool = True,
    reasoning: str = "Ответ подтверждён текстом договора.",
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "correctness": correctness,
                                "completeness": completeness,
                                "faithfulness": faithfulness,
                                "passed": passed,
                                "reasoning": reasoning,
                            },
                            ensure_ascii=False,
                        )
                    },
                }
            ]
        },
    )


@pytest.fixture
def sample_case(tmp_path):
    path = tmp_path / "sample.docx"
    document = docx.Document()
    document.add_paragraph("1.1. Цена договора 100 рублей.")
    document.save(path)
    parsed = parse_contract(path)
    clauses = segment_contract(parsed)
    citation = ground_quote_in_clause("100 рублей", clauses[0])
    checks = {key: {"present": False} for key in SUMMARY_FIELDS}
    checks["price"] = {
        "present": True,
        "evidence": [{"clause_id": "1.1", "quote": "100 рублей"}],
    }
    manifest = PilotManifest.model_validate(
        {
            "schema_version": 1,
            "annotation_status": "reviewed",
            "annotation_note": "Synthetic",
            "cases": [
                {
                    "document_id": "sample",
                    "file": "sample.docx",
                    "url": "synthetic://sample",
                    "source_page": "synthetic://test",
                    "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "text_sha256": parsed.text_sha256,
                    "fields": checks,
                    "risks": {
                        "unilateral_termination": None,
                        "auto_renewal": False,
                        "asymmetric_penalty": False,
                    },
                    "questions": [
                        {
                            "question_id": "price",
                            "question": "Какова цена?",
                            "present": True,
                            "evidence": [{"clause_id": "1.1", "quote": "100 рублей"}],
                            "answer_contains": ["100 рублей"],
                        },
                        {
                            "question_id": "court",
                            "question": "Какой суд?",
                            "present": False,
                        },
                    ],
                }
            ],
        }
    )
    fields = {
        key: ExtractedField(key=key, label=key, found=False) for key in SUMMARY_FIELDS
    }
    fields["price"] = ExtractedField(
        key="price", label="Цена", found=True, value="100 рублей", citations=[citation]
    )
    analysis = AnalysisResult(
        document=parsed,
        clauses=clauses,
        summary=ContractSummary(fields=fields),
        risks=[],
        model="offline",
    )
    record = {
        "document_id": "sample",
        "text_sha256": parsed.text_sha256,
        "analysis": analysis.model_dump(),
        "answers": {
            "price": ChatAnswer(
                question="Какова цена?",
                found=True,
                answer="Цена договора 100 рублей (п. 1.1).",
                citations=[citation],
                retrieved_clause_ids=["1.1"],
            ).model_dump(),
            "court": ChatAnswer(
                question="Какой суд?", found=False, answer="В документе не найдено."
            ).model_dump(),
        },
    }
    return manifest, record, tmp_path


def test_evaluate_with_judge_aggregates_all_targets_and_skips_null_risk(sample_case):
    manifest, record, data_dir = sample_case
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _mock_judge_response(correctness=5, completeness=4, faithfulness=5)

    client = StructuredLLMClient(
        LLMConfig(api_key="test-key", model="judge-model"),
        transport=httpx.MockTransport(respond),
    )
    checkpoint_dir = data_dir / "judge.checkpoints"
    report = evaluate_with_judge(
        manifest,
        [record],
        data_dir,
        client,
        targets=("chat", "summary_field", "risk"),
        checkpoint_dir=checkpoint_dir,
    )
    # 7 summary fields + 2 non-null risks + 2 chat questions = 11 calls
    assert len(calls) == 11
    assert report["judge_model"] == "judge-model"
    assert report["judge_prompt_sha256"] == JUDGE_PROMPT_SHA256
    assert report["partial"] is False
    assert report["overall"]["total_items"] == 11
    assert report["overall"]["evaluated_items"] == 11
    assert report["overall"]["failed_items"] == 0
    assert report["overall"]["pass_rate"] == 1.0
    assert report["overall"]["mean_correctness"] == 5.0
    assert report["overall"]["mean_completeness"] == 4.0
    assert set(report["by_target_type"]) == {"chat", "risk", "summary_field"}
    assert (checkpoint_dir / "sample.json").is_file()


def test_judge_counts_missing_predictions_and_http_errors_without_retries(sample_case):
    manifest, record, data_dir = sample_case
    record["answers"]["court"] = None
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(502, text="bad gateway")

    client = StructuredLLMClient(
        LLMConfig(api_key="test-key", model="judge-model"),
        transport=httpx.MockTransport(respond),
    )
    report = evaluate_with_judge(
        manifest, [record], data_dir, client, targets=("chat",)
    )
    # Missing answer ("court") is NOT sent to LLM; "price" gets 1 call that fails.
    assert len(calls) == 1
    assert report["overall"]["total_items"] == 2
    assert report["overall"]["failed_items"] == 2
    assert report["overall"]["pass_rate"] == 0.0
    assert report["overall"]["mean_overall"] is None


def test_judge_config_prefers_judge_env_overrides(monkeypatch):
    monkeypatch.setenv("NEURAL_DEEP_API_KEY", "base-key")
    monkeypatch.setenv("LLM_MODEL", "base-model")
    monkeypatch.setenv("JUDGE_LLM_MODEL", "strong-judge-model")
    monkeypatch.setenv("JUDGE_LLM_API_KEY", "judge-key")
    config = judge_config_from_environment()
    assert config.model == "strong-judge-model"
    assert config.api_key == "judge-key"


def test_validation_cli_judge_protects_existing_output(sample_case, monkeypatch):
    manifest, record, data_dir = sample_case
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    predictions_path = data_dir / "predictions.jsonl"
    predictions_path.write_text(
        json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    output_path = data_dir / "judge.json"

    monkeypatch.setenv("NEURAL_DEEP_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "judge-model")
    monkeypatch.setattr(
        "legal_doc_analyzer.validation.StructuredLLMClient",
        lambda config: StructuredLLMClient(
            config, transport=httpx.MockTransport(lambda req: _mock_judge_response())
        ),
    )
    argv = [
        "validation",
        "--manifest",
        str(manifest_path),
        "--data-dir",
        str(data_dir),
        "judge",
        "--predictions",
        str(predictions_path),
        "--targets",
        "chat",
        "--output",
        str(output_path),
    ]
    monkeypatch.setattr("sys.argv", argv)
    assert validation_main() == 0
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["overall"]["total_items"] == 2
    assert saved["overall"]["pass_rate"] == 1.0
    # Second run refuses to overwrite an existing paid judge output.
    assert validation_main() == 1


def test_wait_for_quota_polls_until_window_resets(monkeypatch):
    from legal_doc_analyzer import validation

    responses = iter(
        [
            {
                "daily_capacity": {"exhausted": False},
                "decision": {"can_request": False},
                "chat": {"session": {"remaining": 0}, "week": {"remaining": 100}},
            },
            {
                "daily_capacity": {"exhausted": False},
                "decision": {"can_request": True},
                "chat": {"session": {"remaining": 40}, "week": {"remaining": 100}},
            },
        ]
    )
    sleeps: list[float] = []
    monkeypatch.setattr(validation, "_fetch_limits", lambda config: next(responses))
    monkeypatch.setattr(
        validation.time, "sleep", lambda seconds: sleeps.append(seconds)
    )

    validation._wait_for_quota(
        LLMConfig(api_key="test-key", model="test-model"),
        min_remaining=16,
        poll_seconds=5.0,
    )
    assert sleeps == [5.0]

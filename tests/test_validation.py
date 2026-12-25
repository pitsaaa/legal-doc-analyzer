"""Check evaluation denominators, provenance, and annotation integrity offline."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import docx
import pytest

from legal_doc_analyzer.pipeline.llm_client import ground_quote_in_clause
from legal_doc_analyzer.pipeline.models import (
    SUMMARY_FIELDS,
    AnalysisResult,
    ChatAnswer,
    ContractSummary,
    ExtractedField,
)
from legal_doc_analyzer.pipeline.parser import parse_contract
from legal_doc_analyzer.pipeline.segmenter import segment_contract
from legal_doc_analyzer.validation import (
    PilotManifest,
    check_data,
    load_manifest,
    score,
)
from legal_doc_analyzer.validation import main as validation_main


@pytest.fixture
def pilot(tmp_path):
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
            "annotation_status": "draft",
            "annotation_note": "Synthetic",
            "cases": [
                {
                    "document_id": "sample",
                    "file": "sample.docx",
                    "url": "https://example.org/sample.docx",
                    "source_page": "https://example.org",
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
                answer="100 рублей",
                citations=[citation],
                retrieved_clause_ids=["1.1"],
            ).model_dump(),
            "court": ChatAnswer(
                question="Какой суд?", found=False, answer="В документе не найдено."
            ).model_dump(),
        },
    }
    return manifest, record, tmp_path


def test_score_supported_answers_and_partial_question_selection(pilot):
    manifest, record, _ = pilot
    result = score(manifest, [record])
    assert result["field_presence"]["f1"] == 1
    assert result["field_evidence_accuracy"] == 1
    assert result["answer_evidence_accuracy"] == 1
    assert result["answer_fact_accuracy"] == 1
    assert result["retrieval_hit_at_6"] == 1
    assert result["citation_verbatim_rate"] == 1
    assert result["risk_presence"]["f1"] is None
    assert result["partial"] is False
    del record["answers"]["court"]
    assert score(manifest, [record])["partial"] is True


def test_failures_are_counted_and_fact_match_is_not_just_presence(pilot):
    manifest, record, _ = pilot
    record["answers"]["price"]["answer"] = "200 рублей"
    result = score(manifest, [record])
    assert result["answer_fact_accuracy"] == 0.5
    assert result["answer_evidence_accuracy"] == 1
    record["analysis"] = None
    record["answers"] = {"price": None, "court": None}
    result = score(manifest, [record])
    assert result["failed_documents"] == 1
    assert result["field_presence"]["fn"] == 1
    assert result["field_evidence_accuracy"] == 0
    assert result["questions"] == 2
    assert result["answerable_accuracy"] == 0
    assert result["answer_fact_accuracy"] == 0


def test_duplicate_ids_and_wrong_provenance_are_rejected(pilot):
    manifest, record, _ = pilot
    with pytest.raises(ValueError, match="duplicate"):
        score(manifest, [record, record])
    record["text_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        score(manifest, [record])


def test_data_check_detects_source_changes_and_invalid_gold(pilot):
    manifest, _, data_dir = pilot
    assert check_data(manifest, data_dir)["questions"] == 2
    invalid = copy.deepcopy(manifest)
    invalid.cases[0].fields["price"].evidence[0].quote = "invented"
    with pytest.raises(ValueError, match="Invalid gold"):
        check_data(invalid, data_dir)
    (data_dir / "sample.docx").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Source hash"):
        check_data(manifest, data_dir)


def test_committed_manifest_is_draft_and_has_answerable_and_absent_cases():
    manifest = load_manifest(Path(__file__).parents[1] / "data/ru-pilot.json")
    assert manifest.annotation_status == "draft"
    assert any(q.present for c in manifest.cases for q in c.questions)
    assert any(not q.present for c in manifest.cases for q in c.questions)


def test_runner_saves_checkpoints_and_refuses_to_repeat_existing_run(
    pilot, monkeypatch
):
    manifest, record, data_dir = pilot
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    output = data_dir / "predictions.jsonl"
    calls = []

    def analyze(path):
        calls.append("analyze")
        assert path == data_dir / "sample.docx"
        return SimpleNamespace(result=AnalysisResult.model_validate(record["analysis"]))

    def ask(question, analyzed):
        calls.append("ask")
        assert question == "Какова цена?"
        return ChatAnswer.model_validate(record["answers"]["price"])

    monkeypatch.setattr(
        "legal_doc_analyzer.validation.ContractAnalyzer.from_environment",
        lambda: SimpleNamespace(analyze_file=analyze, ask=ask),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "validation",
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "run",
            "--document-id",
            "sample",
            "--question-id",
            "price",
            "--output",
            str(output),
        ],
    )
    assert validation_main() == 0
    assert calls == ["analyze", "ask"]
    saved = json.loads(output.read_text())
    assert saved["answers"]["price"]["found"] is True
    checkpoint = output.with_suffix(".checkpoints") / "sample.json"
    assert json.loads(checkpoint.read_text())["analysis"] == record["analysis"]
    assert validation_main() == 1
    assert calls == ["analyze", "ask"]


def test_local_source_prepare_verifies_existing_and_errors_when_missing(
    pilot, monkeypatch, tmp_path
):
    manifest, _, data_dir = pilot
    local_manifest = copy.deepcopy(manifest)
    local_manifest.cases[0].url = "local://zakupki/sample.docx"
    manifest_path = data_dir / "local-manifest.json"
    manifest_path.write_text(local_manifest.model_dump_json(), encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        [
            "validation",
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "prepare",
        ],
    )
    assert validation_main() == 0

    empty_dir = tmp_path / "missing_local"
    monkeypatch.setattr(
        "sys.argv",
        [
            "validation",
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(empty_dir),
            "prepare",
        ],
    )
    assert validation_main() == 1


def test_real_50_contract_dev_and_test_manifests_are_disjoint_and_complete():
    data_dir = Path(__file__).parents[1] / "data"
    dev = load_manifest(data_dir / "ru-dev-15.json")
    test = load_manifest(data_dir / "ru-test-35.json")

    assert len(dev.cases) == 15
    assert len(test.cases) == 35
    dev_ids = {case.document_id for case in dev.cases}
    test_ids = {case.document_id for case in test.cases}
    assert dev_ids.isdisjoint(test_ids)
    assert {case.file for case in dev.cases}.isdisjoint(
        {case.file for case in test.cases}
    )

    all_cases = [*dev.cases, *test.cases]
    assert len(all_cases) == 50
    assert all(not case.url.startswith("synthetic://") for case in all_cases)
    assert sum(len(case.questions) for case in all_cases) == 200

    for split in (dev, test):
        for risk_key in (
            "unilateral_termination",
            "auto_renewal",
            "asymmetric_penalty",
        ):
            labels = [case.risks[risk_key] for case in split.cases]
            assert True in labels, f"Missing positive {risk_key}"
            assert False in labels, f"Missing negative {risk_key}"
        assert any(
            not check.present for case in split.cases for check in case.fields.values()
        )
        assert any(q.present for case in split.cases for q in case.questions)
        assert any(not q.present for case in split.cases for q in case.questions)

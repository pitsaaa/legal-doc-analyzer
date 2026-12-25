"""Offline unit and integration tests for RAG retrieval metrics."""

import json
from pathlib import Path

import pytest

from legal_doc_analyzer.rag_metrics import (
    RetrievalObservation,
    evaluate_retrieval,
    score_retrieval_observations,
)
from legal_doc_analyzer.synthetic_data import build_synthetic_manifest_dict
from legal_doc_analyzer.validation import PilotManifest
from legal_doc_analyzer.validation import main as validation_main


def test_score_retrieval_observations_exact_accuracy_precision_recall_f1_mrr():
    observations = [
        # Rank 1 hit, 1/1 expected found at K=1
        RetrievalObservation(
            document_id="doc-a",
            item_id="q1",
            query="цена",
            expected_clause_ids=("1.2",),
            retrieved_clause_ids=("1.2", "1.1", "2.1"),
        ),
        # Rank 2 hit (with duplicate retrieved ID), 2 expected: 1 hit, 1 missed
        RetrievalObservation(
            document_id="doc-a",
            item_id="q2",
            query="неустойка",
            expected_clause_ids=("3.1", "3.2"),
            retrieved_clause_ids=("2.1", "3.1", "3.1", "4.1"),
        ),
        # Complete miss (empty retrieval counts honestly in denominator)
        RetrievalObservation(
            document_id="doc-b",
            item_id="q3",
            query="суд",
            expected_clause_ids=("5.1",),
            retrieved_clause_ids=(),
        ),
    ]
    report = score_retrieval_observations(observations, k_values=(1, 3))
    assert report["queries"] == 3
    # MRR = (1.0 + 0.5 + 0.0) / 3 = 0.5
    assert report["mrr"] == 0.5

    at_1 = report["at_k"]["1"]
    assert at_1["accuracy"] == pytest.approx(1 / 3, abs=1e-5)
    assert at_1["precision"] == pytest.approx(1 / 3, abs=1e-5)
    assert at_1["recall"] == pytest.approx(1 / 3, abs=1e-5)
    assert at_1["f1"] == pytest.approx(1 / 3, abs=1e-5)

    at_3 = report["at_k"]["3"]
    assert at_3["accuracy"] == pytest.approx(2 / 3, abs=1e-5)
    # q1 recall=1.0, q2 recall=0.5, q3 recall=0.0 -> macro recall = 0.5
    assert at_3["recall"] == 0.5
    # micro TP = 2, micro expected = 4 -> micro recall = 0.5
    assert at_3["micro_recall"] == 0.5
    # micro retrieved in top-3 (deduped): q1 has 3, q2 has 3 (2.1,3.1,4.1), q3 has 0
    assert at_3["micro_precision"] == pytest.approx(2 / 6, abs=1e-5)
    assert set(report["per_document"]) == {"doc-a", "doc-b"}
    assert len(report["per_query"]) == 3


def test_score_retrieval_observations_empty_returns_null_ratios():
    report = score_retrieval_observations([], k_values=(1, 3, 6))
    assert report["queries"] == 0
    assert report["mrr"] is None
    assert report["at_k"]["6"]["accuracy"] is None
    assert report["at_k"]["6"]["f1"] is None


def test_evaluate_retrieval_and_cli_eval_rag_on_synthetic_set(tmp_path, monkeypatch):
    data_dir = tmp_path / "ru_synthetic"
    manifest_dict = build_synthetic_manifest_dict(data_dir)
    manifest_path = tmp_path / "ru-synthetic.json"
    manifest_path.write_text(
        json.dumps(manifest_dict, ensure_ascii=False), encoding="utf-8"
    )
    manifest = PilotManifest.model_validate(manifest_dict)

    direct = evaluate_retrieval(manifest, data_dir, top_k=6)
    assert direct["documents"] == 5
    assert direct["partial"] is False
    assert direct["questions"]["queries"] == 18
    assert direct["questions"]["at_k"]["6"]["recall"] == 1.0
    assert direct["fields"]["queries"] > 0

    output = tmp_path / "rag-report.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "validation",
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "eval-rag",
            "--document-id",
            "synth-it-services-risks",
            "--output",
            str(output),
        ],
    )
    assert validation_main() == 0
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["partial"] is True
    assert saved["documents"] == 1
    assert saved["questions"]["queries"] == 4
    assert Path(output).is_file()

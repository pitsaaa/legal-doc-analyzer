"""Test scoring with multi-span annotations, repeated words and missing runs."""

import pytest

from legal_doc_analyzer.dataset import Contract
from legal_doc_analyzer.evaluation import evaluate
from legal_doc_analyzer.schema import Prediction, Span, empty_fields, text_hash


def example():
    text = "Alpha Beta Alpha"
    gold = empty_fields()
    gold["parties"] = [
        Span(text="Alpha", start=0, end=5),
        Span(text="Alpha", start=11, end=16),
    ]
    contract = Contract("id", "hidden filename", text, gold)
    predicted = empty_fields()
    predicted["parties"] = [Span(text="Alpha Beta", start=0, end=10)]
    prediction = Prediction(
        document_id="id",
        input_sha256=text_hash(text),
        backend="regex",
        fields=predicted,
    )
    return contract, prediction


def test_token_positions_distinguish_repeated_words_and_multiple_spans():
    contract, prediction = example()
    report = evaluate([contract], [prediction])
    metric = report["per_field"]["parties"]["token_span"]
    assert metric == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "tp": 1,
        "fp": 1,
        "fn": 1,
    }
    assert report["overall"]["positive_span_exact_match"] == 0


def test_perfect_prediction_has_full_recall_and_exact_match():
    contract, prediction = example()
    prediction.fields = contract.gold
    report = evaluate([contract], [prediction])
    assert report["overall"]["token_span"]["f1"] == 1
    assert report["overall"]["span_exact_match"] == 1


def test_failed_documents_count_as_empty_instead_of_disappearing():
    contract, prediction = example()
    prediction.fields = empty_fields()
    prediction.error = "HTTP 429"
    report = evaluate([contract], [prediction])
    assert report["failed_documents"] == 1
    assert report["overall"]["token_span"]["fn"] == 2


def test_evaluation_rejects_missing_duplicate_and_wrong_input_predictions():
    contract, prediction = example()
    with pytest.raises(ValueError, match="ids do not match"):
        evaluate([contract], [])
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate([contract], [prediction, prediction])
    prediction.input_sha256 = "wrong"
    with pytest.raises(ValueError, match="hash"):
        evaluate([contract], [prediction])

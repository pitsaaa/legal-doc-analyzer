"""Document-level span evaluation, independent of the prediction backend."""

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any

from legal_doc_analyzer.dataset import Contract
from legal_doc_analyzer.schema import FIELDS, Prediction, Span, text_hash

__all__ = ["evaluate"]


@dataclass
class _Counts:
    token_tp: int = 0
    token_fp: int = 0
    token_fn: int = 0
    presence_tp: int = 0
    presence_fp: int = 0
    presence_fn: int = 0
    exact: int = 0
    positive_exact: int = 0
    positive: int = 0
    total: int = 0

    def add(self, other: "_Counts") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def metrics(self) -> dict[str, Any]:
        return {
            "token_span": _prf(self.token_tp, self.token_fp, self.token_fn),
            "presence": _prf(self.presence_tp, self.presence_fp, self.presence_fn),
            "span_exact_match": self.exact / self.total if self.total else 0,
            "positive_span_exact_match": (
                self.positive_exact / self.positive if self.positive else 0
            ),
            "positive_cases": self.positive,
            "cases": self.total,
        }


def _prf(tp: int, fp: int, fn: int) -> dict[str, int | float]:
    return {
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn) if tp + fn else 0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _token_ids(spans: list[Span], starts: list[int], ends: list[int]) -> set[int]:
    ids: set[int] = set()
    for span in spans:
        # A token belongs to a span if their character intervals intersect.
        ids.update(range(bisect_right(ends, span.start), bisect_left(starts, span.end)))
    return ids


def _score_field(
    predicted: list[Span], gold: list[Span], starts: list[int], ends: list[int]
) -> _Counts:
    predicted_tokens = _token_ids(predicted, starts, ends)
    gold_tokens = _token_ids(gold, starts, ends)
    exact = {(span.start, span.end) for span in predicted} == {
        (span.start, span.end) for span in gold
    }
    return _Counts(
        token_tp=len(predicted_tokens & gold_tokens),
        token_fp=len(predicted_tokens - gold_tokens),
        token_fn=len(gold_tokens - predicted_tokens),
        presence_tp=int(bool(predicted) and bool(gold)),
        presence_fp=int(bool(predicted) and not gold),
        presence_fn=int(not predicted and bool(gold)),
        exact=int(exact),
        positive_exact=int(exact and bool(gold)),
        positive=int(bool(gold)),
        total=1,
    )


def evaluate(
    contracts: list[Contract], predictions: list[Prediction]
) -> dict[str, Any]:
    """Score exactly the requested documents; failed predictions count as empty.

    Token positions, rather than word strings, distinguish repeated words.
    This is a local diagnostic metric, not the official CUAD AUPR evaluator.
    """
    if not contracts:
        raise ValueError("Cannot evaluate an empty dataset")
    indexed = {prediction.document_id: prediction for prediction in predictions}
    if len(indexed) != len(predictions):
        raise ValueError("Duplicate prediction document ids")
    if set(indexed) != {contract.document_id for contract in contracts}:
        raise ValueError("Prediction ids do not match the selected split/limit")
    runs = {
        (p.backend, p.model, p.prompt_sha256, p.implementation_sha256)
        for p in predictions
    }
    if len(runs) != 1:
        raise ValueError("Cannot mix different backends, models or prompts")
    by_field = {name: _Counts() for name in FIELDS}
    total = _Counts()
    for contract in contracts:
        prediction = indexed[contract.document_id]
        if prediction.input_sha256 != text_hash(contract.text):
            raise ValueError("Prediction text hash differs from dataset text")
        tokens = list(re.finditer(r"\w+", contract.text))
        starts = [token.start() for token in tokens]
        ends = [token.end() for token in tokens]
        for name in FIELDS:
            spans = prediction.fields[name]
            if prediction.error and spans:
                raise ValueError("Failed predictions must contain empty fields")
            if any(contract.text[span.start : span.end] != span.text for span in spans):
                raise ValueError("Prediction has an ungrounded quote")
            counts = _score_field(spans, contract.gold[name], starts, ends)
            by_field[name].add(counts)
            total.add(counts)
    backend, model, prompt_hash, implementation_hash = next(iter(runs))
    return {
        "backend": backend,
        "model": model,
        "prompt_sha256": prompt_hash,
        "implementation_sha256": implementation_hash,
        "documents": len(contracts),
        "failed_documents": sum(p.error is not None for p in predictions),
        "validation_warnings": sum(len(p.warnings) for p in predictions),
        "metric": "micro token-position span overlap; tokenizer=Unicode \\w+",
        "overall": total.metrics(),
        "per_field": {name: counts.metrics() for name, counts in by_field.items()},
        "usage": {
            name: sum(p.usage.get(name, 0) for p in predictions)
            for name in {key for p in predictions for key in p.usage}
        },
    }

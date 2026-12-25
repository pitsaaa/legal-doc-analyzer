"""Offline RAG retrieval metrics: Accuracy (Hit@K), Precision, Recall, F1, MRR."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from legal_doc_analyzer.pipeline.models import SUMMARY_FIELDS
from legal_doc_analyzer.pipeline.parser import parse_contract
from legal_doc_analyzer.pipeline.retriever import (
    ClauseIndex,
    Embedder,
    build_embedder_from_env,
)
from legal_doc_analyzer.pipeline.segmenter import segment_contract

if TYPE_CHECKING:
    from legal_doc_analyzer.validation import PilotManifest

__all__ = [
    "RetrievalObservation",
    "evaluate_retrieval",
    "score_retrieval_observations",
]


@dataclass(frozen=True)
class RetrievalObservation:
    """One retrieval query with its expected gold clause IDs and ranked output."""

    document_id: str
    item_id: str
    query: str
    expected_clause_ids: tuple[str, ...]
    retrieved_clause_ids: tuple[str, ...]


def _ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _harmonic_mean(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or (precision + recall) == 0:
        return 0.0 if (precision is not None and recall is not None) else None
    return round(2.0 * precision * recall / (precision + recall), 6)


def _dedupe_preserve_order(items: tuple[str, ...]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _score_subset(
    observations: list[RetrievalObservation],
    k_values: tuple[int, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not observations:
        empty_at_k = {
            str(k): {
                "k": k,
                "accuracy": None,
                "hit_rate": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "micro_precision": None,
                "micro_recall": None,
                "micro_f1": None,
            }
            for k in k_values
        }
        return {"queries": 0, "mrr": None, "at_k": empty_at_k}, []

    per_item: list[dict[str, Any]] = []
    reciprocal_ranks: list[float] = []

    hits_count: dict[int, int] = {k: 0 for k in k_values}
    sum_precision: dict[int, float] = {k: 0.0 for k in k_values}
    sum_recall: dict[int, float] = {k: 0.0 for k in k_values}
    sum_f1: dict[int, float] = {k: 0.0 for k in k_values}
    micro_tp: dict[int, int] = {k: 0 for k in k_values}
    micro_retrieved: dict[int, int] = {k: 0 for k in k_values}
    micro_expected: dict[int, int] = {k: 0 for k in k_values}

    for obs in observations:
        expected = set(obs.expected_clause_ids)
        retrieved = _dedupe_preserve_order(obs.retrieved_clause_ids)
        first_rank: int | None = None
        for rank, clause_id in enumerate(retrieved, start=1):
            if clause_id in expected:
                first_rank = rank
                break
        rr = 1.0 / first_rank if first_rank is not None else 0.0
        reciprocal_ranks.append(rr)

        item_hits: dict[str, bool] = {}
        item_precision: dict[str, float] = {}
        item_recall: dict[str, float] = {}
        item_f1: dict[str, float] = {}
        for k in k_values:
            top_slice = retrieved[:k]
            tp = sum(1 for clause_id in top_slice if clause_id in expected)
            hit = tp > 0
            prec = tp / len(top_slice) if top_slice else 0.0
            rec = tp / len(expected) if expected else 0.0
            f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

            hits_count[k] += int(hit)
            sum_precision[k] += prec
            sum_recall[k] += rec
            sum_f1[k] += f1
            micro_tp[k] += tp
            micro_retrieved[k] += len(top_slice)
            micro_expected[k] += len(expected)

            key = str(k)
            item_hits[key] = hit
            item_precision[key] = round(prec, 6)
            item_recall[key] = round(rec, 6)
            item_f1[key] = round(f1, 6)

        per_item.append(
            {
                "document_id": obs.document_id,
                "item_id": obs.item_id,
                "query": obs.query,
                "expected_clause_ids": list(obs.expected_clause_ids),
                "retrieved_clause_ids": retrieved,
                "first_relevant_rank": first_rank,
                "reciprocal_rank": round(rr, 6),
                "hit_at_k": item_hits,
                "precision_at_k": item_precision,
                "recall_at_k": item_recall,
                "f1_at_k": item_f1,
            }
        )

    total = len(observations)
    at_k: dict[str, Any] = {}
    for k in k_values:
        hit_rate = _ratio(hits_count[k], total)
        macro_p = _ratio(sum_precision[k], total)
        macro_r = _ratio(sum_recall[k], total)
        macro_f1 = _ratio(sum_f1[k], total)
        micro_p = _ratio(micro_tp[k], micro_retrieved[k])
        micro_r = _ratio(micro_tp[k], micro_expected[k])
        at_k[str(k)] = {
            "k": k,
            "accuracy": hit_rate,
            "hit_rate": hit_rate,
            "precision": macro_p,
            "recall": macro_r,
            "f1": macro_f1,
            "harmonic_f1": _harmonic_mean(macro_p, macro_r),
            "micro_precision": micro_p,
            "micro_recall": micro_r,
            "micro_f1": _harmonic_mean(micro_p, micro_r),
        }

    summary = {
        "queries": total,
        "mrr": _ratio(sum(reciprocal_ranks), total),
        "at_k": at_k,
    }
    return summary, per_item


def score_retrieval_observations(
    observations: list[RetrievalObservation],
    *,
    k_values: tuple[int, ...] = (1, 3, 6),
    include_details: bool = True,
) -> dict[str, Any]:
    """Compute Accuracy (Hit@K), Precision@K, Recall@K, F1@K, and MRR."""
    ordered_ks = tuple(sorted(set(k_values)))
    if not ordered_ks or ordered_ks[0] < 1:
        raise ValueError("k_values must contain positive integers")
    overall, per_query = _score_subset(observations, ordered_ks)
    by_doc: dict[str, list[RetrievalObservation]] = defaultdict(list)
    for obs in observations:
        by_doc[obs.document_id].append(obs)
    per_document = {
        doc_id: _score_subset(doc_obs, ordered_ks)[0]
        for doc_id, doc_obs in sorted(by_doc.items())
    }
    result: dict[str, Any] = {
        **overall,
        "per_document": per_document,
    }
    if include_details:
        result["per_query"] = per_query
    return result


def evaluate_retrieval(
    manifest: PilotManifest,
    data_dir: Path,
    *,
    top_k: int = 6,
    k_values: tuple[int, ...] = (1, 3, 6),
    embedder: Embedder | None = None,
    document_id: str | None = None,
) -> dict[str, Any]:
    """Run offline retrieval evaluation across manifest documents without LLM calls."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    effective_ks = tuple(sorted({k for k in k_values if k <= top_k} | {top_k}))
    cases = [
        case
        for case in manifest.cases
        if document_id is None or case.document_id == document_id
    ]
    if not cases:
        raise ValueError(f"Unknown document ID: {document_id}")

    active_embedder = embedder or build_embedder_from_env()
    question_obs: list[RetrievalObservation] = []
    field_obs: list[RetrievalObservation] = []
    clause_counts: dict[str, int] = {}

    for case in cases:
        path = data_dir / case.file
        parsed = parse_contract(path)
        if parsed.text_sha256 != case.text_sha256:
            raise ValueError(f"Parsed text changed: {case.document_id}")
        clauses = segment_contract(parsed)
        clause_counts[case.document_id] = len(clauses)
        index = ClauseIndex(clauses, embedder=active_embedder)

        for question in case.questions:
            if not question.present:
                continue
            retrieved = index.search(question.question, top_k=top_k)
            question_obs.append(
                RetrievalObservation(
                    document_id=case.document_id,
                    item_id=question.question_id,
                    query=question.question,
                    expected_clause_ids=tuple(
                        dict.fromkeys(e.clause_id for e in question.evidence)
                    ),
                    retrieved_clause_ids=tuple(r.clause.unique_id for r in retrieved),
                )
            )

        for field_key, check in case.fields.items():
            if not check.present:
                continue
            query = SUMMARY_FIELDS[field_key]
            retrieved = index.search(query, top_k=top_k)
            field_obs.append(
                RetrievalObservation(
                    document_id=case.document_id,
                    item_id=field_key,
                    query=query,
                    expected_clause_ids=tuple(
                        dict.fromkeys(e.clause_id for e in check.evidence)
                    ),
                    retrieved_clause_ids=tuple(r.clause.unique_id for r in retrieved),
                )
            )

    return {
        "annotation_status": manifest.annotation_status,
        "embedder": type(active_embedder).__name__,
        "top_k": top_k,
        "documents": len(cases),
        "total_documents": len(manifest.cases),
        "partial": len(cases) != len(manifest.cases),
        "clauses_per_document": clause_counts,
        "questions": score_retrieval_observations(
            question_obs, k_values=effective_ks, include_details=True
        ),
        "fields": score_retrieval_observations(
            field_obs, k_values=effective_ks, include_details=False
        ),
    }

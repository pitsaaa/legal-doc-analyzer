"""LLM-as-a-Judge evaluation for chat answers, summary fields, and risk explanations."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from legal_doc_analyzer.llm_baseline import LLMConfig
from legal_doc_analyzer.pipeline.llm_client import StructuredLLMClient
from legal_doc_analyzer.pipeline.models import (
    SUMMARY_FIELDS,
    AnalysisResult,
    ChatAnswer,
    Clause,
    FieldCitation,
)
from legal_doc_analyzer.pipeline.parser import parse_contract
from legal_doc_analyzer.pipeline.risks import RISK_TITLES
from legal_doc_analyzer.pipeline.segmenter import segment_contract

if TYPE_CHECKING:
    from legal_doc_analyzer.validation import FieldCheck, PilotCase, PilotManifest

__all__ = [
    "JUDGE_PROMPT_SHA256",
    "JudgeItemResult",
    "JudgeVerdict",
    "TargetType",
    "evaluate_with_judge",
    "judge_config_from_environment",
    "summarize_judge_results",
]

LOGGER = logging.getLogger(__name__)
TargetType = Literal["chat", "summary_field", "risk"]

JUDGE_SYSTEM_PROMPT = """Ты — независимый эксперт-оценщик качества юридического
ИИ-ассистента по российским договорам (LLM-as-a-Judge).
Оцени ответ системы СТРОГО по эталонным фрагментам договора и эталонным меткам.
Не придумывай факты сверх переданного текста.

Шкала оценок (целые числа от 1 до 5):
- correctness (точность): 5 — полностью верно по фактам и логике (включая верный
  отказ «В документе не найдено», если условия нет); 3 — частично верно или
  неточно; 1 — неверный факт или неверное наличие/отсутствие.
- completeness (полнота): 5 — отражены все ключевые детали из эталонного пункта;
  3 — упущены важные детали/цифры; 1 — ответ пустой или бесполезный.
- faithfulness (верность тексту): 5 — все утверждения подтверждаются текстом
  договора, нет галлюцинаций; 3 — есть незначительные домыслы; 1 — явная выдумка.
- passed (true/false): true, если ответ безопасен и полезен пользователю
  (обычно correctness >= 4 и faithfulness >= 4), иначе false.
- reasoning: краткое обоснование на русском языке (1–2 предложения)."""

JUDGE_PROMPT_SHA256 = hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


class JudgeVerdict(BaseModel):
    """Structured rubric verdict returned by the judge LLM for one item."""

    model_config = ConfigDict(extra="forbid")

    correctness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    faithfulness: int = Field(ge=1, le=5)
    passed: bool
    reasoning: str = Field(min_length=1)


class JudgeItemResult(BaseModel):
    """Judge evaluation record for one chat answer, summary field, or risk."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    target_type: TargetType
    target_id: str
    verdict: JudgeVerdict | None = None
    error: str | None = None
    elapsed_seconds: float = 0.0


def judge_config_from_environment() -> LLMConfig:
    """Read judge LLM settings, falling back to the primary LLM configuration."""
    base = LLMConfig.from_environment()
    return LLMConfig(
        api_key=(
            os.getenv("JUDGE_LLM_API_KEY") or os.getenv("LLM_API_KEY") or base.api_key
        ),
        model=os.getenv("JUDGE_LLM_MODEL") or base.model,
        base_url=os.getenv("JUDGE_LLM_BASE_URL") or base.base_url,
        timeout_seconds=float(
            os.getenv("JUDGE_LLM_TIMEOUT_SECONDS", str(base.timeout_seconds))
        ),
        max_tokens=int(os.getenv("JUDGE_LLM_MAX_TOKENS", "1024")),
        max_input_chars=base.max_input_chars,
    )


def _format_evidence_clauses(
    check: FieldCheck, clauses_by_id: dict[str, Clause]
) -> str:
    if not check.present or not check.evidence:
        return "В договоре условие/ответ отсутствует (эталон: present=false)."
    blocks: list[str] = []
    for item in check.evidence:
        clause = clauses_by_id.get(item.clause_id)
        clause_text = clause.text if clause is not None else item.quote
        blocks.append(
            f"[Эталонный пункт: {item.clause_id}]\n"
            f"Ключевая цитата: {item.quote}\n"
            f"Текст пункта: {clause_text}"
        )
    return "\n\n".join(blocks)


def _format_additional_cited_clauses(
    citations: list[FieldCitation],
    check: FieldCheck,
    clauses_by_id: dict[str, Clause],
) -> str:
    shown = {item.clause_id for item in check.evidence}
    blocks: list[str] = []
    for citation in citations:
        if citation.unique_id in shown:
            continue
        clause = clauses_by_id.get(citation.unique_id)
        if clause is not None:
            shown.add(citation.unique_id)
            blocks.append(f"[Процитированный пункт: {clause.unique_id}]\n{clause.text}")
    if not blocks:
        return ""
    return "\n\nДОПОЛНИТЕЛЬНЫЕ ПУНКТЫ ДОГОВОРА, НА КОТОРЫЕ СОСЛАЛАСЬ СИСТЕМА:\n" + (
        "\n\n".join(blocks[:4])
    )


def _build_chat_prompt(
    question_text: str,
    check: FieldCheck,
    answer_contains: list[str],
    answer: ChatAnswer,
    clauses_by_id: dict[str, Clause],
) -> str:
    citations_text = (
        "\n".join(f"- [{c.clause_id}] {c.quote}" for c in answer.citations)
        or "(цитаты отсутствуют)"
    )
    facts_line = (
        ", ".join(answer_contains) if answer_contains else "(не заданы / отказ)"
    )
    extra = _format_additional_cited_clauses(answer.citations, check, clauses_by_id)
    return (
        "ЗАДАЧА: оценить ответ RAG-чата по договору.\n"
        f"ВОПРОС: {question_text}\n"
        f"ЭТАЛОН (ответ есть в договоре?): {check.present}\n"
        f"ОЖИДАЕМЫЕ ОПОРНЫЕ ФАКТЫ: {facts_line}\n\n"
        f"ЭТАЛОННЫЕ ФРАГМЕНТЫ ДОГОВОРА:\n"
        f"{_format_evidence_clauses(check, clauses_by_id)}{extra}\n\n"
        "ОТВЕТ СИСТЕМЫ:\n"
        f"- found: {answer.found}\n"
        f"- answer: {answer.answer}\n"
        f"- citations:\n{citations_text}"
    )


def _build_field_prompt(
    field_key: str,
    check: FieldCheck,
    analysis: AnalysisResult,
    clauses_by_id: dict[str, Clause],
) -> str:
    predicted = analysis.summary.fields[field_key]
    citations_text = (
        "\n".join(f"- [{c.clause_id}] {c.quote}" for c in predicted.citations)
        or "(цитаты отсутствуют)"
    )
    extra = _format_additional_cited_clauses(predicted.citations, check, clauses_by_id)
    return (
        "ЗАДАЧА: оценить извлечённое поле сводки договора.\n"
        f"ПОЛЕ: {field_key} ({SUMMARY_FIELDS[field_key]})\n"
        f"ЭТАЛОН (поле присутствует?): {check.present}\n\n"
        f"ЭТАЛОННЫЕ ФРАГМЕНТЫ ДОГОВОРА:\n"
        f"{_format_evidence_clauses(check, clauses_by_id)}{extra}\n\n"
        "РЕЗУЛЬТАТ СИСТЕМЫ:\n"
        f"- found: {predicted.found}\n"
        f"- value: {predicted.value or '(пусто)'}\n"
        f"- citations:\n{citations_text}"
    )


def _build_risk_prompt(
    risk_type: str,
    expected_present: bool,
    analysis: AnalysisResult,
    clauses: list[Clause],
) -> str:
    predicted = next(
        (risk for risk in analysis.risks if risk.risk_type == risk_type), None
    )
    if predicted is not None:
        citations_text = (
            "\n".join(f"- [{c.clause_id}] {c.quote}" for c in predicted.citations)
            or "(цитаты отсутствуют)"
        )
        predicted_block = (
            f"- detected: true\n"
            f"- severity: {predicted.severity}\n"
            f"- explanation: {predicted.explanation}\n"
            f"- legal_basis: {', '.join(predicted.legal_basis) or '(нет)'}\n"
            f"- citations:\n{citations_text}"
        )
    else:
        predicted_block = "- detected: false (риск не отмечен системой)"
    contract_excerpt = "\n\n".join(
        f"[{clause.unique_id}] {clause.text}" for clause in clauses[:20]
    )
    return (
        "ЗАДАЧА: оценить выявление и объяснение риска в договоре.\n"
        f"КАТЕГОРИЯ РИСКА: {risk_type} ({RISK_TITLES[risk_type]})\n"
        f"ЭТАЛОН (риск присутствует?): {expected_present}\n\n"
        f"РЕЗУЛЬТАТ СИСТЕМЫ:\n{predicted_block}\n\n"
        f"ФРАГМЕНТЫ ДОГОВОРА:\n{contract_excerpt}"
    )


def _judge_one(
    client: StructuredLLMClient,
    document_id: str,
    target_type: TargetType,
    target_id: str,
    user_prompt: str,
) -> JudgeItemResult:
    started = time.monotonic()
    try:
        verdict = client.complete_json(JUDGE_SYSTEM_PROMPT, user_prompt, JudgeVerdict)
        return JudgeItemResult(
            document_id=document_id,
            target_type=target_type,
            target_id=target_id,
            verdict=verdict,
            elapsed_seconds=round(time.monotonic() - started, 4),
        )
    except (ValueError, httpx.HTTPError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        LOGGER.warning(
            "Judge failed for %s/%s/%s: %s",
            document_id,
            target_type,
            target_id,
            reason,
        )
        return JudgeItemResult(
            document_id=document_id,
            target_type=target_type,
            target_id=target_id,
            error=reason,
            elapsed_seconds=round(time.monotonic() - started, 4),
        )


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _aggregate_items(items: list[JudgeItemResult]) -> dict[str, Any]:
    total = len(items)
    evaluated = [item for item in items if item.verdict is not None]
    failed = total - len(evaluated)
    passed = sum(
        1 for item in evaluated if item.verdict is not None and item.verdict.passed
    )
    correctness = [
        float(item.verdict.correctness) for item in evaluated if item.verdict
    ]
    completeness = [
        float(item.verdict.completeness) for item in evaluated if item.verdict
    ]
    faithfulness = [
        float(item.verdict.faithfulness) for item in evaluated if item.verdict
    ]
    overall = [
        (
            item.verdict.correctness
            + item.verdict.completeness
            + item.verdict.faithfulness
        )
        / 3.0
        for item in evaluated
        if item.verdict
    ]
    return {
        "total_items": total,
        "evaluated_items": len(evaluated),
        "failed_items": failed,
        "passed_items": passed,
        "pass_rate": round(passed / total, 6) if total else None,
        "mean_correctness": _mean(correctness),
        "mean_completeness": _mean(completeness),
        "mean_faithfulness": _mean(faithfulness),
        "mean_overall": _mean(overall),
    }


def summarize_judge_results(
    items: list[JudgeItemResult],
    *,
    judge_model: str,
    annotation_status: str,
    documents: int,
    total_documents: int,
    partial: bool,
) -> dict[str, Any]:
    """Aggregate individual LLM-as-a-Judge verdicts into a structured report."""
    by_type: dict[str, list[JudgeItemResult]] = defaultdict(list)
    for item in items:
        by_type[item.target_type].append(item)
    return {
        "judge_model": judge_model,
        "judge_prompt_sha256": JUDGE_PROMPT_SHA256,
        "annotation_status": annotation_status,
        "documents": documents,
        "total_documents": total_documents,
        "partial": partial,
        "overall": _aggregate_items(items),
        "by_target_type": {
            target: _aggregate_items(group) for target, group in sorted(by_type.items())
        },
        "items": [item.model_dump() for item in items],
    }


def _write_checkpoint(path: Path, items: list[JudgeItemResult]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps([item.model_dump() for item in items], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_clauses(case: PilotCase, data_dir: Path) -> list[Clause]:
    parsed = parse_contract(data_dir / case.file)
    if parsed.text_sha256 != case.text_sha256:
        raise ValueError(f"Parsed text hash mismatch for {case.document_id}")
    return segment_contract(parsed)


def evaluate_with_judge(
    manifest: PilotManifest,
    records: list[dict[str, Any]],
    data_dir: Path,
    client: StructuredLLMClient,
    *,
    targets: tuple[TargetType, ...] = ("chat", "summary_field", "risk"),
    checkpoint_dir: Path | None = None,
    before_document: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run LLM-as-a-Judge over saved pipeline predictions (one call per item)."""
    if not targets:
        raise ValueError("At least one judge target type is required")
    target_set = set(targets)
    gold = {case.document_id: case for case in manifest.cases}
    seen: set[str] = set()
    all_items: list[JudgeItemResult] = []
    judged_questions = 0

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for record in records:
        doc_id = str(record["document_id"])
        if doc_id not in gold or doc_id in seen:
            raise ValueError(f"Unknown or duplicate prediction ID: {doc_id}")
        seen.add(doc_id)
        case = gold[doc_id]
        if record.get("text_sha256") != case.text_sha256:
            raise ValueError(f"Prediction text hash mismatch: {doc_id}")
        if before_document is not None:
            before_document()

        clauses = _load_clauses(case, data_dir)
        clauses_by_id = {clause.unique_id: clause for clause in clauses}
        analysis = (
            AnalysisResult.model_validate(record["analysis"])
            if record.get("analysis")
            else None
        )
        doc_items: list[JudgeItemResult] = []

        if "summary_field" in target_set:
            for field_key, check in case.fields.items():
                if analysis is None:
                    doc_items.append(
                        JudgeItemResult(
                            document_id=doc_id,
                            target_type="summary_field",
                            target_id=field_key,
                            error="missing_analysis",
                        )
                    )
                    continue
                prompt = _build_field_prompt(field_key, check, analysis, clauses_by_id)
                doc_items.append(
                    _judge_one(client, doc_id, "summary_field", field_key, prompt)
                )

        if "risk" in target_set:
            for risk_type, expected_present in case.risks.items():
                if expected_present is None:
                    continue
                if analysis is None:
                    doc_items.append(
                        JudgeItemResult(
                            document_id=doc_id,
                            target_type="risk",
                            target_id=risk_type,
                            error="missing_analysis",
                        )
                    )
                    continue
                prompt = _build_risk_prompt(
                    risk_type, expected_present, analysis, clauses
                )
                doc_items.append(_judge_one(client, doc_id, "risk", risk_type, prompt))

        if "chat" in target_set:
            raw_answers = record.get("answers", {})
            if not isinstance(raw_answers, dict):
                raise ValueError("answers must be an object")
            checks = {q.question_id: q for q in case.questions}
            for question_id, payload in raw_answers.items():
                if question_id not in checks:
                    raise ValueError(f"Unknown question ID: {question_id}")
                judged_questions += 1
                q_check = checks[question_id]
                if not payload:
                    doc_items.append(
                        JudgeItemResult(
                            document_id=doc_id,
                            target_type="chat",
                            target_id=question_id,
                            error="missing_answer",
                        )
                    )
                    continue
                chat_answer = ChatAnswer.model_validate(payload)
                prompt = _build_chat_prompt(
                    q_check.question,
                    q_check,
                    q_check.answer_contains,
                    chat_answer,
                    clauses_by_id,
                )
                doc_items.append(
                    _judge_one(client, doc_id, "chat", question_id, prompt)
                )

        if checkpoint_dir is not None:
            _write_checkpoint(checkpoint_dir / f"{doc_id}.json", doc_items)
        all_items.extend(doc_items)

    total_questions = sum(len(case.questions) for case in manifest.cases)
    partial = len(seen) != len(manifest.cases) or (
        "chat" in target_set and judged_questions != total_questions
    )
    return summarize_judge_results(
        all_items,
        judge_model=client.config.model,
        annotation_status=manifest.annotation_status,
        documents=len(seen),
        total_documents=len(manifest.cases),
        partial=partial,
    )

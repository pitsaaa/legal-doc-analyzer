"""Download, check, run, and score a small annotated Russian contract pilot."""

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Literal

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

from legal_doc_analyzer.judge import (
    TargetType,
    evaluate_with_judge,
    judge_config_from_environment,
)
from legal_doc_analyzer.llm_baseline import LLMConfig
from legal_doc_analyzer.pipeline.llm_client import (
    StructuredLLMClient,
    ground_quote_in_clause,
)
from legal_doc_analyzer.pipeline.models import AnalysisResult, ChatAnswer, FieldCitation
from legal_doc_analyzer.pipeline.parser import parse_contract
from legal_doc_analyzer.pipeline.risks import RISK_TITLES
from legal_doc_analyzer.pipeline.segmenter import segment_contract
from legal_doc_analyzer.pipeline.service import ContractAnalyzer
from legal_doc_analyzer.rag_metrics import (
    RetrievalObservation,
    evaluate_retrieval,
    score_retrieval_observations,
)
from legal_doc_analyzer.synthetic_data import generate_synthetic_docx

__all__ = ["PilotManifest", "load_manifest", "check_data", "score", "main"]

LOGGER = logging.getLogger(__name__)


class Evidence(BaseModel):
    """One manually selected supporting clause and quote."""

    model_config = ConfigDict(extra="forbid")
    clause_id: str
    quote: str = Field(min_length=1)


class FieldCheck(BaseModel):
    """Presence and evidence expectations, without judging paraphrase quality."""

    model_config = ConfigDict(extra="forbid")
    present: bool
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def evidence_matches_presence(self) -> "FieldCheck":
        if self.present != bool(self.evidence):
            raise ValueError("Positive checks require evidence; negatives have none")
        return self


class QuestionCheck(FieldCheck):
    """Answerability, supporting evidence, and literal facts to check in answers."""

    question_id: str
    question: str = Field(min_length=1)
    answer_contains: list[str] = Field(default_factory=list)


class PilotCase(BaseModel):
    """Source identity and gold labels kept separate from model inputs."""

    model_config = ConfigDict(extra="forbid")
    document_id: str = Field(pattern=r"^[a-z0-9-]+$")
    source_page: str
    url: str
    file: str
    file_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    text_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    fields: dict[str, FieldCheck]
    risks: dict[str, bool | None]
    questions: list[QuestionCheck]

    @model_validator(mode="after")
    def validate_labels(self) -> "PilotCase":
        from legal_doc_analyzer.pipeline.models import SUMMARY_FIELDS

        if set(self.fields) != set(SUMMARY_FIELDS):
            raise ValueError("Annotate every summary field")
        if set(self.risks) != set(RISK_TITLES):
            raise ValueError("Annotate each risk; null means unresolved")
        if Path(self.file).name != self.file or Path(self.file).suffix not in {
            ".docx",
            ".pdf",
        }:
            raise ValueError("Expected a plain DOCX/PDF filename")
        if not self.url.startswith(("https://", "synthetic://", "local://")):
            raise ValueError("Use HTTPS, synthetic://, or local:// sources")
        ids = [q.question_id for q in self.questions]
        if len(set(ids)) != len(ids):
            raise ValueError("Question IDs must be unique within a document")
        return self


class PilotManifest(BaseModel):
    """Versioned pilot metadata; draft labels are never expert gold."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    annotation_status: Literal["draft", "reviewed"]
    annotation_note: str
    cases: list[PilotCase] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_documents(self) -> "PilotManifest":
        ids = [case.document_id for case in self.cases]
        if len(set(ids)) != len(ids) or len({c.file for c in self.cases}) != len(ids):
            raise ValueError("Document IDs and filenames must be unique")
        return self


def load_manifest(path: Path) -> PilotManifest:
    """Load labels; callers pass only document bytes/questions to the analyzer."""
    return PilotManifest.model_validate_json(path.read_text(encoding="utf-8"))


def _verified_path(case: PilotCase, data_dir: Path) -> Path:
    path = data_dir / case.file
    if hashlib.sha256(path.read_bytes()).hexdigest() != case.file_sha256:
        raise ValueError(f"Source hash mismatch: {case.document_id}")
    return path


def _download(manifest: PilotManifest, data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for case in manifest.cases:
            target = data_dir / case.file
            if target.exists():
                _verified_path(case, data_dir)
                continue
            if case.url.startswith("local://"):
                raise ValueError(
                    f"Local source missing: {target} (obtain from {case.source_page})"
                )
            if case.url.startswith("synthetic://"):
                payload = generate_synthetic_docx(case.document_id, target)
                if hashlib.sha256(payload).hexdigest() != case.file_sha256:
                    target.unlink(missing_ok=True)
                    raise ValueError(
                        f"Synthetic source hash mismatch: {case.document_id}"
                    )
                continue
            response = client.get(case.url)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != case.file_sha256:
                raise ValueError(f"Downloaded source changed: {case.document_id}")
            target.write_bytes(response.content)


def check_data(manifest: PilotManifest, data_dir: Path) -> dict[str, object]:
    """Check hashes, parsed text, unique clause IDs, and each gold quote offline."""
    documents = []
    for case in manifest.cases:
        parsed = parse_contract(_verified_path(case, data_dir))
        if parsed.text_sha256 != case.text_sha256:
            raise ValueError(f"Parsed text changed: {case.document_id}")
        clauses = segment_contract(parsed)
        by_id = {c.unique_id: c for c in clauses}
        for check in [*case.fields.values(), *case.questions]:
            for evidence in check.evidence:
                clause = by_id.get(evidence.clause_id)
                if (
                    clause is None
                    or ground_quote_in_clause(evidence.quote, clause) is None
                ):
                    raise ValueError(
                        f"Invalid gold evidence: {case.document_id}/"
                        f"{evidence.clause_id}"
                    )
        documents.append(
            {
                "document_id": case.document_id,
                "clauses": len(clauses),
                "characters": len(parsed.text),
                "warnings": parsed.warnings,
            }
        )
    return {
        "annotation_status": manifest.annotation_status,
        "documents": documents,
        "questions": sum(len(c.questions) for c in manifest.cases),
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _prf(counts: list[int]) -> dict[str, float | int | None]:
    tp, fp, fn = counts
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def _count(counts: list[int], expected: bool, actual: bool) -> None:
    counts[0] += int(expected and actual)
    counts[1] += int(not expected and actual)
    counts[2] += int(expected and not actual)


def _supported(citations: list[FieldCitation], expected: FieldCheck) -> bool:
    return bool(
        {c.unique_id for c in citations} & {e.clause_id for e in expected.evidence}
    )


def _normalize(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


def score(
    manifest: PilotManifest, records: list[dict[str, object]]
) -> dict[str, object]:
    """Score only supplied IDs, counting failed documents/questions as errors.

    Evidence accuracy tests clause selection, not legal/semantic correctness.
    Literal answer checks are a reproducible proxy requiring manual review.
    """
    gold = {case.document_id: case for case in manifest.cases}
    seen: set[str] = set()
    fields, risks = [0, 0, 0], [0, 0, 0]
    field_correct = field_total = failures = question_total = 0
    answerable_correct = evidence_correct = fact_correct = retrieval_hits = 0
    positive_questions = verified_citations = citation_total = 0
    retrieval_observations: list[RetrievalObservation] = []
    for record in records:
        uid = str(record["document_id"])
        if uid not in gold or uid in seen:
            raise ValueError("Unknown or duplicate prediction ID")
        seen.add(uid)
        case = gold[uid]
        if record.get("text_sha256") != case.text_sha256:
            raise ValueError(f"Prediction text hash mismatch: {uid}")
        analysis = (
            AnalysisResult.model_validate(record["analysis"])
            if record.get("analysis")
            else None
        )
        if analysis and analysis.document.text_sha256 != case.text_sha256:
            raise ValueError(f"Analysis text hash mismatch: {uid}")
        failures += int(analysis is None)
        for key, check in case.fields.items():
            predicted = analysis.summary.fields[key] if analysis else None
            present = predicted.found if predicted else False
            _count(fields, check.present, present)
            field_total += 1
            field_correct += int(
                analysis is not None
                and check.present == present
                and (
                    not check.present
                    or _supported(predicted.citations if predicted else [], check)
                )
            )
        actual_risks = {r.risk_type for r in analysis.risks} if analysis else set()
        for key, label in case.risks.items():
            if label is not None:
                _count(risks, label, key in actual_risks)
        answers = record.get("answers", {})
        if not isinstance(answers, dict):
            raise ValueError("answers must be an object")
        checks = {q.question_id: q for q in case.questions}
        for question_id, payload in answers.items():
            if question_id not in checks:
                raise ValueError("Unknown question ID")
            check = checks[question_id]
            answer = ChatAnswer.model_validate(payload) if payload else None
            question_total += 1
            positive_questions += int(check.present)
            answerable_correct += int(
                answer is not None and answer.found == check.present
            )
            supported = bool(
                answer and answer.found and _supported(answer.citations, check)
            )
            abstained = bool(answer and not answer.found and not check.present)
            evidence_correct += int(supported or abstained)
            if check.present:
                retrieved_ids = (
                    tuple(answer.retrieved_clause_ids) if answer is not None else ()
                )
                retrieval_observations.append(
                    RetrievalObservation(
                        document_id=uid,
                        item_id=question_id,
                        query=check.question,
                        expected_clause_ids=tuple(
                            dict.fromkeys(e.clause_id for e in check.evidence)
                        ),
                        retrieved_clause_ids=retrieved_ids,
                    )
                )
                if answer:
                    retrieval_hits += int(
                        bool(
                            set(answer.retrieved_clause_ids)
                            & {e.clause_id for e in check.evidence}
                        )
                    )
            fact_correct += int(
                abstained
                or (
                    supported
                    and answer is not None
                    and bool(check.answer_contains)
                    and all(
                        _normalize(fact) in _normalize(answer.answer)
                        for fact in check.answer_contains
                    )
                )
            )
        if analysis:
            citations = [
                c for field in analysis.summary.fields.values() for c in field.citations
            ]
            citations += [c for risk in analysis.risks for c in risk.citations]
            citations += [
                c
                for payload in answers.values()
                if payload
                for c in ChatAnswer.model_validate(payload).citations
            ]
            for citation in citations:
                citation_total += 1
                verified_citations += int(
                    analysis.document.text[citation.start : citation.end]
                    == citation.quote
                )
    return {
        "annotation_status": manifest.annotation_status,
        "documents": len(seen),
        "total_documents": len(manifest.cases),
        "partial": (
            len(seen) != len(manifest.cases)
            or question_total != sum(len(c.questions) for c in manifest.cases)
        ),
        "failed_documents": failures,
        "field_presence": _prf(fields),
        "risk_presence": _prf(risks),
        "field_evidence_accuracy": _ratio(field_correct, field_total),
        "questions": question_total,
        "total_questions": sum(len(c.questions) for c in manifest.cases),
        "answerable_accuracy": _ratio(answerable_correct, question_total),
        "answer_evidence_accuracy": _ratio(evidence_correct, question_total),
        "answer_fact_accuracy": _ratio(fact_correct, question_total),
        "retrieval_hit_at_6": _ratio(retrieval_hits, positive_questions),
        "retrieval": score_retrieval_observations(
            retrieval_observations, k_values=(1, 3, 6), include_details=False
        ),
        "citation_verbatim_rate": _ratio(verified_citations, citation_total),
        "verified_citations": verified_citations,
        "citations": citation_total,
    }


def _checkpoint(path: Path, record: dict[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _fetch_limits(config: LLMConfig) -> dict[str, object] | None:
    with httpx.Client(timeout=20) as client:
        response = client.get(
            config.base_url.rstrip("/") + "/limits",
            headers={"Authorization": f"Bearer {config.api_key}"},
        )
    if response.status_code == 404:
        return None
    response.raise_for_status()
    payload = response.json()
    return payload if isinstance(payload, dict) else None


def _wait_for_quota(
    config: LLMConfig, *, min_remaining: int = 16, poll_seconds: float = 30.0
) -> None:
    """Wait for NeuralDeep session quota before starting the next document."""
    while True:
        limits = _fetch_limits(config)
        if limits is None:
            return
        daily = limits.get("daily_capacity")
        if isinstance(daily, dict) and daily.get("exhausted"):
            raise ValueError("Provider daily quota exhausted; resume later")
        decision = limits.get("decision")
        can_request = (
            bool(decision.get("can_request")) if isinstance(decision, dict) else True
        )
        chat = limits.get("chat")
        remaining = min_remaining
        if isinstance(chat, dict):
            values = [
                int(window["remaining"])
                for key in ("session", "week")
                if isinstance(window := chat.get(key), dict)
                and isinstance(window.get("remaining"), int)
            ]
            if values:
                remaining = min(values)
        if can_request and remaining >= min_remaining:
            return
        LOGGER.info(
            "Quota low (remaining=%s, can_request=%s); waiting %.0fs...",
            remaining,
            can_request,
            poll_seconds,
        )
        time.sleep(poll_seconds)


def _run(args: argparse.Namespace, manifest: PilotManifest) -> int:
    cases = [
        c
        for c in manifest.cases
        if not args.document_id or c.document_id == args.document_id
    ]
    if not cases:
        raise ValueError("Unknown document ID")
    if args.question_id and (
        len(cases) != 1
        or args.question_id not in {q.question_id for q in cases[0].questions}
    ):
        raise ValueError("Select one document with a known question ID")
    # Validate labels before spending money, but never pass them to the analyzer.
    check_data(
        PilotManifest(**{**manifest.model_dump(), "cases": cases}), args.data_dir
    )
    existing_ids: set[str] = set()
    if args.resume and args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_ids.add(str(json.loads(line)["document_id"]))
        cases = [case for case in cases if case.document_id not in existing_ids]
        if not cases:
            LOGGER.info("All selected documents are already present in %s", args.output)
            return 0
    config = LLMConfig.from_environment() if args.wait_quota else None
    analyzer = ContractAnalyzer.from_environment()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoints = args.output.with_suffix(".checkpoints")
    failed = False
    mode = "a" if args.resume and args.output.exists() else "x"
    with args.output.open(mode, encoding="utf-8") as handle:
        checkpoints.mkdir(exist_ok=True)
        for case in cases:
            if config is not None:
                _wait_for_quota(config, min_remaining=16)
            started = time.monotonic()
            record: dict[str, object] = {
                "document_id": case.document_id,
                "text_sha256": case.text_sha256,
                "analysis": None,
                "answers": {},
                "errors": {},
            }
            answers: dict[str, object] = {}
            errors: dict[str, str] = {}
            questions = [
                q
                for q in case.questions
                if not args.question_id or q.question_id == args.question_id
            ]
            if args.no_questions:
                questions = []
            answers.update({q.question_id: None for q in questions})
            record.update(answers=answers, errors=errors)
            try:
                analyzed = analyzer.analyze_file(_verified_path(case, args.data_dir))
                record["analysis"] = analyzed.result.model_dump()
            except Exception as exc:
                errors["analysis"] = type(exc).__name__
                analyzed = None
            checkpoint = checkpoints / f"{case.document_id}.json"
            _checkpoint(checkpoint, record)
            for question in questions:
                if analyzed is not None:
                    try:
                        answers[question.question_id] = analyzer.ask(
                            question.question, analyzed
                        ).model_dump()
                    except Exception as exc:
                        errors[question.question_id] = type(exc).__name__
                _checkpoint(checkpoint, record)
            record.update(
                answers=answers,
                errors=errors,
                elapsed_seconds=round(time.monotonic() - started, 3),
            )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            _checkpoint(checkpoint, record)
            failed = failed or bool(errors)
            LOGGER.info("Completed %s errors=%d", case.document_id, len(errors))
    return int(failed)


def main() -> int:
    """Run pilot tools; only the explicit run subcommand calls the LLM."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/ru-pilot.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/ru_contracts"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Download sources pinned by SHA256")
    commands.add_parser("check", help="Check parsing and gold quotes without an API")
    run = commands.add_parser(
        "run", help="Paid pipeline run, with no automatic retries"
    )
    run.add_argument("--document-id")
    run.add_argument("--question-id")
    run.add_argument("--no-questions", action="store_true")
    run.add_argument(
        "--resume",
        action="store_true",
        help="Skip document IDs already written to --output",
    )
    run.add_argument(
        "--wait-quota",
        action="store_true",
        help="Check /limits before each document and wait for quota reset",
    )
    run.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("score", help="Score saved outputs without an API")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    rag_eval = commands.add_parser(
        "eval-rag",
        help="Evaluate RAG retrieval offline (Accuracy/Precision/Recall/F1/MRR)",
    )
    rag_eval.add_argument("--document-id")
    rag_eval.add_argument("--top-k", type=int, default=6)
    rag_eval.add_argument("--output", type=Path, required=True)
    judge_cmd = commands.add_parser(
        "judge", help="Paid LLM-as-a-Judge evaluation over saved predictions"
    )
    judge_cmd.add_argument("--predictions", type=Path, required=True)
    judge_cmd.add_argument(
        "--targets",
        default="chat,summary_field,risk",
        help="Comma-separated target types: chat, summary_field, risk",
    )
    judge_cmd.add_argument(
        "--wait-quota",
        action="store_true",
        help="Check /limits before each document and wait for quota reset",
    )
    judge_cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    load_dotenv(Path.cwd() / ".env", override=False)
    try:
        manifest = load_manifest(args.manifest)
        if args.command == "prepare":
            _download(manifest, args.data_dir)
        elif args.command == "check":
            print(
                json.dumps(
                    check_data(manifest, args.data_dir), ensure_ascii=False, indent=2
                )
            )
        elif args.command == "run":
            return _run(args, manifest)
        elif args.command == "eval-rag":
            rag_report = evaluate_retrieval(
                manifest,
                args.data_dir,
                top_k=args.top_k,
                document_id=args.document_id,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(rag_report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                json.dumps(
                    rag_report["questions"]["at_k"], ensure_ascii=False, indent=2
                )
            )
        elif args.command == "judge":
            raw_targets = [
                part.strip() for part in args.targets.split(",") if part.strip()
            ]
            allowed: dict[str, TargetType] = {
                "chat": "chat",
                "summary_field": "summary_field",
                "risk": "risk",
            }
            if not raw_targets or any(t not in allowed for t in raw_targets):
                raise ValueError(
                    "Targets must be a comma-separated subset of: "
                    "chat, summary_field, risk"
                )
            selected_targets = tuple(allowed[t] for t in raw_targets)
            records = [
                json.loads(line)
                for line in args.predictions.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                judge_config = judge_config_from_environment()
                judge_client = StructuredLLMClient(judge_config)
                before_doc = (
                    (lambda: _wait_for_quota(judge_config, min_remaining=18))
                    if args.wait_quota
                    else None
                )
                report = evaluate_with_judge(
                    manifest,
                    records,
                    args.data_dir,
                    judge_client,
                    targets=selected_targets,
                    checkpoint_dir=args.output.with_suffix(".checkpoints"),
                    before_document=before_doc,
                )
                handle.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(report["overall"], ensure_ascii=False, indent=2))
        else:
            records = [
                json.loads(line)
                for line in args.predictions.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            metrics = score(manifest, records)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
    except (OSError, ValueError, httpx.HTTPError) as exc:
        LOGGER.error("Pilot command failed (%s)", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

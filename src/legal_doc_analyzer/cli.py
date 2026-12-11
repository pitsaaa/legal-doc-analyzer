"""Download CUAD, produce either baseline, and score saved predictions."""

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

from legal_doc_analyzer.dataset import CUAD_REVISION, download_cuad, load_contracts
from legal_doc_analyzer.evaluation import evaluate
from legal_doc_analyzer.llm_baseline import PROMPT_SHA256, LLMConfig, predict_llm
from legal_doc_analyzer.pipeline.service import ContractAnalyzer
from legal_doc_analyzer.regex_baseline import predict_regex
from legal_doc_analyzer.schema import Prediction, empty_fields, text_hash

__all__ = ["main"]

LOGGER = logging.getLogger(__name__)


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("Value must be positive")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download-cuad", help="Download verified CUAD v1")
    download.add_argument("--data-dir", type=Path, default=Path("data/cuad"))
    for name in ("predict", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--data-dir", type=Path, default=Path("data/cuad"))
        command.add_argument("--split", choices=["train", "dev", "test"], default="dev")
        command.add_argument("--limit", type=_positive_int)
        command.add_argument("--output", type=Path, required=True)
        if name == "predict":
            command.add_argument("--backend", choices=["regex", "llm"], required=True)
        else:
            command.add_argument("--predictions", type=Path, required=True)
    analyze = commands.add_parser(
        "analyze", help="Analyze a DOCX/PDF contract (summary, risks, optional Q&A)"
    )
    analyze.add_argument("input", type=Path, help="Path to a .docx, .pdf, or .txt file")
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--question", help="Optional RAG question to ask the contract")
    analyze.add_argument(
        "--enable-ocr",
        action="store_true",
        help="Enable optional Tesseract OCR fallback for scanned PDFs",
    )
    return parser


def _predict(args: argparse.Namespace) -> int:
    config = LLMConfig.from_environment() if args.backend == "llm" else None
    contracts = load_contracts(args.data_dir, args.split)[: args.limit]
    implementation = Path(__file__).with_name(f"{args.backend}_baseline.py")
    implementation_hash = hashlib.sha256(implementation.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    # Exclusive creation prevents accidentally repeating a paid run into one file.
    with args.output.open("x", encoding="utf-8") as handle:
        for index, contract in enumerate(contracts, 1):
            started = time.monotonic()
            try:
                prediction = (
                    predict_llm(contract.text, contract.document_id, config)
                    if config
                    else predict_regex(contract.text, contract.document_id)
                )
            except (ValueError, httpx.HTTPError) as exc:
                failed += 1
                # Error classes are safe; provider URLs and bodies stay out of logs.
                reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                LOGGER.error("Document %s failed: %s", contract.document_id, reason)
                prediction = Prediction(
                    document_id=contract.document_id,
                    input_sha256=text_hash(contract.text),
                    backend=args.backend,
                    fields=empty_fields(),
                    model=config.model if config else None,
                    prompt_sha256=PROMPT_SHA256 if config else None,
                    error=reason,
                )
            prediction.elapsed_seconds = round(time.monotonic() - started, 4)
            prediction.implementation_sha256 = implementation_hash
            handle.write(prediction.model_dump_json() + "\n")
            handle.flush()
            LOGGER.info("%s %s/%s", args.backend, index, len(contracts))
    return int(failed > 0)


def _evaluate(args: argparse.Namespace) -> None:
    contracts = load_contracts(args.data_dir, args.split)[: args.limit]
    predictions = [
        Prediction.model_validate_json(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = evaluate(contracts, predictions)
    report["split"] = args.split
    report["cuad_revision"] = CUAD_REVISION
    report["selection_sha256"] = text_hash("\n".join(c.document_id for c in contracts))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    args.output.write_text(rendered, encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))


def _analyze(args: argparse.Namespace) -> None:
    analyzer = ContractAnalyzer.from_environment(enable_ocr=args.enable_ocr or None)
    analyzed = analyzer.analyze_file(args.input)
    payload: dict[str, object] = analyzed.result.model_dump()
    if args.question:
        payload["chat_answer"] = analyzer.ask(args.question, analyzed).model_dump()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    args.output.write_text(rendered, encoding="utf-8")
    summary_brief = {
        "filename": analyzed.result.document.filename,
        "clauses": len(analyzed.result.clauses),
        "found_fields": sum(
            field.found for field in analyzed.result.summary.fields.values()
        ),
        "risks": [risk.risk_type for risk in analyzed.result.risks],
    }
    print(json.dumps(summary_brief, indent=2, ensure_ascii=False))


def main() -> int:
    """Run the minimal command-line workflow with concise error reporting."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    load_dotenv(Path.cwd() / ".env", override=False)
    args = _parser().parse_args()
    try:
        if args.command == "download-cuad":
            download_cuad(args.data_dir)
        elif args.command == "predict":
            return _predict(args)
        elif args.command == "evaluate":
            _evaluate(args)
        else:
            _analyze(args)
    except (OSError, ValueError, httpx.HTTPError) as exc:
        message = (
            str(exc) if not isinstance(exc, httpx.HTTPError) else type(exc).__name__
        )
        LOGGER.error("%s", message)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

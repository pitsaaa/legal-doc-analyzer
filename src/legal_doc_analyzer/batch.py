"""Resumable CUAD first pass: one request per document, failures kept for later."""

import argparse
import hashlib
import json
import logging
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from legal_doc_analyzer.dataset import CUAD_REVISION, Contract, load_contracts
from legal_doc_analyzer.evaluation import evaluate
from legal_doc_analyzer.llm_baseline import PROMPT_SHA256, LLMConfig, predict_llm
from legal_doc_analyzer.schema import Prediction, empty_fields, text_hash

__all__ = ["run_batch"]

LOGGER = logging.getLogger(__name__)
IMPLEMENTATION_HASH = hashlib.sha256(
    Path(__file__).with_name("llm_baseline.py").read_bytes()
).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _usage(payload: dict[str, Any]) -> dict[str, int]:
    return {
        name: value
        for name, value in (payload.get("usage") or {}).items()
        if isinstance(value, int) and not isinstance(value, bool)
    }


class _ObservedTransport(httpx.BaseTransport):
    def __init__(self, response_path: Path) -> None:
        self.inner = httpx.HTTPTransport(retries=0)
        self.response_path = response_path
        self.diagnostics: dict[str, Any] = {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self.inner.handle_request(request)
        response.read()
        self.diagnostics = {
            "http_status": response.status_code,
            "quota_window": response.headers.get("x-window"),
            "retry_after": response.headers.get("retry-after"),
        }
        try:
            payload = response.json()
            if isinstance(payload, dict):
                self.diagnostics["usage"] = _usage(payload)
                choices = payload.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    self.diagnostics["finish_reason"] = choices[0].get("finish_reason")
                if response.status_code == 200:
                    # Local ignored artifact, never request headers or API keys.
                    _write_json(self.response_path, payload)
        except ValueError:
            self.diagnostics["response_is_json"] = False
        return response

    def close(self) -> None:
        self.inner.close()


def _failure(contract: Contract, config: LLMConfig, reason: str) -> Prediction:
    return Prediction(
        document_id=contract.document_id,
        input_sha256=text_hash(contract.text),
        backend="llm",
        fields=empty_fields(),
        model=config.model,
        prompt_sha256=PROMPT_SHA256,
        implementation_sha256=IMPLEMENTATION_HASH,
        error=reason,
    )


def _process(contract: Contract, config: LLMConfig, run_dir: Path) -> dict[str, Any]:
    started = time.monotonic()
    transport = _ObservedTransport(
        run_dir / "responses" / f"{contract.document_id}.json"
    )
    try:
        prediction = predict_llm(
            contract.text, contract.document_id, config, transport=transport
        )
    except (ValueError, httpx.HTTPError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        if transport.diagnostics.get("finish_reason") == "length":
            reason = (
                f"output_limit: finish_reason=length, max_tokens={config.max_tokens}"
            )
        prediction = _failure(contract, config, reason)
        prediction.usage = transport.diagnostics.get("usage", {})
    prediction.implementation_sha256 = IMPLEMENTATION_HASH
    prediction.elapsed_seconds = round(time.monotonic() - started, 4)
    record = {
        "prediction": prediction.model_dump(),
        "diagnostics": transport.diagnostics,
    }
    _write_json(run_dir / "results" / f"{contract.document_id}.json", record)
    return record


def _limits(config: LLMConfig) -> dict[str, Any]:
    with httpx.Client(timeout=20) as client:
        response = client.get(
            config.base_url.rstrip("/") + "/limits",
            headers={"Authorization": f"Bearer {config.api_key}"},
        )
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    return {
        "chat": payload["chat"],
        "parallel_limit": payload["parallel_limit"],
        "daily_capacity": payload["daily_capacity"],
        "can_request": payload["decision"]["can_request"],
    }


def _budget(limits: dict[str, Any]) -> int:
    if limits["daily_capacity"]["exhausted"] or not limits["can_request"]:
        return 0
    return int(min(limits["chat"][name]["remaining"] for name in ("session", "week")))


def _load_saved(run_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        path.stem: json.loads(path.read_text())
        for path in (run_dir / "results").glob("*.json")
    }


def _checkpoint(
    run_dir: Path,
    contracts: dict[str, Contract],
    splits: dict[str, str],
    records: dict[str, dict[str, Any]],
    status: str,
) -> dict[str, Any]:
    predictions = [
        Prediction.model_validate(row["prediction"]) for row in records.values()
    ]
    failures = [
        {
            "document_id": prediction.document_id,
            "title": contracts[prediction.document_id].title,
            "split": splits[prediction.document_id],
            "input_characters": len(contracts[prediction.document_id].text),
            "error": prediction.error,
            **records[prediction.document_id]["diagnostics"],
        }
        for prediction in predictions
        if prediction.error
    ]
    summary = {
        "status": status,
        "total": len(contracts),
        "processed": len(records),
        "successful": len(records) - len(failures),
        "failed": len(failures),
        "pending": len(contracts) - len(records),
        "usage_including_failed": {
            key: sum(prediction.usage.get(key, 0) for prediction in predictions)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
    }
    _write_json(run_dir / "progress.json", summary)
    _write_json(run_dir / "failures.json", failures)
    return summary


def _export(
    run_dir: Path,
    contracts: dict[str, Contract],
    splits: dict[str, str],
    records: dict[str, dict[str, Any]],
) -> None:
    predictions = [
        Prediction.model_validate(row["prediction"]) for row in records.values()
    ]
    (run_dir / "predictions.jsonl").write_text(
        "".join(prediction.model_dump_json() + "\n" for prediction in predictions)
    )
    for split in ("train", "dev", "test"):
        selected = [p for p in predictions if splits[p.document_id] == split]
        if selected:
            report = evaluate([contracts[p.document_id] for p in selected], selected)
            report.update(split=split, cuad_revision=CUAD_REVISION)
            _write_json(run_dir / f"metrics-{split}.json", report)


def _import_smoke(
    source: Path,
    run_dir: Path,
    contracts: dict[str, Contract],
    config: LLMConfig,
) -> None:
    diagnostic_path = source.with_name(source.stem + "-diagnostics.jsonl")
    diagnostics = {
        row["document_id"]: row
        for row in map(json.loads, diagnostic_path.read_text().splitlines())
    }
    for line in source.read_text().splitlines():
        prediction = Prediction.model_validate_json(line)
        contract = contracts[prediction.document_id]
        if (
            prediction.model != config.model
            or prediction.prompt_sha256 != PROMPT_SHA256
            or prediction.implementation_sha256 != IMPLEMENTATION_HASH
            or prediction.input_sha256 != text_hash(contract.text)
        ):
            raise ValueError(
                "Imported smoke prediction has different inputs or version"
            )
        diagnostic = diagnostics[prediction.document_id]
        prediction.usage = _usage(diagnostic)
        normalized = {
            "http_status": diagnostic.get("status"),
            "finish_reason": diagnostic.get("finish_reason"),
            "usage": prediction.usage,
            "imported_from": str(source),
        }
        if normalized["finish_reason"] == "length":
            prediction.error = (
                f"output_limit: finish_reason=length, max_tokens={config.max_tokens}"
            )
        target = run_dir / "results" / f"{prediction.document_id}.json"
        if not target.exists():
            _write_json(
                target,
                {"prediction": prediction.model_dump(), "diagnostics": normalized},
            )


@dataclass
class _Schedule:
    budget: int
    next_request: float = 0
    refresh_at: float = 0
    submissions: int = 0


def run_batch(
    data_dir: Path,
    run_dir: Path,
    config: LLMConfig,
    import_run: Path | None = None,
    workers: int = 3,
    rpm: int = 18,
) -> dict[str, Any]:
    """Process all CUAD splits, checkpoint each result, and wait out quotas.

    Re-running the same command resumes pending ids, never retries failures.
    A started request with no saved result is recorded as an interrupted attempt.
    """
    if workers < 1 or rpm < 1:
        raise ValueError("workers and rpm must be positive")
    partitions = {
        split: load_contracts(data_dir, split) for split in ("dev", "train", "test")
    }
    contracts = {doc.document_id: doc for docs in partitions.values() for doc in docs}
    splits = {
        doc.document_id: split for split, docs in partitions.items() for doc in docs
    }
    for folder in ("results", "responses", "started"):
        (run_dir / folder).mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": config.model,
        "base_url": config.base_url,
        "max_tokens": config.max_tokens,
        "timeout_seconds": config.timeout_seconds,
        "max_input_chars": config.max_input_chars,
        "prompt_sha256": PROMPT_SHA256,
        "implementation_sha256": IMPLEMENTATION_HASH,
        "cuad_revision": CUAD_REVISION,
    }
    manifest_path = run_dir / "config.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Run configuration changed; use a new run directory")
    _write_json(manifest_path, manifest)
    if import_run:
        _import_smoke(import_run, run_dir, contracts, config)
    records = _load_saved(run_dir)
    for marker in (run_dir / "started").glob("*.json"):
        if marker.stem not in records:
            record = {
                "prediction": _failure(
                    contracts[marker.stem], config, "interrupted_unknown_result"
                ).model_dump(),
                "diagnostics": {"request_outcome": "unknown; not resent"},
            }
            _write_json(run_dir / "results" / marker.name, record)
            records[marker.stem] = record
    pending = [doc for key, doc in contracts.items() if key not in records]
    limits = _limits(config)
    workers = min(workers, int(limits["parallel_limit"]))
    rpm = min(rpm, max(1, int(limits["chat"]["rpm"]["limit"]) - 1))
    schedule = _Schedule(_budget(limits))
    _write_json(run_dir / "limits.json", limits)
    status = "running"
    _checkpoint(run_dir, contracts, splits, records, status)
    active: dict[Future[dict[str, Any]], str] = {}
    position = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while position < len(pending) or active:
            now = time.monotonic()
            if (
                position < len(pending)
                and not active
                and now >= schedule.refresh_at
                and schedule.budget <= 0
            ):
                limits = _limits(config)
                schedule.budget = _budget(limits)
                schedule.refresh_at = now + 30
                _write_json(run_dir / "limits.json", limits)
                status = "running" if schedule.budget else "waiting_for_quota"
                _checkpoint(run_dir, contracts, splits, records, status)
                LOGGER.info("Quota remaining=%s status=%s", schedule.budget, status)
            if (
                position < len(pending)
                and len(active) < workers
                and schedule.budget > 0
                and now >= schedule.next_request
                and status != "needs_attention"
            ):
                doc = pending[position]
                _write_json(
                    run_dir / "started" / f"{doc.document_id}.json",
                    {"document_id": doc.document_id},
                )
                LOGGER.info("Start %s chars=%s", doc.document_id, len(doc.text))
                active[pool.submit(_process, doc, config, run_dir)] = doc.document_id
                position += 1
                schedule.budget -= 1
                schedule.next_request = now + 60 / rpm
            if active:
                done, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    doc_id = active.pop(future)
                    records[doc_id] = future.result()
                    diagnostic = records[doc_id]["diagnostics"]
                    if diagnostic.get("http_status") == 429:
                        schedule.budget = 0
                        schedule.refresh_at = time.monotonic() + max(
                            30, float(diagnostic.get("retry_after") or 30)
                        )
                    if diagnostic.get("http_status") in {401, 402, 403}:
                        status = "needs_attention"
                    summary = _checkpoint(run_dir, contracts, splits, records, status)
                    LOGGER.info("Progress %s", json.dumps(summary))
                    if len(records) % 25 == 0:
                        _export(run_dir, contracts, splits, records)
            else:
                if status == "needs_attention":
                    break
                time.sleep(1)
    status = "complete" if len(records) == len(contracts) else status
    _export(run_dir, contracts, splits, records)
    return _checkpoint(run_dir, contracts, splits, records, status)


def main() -> None:
    """Launch or resume a full corpus pass with the same frozen settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/cuad"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/llm-all-v1"))
    parser.add_argument("--import-run", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--rpm", type=int, default=18)
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env", override=False)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    result = run_batch(
        args.data_dir,
        args.run_dir,
        LLMConfig.from_environment(),
        args.import_run,
        args.workers,
        args.rpm,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Download verified CUAD data and preserve its document-level test split."""

import hashlib
import io
import json
import logging
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from legal_doc_analyzer.schema import FIELDS, Span, empty_fields

__all__ = ["Contract", "download_cuad", "load_contracts"]

LOGGER = logging.getLogger(__name__)
CUAD_REVISION = "67faa0e6023b04fcaae6cc09497ab00e5d63a2a2"
CUAD_URL = (
    "https://raw.githubusercontent.com/The-Atticus-Project/cuad/"
    f"{CUAD_REVISION}/data.zip"
)
CUAD_SHA256 = "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a"
SPLIT_FILES = {
    "all": "CUADv1.json",
    "train": "train_separate_questions.json",
    "test": "test.json",
}
DEV_SIZE = 41


@dataclass(frozen=True)
class Contract:
    """Source text and annotations; only text and id go to a predictor."""

    document_id: str
    title: str
    text: str
    gold: dict[str, list[Span]]


def download_cuad(destination: Path) -> None:
    """Fetch a pinned archive and extract only its three known JSON files."""
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        response = client.get(CUAD_URL)
        response.raise_for_status()
    payload = response.content
    if hashlib.sha256(payload).hexdigest() != CUAD_SHA256:
        raise ValueError("CUAD archive checksum mismatch; no data extracted")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        contents = {name: archive.read(name) for name in SPLIT_FILES.values()}
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in contents.items():
        (destination / name).write_bytes(content)
    manifest = {
        "dataset": "CUAD v1",
        "source_url": CUAD_URL,
        "revision": CUAD_REVISION,
        "archive_sha256": CUAD_SHA256,
        "files_sha256": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in contents.items()
        },
        "license": "CC BY 4.0",
        "attribution": "The Atticus Project; Hendrycks et al., NeurIPS 2021",
        "dev_split": "41 train titles with smallest SHA256(title), no test reuse",
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info("Downloaded CUAD to %s", destination)


def _read_data(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run: legal-docs download-cuad")
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["data"])


def _parse_contract(raw: dict[str, Any]) -> Contract:
    paragraphs = raw["paragraphs"]
    if len(paragraphs) != 1:
        raise ValueError("Expected one full-text paragraph per CUAD contract")
    paragraph = paragraphs[0]
    text: str = paragraph["context"]
    gold = empty_fields()
    labels = {label: name for name, (label, _) in FIELDS.items()}
    seen: dict[str, set[tuple[int, int]]] = {name: set() for name in FIELDS}
    found: set[str] = set()
    for question in paragraph["qas"]:
        match = re.search(r'"([^"]+)"', question["question"])
        if not match or match[1] not in labels:
            continue
        name = labels[match[1]]
        found.add(name)
        for answer in question["answers"]:
            start = answer["answer_start"]
            end = start + len(answer["text"])
            if text[start:end] != answer["text"]:
                raise ValueError(f"Invalid annotation in {raw['title']}: {name}")
            if (start, end) not in seen[name]:
                gold[name].append(Span(text=answer["text"], start=start, end=end))
                seen[name].add((start, end))
    if found != FIELDS.keys():
        raise ValueError(f"Missing CUAD categories in {raw['title']}")
    title: str = raw["title"]
    return Contract(hashlib.sha256(title.encode()).hexdigest()[:16], title, text, gold)


def load_contracts(directory: Path, split: str) -> list[Contract]:
    """Load canonical annotations with disjoint train/dev/official-test titles."""
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"Unknown split: {split}")
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for filename in SPLIT_FILES.values():
            path = directory / filename
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest()
                != manifest["files_sha256"][filename]
            ):
                raise ValueError(f"CUAD file checksum mismatch: {filename}")
    raw = _read_data(directory / SPLIT_FILES["all"])
    train_titles = {
        item["title"] for item in _read_data(directory / SPLIT_FILES["train"])
    }
    test_titles = {
        item["title"] for item in _read_data(directory / SPLIT_FILES["test"])
    }
    all_titles = {item["title"] for item in raw}
    if train_titles & test_titles or train_titles | test_titles != all_titles:
        raise ValueError("CUAD train/test titles overlap or fail to cover the corpus")
    if len(all_titles) != len(raw):
        raise ValueError("Duplicate contract titles")
    dev_titles = set(
        sorted(
            train_titles, key=lambda title: hashlib.sha256(title.encode()).hexdigest()
        )[:DEV_SIZE]
    )
    selected = {
        "train": train_titles - dev_titles,
        "dev": dev_titles,
        "test": test_titles,
    }[split]
    return [_parse_contract(item) for item in raw if item["title"] in selected]

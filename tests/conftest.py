"""Synthetic, freely redistributable CUAD-shaped fixtures."""

import json
from pathlib import Path

import pytest

from legal_doc_analyzer.schema import FIELDS


@pytest.fixture
def tiny_cuad(tmp_path, monkeypatch):
    def contract(title, text):
        questions = []
        for name, (label, _) in FIELDS.items():
            answers = []
            if name == "document_name":
                answers = [{"text": "SUPPLY AGREEMENT", "answer_start": 0}]
            questions.append(
                {
                    "question": f'Highlight "{label}" clauses',
                    "answers": answers,
                    "is_impossible": not answers,
                }
            )
        return {
            "title": title,
            "paragraphs": [{"context": text, "qas": questions}],
        }

    docs = [
        contract(f"filename-secret-{index}", "SUPPLY AGREEMENT\nAlpha Inc. pays.")
        for index in range(3)
    ]
    for filename, documents in {
        "CUADv1.json": docs,
        "train_separate_questions.json": docs[:2],
        "test.json": docs[2:],
    }.items():
        (tmp_path / filename).write_text(json.dumps({"data": documents}))
    monkeypatch.setattr("legal_doc_analyzer.dataset.DEV_SIZE", 1)
    return Path(tmp_path)

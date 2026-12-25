"""Verify deterministic synthetic Russian contracts and committed manifest."""

import hashlib
from pathlib import Path

from legal_doc_analyzer.synthetic_data import (
    SYNTHETIC_SPECS,
    generate_synthetic_docx,
)
from legal_doc_analyzer.validation import check_data, load_manifest
from legal_doc_analyzer.validation import main as validation_main


def test_synthetic_docx_generation_is_bit_deterministic(tmp_path):
    first = tmp_path / "first.docx"
    second = tmp_path / "second.docx"
    bytes_a = generate_synthetic_docx(SYNTHETIC_SPECS[0].document_id, first)
    bytes_b = generate_synthetic_docx(SYNTHETIC_SPECS[0].document_id, second)
    assert bytes_a == bytes_b
    assert hashlib.sha256(bytes_a).hexdigest() == hashlib.sha256(bytes_b).hexdigest()


def test_committed_synthetic_manifest_covers_all_risks_and_passes_prepare_check(
    tmp_path, monkeypatch
):
    manifest_path = Path(__file__).parents[1] / "data/ru-synthetic.json"
    manifest = load_manifest(manifest_path)
    assert manifest.annotation_status == "reviewed"
    assert len(manifest.cases) == 5

    # Every risk category has both positive and negative ground-truth cases.
    for risk_key in ("unilateral_termination", "auto_renewal", "asymmetric_penalty"):
        labels = [case.risks[risk_key] for case in manifest.cases]
        assert True in labels, f"Missing positive case for {risk_key}"
        assert False in labels, f"Missing negative case for {risk_key}"

    # Includes negative field checks and both answerable & unanswerable questions.
    assert any(
        not check.present for case in manifest.cases for check in case.fields.values()
    )
    assert any(q.present for case in manifest.cases for q in case.questions)
    assert any(not q.present for case in manifest.cases for q in case.questions)

    data_dir = tmp_path / "ru_synthetic"
    monkeypatch.setattr(
        "sys.argv",
        [
            "validation",
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "prepare",
        ],
    )
    assert validation_main() == 0
    summary = check_data(manifest, data_dir)
    assert summary["questions"] == 25
    assert len(summary["documents"]) == 5


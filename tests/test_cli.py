"""Exercise the complete offline CLI workflow with CUAD-shaped data."""

import json

from legal_doc_analyzer.cli import main


def test_predict_then_evaluate_and_protect_existing_output(
    tiny_cuad, tmp_path, monkeypatch
):
    predictions = tmp_path / "predictions.jsonl"
    report = tmp_path / "report.json"
    predict_args = [
        "legal-docs",
        "predict",
        "--backend",
        "regex",
        "--data-dir",
        str(tiny_cuad),
        "--split",
        "test",
        "--output",
        str(predictions),
    ]
    monkeypatch.setattr("sys.argv", predict_args)
    assert main() == 0
    original = predictions.read_text()
    assert main() == 1
    assert predictions.read_text() == original
    monkeypatch.setattr(
        "sys.argv",
        [
            "legal-docs",
            "evaluate",
            "--data-dir",
            str(tiny_cuad),
            "--split",
            "test",
            "--predictions",
            str(predictions),
            "--output",
            str(report),
        ],
    )
    assert main() == 0
    assert json.loads(report.read_text())["documents"] == 1

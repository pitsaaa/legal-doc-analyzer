"""Protect annotation offsets and document split boundaries."""

import hashlib
import io
import json
import zipfile

import httpx
import pytest

from legal_doc_analyzer import dataset
from legal_doc_analyzer.dataset import download_cuad, load_contracts


def test_splits_are_disjoint_and_preserve_official_test(tiny_cuad):
    splits = {
        split: load_contracts(tiny_cuad, split) for split in ("train", "dev", "test")
    }
    ids = [{doc.document_id for doc in docs} for docs in splits.values()]
    assert all(len(items) == 1 for items in ids)
    assert len(set.union(*ids)) == 3
    assert splits["test"][0].title == "filename-secret-2"
    assert load_contracts(tiny_cuad, "dev") == splits["dev"]


def test_loader_rejects_incorrect_gold_coordinates(tiny_cuad):
    path = tiny_cuad / "CUADv1.json"
    payload = json.loads(path.read_text())
    payload["data"][2]["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = 1
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Invalid annotation"):
        load_contracts(tiny_cuad, "test")


def test_loader_rejects_leakage_between_official_splits(tiny_cuad):
    path = tiny_cuad / "test.json"
    path.write_text((tiny_cuad / "train_separate_questions.json").read_text())
    with pytest.raises(ValueError, match="overlap"):
        load_contracts(tiny_cuad, "dev")


@pytest.mark.parametrize("valid_checksum", [True, False])
def test_downloader_checks_archive_and_extracts_only_known_files(
    tmp_path, monkeypatch, valid_checksum
):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for name in dataset.SPLIT_FILES.values():
            archive.writestr(name, '{"data": []}')
        archive.writestr("../unexpected.txt", "must not be extracted")
    data = payload.getvalue()
    client_class = httpx.Client
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=data))
    monkeypatch.setattr(
        dataset.httpx,
        "Client",
        lambda **kwargs: client_class(transport=transport, **kwargs),
    )
    monkeypatch.setattr(
        dataset,
        "CUAD_SHA256",
        hashlib.sha256(data).hexdigest() if valid_checksum else "wrong",
    )
    destination = tmp_path / "cuad"
    if not valid_checksum:
        with pytest.raises(ValueError, match="checksum mismatch"):
            download_cuad(destination)
        assert not destination.exists()
        return
    download_cuad(destination)
    assert {path.name for path in destination.iterdir()} == {
        *dataset.SPLIT_FILES.values(),
        "manifest.json",
    }
    assert not (tmp_path / "unexpected.txt").exists()

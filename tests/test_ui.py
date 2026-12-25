"""Exercise the complete UI without paid API calls."""

from pathlib import Path
from types import SimpleNamespace

import httpx
from streamlit.testing.v1 import AppTest

from legal_doc_analyzer.pipeline.llm_client import ground_quote_in_clause
from legal_doc_analyzer.pipeline.models import (
    SUMMARY_FIELDS,
    AnalysisResult,
    ChatAnswer,
    ContractSummary,
    ExtractedField,
)
from legal_doc_analyzer.pipeline.parser import parse_contract_bytes
from legal_doc_analyzer.pipeline.retriever import ClauseIndex
from legal_doc_analyzer.pipeline.segmenter import segment_contract
from legal_doc_analyzer.pipeline.service import AnalyzedContract
from legal_doc_analyzer.ui import _highlight_clause

APP_PATH = Path(__file__).parents[1] / "src/legal_doc_analyzer/ui.py"


def _sample():
    document = parse_contract_bytes(
        "1. ПРЕДМЕТ\n1.1. Поставка оборудования за 200 000 руб.".encode(), "demo.txt"
    )
    clauses = segment_contract(document)
    citation = ground_quote_in_clause("200 000 руб.", clauses[0])
    fields = {
        key: ExtractedField(key=key, label=label, found=False)
        for key, label in SUMMARY_FIELDS.items()
    }
    fields["price"] = ExtractedField(
        key="price",
        label="Цена",
        found=True,
        value="200 000 руб.",
        citations=[citation],
    )
    result = AnalysisResult(
        document=document,
        clauses=clauses,
        summary=ContractSummary(fields=fields),
        risks=[],
        model="offline-test",
    )
    return AnalyzedContract(result=result, index=ClauseIndex(clauses)), citation


def test_upload_chat_citation_rerun_and_document_reset(monkeypatch):
    analyzed, citation = _sample()
    calls = []

    def analyze(data, filename, *, on_progress):
        calls.append("analyze")
        on_progress("Проверка")
        return analyzed

    def ask(question, contract):
        calls.append("ask")
        assert contract is analyzed
        return ChatAnswer(
            question=question,
            found=True,
            answer="200 000 руб. (п. 1.1)",
            citations=[citation],
        )

    monkeypatch.setattr(
        "legal_doc_analyzer.ui.ContractAnalyzer.from_environment",
        lambda: SimpleNamespace(analyze_bytes=analyze, ask=ask),
    )
    app = AppTest.from_file(str(APP_PATH), default_timeout=10).run()
    assert app.button[0].disabled
    app.file_uploader[0].set_value(
        ("demo.docx", b"file", "application/octet-stream")
    ).run()
    app.button[0].click().run()
    assert not app.exception
    assert calls == ["analyze"]
    app.run()
    assert calls == ["analyze"]
    app.text_input[0].input("Какова цена?")
    next(b for b in app.button if b.label == "Задать вопрос").click().run()
    assert not app.exception
    assert calls == ["analyze", "ask"]
    assert len(app.chat_message) == 2
    next(b for b in app.button if b.key == "cite:answer:0:0").click().run()
    assert app.session_state["source_clause"] == citation.unique_id
    assert app.session_state["source_citations"] == [citation]
    assert calls == ["analyze", "ask"]
    app.file_uploader[0].set_value(("other.pdf", b"different", "application/pdf")).run()
    assert "analyzed" not in app.session_state
    assert "answers" not in app.session_state
    assert not app.exception


def test_analysis_timeout_is_safe_and_does_not_store_result(monkeypatch):
    def fail(*args, **kwargs):
        raise httpx.ReadTimeout("sensitive-provider-details")

    monkeypatch.setattr(
        "legal_doc_analyzer.ui.ContractAnalyzer.from_environment",
        lambda: SimpleNamespace(analyze_bytes=fail),
    )
    app = AppTest.from_file(str(APP_PATH), default_timeout=10).run()
    app.file_uploader[0].set_value(("demo.pdf", b"bad", "application/pdf")).run()
    app.button[0].click().run()
    assert not app.exception
    assert "вовремя" in app.error[0].value
    assert "sensitive" not in app.error[0].value
    assert "analyzed" not in app.session_state


def test_source_html_escapes_contract_and_highlights_verified_quote():
    document = parse_contract_bytes(
        '1.1. Цена <script>alert("x")</script> 100 рублей.'.encode(), "demo.txt"
    )
    clause = segment_contract(document)[0]
    citation = ground_quote_in_clause("100 рублей", clause)
    rendered = _highlight_clause(clause, [citation])
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "<mark>100 рублей</mark>" in rendered

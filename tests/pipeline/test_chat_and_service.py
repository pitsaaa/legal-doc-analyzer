"""End-to-end offline tests for RAG chat, ContractAnalyzer facade, and CLI."""

import json

import docx
import httpx
import pytest

from legal_doc_analyzer.cli import main
from legal_doc_analyzer.llm_baseline import LLMConfig
from legal_doc_analyzer.pipeline.chat import NOT_FOUND_MESSAGE, answer_question
from legal_doc_analyzer.pipeline.llm_client import StructuredLLMClient
from legal_doc_analyzer.pipeline.parser import parse_contract_bytes
from legal_doc_analyzer.pipeline.retriever import ClauseIndex
from legal_doc_analyzer.pipeline.segmenter import segment_contract
from legal_doc_analyzer.pipeline.service import ContractAnalyzer


def _mock_response(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(payload, ensure_ascii=False)},
                }
            ]
        },
    )


def _make_sample_docx(path) -> None:
    document = docx.Document()
    document.add_paragraph("ДОГОВОР ПОСТАВКИ № 7")
    document.add_paragraph("ООО «Север» (Поставщик) и ООО «Юг» (Покупатель).")
    document.add_paragraph("1. ПРЕДМЕТ И ЦЕНА")
    document.add_paragraph(
        "1.1. Поставщик поставляет оборудование на сумму 200 000 руб."
    )
    document.add_paragraph("2. СПОРЫ")
    document.add_paragraph("2.1. Споры рассматриваются в Арбитражном суде г. Казани.")
    document.save(path)


def test_chat_rejects_ungrounded_hallucination_as_not_found():
    text = "1. СПОРЫ\n1.1. Споры рассматриваются в Арбитражном суде г. Казани."
    doc = parse_contract_bytes(text.encode("utf-8"), "dispute.txt")
    index = ClauseIndex(segment_contract(doc))
    client = StructuredLLMClient(
        LLMConfig(api_key="test-key", model="test-model"),
        transport=httpx.MockTransport(
            lambda request: _mock_response(
                {
                    "found": True,
                    "answer": "Споры рассматриваются в суде Лондона.",
                    "citations": [{"clause_id": "1.1", "quote": "суде Лондона"}],
                }
            )
        ),
    )
    answer = answer_question("Какая подсудность споров?", index, client)
    assert answer.found is False
    assert answer.answer == NOT_FOUND_MESSAGE
    assert any("rejected" in warning for warning in answer.warnings)


def test_empty_document_fails_before_any_llm_request():
    def unexpected_request(request):
        raise AssertionError("Empty documents must never reach the provider")

    analyzer = ContractAnalyzer(
        StructuredLLMClient(
            LLMConfig(api_key="test-key", model="test-model"),
            transport=httpx.MockTransport(unexpected_request),
        )
    )
    with pytest.raises(ValueError, match="No extractable text"):
        analyzer.analyze_bytes(b"", "empty.txt")


def test_end_to_end_analyzer_and_cli_analyze(tmp_path, monkeypatch):
    contract_path = tmp_path / "contract.docx"
    output_path = tmp_path / "analysis.json"
    _make_sample_docx(contract_path)

    summary_responses = iter(
        [
            # Summary group 1
            {
                "fields": [
                    {
                        "key": "parties",
                        "found": True,
                        "value": "ООО «Север» и ООО «Юг»",
                        "citations": [
                            {
                                "clause_id": "Преамбула",
                                "quote": (
                                    "ООО «Север» (Поставщик) и ООО «Юг» (Покупатель)."
                                ),
                            }
                        ],
                    },
                    {
                        "key": "subject",
                        "found": True,
                        "value": "Поставка оборудования",
                        "citations": [
                            {
                                "clause_id": "1.1",
                                "quote": (
                                    "Поставщик поставляет оборудование "
                                    "на сумму 200 000 руб."
                                ),
                            }
                        ],
                    },
                    {
                        "key": "price",
                        "found": True,
                        "value": "200 000 руб.",
                        "citations": [
                            {"clause_id": "1.1", "quote": "на сумму 200 000 руб."}
                        ],
                    },
                    {"key": "term", "found": False, "value": "", "citations": []},
                ]
            },
            # Summary group 2
            {
                "fields": [
                    {"key": "liability", "found": False, "value": "", "citations": []},
                    {
                        "key": "termination",
                        "found": False,
                        "value": "",
                        "citations": [],
                    },
                    {
                        "key": "jurisdiction",
                        "found": True,
                        "value": "Арбитражный суд г. Казани",
                        "citations": [
                            {
                                "clause_id": "2.1",
                                "quote": (
                                    "Споры рассматриваются в Арбитражном суде "
                                    "г. Казани."
                                ),
                            }
                        ],
                    },
                ]
            },
        ]
    )

    def dispatch(request: httpx.Request) -> httpx.Response:
        system = json.loads(request.content)["messages"][0]["content"]
        if '"_RawGroupResponse"' in system:
            return _mock_response(next(summary_responses))
        if '"_BinaryRiskResponse"' in system:
            return _mock_response({"present": False, "citations": []})
        if '"_PenaltyExtractionResponse"' in system:
            return _mock_response({"parties": []})
        return _mock_response(
            {
                "found": True,
                "answer": (
                    "Споры рассматриваются в Арбитражном суде г. Казани (п. 2.1)."
                ),
                "citations": [
                    {
                        "clause_id": "2.1",
                        "quote": (
                            "Споры рассматриваются в Арбитражном суде г. Казани."
                        ),
                    }
                ],
            }
        )

    transport = httpx.MockTransport(dispatch)
    monkeypatch.setenv("NEURAL_DEEP_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("EMBEDDING_BACKEND", "lexical")
    orig_from_env = ContractAnalyzer.from_environment
    monkeypatch.setattr(
        "legal_doc_analyzer.cli.ContractAnalyzer.from_environment",
        classmethod(
            lambda cls, enable_ocr=None: orig_from_env(
                enable_ocr=enable_ocr, transport=transport
            )
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "legal-docs",
            "analyze",
            str(contract_path),
            "--output",
            str(output_path),
            "--question",
            "Какой суд рассматривает споры?",
        ],
    )
    assert main() == 0
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["document"]["source_format"] == "docx"
    assert saved["summary"]["fields"]["jurisdiction"]["found"] is True
    assert saved["risks"] == []
    assert saved["chat_answer"]["found"] is True
    assert saved["chat_answer"]["citations"][0]["clause_id"] == "2.1"

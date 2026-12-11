"""Offline tests for Russian contract clause segmentation and exact offsets."""

from legal_doc_analyzer.pipeline.parser import parse_contract_bytes
from legal_doc_analyzer.pipeline.segmenter import segment_contract

SAMPLE_CONTRACT = """ДОГОВОР ОКАЗАНИЯ УСЛУГ № 42
ООО «Альфа» (Заказчик) и ООО «Бета» (Исполнитель) заключили настоящий договор.

1. ПРЕДМЕТ ДОГОВОРА
1.1. Исполнитель обязуется оказать услуги по разработке ПО.
1.2. Дата начала работ: 01.02.2026 года.

2. ОТВЕТСТВЕННОСТЬ СТОРОН
2.1. За просрочку оплаты Заказчик уплачивает пеню 0.05% в день.
2.2. За просрочку сдачи Исполнитель уплачивает пеню 0.5% в день без ограничения.

ПРИЛОЖЕНИЕ № 1
1.1. Спецификация услуг.
| Услуга | Сумма |
| Разработка | 1 000 000 руб. |
"""


def test_segmenter_extracts_preamble_clauses_annex_and_table_offsets():
    doc = parse_contract_bytes(SAMPLE_CONTRACT.encode("utf-8"), "sample.txt")
    clauses = segment_contract(doc)
    ids = [clause.unique_id for clause in clauses]

    assert "Преамбула" in ids
    assert "1.1" in ids
    assert "1.2" in ids
    assert "2.1" in ids
    assert "2.2" in ids
    assert "Прил.1:1.1" in ids
    assert any(clause.is_table for clause in clauses)

    # Every clause's offsets must match its exact text slice in doc.text.
    for clause in clauses:
        assert doc.text[clause.start : clause.end].strip() == clause.text.strip()

    clause_12 = next(c for c in clauses if c.unique_id == "1.2")
    assert "01.02.2026" in clause_12.text
    assert clause_12.section_title == "1. ПРЕДМЕТ ДОГОВОРА"


def test_segmenter_falls_back_to_paragraphs_without_numbering():
    freeform = "Первый абзац договора без нумерации.\n\nВторой абзац про оплату."
    doc = parse_contract_bytes(freeform.encode("utf-8"), "freeform.txt")
    clauses = segment_contract(doc)
    assert len(clauses) == 2
    assert [c.unique_id for c in clauses] == ["Абз.1", "Абз.2"]
    for clause in clauses:
        assert doc.text[clause.start : clause.end] == clause.text


def test_clause_number_on_separate_pdf_line():
    from legal_doc_analyzer.pipeline.parser import parse_contract_bytes

    document = parse_contract_bytes(
        "1. ПРЕДМЕТ\n1.1.\nПоставка оборудования.\n1.2.\nЦена 100 рублей.".encode(),
        "contract.txt",
    )
    clauses = segment_contract(document)
    assert [clause.clause_id for clause in clauses] == ["1.1", "1.2"]
    assert all(document.text[c.start : c.end] == c.text for c in clauses)

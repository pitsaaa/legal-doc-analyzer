"""Offline tests for DOCX, PDF, and text contract parsing."""

import docx
import fitz
import pytest
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from legal_doc_analyzer.pipeline.parser import parse_contract, parse_contract_bytes


def test_parse_docx_preserves_paragraphs_and_tables(tmp_path):
    path = tmp_path / "contract.docx"
    document = docx.Document()
    document.add_paragraph("ДОГОВОР ПОСТАВКИ № 1")
    document.add_paragraph("1. ПРЕДМЕТ ДОГОВОРА")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Товар"
    table.cell(0, 1).text = "Цена"
    table.cell(1, 0).text = "Сервер"
    table.cell(1, 1).text = "500 000 руб."
    document.add_paragraph("2. СРОК ДЕЙСТВИЯ")
    document.save(path)

    parsed = parse_contract(path)
    assert parsed.source_format == "docx"
    assert not parsed.warnings
    assert "ДОГОВОР ПОСТАВКИ № 1" in parsed.text
    assert "| Сервер | 500 000 руб. |" in parsed.text
    assert parsed.text.index("1. ПРЕДМЕТ ДОГОВОРА") < parsed.text.index("| Сервер |")
    assert parsed.text.index("| Сервер |") < parsed.text.index("2. СРОК ДЕЙСТВИЯ")


def test_parse_pdf_extracts_text_and_strips_repeated_headers(tmp_path):
    path = tmp_path / "contract.pdf"
    pdf = fitz.open()
    for page_num in range(1, 4):
        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            f"CONFIDENTIAL HEADER\n"
            f"Section {page_num}. Contract obligations and payment terms "
            f"for delivery number {page_num} under agreement.\n"
            f"{page_num}",
        )
    pdf.save(path)
    pdf.close()

    parsed = parse_contract(path)
    assert parsed.source_format == "pdf"
    assert parsed.page_count == 3
    assert "CONFIDENTIAL HEADER" not in parsed.text
    assert "Section 1." in parsed.text
    assert "Section 3." in parsed.text


def test_parse_empty_pdf_warns_about_ocr_without_crashing():
    pdf = fitz.open()
    pdf.new_page()
    raw = pdf.tobytes()
    pdf.close()

    parsed = parse_contract_bytes(raw, "scan.pdf", enable_ocr=False)
    assert parsed.source_format == "pdf"
    assert parsed.used_ocr is False
    assert any("ENABLE_OCR" in warning for warning in parsed.warnings)


def test_parse_unsupported_extension_raises():
    with pytest.raises(ValueError, match="Unsupported contract format"):
        parse_contract_bytes(b"data", "contract.rtf")


def test_docx_automatic_multilevel_numbering_and_restart(tmp_path):
    document = docx.Document()
    root = document.part.numbering_part.element
    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), "99")
    for depth, template in [(0, "%1."), (1, "%1.%2.")]:
        level = OxmlElement("w:lvl")
        level.set(qn("w:ilvl"), str(depth))
        for tag, value in [
            ("start", "1"),
            ("numFmt", "decimal"),
            ("lvlText", template),
        ]:
            item = OxmlElement(f"w:{tag}")
            item.set(qn("w:val"), value)
            level.append(item)
        abstract.append(level)
    root.append(abstract)
    num = root.add_num(99)
    for depth, text in [
        (0, "ПРЕДМЕТ ДОГОВОРА"),
        (1, "Поставка оборудования."),
        (1, "Доставка по адресу заказчика."),
        (0, "ЦЕНА ДОГОВОРА"),
        (1, "Стоимость 100 рублей."),
    ]:
        paragraph = document.add_paragraph(text)
        num_pr = paragraph._p.get_or_add_pPr().get_or_add_numPr()
        num_pr.get_or_add_numId().val = num.numId
        num_pr.get_or_add_ilvl().val = depth
    path = tmp_path / "numbered.docx"
    document.save(path)
    parsed = parse_contract(path)
    assert "1.1. Поставка оборудования." in parsed.text
    assert "1.2. Доставка по адресу заказчика." in parsed.text
    assert "2.1. Стоимость 100 рублей." in parsed.text

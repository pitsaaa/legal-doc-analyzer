"""Offline tests for DOCX, PDF, and text contract parsing."""

import docx
import fitz
import pytest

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

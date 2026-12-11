"""Parse DOCX, PDF, and plain-text contracts into normalized text."""

import io
import logging
import re
from collections import Counter
from pathlib import Path

import docx
import fitz
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from legal_doc_analyzer.pipeline.docx_numbering import DocxNumbering
from legal_doc_analyzer.pipeline.models import ParsedDocument
from legal_doc_analyzer.schema import text_hash

__all__ = ["parse_contract", "parse_contract_bytes"]

LOGGER = logging.getLogger(__name__)
MIN_TEXT_CHARS_PER_PAGE = 40
PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:страница|стр\.?|page)?\s*\d+\s*(?:из|of|/)?\s*\d*\s*$",
    re.IGNORECASE,
)


def _normalize_line(line: str) -> str:
    cleaned = line.replace("\u00a0", " ").replace("\t", " ")
    return re.sub(r"[ ]{2,}", " ", cleaned).strip()


def _normalize_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_normalize_line(line) for line in text.split("\n")]
    normalized = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", normalized).strip()


def _format_table(table: Table) -> str:
    rows: list[str] = []
    for row in table.rows:
        cells = [_normalize_line(cell.text).replace("\n", " ") for cell in row.cells]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _iter_docx_blocks(document: DocxDocument, numbering: DocxNumbering) -> list[str]:
    blocks: list[str] = []
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, document)
            text = _normalize_line(paragraph.text)
            label = numbering.label(paragraph)
            if text:
                if label and not text.startswith(label + " "):
                    text = f"{label} {text}"
                blocks.append(text)
        elif isinstance(child, CT_Tbl):
            rendered = _format_table(Table(child, document))
            if rendered:
                blocks.append(rendered)
    return blocks


def _parse_docx(data: bytes, filename: str) -> ParsedDocument:
    document = docx.Document(io.BytesIO(data))
    numbering = DocxNumbering(document)
    blocks = _iter_docx_blocks(document, numbering)
    text = _normalize_text("\n\n".join(blocks))
    warnings: list[str] = []
    if numbering.unsupported:
        warnings.append("Some non-decimal DOCX list labels could not be reconstructed")
    if not text:
        warnings.append("DOCX document contains no extractable text")
    return ParsedDocument(
        filename=filename,
        source_format="docx",
        text=text,
        text_sha256=text_hash(text),
        page_count=1,
        used_ocr=False,
        warnings=warnings,
    )


def _strip_repeated_headers_footers(pages: list[str]) -> list[str]:
    if len(pages) < 3:
        return pages
    first_lines: Counter[str] = Counter()
    last_lines: Counter[str] = Counter()
    split_pages: list[list[str]] = []
    for page in pages:
        lines = [line for line in page.split("\n") if line.strip()]
        split_pages.append(lines)
        if lines:
            first_lines[lines[0]] += 1
            last_lines[lines[-1]] += 1
    threshold = max(2, len(pages) // 2 + 1)
    repeated_first = {line for line, count in first_lines.items() if count >= threshold}
    repeated_last = {line for line, count in last_lines.items() if count >= threshold}
    cleaned_pages: list[str] = []
    for lines in split_pages:
        if lines and lines[0] in repeated_first:
            lines = lines[1:]
        if lines and lines[-1] in repeated_last:
            lines = lines[:-1]
        lines = [line for line in lines if not PAGE_NUMBER_RE.match(line)]
        cleaned_pages.append("\n".join(lines))
    return cleaned_pages


def _ocr_pdf(pdf_doc: fitz.Document) -> tuple[list[str], list[str]]:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return [], [
            "PDF has minimal text layer; install optional [ocr] extras and "
            "Tesseract to enable OCR"
        ]
    pages: list[str] = []
    for page in pdf_doc:
        pixmap = page.get_pixmap(dpi=200)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        pages.append(
            _normalize_text(pytesseract.image_to_string(image, lang="rus+eng"))
        )
    return pages, []


def _parse_pdf(data: bytes, filename: str, *, enable_ocr: bool) -> ParsedDocument:
    warnings: list[str] = []
    used_ocr = False
    with fitz.open(stream=data, filetype="pdf") as pdf_doc:
        page_count = max(1, len(pdf_doc))
        raw_pages = [_normalize_text(page.get_text("text")) for page in pdf_doc]
        non_ws = sum(len(re.sub(r"\s+", "", page)) for page in raw_pages)
        if non_ws < MIN_TEXT_CHARS_PER_PAGE * page_count:
            if enable_ocr:
                ocr_pages, ocr_warnings = _ocr_pdf(pdf_doc)
                warnings.extend(ocr_warnings)
                if ocr_pages:
                    raw_pages = ocr_pages
                    used_ocr = True
            else:
                warnings.append(
                    "PDF has little or no extractable text; scanned PDF may "
                    "require ENABLE_OCR=true"
                )
    cleaned_pages = _strip_repeated_headers_footers(raw_pages)
    text = _normalize_text("\n\n".join(page for page in cleaned_pages if page))
    return ParsedDocument(
        filename=filename,
        source_format="pdf",
        text=text,
        text_sha256=text_hash(text),
        page_count=page_count,
        used_ocr=used_ocr,
        warnings=warnings,
    )


def parse_contract_bytes(
    data: bytes, filename: str, *, enable_ocr: bool = False
) -> ParsedDocument:
    """Parse raw DOCX, PDF, or UTF-8 text bytes into a ParsedDocument."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".docx":
        return _parse_docx(data, filename)
    if suffix == ".pdf":
        return _parse_pdf(data, filename, enable_ocr=enable_ocr)
    if suffix in {".txt", ".md"}:
        text = _normalize_text(data.decode("utf-8"))
        return ParsedDocument(
            filename=filename,
            source_format="text",
            text=text,
            text_sha256=text_hash(text),
            page_count=1,
            used_ocr=False,
        )
    raise ValueError(f"Unsupported contract format: {suffix or filename}")


def parse_contract(path: Path, *, enable_ocr: bool = False) -> ParsedDocument:
    """Read and parse a contract file from disk."""
    if not path.is_file():
        raise ValueError(f"Contract file not found: {path}")
    LOGGER.info("Parsing contract %s", path.name)
    return parse_contract_bytes(path.read_bytes(), path.name, enable_ocr=enable_ocr)

"""Segment Russian legal contracts into clauses with exact character offsets."""

import re
from dataclasses import dataclass

from legal_doc_analyzer.pipeline.models import Clause, ParsedDocument

__all__ = ["segment_contract"]

ANNEX_RE = re.compile(
    r"^(?:ПРИЛОЖЕНИЕ|Приложение)\s*(?:№\s*)?(?P<num>\d+[а-яА-Я]?)",
)
NAMED_SECTION_RE = re.compile(
    r"^(?:(?:РАЗДЕЛ|Раздел|СТАТЬЯ|Статья)\s+(?P<num>[IVXLCDM]+|\d+)\.?\s*"
    r"(?P<title>.*)"
    r"|(?P<reqs>(?:АДРЕСА,?\s+)?РЕКВИЗИТЫ(?:\s+И\s+ПОДПИСИ)?\s+СТОРОН.*))$",
)
NUMBERED_SECTION_RE = re.compile(
    r"^(?P<num>\d{1,2})\.\s+(?P<title>[А-ЯЁA-Z][^\n]{2,120})$",
)
CLAUSE_RE = re.compile(
    r"^(?:п\.?\s*)?(?P<num>\d{1,2}(?:\.\d{1,2}){1,3})\.?(?:\s+(?P<body>.+))?$",
)
SINGLE_LEVEL_CLAUSE_RE = re.compile(
    r"^(?:п\.?\s*)?(?P<num>\d{1,2})\.\s+(?P<body>.+)$",
)
DATE_LIKE_RE = re.compile(r"^\d{2}\.\d{2}\.\d{4}\b")


@dataclass
class _LineSpan:
    text: str
    start: int
    end: int


def _iter_lines(text: str) -> list[_LineSpan]:
    spans: list[_LineSpan] = []
    cursor = 0
    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.strip()
        if stripped:
            rel_start = raw_line.find(stripped)
            start = cursor + rel_start
            end = start + len(stripped)
            spans.append(_LineSpan(stripped, start, end))
        cursor += len(raw_line)
    return spans


def _is_section_heading(line: str) -> tuple[str, str] | None:
    named = NAMED_SECTION_RE.match(line)
    if named:
        if named.group("reqs"):
            return ("Реквизиты", line)
        num = named.group("num")
        title = (named.group("title") or "").strip()
        return (num, f"{num}. {title}".strip(". "))
    numbered = NUMBERED_SECTION_RE.match(line)
    if numbered:
        title = numbered.group("title").strip()
        # A heading is short and does not end with a sentence-ending semicolon or comma.
        words = title.split()
        is_upper_title = title.isupper()
        is_short_heading = len(words) <= 10 and not title.endswith((".", ";", ","))
        if is_upper_title or is_short_heading:
            return (numbered.group("num"), f"{numbered.group('num')}. {title}")
    return None


def _match_clause_id(line: str) -> str | None:
    if DATE_LIKE_RE.match(line):
        return None
    multi = CLAUSE_RE.match(line)
    if multi:
        return multi.group("num")
    single = SINGLE_LEVEL_CLAUSE_RE.match(line)
    if single:
        return single.group("num")
    return None


def _make_unique_id(base_id: str, annex_prefix: str, counts: dict[str, int]) -> str:
    candidate = f"{annex_prefix}{base_id}" if annex_prefix else base_id
    count = counts.get(candidate, 0) + 1
    counts[candidate] = count
    return candidate if count == 1 else f"{candidate}#{count}"


def _fallback_paragraphs(text: str) -> list[Clause]:
    clauses: list[Clause] = []
    for index, match in enumerate(re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", text), 1):
        chunk = match.group(0).strip()
        if not chunk:
            continue
        rel_start = match.group(0).find(chunk)
        start = match.start() + rel_start
        end = start + len(chunk)
        is_table = all(line.startswith("|") for line in chunk.splitlines())
        clauses.append(
            Clause(
                unique_id=f"Абз.{index}",
                clause_id=f"Абз. {index}",
                section_title="Текст договора",
                text=chunk,
                start=start,
                end=end,
                is_table=is_table,
            )
        )
    return clauses


def segment_contract(document: ParsedDocument) -> list[Clause]:
    """Split a parsed contract into numbered clauses with fallback to paragraphs."""
    text = document.text
    if not text.strip():
        return []
    lines = _iter_lines(text)
    clauses: list[Clause] = []
    id_counts: dict[str, int] = {}

    current_section = "Преамбула"
    annex_prefix = ""
    current_id: str | None = None
    current_start = 0
    current_end = 0
    current_is_table = False
    found_structured = False

    def flush() -> None:
        nonlocal current_id, current_start, current_end, current_is_table
        if current_id is None or current_end <= current_start:
            return
        chunk = text[current_start:current_end].strip()
        if chunk:
            unique_id = _make_unique_id(current_id, annex_prefix, id_counts)
            clauses.append(
                Clause(
                    unique_id=unique_id,
                    clause_id=current_id,
                    section_title=current_section,
                    text=chunk,
                    start=current_start,
                    end=current_end,
                    is_table=current_is_table,
                )
            )
        current_id = None
        current_is_table = False

    for line in lines:
        if line.text.startswith("|") and line.text.endswith("|"):
            if current_is_table:
                current_end = line.end
            else:
                flush()
                current_id = "Таблица"
                current_start = line.start
                current_end = line.end
                current_is_table = True
            continue
        if current_is_table:
            flush()

        annex = ANNEX_RE.match(line.text)
        if annex:
            flush()
            annex_prefix = f"Прил.{annex.group('num')}:"
            current_section = line.text
            found_structured = True
            continue

        heading = _is_section_heading(line.text)
        if heading:
            flush()
            _, section_title = heading
            current_section = section_title
            found_structured = True
            continue

        clause_num = _match_clause_id(line.text)
        if clause_num:
            flush()
            current_id = clause_num
            current_start = line.start
            current_end = line.end
            found_structured = True
            continue

        if current_id is None:
            current_id = (
                "Преамбула" if current_section == "Преамбула" else current_section[:32]
            )
            current_start = line.start
            current_end = line.end
        else:
            current_end = line.end

    flush()
    if not found_structured and len(clauses) <= 1:
        return _fallback_paragraphs(text)
    return clauses

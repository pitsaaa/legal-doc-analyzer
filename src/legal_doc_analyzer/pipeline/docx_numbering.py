"""Recover decimal Word list labels omitted by Paragraph.text."""

import re
from collections import defaultdict
from typing import Any

from docx.document import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

__all__ = ["DocxNumbering"]


def _value(element: Any, tag: str, default: str = "") -> str:
    child = element.find(qn(f"w:{tag}"))
    return str(child.get(qn("w:val"), default)) if child is not None else default


class DocxNumbering:
    """Resolve decimal lists, parent counters, starts, and level overrides.

    Exotic labels and field-based numbering remain unsupported and are reported.
    """

    def __init__(self, document: Document) -> None:
        root = document.part.numbering_part.element
        self._abstract = {
            node.get(qn("w:abstractNumId")): node
            for node in root.findall(qn("w:abstractNum"))
        }
        self._nums = {
            node.get(qn("w:numId")): node for node in root.findall(qn("w:num"))
        }
        self._counts: dict[str, dict[int, int]] = defaultdict(dict)
        self.unsupported = False

    def _level(self, num: Any, depth: int) -> tuple[Any, int]:
        abstract = self._abstract.get(_value(num, "abstractNumId"))
        level = None
        if abstract is not None:
            level = next(
                (
                    node
                    for node in abstract.findall(qn("w:lvl"))
                    if node.get(qn("w:ilvl")) == str(depth)
                ),
                None,
            )
        start_override = None
        for override in num.findall(qn("w:lvlOverride")):
            if override.get(qn("w:ilvl")) == str(depth):
                replacement = override.find(qn("w:lvl"))
                if replacement is not None:
                    level = replacement
                start_override = _value(override, "startOverride") or None
        start = int(
            start_override
            or (_value(level, "start", "1") if level is not None else "1")
        )
        return level, start

    def label(self, paragraph: Paragraph) -> str:
        """Return the rendered list prefix, or an empty string for plain text."""
        num_pr = None
        p_pr = paragraph._p.pPr
        if p_pr is not None:
            num_pr = p_pr.numPr
        style = paragraph.style
        while num_pr is None and style is not None:
            style_pr = style.element.find(qn("w:pPr"))
            if style_pr is not None:
                num_pr = style_pr.find(qn("w:numPr"))
            style = style.base_style
        if num_pr is None:
            return ""
        num_id = _value(num_pr, "numId")
        if not num_id or num_id == "0":
            return ""
        num = self._nums.get(num_id)
        if num is None:
            self.unsupported = True
            return ""
        depth = int(_value(num_pr, "ilvl", "0"))
        level, start = self._level(num, depth)
        if level is None:
            self.unsupported = True
            return ""
        fmt = _value(level, "numFmt")
        if fmt == "bullet":
            return "•"
        if fmt != "decimal":
            self.unsupported = True
            return ""
        counts = self._counts[num_id]
        for parent in range(depth):
            counts.setdefault(parent, self._level(num, parent)[1])
        counts[depth] = counts.get(depth, start - 1) + 1
        for child in list(counts):
            if child > depth:
                del counts[child]
        template = _value(level, "lvlText")
        return re.sub(
            r"%([1-9])", lambda m: str(counts.get(int(m[1]) - 1, 1)), template
        )

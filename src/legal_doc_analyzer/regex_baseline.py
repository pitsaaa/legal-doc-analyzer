"""Fixed English regex rules; no training, gold labels, or model calls."""

import re

from legal_doc_analyzer.schema import Prediction, Span, empty_fields, text_hash

__all__ = ["predict_regex"]

MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
DATE = (
    rf"(?:{MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\s*,?\s*\d{{4}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?(?:\s+day)?\s+of\s+{MONTH}\s*,?\s*\d{{4}}"
    r"|\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})"
)
DATE_RULES = {
    "agreement_date": rf"\b(?:dated(?:\s+as\s+of)?|made\s+as\s+of)\s+(?P<value>{DATE})",
    "effective_date": (
        r"\b(?:effective(?:\s+as\s+of|\s+on|\s+date\s*:?\s*)?)"
        rf"\s+(?P<value>{DATE})"
    ),
    "expiration_date": (
        rf"\b(?:expires?\s+on|ends?\s+on|until|ending\s+on)\s+(?P<value>{DATE})"
    ),
}
CLAUSE_RULES = {
    "renewal_term": (
        r"\b(?:automatic(?:ally)?\s+(?:renew|extend)|renew(?:al|ed)?\s+(?:term|for)"
        r"|successive\s+\w+\s+(?:year|month))"
    ),
    "renewal_notice": (
        r"\b(?:notice|notif\w+)\b[\s\S]{0,180}"
        r"\b(?:renew|expir|end\s+of\s+the\s+term)"
        r"|\b(?:renew|expir)\w*\b[\s\S]{0,180}\bnotice\b"
    ),
    "governing_law": (
        r"\b(?:governed\s+by|construed\s+in\s+accordance\s+with"
        r"|laws\s+of\s+the\s+state)\b"
    ),
    "termination_for_convenience": (
        r"\b(?:terminat\w*\s+(?:without\s+cause|for\s+convenience"
        r"|at\s+(?:any|its)\s+(?:time|sole\s+discretion))"
        r"|(?:either\s+party|\w+)\s+may\s+terminate\s+"
        r"(?:this\s+agreement\s+)?(?:without\s+cause|for\s+any\s+reason))\b"
    ),
    "liability_cap": (
        r"\b(?:(?:aggregate|total|maximum)\s+liability|liability\s+"
        r"(?:shall\s+not\s+exceed|is\s+limited|will\s+not\s+exceed)"
        r"|limitation\s+of\s+liability)\b"
    ),
    "uncapped_liability": (
        r"\b(?:unlimited\s+liability|liability\s+"
        r"(?:shall\s+not\s+be\s+limited|is\s+unlimited)"
        r"|no\s+(?:cap|limit)\s+on\s+liability)\b"
    ),
    "liquidated_damages": (
        r"\b(?:liquidated\s+damages|termination\s+fee"
        r"|early\s+termination\s+(?:charge|payment))\b"
    ),
}
# Deliberately simple sentence/paragraph boundaries, not a legal clause parser.
BOUNDARY = re.compile(r"(?<=[.!?;])(?:[ \t]+|\n+)|\n[ \t]*\n")


def _span(text: str, start: int, end: int) -> Span:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return Span(text=text[start:end], start=start, end=end)


def _clauses(text: str) -> list[Span]:
    clauses: list[Span] = []
    start = 0
    for boundary in BOUNDARY.finditer(text):
        if text[start : boundary.start()].strip():
            clauses.append(_span(text, start, boundary.start()))
        start = boundary.end()
    if text[start:].strip():
        clauses.append(_span(text, start, len(text)))
    return clauses


def predict_regex(text: str, document_id: str) -> Prediction:
    """Extract grounded spans with fixed, intentionally weak lexical rules."""
    fields = empty_fields()
    title = re.search(
        r"(?m)^[ \t]*(?P<value>(?:[A-Z][A-Z0-9,&()/’'\-]*[ \t]+){0,10}"
        r"(?:AGREEMENT|CONTRACT|LEASE))[ \t]*$",
        text[:3000],
    )
    if title:
        fields["document_name"] = [_span(text, *title.span("value"))]
    party_pattern = (
        r"\b(?:[A-Z][A-Za-z0-9&’'\-]*,?[ \t]+){1,7}"
        r"(?:Inc\.?|Incorporated|Corp\.?|Corporation|LLC|L\.L\.C\.|Ltd\.?|Limited|Company)"
    )
    fields["parties"] = [
        _span(text, *match.span()) for match in re.finditer(party_pattern, text[:6000])
    ]
    for name, pattern in DATE_RULES.items():
        fields[name] = [
            _span(text, *match.span("value"))
            for match in re.finditer(pattern, text, re.IGNORECASE)
        ]
    for clause in _clauses(text):
        for name, pattern in CLAUSE_RULES.items():
            if re.search(pattern, clause.text, re.IGNORECASE):
                fields[name].append(clause)
    return Prediction(
        document_id=document_id,
        input_sha256=text_hash(text),
        backend="regex",
        fields=fields,
    )

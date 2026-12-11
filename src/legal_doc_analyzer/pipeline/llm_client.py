"""Structured OpenAI-compatible LLM client and verbatim quote grounding."""

import json
import logging
import re
import time
from typing import TypeVar

import httpx
from pydantic import BaseModel, Field

from legal_doc_analyzer.llm_baseline import LLMConfig
from legal_doc_analyzer.pipeline.models import Clause, FieldCitation

__all__ = [
    "StructuredLLMClient",
    "format_clauses_context",
    "ground_citation",
    "ground_quote_in_clause",
]

T = TypeVar("T", bound=BaseModel)
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
LOGGER = logging.getLogger(__name__)


class _Message(BaseModel):
    content: str | None = None


class _Choice(BaseModel):
    finish_reason: str
    message: _Message


class _Completion(BaseModel):
    choices: list[_Choice] = Field(min_length=1)
    usage: dict[str, object] | None = None


def _strip_code_fence(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = CODE_FENCE_RE.sub("", cleaned).strip()
    return cleaned


class StructuredLLMClient:
    """Thin OpenAI-compatible client enforcing Pydantic JSON schemas (SGR)."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self._transport = transport

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Send one chat completion request and validate JSON into response_model."""
        if len(user_prompt) > self.config.max_input_chars:
            raise ValueError("Prompt exceeds LLM_MAX_INPUT_CHARS; no request sent")
        schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        full_system = (
            f"{system_prompt.strip()}\n\n"
            "Return ONLY a valid JSON object matching this JSON Schema "
            "(no markdown fences, no commentary):\n"
            f"{schema_json}"
        )
        body = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": full_system},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "max_tokens": self.config.max_tokens,
            "temperature": 0,
        }
        started = time.monotonic()
        LOGGER.info("LLM stage=%s started", response_model.__name__)
        with httpx.Client(
            timeout=self.config.timeout_seconds,
            transport=self._transport,
            follow_redirects=False,
        ) as client:
            response = client.post(
                self.config.base_url.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {self.config.api_key}"},
                json=body,
            )
        if response.is_error:
            LOGGER.warning(
                "LLM stage=%s HTTP=%d", response_model.__name__, response.status_code
            )
            raise ValueError(f"LLM HTTP {response.status_code}")
        if response.status_code != 200:
            raise ValueError(f"Unexpected LLM HTTP {response.status_code}")
        try:
            completion = _Completion.model_validate_json(response.content)
            usage = completion.usage or {}
            LOGGER.info(
                "LLM stage=%s elapsed=%.1fs prompt_tokens=%s completion_tokens=%s",
                response_model.__name__,
                time.monotonic() - started,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
            )
            choice = completion.choices[0]
            if choice.finish_reason != "stop":
                raise ValueError(
                    f"LLM generation ended with finish_reason={choice.finish_reason}"
                )
            content = choice.message.content
            if not isinstance(content, str) or not content.strip():
                raise ValueError("LLM returned empty content")
            return response_model.model_validate_json(_strip_code_fence(content))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            # Validation errors may include source text and raw model output.
            raise ValueError("Invalid structured LLM response") from exc


def format_clauses_context(clauses: list[Clause]) -> str:
    """Format candidate clauses with explicit unique_id and section labels."""
    blocks = [
        (f"[Пункт: {clause.unique_id} | Раздел: {clause.section_title}]\n{clause.text}")
        for clause in clauses
    ]
    return "\n\n".join(blocks)


def ground_quote_in_clause(quote: str, clause: Clause) -> FieldCitation | None:
    """Verify that quote exists verbatim (or up to whitespace) inside clause."""
    cleaned = quote.strip()
    if not cleaned:
        return None
    local_start = clause.text.find(cleaned)
    if local_start >= 0:
        matched_text = cleaned
        local_end = local_start + len(matched_text)
    else:
        tokens = cleaned.split()
        if not tokens:
            return None
        pattern = r"\s+".join(re.escape(token) for token in tokens)
        match = re.search(pattern, clause.text)
        if not match:
            return None
        matched_text = match.group(0)
        local_start, local_end = match.span()
    return FieldCitation(
        unique_id=clause.unique_id,
        clause_id=clause.clause_id,
        quote=matched_text,
        start=clause.start + local_start,
        end=clause.start + local_end,
        section_title=clause.section_title,
    )


def ground_citation(
    quote: str,
    clause_id: str,
    clauses: list[Clause],
) -> FieldCitation | None:
    """Locate a quote first in the named clause, then across candidate clauses."""
    target = clause_id.strip()
    prioritized = [
        clause
        for clause in clauses
        if clause.unique_id == target or clause.clause_id == target
    ]
    for clause in prioritized:
        grounded = ground_quote_in_clause(quote, clause)
        if grounded is not None:
            return grounded
    seen = {clause.unique_id for clause in prioritized}
    for clause in clauses:
        if clause.unique_id in seen:
            continue
        grounded = ground_quote_in_clause(quote, clause)
        if grounded is not None:
            return grounded
    return None

"""Facade orchestrating parsing, indexing, extraction, risk analysis, and RAG chat."""

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from legal_doc_analyzer.llm_baseline import LLMConfig
from legal_doc_analyzer.pipeline.chat import answer_question
from legal_doc_analyzer.pipeline.extractor import extract_summary
from legal_doc_analyzer.pipeline.llm_client import StructuredLLMClient
from legal_doc_analyzer.pipeline.models import (
    AnalysisResult,
    ChatAnswer,
    ParsedDocument,
)
from legal_doc_analyzer.pipeline.parser import parse_contract, parse_contract_bytes
from legal_doc_analyzer.pipeline.retriever import (
    ClauseIndex,
    Embedder,
    build_embedder_from_env,
)
from legal_doc_analyzer.pipeline.risks import analyze_risks
from legal_doc_analyzer.pipeline.segmenter import segment_contract

__all__ = ["AnalyzedContract", "ContractAnalyzer"]

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnalyzedContract:
    """Bundled analysis output and in-memory index for follow-up RAG questions."""

    result: AnalysisResult
    index: ClauseIndex


class ContractAnalyzer:
    """Explicit workflow for Russian contract analysis with grounded LLM outputs."""

    def __init__(
        self,
        llm_client: StructuredLLMClient,
        embedder: Embedder | None = None,
        *,
        enable_ocr: bool = False,
    ) -> None:
        self._llm = llm_client
        self._embedder = embedder
        self._enable_ocr = enable_ocr

    @classmethod
    def from_environment(
        cls,
        *,
        enable_ocr: bool | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> "ContractAnalyzer":
        """Build an analyzer configured from environment variables."""
        config = LLMConfig.from_environment()
        ocr_flag = (
            enable_ocr
            if enable_ocr is not None
            else os.getenv("ENABLE_OCR", "false").strip().lower()
            in {"1", "true", "yes"}
        )
        return cls(
            llm_client=StructuredLLMClient(config, transport=transport),
            embedder=build_embedder_from_env(),
            enable_ocr=ocr_flag,
        )

    def analyze_document(
        self,
        document: ParsedDocument,
        *,
        on_progress: Callable[[str], None] | None = None,
    ) -> AnalyzedContract:
        """Segment, index, extract summary fields, and detect risks."""
        if not document.text.strip():
            raise ValueError("No extractable text; scanned documents may require OCR")
        progress = on_progress or (lambda stage: None)
        progress("Выделение пунктов и построение индекса")
        clauses = segment_contract(document)
        LOGGER.info("Segmented %s into %d clauses", document.filename, len(clauses))
        index = ClauseIndex(clauses, embedder=self._embedder)
        progress("Извлечение полей договора")
        summary = extract_summary(index, self._llm)
        progress("Проверка рисковых условий")
        risks = analyze_risks(index, self._llm)
        warnings = list(document.warnings)
        for field in summary.fields.values():
            warnings.extend(field.warnings)
        result = AnalysisResult(
            document=document,
            clauses=clauses,
            summary=summary,
            risks=risks,
            model=self._llm.config.model,
            warnings=warnings,
        )
        return AnalyzedContract(result=result, index=index)

    def analyze_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        on_progress: Callable[[str], None] | None = None,
    ) -> AnalyzedContract:
        """Parse raw DOCX/PDF/text bytes and run full contract analysis."""
        if on_progress:
            on_progress("Чтение документа")
        document = parse_contract_bytes(data, filename, enable_ocr=self._enable_ocr)
        return self.analyze_document(document, on_progress=on_progress)

    def analyze_file(self, path: Path) -> AnalyzedContract:
        """Read a contract file from disk and run full contract analysis."""
        document = parse_contract(path, enable_ocr=self._enable_ocr)
        return self.analyze_document(document)

    def ask(
        self,
        question: str,
        analyzed: AnalyzedContract,
        *,
        top_k: int = 6,
    ) -> ChatAnswer:
        """Answer a user question grounded in the analyzed contract's index."""
        return answer_question(question, analyzed.index, self._llm, top_k=top_k)

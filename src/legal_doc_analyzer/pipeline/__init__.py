"""Russian contract analysis pipeline: parsing, RAG, summary, risks, and Q&A."""

from legal_doc_analyzer.pipeline.chat import NOT_FOUND_MESSAGE, answer_question
from legal_doc_analyzer.pipeline.extractor import extract_summary
from legal_doc_analyzer.pipeline.gk_rf import RISK_LEGAL_NORMS, LegalNorm
from legal_doc_analyzer.pipeline.llm_client import (
    StructuredLLMClient,
    ground_citation,
    ground_quote_in_clause,
)
from legal_doc_analyzer.pipeline.models import (
    SUMMARY_FIELDS,
    AnalysisResult,
    ChatAnswer,
    Clause,
    ContractSummary,
    ExtractedField,
    FieldCitation,
    ParsedDocument,
    PenaltyComparison,
    PenaltyPartyTerms,
    RiskItem,
)
from legal_doc_analyzer.pipeline.parser import parse_contract, parse_contract_bytes
from legal_doc_analyzer.pipeline.retriever import (
    APIEmbedder,
    ClauseIndex,
    Embedder,
    LexicalEmbedder,
    LocalE5Embedder,
    RetrievedClause,
    build_embedder_from_env,
)
from legal_doc_analyzer.pipeline.risks import analyze_risks, compare_penalty_symmetry
from legal_doc_analyzer.pipeline.segmenter import segment_contract
from legal_doc_analyzer.pipeline.service import AnalyzedContract, ContractAnalyzer

__all__ = [
    "APIEmbedder",
    "AnalysisResult",
    "AnalyzedContract",
    "ChatAnswer",
    "Clause",
    "ClauseIndex",
    "ContractAnalyzer",
    "ContractSummary",
    "Embedder",
    "ExtractedField",
    "FieldCitation",
    "LegalNorm",
    "LexicalEmbedder",
    "LocalE5Embedder",
    "NOT_FOUND_MESSAGE",
    "ParsedDocument",
    "PenaltyComparison",
    "PenaltyPartyTerms",
    "RISK_LEGAL_NORMS",
    "RetrievedClause",
    "RiskItem",
    "SUMMARY_FIELDS",
    "StructuredLLMClient",
    "analyze_risks",
    "answer_question",
    "build_embedder_from_env",
    "compare_penalty_symmetry",
    "extract_summary",
    "ground_citation",
    "ground_quote_in_clause",
    "parse_contract",
    "parse_contract_bytes",
    "segment_contract",
]

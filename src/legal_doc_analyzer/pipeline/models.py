"""Pydantic models for the Russian contract analysis pipeline."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "AnalysisResult",
    "ChatAnswer",
    "Clause",
    "ContractSummary",
    "ExtractedField",
    "FieldCitation",
    "ParsedDocument",
    "PenaltyComparison",
    "PenaltyPartyTerms",
    "RiskItem",
    "SUMMARY_FIELDS",
]

SUMMARY_FIELDS: dict[str, str] = {
    "parties": "Стороны договора (полные наименования, роли и реквизиты при наличии).",
    "subject": "Предмет договора (что поставляется, выполняется или оказывается).",
    "price": "Цена договора, стоимость, порядок расчётов и НДС.",
    "term": "Сроки действия договора, сроки выполнения обязательств и пролонгация.",
    "liability": "Ответственность сторон: неустойки, пени, штрафы, ограничения.",
    "termination": "Порядок изменения и расторжения договора, односторонний отказ.",
    "jurisdiction": "Подсудность, порядок разрешения споров и применимый суд.",
}


class ParsedDocument(BaseModel):
    """Normalized text extracted from a DOCX or PDF contract."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1)
    source_format: Literal["docx", "pdf", "text"]
    text: str
    text_sha256: str
    page_count: int = Field(ge=1)
    used_ocr: bool = False
    warnings: list[str] = Field(default_factory=list)


class Clause(BaseModel):
    """One segmented contract clause with grounded character offsets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unique_id: str = Field(min_length=1)
    clause_id: str = Field(min_length=1)
    section_title: str = ""
    text: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    page: int | None = Field(default=None, ge=1)
    is_table: bool = False

    @model_validator(mode="after")
    def validate_offsets(self) -> "Clause":
        """Ensure character offsets are ordered and non-empty."""
        if self.end <= self.start:
            raise ValueError("Clause end offset must be greater than start offset")
        return self


class FieldCitation(BaseModel):
    """Verified verbatim quote linked to a concrete segmented clause."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unique_id: str = Field(min_length=1)
    clause_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    section_title: str = ""


class ExtractedField(BaseModel):
    """Structured value and grounded citations for one summary field."""

    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    found: bool
    value: str = ""
    citations: list[FieldCitation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ContractSummary(BaseModel):
    """Structured summary of the seven core Russian contract fields."""

    model_config = ConfigDict(extra="forbid")

    fields: dict[str, ExtractedField]

    @model_validator(mode="after")
    def validate_field_keys(self) -> "ContractSummary":
        """Require exactly the seven supported summary fields."""
        if set(self.fields.keys()) != set(SUMMARY_FIELDS.keys()):
            raise ValueError("ContractSummary must contain exactly SUMMARY_FIELDS")
        return self


class PenaltyPartyTerms(BaseModel):
    """Structured penalty terms extracted for one side of the contract."""

    model_config = ConfigDict(extra="forbid")

    party_role: str = Field(min_length=1)
    daily_rate_percent: float | None = Field(default=None, ge=0)
    fixed_rate_percent: float | None = Field(default=None, ge=0)
    cap_percent: float | None = Field(default=None, ge=0)
    has_cap: bool | None = None
    clause_id: str = ""
    quote: str = ""


class PenaltyComparison(BaseModel):
    """Deterministic comparison of penalty symmetry between contract parties."""

    model_config = ConfigDict(extra="forbid")

    asymmetric: bool
    reasons: list[str] = Field(default_factory=list)
    parties: list[PenaltyPartyTerms] = Field(default_factory=list)


class RiskItem(BaseModel):
    """Detected contract risk grounded in clause citations and GK RF norms."""

    model_config = ConfigDict(extra="forbid")

    risk_type: Literal[
        "unilateral_termination",
        "auto_renewal",
        "asymmetric_penalty",
    ]
    title: str
    severity: Literal["high", "medium", "low"]
    explanation: str
    legal_basis: list[str] = Field(default_factory=list)
    citations: list[FieldCitation] = Field(default_factory=list)
    penalty_comparison: PenaltyComparison | None = None


class ChatAnswer(BaseModel):
    """Grounded RAG answer to a user question about the contract."""

    model_config = ConfigDict(extra="forbid")

    question: str
    found: bool
    answer: str
    citations: list[FieldCitation] = Field(default_factory=list)
    retrieved_clause_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    """Complete output of analyzing one contract through the pipeline."""

    model_config = ConfigDict(extra="forbid")

    document: ParsedDocument
    clauses: list[Clause]
    summary: ContractSummary
    risks: list[RiskItem]
    model: str
    warnings: list[str] = Field(default_factory=list)

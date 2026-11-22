"""Shared fields and grounded character spans for both baselines."""

import hashlib

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["FIELDS", "Prediction", "Span", "empty_fields", "text_hash"]

# Keys are project API names; labels are the exact CUAD question categories.
FIELDS: dict[str, tuple[str, str]] = {
    "document_name": ("Document Name", "The title appearing in the contract."),
    "parties": ("Parties", "Each signatory's full entity or individual name."),
    "agreement_date": ("Agreement Date", "The date the agreement was made."),
    "effective_date": ("Effective Date", "The date the agreement takes effect."),
    "expiration_date": ("Expiration Date", "The initial term's end date or term."),
    "renewal_term": (
        "Renewal Term",
        "The length and mechanism of renewal, including unilateral extensions.",
    ),
    "renewal_notice": (
        "Notice Period To Terminate Renewal",
        "The advance notice required to prevent renewal.",
    ),
    "governing_law": (
        "Governing Law",
        "The applicable jurisdiction's law; not a court venue clause.",
    ),
    "termination_for_convenience": (
        "Termination For Convenience",
        "A right to terminate without cause, including any notice requirement.",
    ),
    "liability_cap": (
        "Cap On Liability",
        "Limits on liability amounts or on the time for bringing a claim.",
    ),
    "uncapped_liability": (
        "Uncapped Liability",
        "Liability that is unlimited or expressly excluded from a cap.",
    ),
    "liquidated_damages": (
        "Liquidated Damages",
        "Predetermined damages for breach or a contractual termination fee.",
    ),
}


class Span(BaseModel):
    """Exact source quote at zero-based, half-open character offsets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_length(self) -> "Span":
        """Reject inconsistent coordinates before scoring or display."""
        if self.end - self.start != len(self.text):
            raise ValueError("Span length does not match its text")
        return self


def empty_fields() -> dict[str, list[Span]]:
    """Create an independent empty result for every supported field."""
    return {name: [] for name in FIELDS}


def text_hash(text: str) -> str:
    """Fingerprint exact input text for reproducible evaluation."""
    return hashlib.sha256(text.encode()).hexdigest()


class Prediction(BaseModel):
    """One document's output and run metadata, with no gold annotations."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    input_sha256: str
    backend: str
    fields: dict[str, list[Span]]
    model: str | None = None
    prompt_sha256: str | None = None
    implementation_sha256: str | None = None
    elapsed_seconds: float = 0
    usage: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def validate_fields(self) -> "Prediction":
        """Require identical output keys across implementations."""
        if self.fields.keys() != FIELDS.keys():
            raise ValueError("Prediction must contain exactly the supported fields")
        return self

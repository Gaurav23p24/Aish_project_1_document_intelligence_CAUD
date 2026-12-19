from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

ClauseType = Literal["governing_law", "termination", "liability_cap"]
ExtractionStatus = Literal["FOUND", "NOT_FOUND", "NEEDS_HUMAN_REVIEW"]


class ClauseExtraction(BaseModel):
    """One clause extraction result. FOUND results must carry full provenance."""

    model_config = ConfigDict(extra="forbid")

    clause_type: ClauseType
    status: ExtractionStatus
    answer: str | None = Field(default=None, min_length=1)
    exact_quote: str | None = Field(default=None, min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _found_requires_provenance(self) -> Self:
        if self.status == "FOUND":
            missing = [
                name
                for name in ("answer", "exact_quote", "page_number")
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(
                    f"status FOUND requires non-null fields: {', '.join(missing)}"
                )
        return self

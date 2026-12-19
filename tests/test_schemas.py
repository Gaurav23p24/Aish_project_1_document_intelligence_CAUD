from typing import Any

import pytest
from pydantic import ValidationError

from src.schemas import ClauseExtraction


def _found(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "clause_type": "governing_law",
        "status": "FOUND",
        "answer": "State of Delaware",
        "exact_quote": "This Agreement shall be governed by the laws of the State of Delaware.",
        "page_number": 12,
        "confidence": 0.93,
    }
    data.update(overrides)
    return data


# --- valid cases ---------------------------------------------------------------


def test_valid_found() -> None:
    m = ClauseExtraction.model_validate(_found())
    assert m.status == "FOUND"
    assert m.page_number == 12


@pytest.mark.parametrize("status", ["NOT_FOUND", "NEEDS_HUMAN_REVIEW"])
def test_valid_non_found_without_provenance(status: str) -> None:
    m = ClauseExtraction.model_validate(
        {"clause_type": "termination", "status": status, "confidence": 0.1}
    )
    assert m.answer is None and m.exact_quote is None and m.page_number is None


@pytest.mark.parametrize("confidence", [0.0, 1.0])
def test_confidence_inclusive_bounds(confidence: float) -> None:
    assert ClauseExtraction.model_validate(_found(confidence=confidence)).confidence == confidence


@pytest.mark.parametrize("clause_type", ["governing_law", "termination", "liability_cap"])
def test_all_clause_types_accepted(clause_type: str) -> None:
    assert ClauseExtraction.model_validate(_found(clause_type=clause_type)).clause_type == clause_type


# --- extra keys ----------------------------------------------------------------


def test_extra_key_rejected() -> None:
    with pytest.raises(ValidationError) as exc:
        ClauseExtraction.model_validate(_found(reasoning="model chain of thought"))
    assert exc.value.errors()[0]["type"] == "extra_forbidden"


# --- invalid enums / bounds ------------------------------------------------------


@pytest.mark.parametrize("confidence", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_confidence_rejected(confidence: float) -> None:
    with pytest.raises(ValidationError):
        ClauseExtraction.model_validate(_found(confidence=confidence))


def test_missing_confidence_rejected() -> None:
    data = _found()
    del data["confidence"]
    with pytest.raises(ValidationError):
        ClauseExtraction.model_validate(data)


@pytest.mark.parametrize("page_number", [0, -1])
def test_invalid_page_number_rejected(page_number: int) -> None:
    with pytest.raises(ValidationError):
        ClauseExtraction.model_validate(_found(page_number=page_number))


@pytest.mark.parametrize(
    ("field", "value"),
    [("clause_type", "indemnification"), ("status", "found"), ("status", "MAYBE")],
)
def test_invalid_literal_rejected(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        ClauseExtraction.model_validate(_found(**{field: value}))


# --- provenance when FOUND -------------------------------------------------------


@pytest.mark.parametrize("field", ["answer", "exact_quote", "page_number"])
def test_found_with_null_provenance_rejected(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        ClauseExtraction.model_validate(_found(**{field: None}))


@pytest.mark.parametrize("field", ["answer", "exact_quote", "page_number"])
def test_found_with_omitted_provenance_rejected(field: str) -> None:
    data = _found()
    del data[field]
    with pytest.raises(ValidationError, match=field):
        ClauseExtraction.model_validate(data)


@pytest.mark.parametrize("field", ["answer", "exact_quote"])
def test_found_with_empty_string_provenance_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        ClauseExtraction.model_validate(_found(**{field: ""}))

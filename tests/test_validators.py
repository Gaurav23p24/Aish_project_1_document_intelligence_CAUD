from typing import Any

import pytest

from src.schemas import ClauseExtraction
from src.validators import extract_page_spans, normalize_text, validate_extraction

QUOTE = "This Agreement shall be governed by the laws of the State of Delaware."

PAGED_DOC = (
    "[PAGE 1]\nMASTER SERVICES AGREEMENT\nEither party may terminate on 30 days notice.\n"
    f"[PAGE 2]\n12. Governing Law. {QUOTE}\n"
    "[PAGE 3]\nSignatures.\n"
)
PLAIN_DOC = f"MASTER SERVICES AGREEMENT\n12. Governing Law. {QUOTE}\n"


def _found(**overrides: Any) -> ClauseExtraction:
    data: dict[str, Any] = {
        "clause_type": "governing_law",
        "status": "FOUND",
        "answer": "State of Delaware",
        "exact_quote": QUOTE,
        "page_number": 2,
        "confidence": 0.95,
    }
    data.update(overrides)
    return ClauseExtraction.model_validate(data)


# --- normalize_text / extract_page_spans -------------------------------------------


def test_normalize_text_lowercases_and_collapses_whitespace() -> None:
    assert normalize_text("  Governing\n\tLaw   OF\r\nDelaware ") == "governing law of delaware"


def test_extract_page_spans_splits_on_markers() -> None:
    spans = extract_page_spans(PAGED_DOC)
    assert sorted(spans) == [1, 2, 3]
    assert QUOTE in spans[2]
    assert QUOTE not in spans[1]


def test_extract_page_spans_without_markers_is_empty() -> None:
    assert extract_page_spans(PLAIN_DOC) == {}


@pytest.mark.parametrize("doc", ["[PAGE 1] a [PAGE 1] b", "[PAGE 0] a"])
def test_extract_page_spans_rejects_malformed_markers(doc: str) -> None:
    with pytest.raises(ValueError):
        extract_page_spans(doc)


# --- grounding -------------------------------------------------------------------


def test_exact_grounded_match_passes() -> None:
    result = validate_extraction(_found(), PAGED_DOC, total_pages=3)
    assert result.passed
    assert result.final_status == "FOUND"
    assert result.reasons == []


def test_grounded_match_without_page_markers_passes() -> None:
    result = validate_extraction(_found(page_number=1), PLAIN_DOC, total_pages=1)
    assert result.passed and result.final_status == "FOUND"


def test_whitespace_and_case_mismatched_quote_passes_after_normalization() -> None:
    messy = "this agreement shall be governed\n   by the LAWS of the\tState of Delaware."
    result = validate_extraction(_found(exact_quote=messy), PAGED_DOC, total_pages=3)
    assert result.passed, result.reasons


def test_hallucinated_quote_forces_review() -> None:
    fake = "This Agreement shall be governed by the laws of England and Wales."
    result = validate_extraction(_found(exact_quote=fake), PAGED_DOC, total_pages=3)
    assert not result.passed
    assert result.final_status == "NEEDS_HUMAN_REVIEW"
    assert any(r.startswith("grounding:") for r in result.reasons)


# --- page attribution -------------------------------------------------------------


def test_wrong_page_claim_forces_review_and_names_actual_page() -> None:
    result = validate_extraction(_found(page_number=1), PAGED_DOC, total_pages=3)
    assert not result.passed
    assert result.final_status == "NEEDS_HUMAN_REVIEW"
    assert result.reasons == [
        "page_attribution: exact_quote not on claimed page 1; found on page(s) 2"
    ]


def test_claimed_page_without_marker_forces_review() -> None:
    doc = f"[PAGE 1]\nPreamble.\n[PAGE 3]\n{QUOTE}\n"
    result = validate_extraction(_found(page_number=2), doc, total_pages=3)
    assert not result.passed
    assert result.reasons == ["page_attribution: no [PAGE 2] marker in document"]


def test_quote_spanning_page_break_forces_review() -> None:
    doc = "[PAGE 1]\nThis Agreement shall be governed\n[PAGE 2]\nby the laws of the State of Delaware.\n"
    result = validate_extraction(_found(page_number=1), doc, total_pages=2)
    assert not result.passed
    assert len(result.reasons) == 1
    assert result.reasons[0].startswith("page_attribution:")


# --- page range ---------------------------------------------------------------------


def test_out_of_range_page_number_forces_review() -> None:
    result = validate_extraction(_found(page_number=7), PAGED_DOC, total_pages=3)
    assert not result.passed
    assert result.final_status == "NEEDS_HUMAN_REVIEW"
    assert result.reasons == ["page_range: page_number 7 exceeds total_pages 3"]


def test_out_of_range_page_checked_for_non_found_status() -> None:
    extraction = ClauseExtraction.model_validate(
        {"clause_type": "termination", "status": "NOT_FOUND", "page_number": 9, "confidence": 0.9}
    )
    result = validate_extraction(extraction, PAGED_DOC, total_pages=3)
    assert not result.passed and result.final_status == "NEEDS_HUMAN_REVIEW"


# --- confidence -------------------------------------------------------------------


def test_low_confidence_forces_review() -> None:
    result = validate_extraction(_found(confidence=0.79), PAGED_DOC, total_pages=3)
    assert not result.passed
    assert result.final_status == "NEEDS_HUMAN_REVIEW"
    assert result.reasons == ["confidence: 0.79 below threshold 0.80"]


def test_confidence_at_threshold_passes() -> None:
    assert validate_extraction(_found(confidence=0.80), PAGED_DOC, total_pages=3).passed


def test_low_confidence_not_found_forces_review() -> None:
    extraction = ClauseExtraction.model_validate(
        {"clause_type": "liability_cap", "status": "NOT_FOUND", "confidence": 0.4}
    )
    result = validate_extraction(extraction, PAGED_DOC, total_pages=3)
    assert result.final_status == "NEEDS_HUMAN_REVIEW"


def test_confident_not_found_passes() -> None:
    extraction = ClauseExtraction.model_validate(
        {"clause_type": "liability_cap", "status": "NOT_FOUND", "confidence": 0.9}
    )
    result = validate_extraction(extraction, PAGED_DOC, total_pages=3)
    assert result.passed and result.final_status == "NOT_FOUND"


# --- multiple failures & argument validation ------------------------------------------


def test_all_failure_reasons_are_accumulated() -> None:
    fake = "Governed by the laws of Mars."
    result = validate_extraction(
        _found(exact_quote=fake, page_number=9, confidence=0.1), PAGED_DOC, total_pages=3
    )
    prefixes = sorted(r.split(":")[0] for r in result.reasons)
    assert prefixes == ["confidence", "grounding", "page_range"]


@pytest.mark.parametrize(
    ("total_pages", "min_confidence"), [(0, 0.8), (3, -0.1), (3, 1.1)]
)
def test_invalid_arguments_raise(total_pages: int, min_confidence: float) -> None:
    with pytest.raises(ValueError):
        validate_extraction(_found(), PAGED_DOC, total_pages, min_confidence)

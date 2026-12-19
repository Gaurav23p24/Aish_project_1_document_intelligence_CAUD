"""Deterministic, zero-LLM post-validation of ClauseExtraction results.

All checks run (no short-circuit) so every failure reason is recorded for audit.
Any failed check forces final_status to NEEDS_HUMAN_REVIEW.
"""

import re
from typing import Final

from pydantic import BaseModel, ConfigDict

from src.schemas import ClauseExtraction, ExtractionStatus

_WS_RE: Final = re.compile(r"\s+")
_PAGE_MARKER_RE: Final = re.compile(r"\[PAGE\s+(\d+)\]", re.IGNORECASE)

REVIEW_STATUS: Final[ExtractionStatus] = "NEEDS_HUMAN_REVIEW"


class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    final_status: ExtractionStatus
    reasons: list[str]


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def extract_page_spans(document_text: str) -> dict[int, str]:
    """Split on [PAGE n] markers. Text before the first marker is ignored.

    Raises ValueError on page 0 or a repeated page number: a malformed document
    must not silently merge or drop pages.
    """
    markers = list(_PAGE_MARKER_RE.finditer(document_text))
    spans: dict[int, str] = {}
    for i, marker in enumerate(markers):
        page = int(marker.group(1))
        if page < 1:
            raise ValueError(f"invalid page marker: {marker.group(0)}")
        if page in spans:
            raise ValueError(f"duplicate page marker: {marker.group(0)}")
        end = markers[i + 1].start() if i + 1 < len(markers) else len(document_text)
        spans[page] = document_text[marker.end() : end]
    return spans


def _strip_page_markers(document_text: str) -> str:
    return _PAGE_MARKER_RE.sub(" ", document_text)


def validate_extraction(
    extraction: ClauseExtraction,
    document_text: str,
    total_pages: int,
    min_confidence: float = 0.80,
) -> ValidationResult:
    if total_pages < 1:
        raise ValueError(f"total_pages must be >= 1, got {total_pages}")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError(f"min_confidence must be within [0.0, 1.0], got {min_confidence}")

    reasons: list[str] = []
    page_spans = extract_page_spans(document_text)
    page = extraction.page_number
    page_in_range = page is not None and page <= total_pages

    if page is not None and not page_in_range:
        reasons.append(f"page_range: page_number {page} exceeds total_pages {total_pages}")

    if extraction.status == "FOUND":
        quote = normalize_text(extraction.exact_quote or "")
        if not quote:
            reasons.append("grounding: FOUND result has no exact_quote")
        else:
            # Markers are stripped so a quote spanning a page break still grounds globally;
            # the per-page check below then flags it.
            if quote not in normalize_text(_strip_page_markers(document_text)):
                reasons.append("grounding: exact_quote not found in document text")
            elif page_spans and page_in_range:
                assert page is not None
                reasons.extend(_check_page_attribution(quote, page, page_spans))

    if extraction.confidence < min_confidence:
        reasons.append(
            f"confidence: {extraction.confidence:.2f} below threshold {min_confidence:.2f}"
        )

    passed = not reasons
    return ValidationResult(
        passed=passed,
        final_status=extraction.status if passed else REVIEW_STATUS,
        reasons=reasons,
    )


def _check_page_attribution(quote: str, page: int, page_spans: dict[int, str]) -> list[str]:
    if page not in page_spans:
        return [f"page_attribution: no [PAGE {page}] marker in document"]
    if quote in normalize_text(page_spans[page]):
        return []
    found_on = sorted(p for p, text in page_spans.items() if quote in normalize_text(text))
    if found_on:
        pages = ", ".join(str(p) for p in found_on)
        return [f"page_attribution: exact_quote not on claimed page {page}; found on page(s) {pages}"]
    return [f"page_attribution: exact_quote not on claimed page {page} (spans a page break?)"]

import sqlite3
from collections.abc import Iterator

import pytest

from src.extractor import ExtractionError, ExtractionTimeoutError, MockExtractor
from src.ingestion import (
    InvalidStateTransitionError,
    compute_sha256,
    connect,
    get_document,
    list_dlq,
    mark_status,
    register_document,
)
from src.pipeline import process_document
from src.schemas import ClauseExtraction, ClauseType

PDF_BYTES = b"%PDF-1.7 synthetic msa"
V1 = "v1"
DOC = (
    "[PAGE 1]\n"
    "12. Governing Law. This Agreement shall be governed by the laws of the State of Delaware.\n"
    "[PAGE 2]\n"
    "13. Termination. Either party may terminate this Agreement upon thirty (30) days' "
    "written notice.\n"
)


def _found(clause_type: ClauseType, answer: str, quote: str, page: int) -> str:
    return ClauseExtraction(
        clause_type=clause_type,
        status="FOUND",
        answer=answer,
        exact_quote=quote,
        page_number=page,
        confidence=0.95,
    ).model_dump_json()


def _not_found(clause_type: ClauseType) -> str:
    return ClauseExtraction(
        clause_type=clause_type, status="NOT_FOUND", confidence=0.9
    ).model_dump_json()


GOOD_RESPONSES: dict[ClauseType, str] = {
    "governing_law": _found(
        "governing_law",
        "State of Delaware",
        "This Agreement shall be governed by the laws of the State of Delaware.",
        1,
    ),
    "termination": _found(
        "termination",
        "thirty (30) days",
        "Either party may terminate this Agreement upon thirty (30) days' written notice.",
        2,
    ),
    "liability_cap": _not_found("liability_cap"),
}


class RaisingExtractor:
    def __init__(self, exc: ExtractionError) -> None:
        self._exc = exc
        self.calls = 0

    def extract(self, document_text: str, clause_type: ClauseType) -> ClauseExtraction:
        self.calls += 1
        raise self._exc


@pytest.fixture
def store() -> Iterator[sqlite3.Connection]:
    c = connect(":memory:")
    yield c
    c.close()


def _run(store: sqlite3.Connection, extractor: object, **kwargs: object):  # type: ignore[no-untyped-def]
    return process_document(
        PDF_BYTES, "msa.pdf", DOC, 2, store=store, extractor=extractor, **kwargs  # type: ignore[arg-type]
    )


def _count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# --- happy path ----------------------------------------------------------------------


def test_all_clauses_validated(store: sqlite3.Connection) -> None:
    extractor = MockExtractor(GOOD_RESPONSES)
    result = _run(store, extractor)

    assert result.status == "VALIDATED"
    assert result.skipped_duplicate is False and result.error is None
    assert result.doc_hash == compute_sha256(PDF_BYTES)
    assert [c.clause_type for c in result.clauses] == ["governing_law", "termination", "liability_cap"]
    assert all(c.validation.passed for c in result.clauses)
    assert extractor.calls == ["governing_law", "termination", "liability_cap"]

    record = get_document(store, result.doc_hash, V1)
    assert record is not None and record.status == "VALIDATED" and record.retries == 0


def test_clause_subset_is_respected(store: sqlite3.Connection) -> None:
    extractor = MockExtractor(GOOD_RESPONSES)
    result = _run(store, extractor, clauses=("governing_law",))
    assert result.status == "VALIDATED"
    assert extractor.calls == ["governing_law"]


def test_empty_clauses_rejected(store: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="clauses"):
        _run(store, MockExtractor(GOOD_RESPONSES), clauses=())


# --- idempotency ---------------------------------------------------------------------


@pytest.mark.parametrize("first_status", ["VALIDATED", "NEEDS_HUMAN_REVIEW"])
def test_duplicate_upload_skips_extractor(store: sqlite3.Connection, first_status: str) -> None:
    responses = dict(GOOD_RESPONSES)
    if first_status == "NEEDS_HUMAN_REVIEW":
        responses["governing_law"] = _found("governing_law", "England", "laws of England", 1)
    first = _run(store, MockExtractor(responses))
    assert first.status == first_status

    second_extractor = MockExtractor(GOOD_RESPONSES)
    second = _run(store, second_extractor)

    assert second.skipped_duplicate is True
    assert second.status == first_status
    assert second.clauses == []
    assert second_extractor.calls == []
    assert _count(store, "documents") == 1


def test_new_pipeline_version_reprocesses(store: sqlite3.Connection) -> None:
    _run(store, MockExtractor(GOOD_RESPONSES))
    extractor = MockExtractor(GOOD_RESPONSES)
    result = _run(store, extractor, pipeline_version="v2")
    assert result.skipped_duplicate is False
    assert len(extractor.calls) == 3


# --- validator rejection -----------------------------------------------------------


def test_hallucinated_quote_routes_to_review_without_retry(store: sqlite3.Connection) -> None:
    responses = dict(GOOD_RESPONSES)
    responses["governing_law"] = _found(
        "governing_law",
        "England and Wales",
        "This Agreement is governed by the laws of England and Wales.",
        1,
    )
    result = _run(store, MockExtractor(responses))

    assert result.status == "NEEDS_HUMAN_REVIEW"
    assert result.error is None
    gl = result.clauses[0]
    assert gl.validation.final_status == "NEEDS_HUMAN_REVIEW"
    assert any(r.startswith("grounding:") for r in gl.validation.reasons)
    assert all(c.validation.passed for c in result.clauses[1:])

    record = get_document(store, result.doc_hash, V1)
    assert record is not None
    assert record.status == "NEEDS_HUMAN_REVIEW" and record.retries == 0
    assert list_dlq(store) == []


def test_low_confidence_routes_to_review(store: sqlite3.Connection) -> None:
    result = _run(store, MockExtractor(GOOD_RESPONSES), min_confidence=0.99)
    assert result.status == "NEEDS_HUMAN_REVIEW"
    assert list_dlq(store) == []


# --- extraction failures -----------------------------------------------------------


def test_repeated_extraction_errors_reach_dlq(store: sqlite3.Connection) -> None:
    extractor = RaisingExtractor(ExtractionTimeoutError("provider timeout for governing_law"))

    statuses = [_run(store, extractor, max_retries=3).status for _ in range(3)]

    assert statuses == ["RETRYING", "RETRYING", "FAILED"]
    record = get_document(store, compute_sha256(PDF_BYTES), V1)
    assert record is not None and record.status == "FAILED" and record.retries == 3
    dlq = list_dlq(store)
    assert len(dlq) == 1 and dlq[0].reason == "provider timeout for governing_law"

    # FAILED is terminal: a further upload is skipped without calling the extractor.
    after = _run(store, extractor, max_retries=3)
    assert after.skipped_duplicate is True and after.status == "FAILED"
    assert after.error == "provider timeout for governing_law"
    assert extractor.calls == 3
    assert len(list_dlq(store)) == 1


def test_extraction_error_result_carries_error_and_partial_outcomes(
    store: sqlite3.Connection,
) -> None:
    # termination has no configured response -> ExtractionError after governing_law succeeds.
    extractor = MockExtractor({"governing_law": GOOD_RESPONSES["governing_law"]})
    result = _run(store, extractor)

    assert result.status == "RETRYING"
    assert result.error is not None and "termination" in result.error
    assert [c.clause_type for c in result.clauses] == ["governing_law"]
    assert extractor.calls == ["governing_law", "termination"]


def test_schema_error_counts_as_extraction_failure(store: sqlite3.Connection) -> None:
    # Default mock termination response is malformed -> ExtractionSchemaError.
    result = _run(store, MockExtractor(), max_retries=1)
    assert result.status == "FAILED"
    assert len(list_dlq(store)) == 1


# --- ingestion.mark_status ---------------------------------------------------------


def test_mark_status_rejects_failed_document(store: sqlite3.Connection) -> None:
    _run(store, RaisingExtractor(ExtractionError("boom")), max_retries=1)
    with pytest.raises(InvalidStateTransitionError):
        mark_status(store, compute_sha256(PDF_BYTES), V1, "VALIDATED")


def test_mark_status_rejects_unknown_status(store: sqlite3.Connection) -> None:
    doc_hash = compute_sha256(PDF_BYTES)
    register_document(store, doc_hash, "msa.pdf", V1)
    with pytest.raises(ValueError, match="status"):
        mark_status(store, doc_hash, V1, "FAILED")  # type: ignore[arg-type]

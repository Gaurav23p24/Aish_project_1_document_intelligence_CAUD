import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest

from src.ingestion import (
    DocumentNotFoundError,
    InvalidStateTransitionError,
    compute_sha256,
    connect,
    get_document,
    list_dlq,
    mark_failed,
    register_document,
)

PDF_BYTES = b"%PDF-1.7 master services agreement"
V1 = "v1.0.0"
V2 = "v2.0.0"


class FakeClock:
    def __init__(self) -> None:
        self._t = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        self._t += timedelta(seconds=1)
        return self._t


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = connect(":memory:")
    yield c
    c.close()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def doc_hash() -> str:
    return compute_sha256(PDF_BYTES)


def _count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# --- hashing -------------------------------------------------------------------


def test_sha256_is_deterministic_and_known() -> None:
    assert compute_sha256(b"") == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert compute_sha256(PDF_BYTES) == compute_sha256(bytes(PDF_BYTES))


def test_sha256_differs_for_different_content() -> None:
    assert compute_sha256(b"a") != compute_sha256(b"b")


def test_sha256_rejects_non_bytes() -> None:
    with pytest.raises(TypeError):
        compute_sha256("not bytes")  # type: ignore[arg-type]


# --- idempotent registration -----------------------------------------------------


def test_register_creates_pending(conn: sqlite3.Connection, doc_hash: str, clock: FakeClock) -> None:
    rec = register_document(conn, doc_hash, "msa.pdf", V1, now=clock)
    assert rec.status == "PENDING"
    assert rec.retries == 0
    assert rec.error_message is None


def test_register_same_content_is_idempotent(
    conn: sqlite3.Connection, doc_hash: str, clock: FakeClock
) -> None:
    first = register_document(conn, doc_hash, "msa.pdf", V1, now=clock)
    # Same bytes uploaded under a different name: same hash, no new row.
    second = register_document(
        conn, compute_sha256(PDF_BYTES), "msa_copy.pdf", V1, now=clock
    )
    assert second == first
    assert second.filename == "msa.pdf"
    assert _count(conn, "documents") == 1


def test_register_does_not_reset_existing_state(
    conn: sqlite3.Connection, doc_hash: str, clock: FakeClock
) -> None:
    register_document(conn, doc_hash, "msa.pdf", V1, now=clock)
    failed_once = mark_failed(conn, doc_hash, V1, "parse error", now=clock)
    again = register_document(conn, doc_hash, "msa.pdf", V1, now=clock)
    assert again == failed_once
    assert again.retries == 1


def test_new_pipeline_version_creates_separate_record(
    conn: sqlite3.Connection, doc_hash: str, clock: FakeClock
) -> None:
    register_document(conn, doc_hash, "msa.pdf", V1, now=clock)
    rec_v2 = register_document(conn, doc_hash, "msa.pdf", V2, now=clock)
    assert rec_v2.pipeline_version == V2
    assert _count(conn, "documents") == 2


@pytest.mark.parametrize("bad_hash", ["", "abc", "Z" * 64, "E3B0" + "0" * 60])
def test_register_rejects_malformed_hash(conn: sqlite3.Connection, bad_hash: str) -> None:
    with pytest.raises(ValueError):
        register_document(conn, bad_hash, "msa.pdf", V1)


# --- status transitions ----------------------------------------------------------


def test_failure_below_max_moves_to_retrying(
    conn: sqlite3.Connection, doc_hash: str, clock: FakeClock
) -> None:
    created = register_document(conn, doc_hash, "msa.pdf", V1, now=clock)
    rec = mark_failed(conn, doc_hash, V1, "timeout", now=clock)
    assert rec.status == "RETRYING"
    assert rec.retries == 1
    assert rec.error_message == "timeout"
    assert rec.updated_at > created.updated_at
    assert _count(conn, "dlq") == 0


def test_mark_failed_unknown_document_raises(conn: sqlite3.Connection, doc_hash: str) -> None:
    with pytest.raises(DocumentNotFoundError):
        mark_failed(conn, doc_hash, V1, "boom")


def test_mark_failed_scoped_to_pipeline_version(
    conn: sqlite3.Connection, doc_hash: str, clock: FakeClock
) -> None:
    register_document(conn, doc_hash, "msa.pdf", V1, now=clock)
    register_document(conn, doc_hash, "msa.pdf", V2, now=clock)
    mark_failed(conn, doc_hash, V1, "boom", now=clock)
    v2 = get_document(conn, doc_hash, V2)
    assert v2 is not None and v2.retries == 0 and v2.status == "PENDING"


@pytest.mark.parametrize("max_retries", [0, -1])
def test_mark_failed_rejects_invalid_max_retries(
    conn: sqlite3.Connection, doc_hash: str, max_retries: int
) -> None:
    register_document(conn, doc_hash, "msa.pdf", V1)
    with pytest.raises(ValueError):
        mark_failed(conn, doc_hash, V1, "boom", max_retries=max_retries)


# --- DLQ routing -------------------------------------------------------------------


def test_dlq_routing_after_three_failures(
    conn: sqlite3.Connection, doc_hash: str, clock: FakeClock
) -> None:
    register_document(conn, doc_hash, "msa.pdf", V1, now=clock)

    statuses = [mark_failed(conn, doc_hash, V1, f"err {i}", now=clock).status for i in (1, 2)]
    assert statuses == ["RETRYING", "RETRYING"]
    assert _count(conn, "dlq") == 0

    final = mark_failed(conn, doc_hash, V1, "err 3", now=clock)
    assert final.status == "FAILED"
    assert final.retries == 3

    entries = list_dlq(conn)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.doc_hash == doc_hash
    assert entry.pipeline_version == V1
    assert entry.reason == "err 3"
    assert entry.payload_ref == f"sha256:{doc_hash}"


def test_failed_is_terminal_and_no_duplicate_dlq_entry(
    conn: sqlite3.Connection, doc_hash: str, clock: FakeClock
) -> None:
    register_document(conn, doc_hash, "msa.pdf", V1, now=clock)
    for i in range(3):
        mark_failed(conn, doc_hash, V1, f"err {i}", now=clock)

    with pytest.raises(InvalidStateTransitionError):
        mark_failed(conn, doc_hash, V1, "err 4", now=clock)

    rec = get_document(conn, doc_hash, V1)
    assert rec is not None and rec.retries == 3 and rec.status == "FAILED"
    assert _count(conn, "dlq") == 1


def test_custom_max_retries_of_one_routes_immediately(
    conn: sqlite3.Connection, doc_hash: str, clock: FakeClock
) -> None:
    register_document(conn, doc_hash, "msa.pdf", V1, now=clock)
    rec = mark_failed(conn, doc_hash, V1, "fatal", max_retries=1, now=clock)
    assert rec.status == "FAILED"
    assert _count(conn, "dlq") == 1

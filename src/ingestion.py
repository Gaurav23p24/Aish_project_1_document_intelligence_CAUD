"""Idempotent document ingestion state store with dead-letter queue.

DDL is portable across SQLite and Postgres. Query placeholders use the sqlite3
`?` paramstyle; a Postgres driver would need `%s` substitution.
"""

import hashlib
import logging
import re
import sqlite3
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

DocumentStatus = Literal["PENDING", "RETRYING", "FAILED", "VALIDATED", "NEEDS_HUMAN_REVIEW"]
OutcomeStatus = Literal["VALIDATED", "NEEDS_HUMAN_REVIEW"]
Clock = Callable[[], datetime]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

SCHEMA_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS documents (
        doc_hash         TEXT        NOT NULL,
        filename         TEXT        NOT NULL,
        pipeline_version TEXT        NOT NULL,
        status           TEXT        NOT NULL
            CHECK (status IN ('PENDING', 'RETRYING', 'FAILED', 'VALIDATED', 'NEEDS_HUMAN_REVIEW')),
        retries          INTEGER     NOT NULL DEFAULT 0 CHECK (retries >= 0),
        error_message    TEXT,
        updated_at       TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (doc_hash, pipeline_version)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS dlq (
        id               TEXT        PRIMARY KEY,
        doc_hash         TEXT        NOT NULL,
        pipeline_version TEXT        NOT NULL,
        reason           TEXT        NOT NULL,
        payload_ref      TEXT        NOT NULL,
        created_at       TIMESTAMPTZ NOT NULL,
        FOREIGN KEY (doc_hash, pipeline_version)
            REFERENCES documents (doc_hash, pipeline_version)
    )
    """,
)

_DOC_COLUMNS = (
    "doc_hash, filename, pipeline_version, status, retries, error_message, updated_at"
)


class IngestionError(Exception):
    """Base class for ingestion state errors."""


class DocumentNotFoundError(IngestionError):
    pass


class InvalidStateTransitionError(IngestionError):
    pass


class DocumentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_hash: str = Field(pattern=_SHA256_RE.pattern)
    filename: str = Field(min_length=1)
    pipeline_version: str = Field(min_length=1)
    status: DocumentStatus
    retries: int = Field(ge=0)
    error_message: str | None
    updated_at: datetime


class DLQEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    doc_hash: str = Field(pattern=_SHA256_RE.pattern)
    pipeline_version: str = Field(min_length=1)
    reason: str
    payload_ref: str
    created_at: datetime


def _utc_now() -> datetime:
    return datetime.now(UTC)


def compute_sha256(file_bytes: bytes) -> str:
    if not isinstance(file_bytes, bytes):
        raise TypeError(f"file_bytes must be bytes, got {type(file_bytes).__name__}")
    return hashlib.sha256(file_bytes).hexdigest()


def connect(database: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(database)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    with conn:
        for ddl in SCHEMA_DDL:
            conn.execute(ddl)


def _require_hash(doc_hash: str) -> None:
    if not _SHA256_RE.fullmatch(doc_hash):
        raise ValueError(f"doc_hash is not a lowercase hex SHA-256 digest: {doc_hash!r}")


def _row_to_record(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord.model_validate(dict(row))


def get_document(
    conn: sqlite3.Connection, doc_hash: str, pipeline_version: str
) -> DocumentRecord | None:
    row = conn.execute(
        f"SELECT {_DOC_COLUMNS} FROM documents WHERE doc_hash = ? AND pipeline_version = ?",
        (doc_hash, pipeline_version),
    ).fetchone()
    return None if row is None else _row_to_record(row)


def register_document(
    conn: sqlite3.Connection,
    doc_hash: str,
    filename: str,
    pipeline_version: str,
    now: Clock = _utc_now,
) -> DocumentRecord:
    """Insert a PENDING record, or return the existing one for (doc_hash, pipeline_version)."""
    _require_hash(doc_hash)
    if not filename or not pipeline_version:
        raise ValueError("filename and pipeline_version must be non-empty")

    with conn:
        cursor = conn.execute(
            """
            INSERT INTO documents
                (doc_hash, filename, pipeline_version, status, retries, error_message, updated_at)
            VALUES (?, ?, ?, 'PENDING', 0, NULL, ?)
            ON CONFLICT (doc_hash, pipeline_version) DO NOTHING
            """,
            (doc_hash, filename, pipeline_version, now().isoformat()),
        )
        created = cursor.rowcount == 1

    record = get_document(conn, doc_hash, pipeline_version)
    if record is None:  # pragma: no cover - would indicate a storage invariant violation
        raise IngestionError(f"record vanished after upsert: {doc_hash}")

    logger.info(
        "document_registered",
        extra={
            "doc_hash": doc_hash,
            "pipeline_version": pipeline_version,
            "created": created,
            "status": record.status,
        },
    )
    return record


def mark_failed(
    conn: sqlite3.Connection,
    doc_hash: str,
    pipeline_version: str,
    error_message: str,
    max_retries: int = 3,
    now: Clock = _utc_now,
) -> DocumentRecord:
    """Record a failure; on reaching max_retries, set FAILED and route to the DLQ atomically."""
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")
    _require_hash(doc_hash)
    timestamp = now().isoformat()

    with conn:
        row = conn.execute(
            f"""
            UPDATE documents
            SET retries = retries + 1,
                error_message = ?,
                updated_at = ?,
                status = CASE WHEN retries + 1 >= ? THEN 'FAILED' ELSE 'RETRYING' END
            WHERE doc_hash = ? AND pipeline_version = ? AND status <> 'FAILED'
            RETURNING {_DOC_COLUMNS}
            """,
            (error_message, timestamp, max_retries, doc_hash, pipeline_version),
        ).fetchone()

        if row is None:
            existing = get_document(conn, doc_hash, pipeline_version)
            if existing is None:
                raise DocumentNotFoundError(
                    f"no document for doc_hash={doc_hash} pipeline_version={pipeline_version}"
                )
            raise InvalidStateTransitionError(
                f"document already FAILED: doc_hash={doc_hash} pipeline_version={pipeline_version}"
            )

        record = _row_to_record(row)
        if record.status == "FAILED":
            conn.execute(
                """
                INSERT INTO dlq (id, doc_hash, pipeline_version, reason, payload_ref, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    doc_hash,
                    pipeline_version,
                    error_message,
                    f"sha256:{doc_hash}",
                    timestamp,
                ),
            )

    log = logger.error if record.status == "FAILED" else logger.warning
    log(
        "document_failed",
        extra={
            "doc_hash": doc_hash,
            "pipeline_version": pipeline_version,
            "retries": record.retries,
            "max_retries": max_retries,
            "status": record.status,
            "routed_to_dlq": record.status == "FAILED",
        },
    )
    return record


def mark_status(
    conn: sqlite3.Connection,
    doc_hash: str,
    pipeline_version: str,
    status: OutcomeStatus,
    now: Clock = _utc_now,
) -> DocumentRecord:
    """Record a processing outcome. Only PENDING/RETRYING documents may transition."""
    _require_hash(doc_hash)
    if status not in get_args(OutcomeStatus):
        raise ValueError(f"status must be one of {get_args(OutcomeStatus)}, got {status!r}")

    with conn:
        row = conn.execute(
            f"""
            UPDATE documents
            SET status = ?, updated_at = ?
            WHERE doc_hash = ? AND pipeline_version = ? AND status IN ('PENDING', 'RETRYING')
            RETURNING {_DOC_COLUMNS}
            """,
            (status, now().isoformat(), doc_hash, pipeline_version),
        ).fetchone()

    if row is None:
        existing = get_document(conn, doc_hash, pipeline_version)
        if existing is None:
            raise DocumentNotFoundError(
                f"no document for doc_hash={doc_hash} pipeline_version={pipeline_version}"
            )
        raise InvalidStateTransitionError(
            f"cannot mark {existing.status} document as {status}: doc_hash={doc_hash}"
        )

    record = _row_to_record(row)
    logger.info(
        "document_status_set",
        extra={"doc_hash": doc_hash, "pipeline_version": pipeline_version, "status": status},
    )
    return record


def list_dlq(conn: sqlite3.Connection) -> list[DLQEntry]:
    rows = conn.execute(
        "SELECT id, doc_hash, pipeline_version, reason, payload_ref, created_at "
        "FROM dlq ORDER BY created_at, id"
    ).fetchall()
    return [DLQEntry.model_validate(dict(r)) for r in rows]

"""Document orchestrator: ingestion state -> extraction -> deterministic validation.

Owns control flow only. Hashing/SQL live in src.ingestion, prompting/parsing in
src.extractor, grounding/confidence checks in src.validators.
"""

import logging
import sqlite3
from typing import Final

from pydantic import BaseModel, ConfigDict

from src.extractor import BaseExtractor, ExtractionError
from src.ingestion import (
    DocumentStatus,
    compute_sha256,
    mark_failed,
    mark_status,
    register_document,
)
from src.schemas import ClauseExtraction, ClauseType
from src.validators import ValidationResult, validate_extraction

logger = logging.getLogger(__name__)

DEFAULT_CLAUSES: Final[tuple[ClauseType, ...]] = ("governing_law", "termination", "liability_cap")
# Terminal states: re-uploading the same bytes must not trigger new (paid) extraction.
SKIP_STATUSES: Final[frozenset[DocumentStatus]] = frozenset(
    {"VALIDATED", "NEEDS_HUMAN_REVIEW", "FAILED"}
)


class ClauseOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    clause_type: ClauseType
    extraction: ClauseExtraction
    validation: ValidationResult


class PipelineResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_hash: str
    filename: str
    skipped_duplicate: bool
    status: DocumentStatus
    clauses: list[ClauseOutcome]
    error: str | None


def process_document(
    file_bytes: bytes,
    filename: str,
    document_text: str,
    total_pages: int,
    *,
    store: sqlite3.Connection,
    extractor: BaseExtractor,
    pipeline_version: str = "v1",
    clauses: tuple[ClauseType, ...] = DEFAULT_CLAUSES,
    min_confidence: float = 0.80,
    max_retries: int = 3,
) -> PipelineResult:
    if not clauses:
        raise ValueError("clauses must be non-empty")

    doc_hash = compute_sha256(file_bytes)
    record = register_document(store, doc_hash, filename, pipeline_version)
    log_ctx = {"doc_hash": doc_hash, "pipeline_version": pipeline_version}

    if record.status in SKIP_STATUSES:
        logger.info("pipeline_skipped_duplicate", extra={**log_ctx, "status": record.status})
        return PipelineResult(
            doc_hash=doc_hash,
            filename=record.filename,
            skipped_duplicate=True,
            status=record.status,
            clauses=[],
            error=record.error_message,
        )

    outcomes: list[ClauseOutcome] = []
    for clause_type in clauses:
        try:
            extraction = extractor.extract(document_text, clause_type)
        except ExtractionError as exc:
            error = str(exc)
            failed = mark_failed(store, doc_hash, pipeline_version, error, max_retries=max_retries)
            logger.warning(
                "pipeline_extraction_failed",
                extra={**log_ctx, "clause_type": clause_type, "status": failed.status},
            )
            # Status mirrors the store: RETRYING until max_retries, then FAILED (+ DLQ row).
            return PipelineResult(
                doc_hash=doc_hash,
                filename=filename,
                skipped_duplicate=False,
                status=failed.status,
                clauses=outcomes,
                error=error,
            )
        validation = validate_extraction(
            extraction, document_text, total_pages, min_confidence=min_confidence
        )
        outcomes.append(
            ClauseOutcome(clause_type=clause_type, extraction=extraction, validation=validation)
        )

    final = "VALIDATED" if all(o.validation.passed for o in outcomes) else "NEEDS_HUMAN_REVIEW"
    record = mark_status(store, doc_hash, pipeline_version, final)
    logger.info("pipeline_completed", extra={**log_ctx, "status": record.status})
    return PipelineResult(
        doc_hash=doc_hash,
        filename=filename,
        skipped_duplicate=False,
        status=record.status,
        clauses=outcomes,
        error=None,
    )

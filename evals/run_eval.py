"""Evaluation harness: run an extractor over the golden set and score post-validation outcomes.

Usage:
    python evals/run_eval.py           # MockExtractor, no network
    python evals/run_eval.py --live    # GeminiExtractor.from_env() -- PAID API calls
    python evals/run_eval.py --live --provider groq   # GroqExtractor.from_env() -- PAID
    python evals/run_eval.py --golden-set evals/cuad_golden_set.jsonl
"""

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT: Final = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.extractor import (  # noqa: E402
    BaseExtractor,
    ExtractionError,
    ExtractionSchemaError,
    GeminiExtractor,
    GroqExtractor,
    MockExtractor,
)
from src.schemas import ClauseType, ExtractionStatus  # noqa: E402
from src.validators import REVIEW_STATUS, validate_extraction  # noqa: E402

logger = logging.getLogger("evals.run_eval")

EVALS_DIR: Final = Path(__file__).resolve().parent
DEFAULT_GOLDEN: Final = EVALS_DIR / "golden_set.jsonl"
DEFAULT_OUTPUT: Final = EVALS_DIR / "last_run.json"
DOTENV_PATH: Final = PROJECT_ROOT / ".env"
_ENV_KEY_RE: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
GROUNDING_PREFIXES: Final = ("grounding:", "page_attribution:")

Outcome = Literal["validated", "schema_error", "extraction_error"]


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    clause_type: ClauseType
    document_text: str = Field(min_length=1)
    total_pages: int = Field(ge=1)
    expected_status: ExtractionStatus
    expected_answer_contains: str | None = Field(default=None, min_length=1)
    notes: str = ""

    @model_validator(mode="after")
    def _found_requires_expected_answer(self) -> "GoldenCase":
        if (self.expected_status == "FOUND") != (self.expected_answer_contains is not None):
            raise ValueError("expected_answer_contains must be set iff expected_status is FOUND")
        return self


class CaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    clause_type: ClauseType
    expected_status: ExtractionStatus
    outcome: Outcome
    model_status: ExtractionStatus | None
    final_status: ExtractionStatus
    answer: str | None
    correct: bool
    grounding_failure: bool
    reasons: list[str]
    latency_ms: float


class GoldenSetError(Exception):
    pass


def load_golden_set(path: Path) -> list[GoldenCase]:
    cases: list[GoldenCase] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(GoldenCase.model_validate_json(line))
        except ValueError as exc:
            raise GoldenSetError(f"{path.name}:{lineno}: invalid golden case: {exc}") from exc
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise GoldenSetError(f"{path.name}: duplicate case ids")
    if not cases:
        raise GoldenSetError(f"{path.name}: no cases")
    return cases


def is_correct(case: GoldenCase, final_status: ExtractionStatus, answer: str | None) -> bool:
    if final_status != case.expected_status:
        return False
    if case.expected_status == "FOUND":
        assert case.expected_answer_contains is not None
        return answer is not None and case.expected_answer_contains.lower() in answer.lower()
    return True


def run_case(extractor: BaseExtractor, case: GoldenCase) -> CaseResult:
    start = time.perf_counter()
    try:
        extraction = extractor.extract(case.document_text, case.clause_type)
    except ExtractionError as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        outcome: Outcome = (
            "schema_error" if isinstance(exc, ExtractionSchemaError) else "extraction_error"
        )
        logger.warning("eval_case_failed", extra={"case_id": case.id, "outcome": outcome})
        # Failed calls route to review in production but never count as correct.
        return CaseResult(
            id=case.id,
            clause_type=case.clause_type,
            expected_status=case.expected_status,
            outcome=outcome,
            model_status=None,
            final_status=REVIEW_STATUS,
            answer=None,
            correct=False,
            grounding_failure=False,
            reasons=[f"{outcome}: {exc}"],
            latency_ms=latency_ms,
        )
    latency_ms = (time.perf_counter() - start) * 1000

    validation = validate_extraction(extraction, case.document_text, case.total_pages)
    return CaseResult(
        id=case.id,
        clause_type=case.clause_type,
        expected_status=case.expected_status,
        outcome="validated",
        model_status=extraction.status,
        final_status=validation.final_status,
        answer=extraction.answer,
        correct=is_correct(case, validation.final_status, extraction.answer),
        grounding_failure=any(r.startswith(GROUNDING_PREFIXES) for r in validation.reasons),
        reasons=validation.reasons,
        latency_ms=latency_ms,
    )


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    if not values:
        raise ValueError("p95 of empty sequence")
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(results: list[CaseResult]) -> dict[str, object]:
    total = len(results)
    validated = [r for r in results if r.outcome == "validated"]
    latencies = [r.latency_ms for r in results]

    accuracy: dict[str, dict[str, object]] = {}
    for status in ("FOUND", "NOT_FOUND", "NEEDS_HUMAN_REVIEW"):
        subset = [r for r in results if r.expected_status == status]
        correct = sum(r.correct for r in subset)
        accuracy[status] = {"correct": correct, "total": len(subset), "rate": _rate(correct, len(subset))}

    return {
        "total_cases": total,
        "schema_pass": {"count": len(validated), "rate": _rate(len(validated), total)},
        "extraction_errors": sum(r.outcome == "extraction_error" for r in results),
        "accuracy_by_expected_status": accuracy,
        "accuracy_overall": _rate(sum(r.correct for r in results), total),
        # Denominator: schema-valid results only (the validator never sees the others).
        "grounding_failure": {
            "count": sum(r.grounding_failure for r in validated),
            "rate": _rate(sum(r.grounding_failure for r in validated), len(validated)),
        },
        # Includes schema/extraction failures, which route to review in production.
        "human_review_routing": {
            "count": sum(r.final_status == REVIEW_STATUS for r in results),
            "rate": _rate(sum(r.final_status == REVIEW_STATUS for r in results), total),
        },
        "latency_ms": {"avg": sum(latencies) / total, "p95": p95(latencies)},
    }


def _pct(rate: object) -> str:
    return "n/a" if rate is None else f"{float(rate) * 100:5.1f}%"  # type: ignore[arg-type]


def format_report(extractor_name: str, summary: dict[str, object], results: list[CaseResult]) -> str:
    s = summary
    schema = s["schema_pass"]
    grounding = s["grounding_failure"]
    review = s["human_review_routing"]
    latency = s["latency_ms"]
    acc = s["accuracy_by_expected_status"]
    assert isinstance(schema, dict) and isinstance(grounding, dict) and isinstance(review, dict)
    assert isinstance(latency, dict) and isinstance(acc, dict)

    lines = [
        f"Eval report  extractor={extractor_name}  cases={s['total_cases']}",
        "-" * 64,
        f"Schema pass rate            {_pct(schema['rate'])}  ({schema['count']}/{s['total_cases']})",
    ]
    for status, a in acc.items():
        lines.append(f"Accuracy {status:<19}{_pct(a['rate'])}  ({a['correct']}/{a['total']})")
    lines += [
        f"Accuracy overall            {_pct(s['accuracy_overall'])}",
        f"Grounding failure rate      {_pct(grounding['rate'])}  ({grounding['count']} of schema-valid)",
        f"Human-review routing rate   {_pct(review['rate'])}  ({review['count']}/{s['total_cases']})",
        f"Latency avg / p95           {latency['avg']:.2f} ms / {latency['p95']:.2f} ms",
        "-" * 64,
    ]
    for r in results:
        mark = "PASS" if r.correct else "FAIL"
        lines.append(
            f"{mark}  {r.id:<30} expected={r.expected_status:<18} final={r.final_status}"
        )
        for reason in r.reasons:
            lines.append(f"        - {reason}")
    return "\n".join(lines) + "\n"


Provider = Literal["mock", "gemini", "groq"]
LIVE_PROVIDERS: Final[tuple[Provider, ...]] = ("gemini", "groq")


def resolve_provider(provider: Provider | None, live: bool) -> Provider:
    """--live alone means gemini; a live provider requires --live so paid calls are explicit."""
    if provider is None:
        return "gemini" if live else "mock"
    if provider in LIVE_PROVIDERS and not live:
        raise ValueError(f"--provider {provider} makes paid API calls; add --live")
    if provider == "mock" and live:
        raise ValueError("--provider mock cannot be combined with --live")
    return provider


def build_extractor(provider: Provider) -> BaseExtractor:
    if provider == "gemini":
        return GeminiExtractor.from_env()
    if provider == "groq":
        return GroqExtractor.from_env()
    return MockExtractor()


class DotenvError(Exception):
    pass


def load_dotenv(path: Path) -> list[str]:
    """Load KEY=VALUE lines into os.environ without overriding existing variables.

    Supports blank lines, # comments, an optional `export ` prefix and matching
    surrounding quotes. Returns the keys newly set. A missing file is not an error.
    Values are never logged or included in error messages.
    """
    if not path.is_file():
        return []
    loaded: list[str] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not _ENV_KEY_RE.fullmatch(key):
            raise DotenvError(f"{path.name}:{lineno}: expected KEY=VALUE")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key not in os.environ:
            loaded.append(key)
        os.environ.setdefault(key, value)
    return loaded


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="allow paid API calls (default provider: gemini)")
    parser.add_argument(
        "--provider",
        choices=["mock", "gemini", "groq"],
        default=None,
        help="extractor to run (default: gemini with --live, otherwise mock)",
    )
    parser.add_argument(
        "--golden-set",
        "--golden",
        dest="golden",
        type=Path,
        default=DEFAULT_GOLDEN,
        help="golden set JSONL (default: evals/golden_set.jsonl; e.g. evals/cuad_golden_set.jsonl)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        provider = resolve_provider(args.provider, args.live)
    except ValueError as exc:
        parser.error(str(exc))
    if args.live:
        loaded = load_dotenv(DOTENV_PATH)
        logger.info("dotenv_loaded", extra={"keys": loaded})

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")

    cases = load_golden_set(args.golden)
    extractor = build_extractor(provider)
    extractor_name = type(extractor).__name__
    results = [run_case(extractor, case) for case in cases]
    summary = summarize(results)

    payload = {
        "run_at": datetime.now(UTC).isoformat(),
        "provider": provider,
        "extractor": extractor_name,
        "golden_set": args.golden.name,
        "summary": summary,
        "cases": [r.model_dump() for r in results],
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(format_report(extractor_name, summary, results))
    sys.stdout.write(f"Results written to {args.output}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

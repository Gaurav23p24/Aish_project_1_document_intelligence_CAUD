# Document Intelligence: Auditable Contract Clause Extraction

[![CI](https://github.com/Gaurav23p24/Aish_project_1_document_intelligence_CAUD/actions/workflows/ci.yml/badge.svg)](https://github.com/Gaurav23p24/Aish_project_1_document_intelligence_CAUD/actions/workflows/ci.yml)

Extracts governing law, termination, and liability-cap clauses from contracts with LLMs.
Every answer must carry a verbatim, page-attributed quote that is checked locally, with
idempotent ingestion and a dead-letter queue. Anything the checks can't confirm is routed
to human review.

## Architecture

```mermaid
flowchart LR
    A[file_bytes] --> B["src/ingestion.py<br/>SHA-256 idempotency<br/>SQLite state + DLQ"]
    B -- "already VALIDATED / REVIEW / FAILED" --> S[skip: no LLM call]
    B --> C["src/extractor.py<br/>BaseExtractor Protocol<br/>GeminiExtractor | GroqExtractor | MockExtractor"]
    C -- "ExtractionError<br/>(timeout, 429, schema)" --> F["retry → FAILED + DLQ row"]
    C --> D["src/validators.py<br/>verbatim quote · [PAGE n] attribution<br/>page range · confidence ≥ threshold"]
    D -- all checks pass --> V[VALIDATED]
    D -- any check fails --> R[NEEDS_HUMAN_REVIEW]
```

`src/pipeline.py` runs these steps in order. Each concern has exactly one owner:

- **Hashing and SQL:** `ingestion.py`
- **Prompts and provider calls:** `extractor.py`
- **Grounding checks:** `validators.py`
- **Data contracts:** `schemas.py`. All model output is parsed into Pydantic v2 models with `extra="forbid"`, and a `FOUND` result without a quote and page is rejected.

## Benchmark results

Each eval case runs one extraction and passes the output through `validate_extraction`.
**Accuracy** counts only the final status after validation, plus a substring match on the answer for `FOUND` cases.

| Metric | Synthetic set, **Gemini** | Real CUAD v1 set, **Groq** `openai/gpt-oss-120b` |
|---|---|---|
| Cases | 10 | 29 (15 contracts) |
| Schema pass rate | 100.0% (10/10) | 100.0% (29/29) |
| Accuracy: expected `FOUND` | 80.0% (4/5) | 81.0% (17/21) |
| Accuracy: expected `NOT_FOUND` | 100.0% (3/3) | 87.5% (7/8) |
| Accuracy: expected `NEEDS_HUMAN_REVIEW` | 100.0% (2/2) | n/a (0 cases) |
| **Overall accuracy** | **90.0%** | **82.8%** |
| Grounding failures caught by the validator | 10.0% (1/10) | 3.4% (1/29) |
| Human-review routing rate | 30.0% (3/10) | 6.9% (2/29) |
| Latency avg / p95 per call | 25.7 s / 44.2 s | 16.4 s / 43.5 s* |

Sources: [`evals/last_run.json`](evals/last_run.json) and [`evals/cuad_groq_run.json`](evals/cuad_groq_run.json).

\* Groq latency includes the exponential backoff spent retrying free-tier HTTP 429 responses.
The Gemini run was recorded on 2026-12-19 with an earlier prompt revision, before
`thinking_level=low` and the short-canonical-answer rule were added.

**The CUAD set** (`evals/cuad_golden_set.jsonl`) uses lawyer-labelled excerpts from
[CUAD v1](https://www.atticusprojectai.org/cuad) (CC BY 4.0, The Atticus Project).
It includes:
- 30,000-character, 13-page excerpts;
- clauses split across a page break;
- liability negatives built around consequential-damages exclusions that mention liability but cap nothing.

CUAD has no page data, so the `[PAGE n]` breaks are synthetic. It only labels termination
*for convenience*, so the set has no termination `NOT_FOUND` cases.

## Quickstart

Requires Python 3.11 or later.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Offline test suite (mocked transports, zero API calls), as run in CI
python -m pytest -q

# Mock eval (no network)
python evals/run_eval.py
python evals/run_eval.py --golden-set evals/cuad_golden_set.jsonl
```

For a live eval, create `.env` in the repo root. `run_eval.py` loads it only with
`--live`, and variables already set in your shell take precedence.

```dotenv
GEMINI_API_KEY=...
GEMINI_EXTRACTION_MODEL=...
GROQ_API_KEY=...
GROQ_MODEL=openai/gpt-oss-120b   # optional; defaults to llama-3.3-70b-versatile
```

```bash
python evals/run_eval.py --live                      # Gemini, synthetic set
python evals/run_eval.py --live --provider groq \
    --golden-set evals/cuad_golden_set.jsonl --output evals/cuad_groq_run.json
```

Live runs make paid API calls. Without `--output`, results overwrite `evals/last_run.json`.

To rebuild the CUAD set, run `python scripts/prepare_cuad_sample.py`. It downloads only the
label CSV and about 15 contracts into the git-ignored `data/` folder.

## Known limitations and next improvements

- **Extracted clauses aren't saved.** Re-uploading the same document returns no clauses,
  because there's no results table. Add a `clause_results` table keyed by
  `(doc_hash, pipeline_version, clause_type)`.
- **Some errors leave documents stuck.** In `pipeline.py`, errors that aren't an
  `ExtractionError` pass straight up. One example is a `ValueError` from a malformed
  `[PAGE n]` marker. The document stays `PENDING` and never reaches the retry count or
  the DLQ. These errors should be caught and routed to `mark_failed`.
- **Existing database files need a migration.** The status CHECK constraint was widened
  to add `VALIDATED` and `NEEDS_HUMAN_REVIEW`. `CREATE TABLE IF NOT EXISTS` doesn't
  update existing on-disk SQLite tables, so older databases need a versioned migration.
- **Groq's token-per-minute limit slows long excerpts.** The roughly 8,000-token CUAD
  excerpts hit the free tier's per-minute limit and spend time in 429 backoff. Fixes:
  client-side token budgeting, retrieving only relevant pages per clause, or a paid tier.

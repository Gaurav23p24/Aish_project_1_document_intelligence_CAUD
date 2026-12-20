"""Build evals/cuad_golden_set.jsonl from a small sample of CUAD v1 contracts.

Source: theatticusproject/cuad on Hugging Face (CUAD v1, CC BY 4.0, The Atticus Project).
Only the label CSV (~4 MB) and the selected contracts' .txt files are fetched, into a
git-ignored cache. The 510-contract corpus is never downloaded in full.

CUAD category -> clause type:
  Governing Law               -> governing_law  FOUND / NOT_FOUND
  Termination For Convenience -> termination    FOUND only: a CUAD "No" does not mean the
                                                contract lacks every termination clause.
  Cap On Liability            -> liability_cap  FOUND / NOT_FOUND

NOT_FOUND cases come only from contracts whose CUAD label for that category is empty, so
any excerpt of them is a true negative. Contract text carries no page data; pages are
synthetic fixed-size splits marked [PAGE n], so src.validators can check page attribution.

Usage:
  python scripts/prepare_cuad_sample.py
  python scripts/prepare_cuad_sample.py --local-dir path/to/CUAD_v1   # no network
"""

import argparse
import ast
import csv
import hashlib
import io
import json
import logging
import random
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol

PROJECT_ROOT: Final = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.run_eval import GoldenCase  # noqa: E402
from src.schemas import ClauseType  # noqa: E402
from src.validators import extract_page_spans, normalize_text  # noqa: E402

logger = logging.getLogger("scripts.prepare_cuad_sample")

HF_BASE: Final = "https://huggingface.co"
HF_REPO: Final = "datasets/theatticusproject/cuad"
HF_REVISION: Final = "main"
LABELS_PATH: Final = "CUAD_v1/master_clauses.csv"
TXT_DIR: Final = "CUAD_v1/full_contract_txt"
MAX_DOWNLOAD_BYTES: Final = 8 * 1024 * 1024
USER_AGENT: Final = "cuad-sample-prep/1.0"

DEFAULT_CACHE_DIR: Final = PROJECT_ROOT / "data" / "cuad_cache"
DEFAULT_OUTPUT: Final = PROJECT_ROOT / "evals" / "cuad_golden_set.jsonl"

CUAD_CATEGORY: Final[Mapping[ClauseType, str]] = {
    "governing_law": "Governing Law",
    "termination": "Termination For Convenience",
    "liability_cap": "Cap On Liability",
}
GOVERNING_LAW_ANSWER_COL: Final = "Governing Law-Answer"

Kind = Literal["standard", "long", "cross_page", "distractor"]
GoldStatus = Literal["FOUND", "NOT_FOUND"]
QuotaKey = tuple[ClauseType, GoldStatus, Kind]

# Declaration order matters: within a clause, earlier kinds are filled first.
DEFAULT_QUOTAS: Final[Mapping[QuotaKey, int]] = {
    ("governing_law", "FOUND", "standard"): 5,
    ("governing_law", "FOUND", "long"): 2,
    ("governing_law", "FOUND", "cross_page"): 1,
    ("governing_law", "NOT_FOUND", "standard"): 4,
    ("termination", "FOUND", "standard"): 4,
    ("termination", "FOUND", "long"): 1,
    ("termination", "FOUND", "cross_page"): 1,
    ("liability_cap", "FOUND", "standard"): 5,
    ("liability_cap", "FOUND", "long"): 1,
    ("liability_cap", "FOUND", "cross_page"): 1,
    ("liability_cap", "NOT_FOUND", "standard"): 2,
    ("liability_cap", "NOT_FOUND", "distractor"): 3,
}

STANDARD_WINDOW: Final = 6000
STANDARD_PAGE: Final = 2000
LONG_WINDOW: Final = 30000
LONG_PAGE: Final = 2500
LONG_MIN_CONTRACT: Final = 15000
MIN_CROSS_SPAN: Final = 80

_PAGE_MARKER_RE: Final = re.compile(r"\[PAGE\s+\d+\]", re.IGNORECASE)
_PERIOD_RE: Final = re.compile(
    r"(?:\(\s*(\d{1,3})\s*\)|\b(\d{1,3}))\s*(?:calendar\s+|business\s+|working\s+)?"
    r"(?:days?|months?)\b",
    re.IGNORECASE,
)
_AMOUNT_RE: Final = re.compile(
    r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|thousand|billion|mm|m|k)\b)?", re.IGNORECASE
)
# Short values ("3", "$5m") are substrings of too many wrong answers to score fairly.
MIN_PERIOD_DIGITS: Final = 2
MIN_AMOUNT_DIGITS: Final = 3
_FEES_RE: Final = re.compile(r"\bfees?\b", re.IGNORECASE)
_CAP_DISTRACTOR_RE: Final = re.compile(r"liabilit|consequential damages", re.IGNORECASE)
_LINK_NEXT_RE: Final = re.compile(r'<([^>]+)>;\s*rel="next"')


class PrepError(Exception):
    pass


@dataclass(frozen=True)
class ContractLabels:
    stem: str
    filename: str
    spans: Mapping[ClauseType, tuple[str, ...]]
    governing_law_answer: str


# --- sources -----------------------------------------------------------------------


class CuadSource(Protocol):
    def read_labels(self) -> str: ...
    def contract_stems(self) -> frozenset[str]: ...
    def read_contract(self, stem: str) -> str: ...


def http_get(url: str) -> tuple[bytes, str]:
    """Return (body, Link header). Only Hugging Face HTTPS URLs are allowed."""
    if not url.startswith(HF_BASE + "/"):
        raise PrepError(f"refusing non-Hugging Face URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read(MAX_DOWNLOAD_BYTES + 1)
        link = response.headers.get("Link", "")
    if len(body) > MAX_DOWNLOAD_BYTES:
        raise PrepError(f"download exceeds {MAX_DOWNLOAD_BYTES} bytes: {url}")
    return body, link


def _decode(raw: bytes, what: str) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PrepError(f"{what} is not valid UTF-8") from exc


class HuggingFaceSource:
    def __init__(self, cache_dir: Path, fetch: Callable[[str], tuple[bytes, str]] = http_get) -> None:
        self._cache = cache_dir
        self._fetch = fetch
        self._index: dict[str, str] | None = None

    def _resolve_url(self, path: str) -> str:
        return f"{HF_BASE}/{HF_REPO}/resolve/{HF_REVISION}/{urllib.parse.quote(path)}"

    def _cached(self, cache_path: Path, url: str) -> bytes:
        if cache_path.exists():
            return cache_path.read_bytes()
        body, _ = self._fetch(url)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(body)
        logger.info("cuad_downloaded", extra={"url": url, "bytes": len(body)})
        return body

    def read_labels(self) -> str:
        raw = self._cached(self._cache / "master_clauses.csv", self._resolve_url(LABELS_PATH))
        return _decode(raw, "master_clauses.csv")

    def _load_index(self) -> dict[str, str]:
        index_path = self._cache / "txt_index.json"
        if index_path.exists():
            return dict(json.loads(index_path.read_text(encoding="utf-8")))
        index: dict[str, str] = {}
        url: str | None = f"{HF_BASE}/api/{HF_REPO}/tree/{HF_REVISION}/{TXT_DIR}?recursive=true"
        while url:
            body, link = self._fetch(url)
            for entry in json.loads(_decode(body, "tree listing")):
                path = entry.get("path", "")
                if entry.get("type") == "file" and path.endswith(".txt"):
                    index[path.rsplit("/", 1)[-1][: -len(".txt")]] = path
            match = _LINK_NEXT_RE.search(link)
            url = match.group(1) if match else None
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(index, indent=0, sort_keys=True), encoding="utf-8")
        return index

    def contract_stems(self) -> frozenset[str]:
        if self._index is None:
            self._index = self._load_index()
        return frozenset(self._index)

    def read_contract(self, stem: str) -> str:
        if self._index is None:
            self._index = self._load_index()
        if stem not in self._index:
            raise PrepError(f"no contract text for {stem!r}")
        key = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:16]
        raw = self._cached(self._cache / "txt" / f"{key}.txt", self._resolve_url(self._index[stem]))
        return _decode(raw, stem)


class LocalSource:
    """An extracted CUAD_v1 folder: master_clauses.csv + full_contract_txt/**/*.txt."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._paths = {p.stem: p for p in (root / "full_contract_txt").rglob("*.txt")}
        if not self._paths:
            raise PrepError(f"no .txt contracts under {root / 'full_contract_txt'}")

    def read_labels(self) -> str:
        return (self._root / "master_clauses.csv").read_text(encoding="utf-8")

    def contract_stems(self) -> frozenset[str]:
        return frozenset(self._paths)

    def read_contract(self, stem: str) -> str:
        return _decode(self._paths[stem].read_bytes(), stem)


# --- labels ------------------------------------------------------------------------


def _parse_spans(cell: str, where: str) -> tuple[str, ...]:
    try:
        value = ast.literal_eval(cell) if cell.strip() else []
    except (ValueError, SyntaxError) as exc:
        raise PrepError(f"unparseable span list at {where}") from exc
    if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
        raise PrepError(f"span cell is not a list of strings at {where}")
    return tuple(s for s in value if s.strip())


def load_labels(csv_text: str) -> list[ContractLabels]:
    csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)
    reader = csv.DictReader(io.StringIO(csv_text))
    required = {"Filename", GOVERNING_LAW_ANSWER_COL, *CUAD_CATEGORY.values()}
    missing = required - set(reader.fieldnames or ())
    if missing:
        raise PrepError(f"label CSV missing columns: {sorted(missing)}")
    labels: list[ContractLabels] = []
    for row in reader:
        filename = row["Filename"]
        labels.append(
            ContractLabels(
                stem=Path(filename).stem,
                filename=filename,
                spans={
                    clause: _parse_spans(row[col], f"{filename}:{col}")
                    for clause, col in CUAD_CATEGORY.items()
                },
                governing_law_answer=row[GOVERNING_LAW_ANSWER_COL].strip(),
            )
        )
    return labels


def _first_containing(spans: Sequence[str], needle: str) -> str | None:
    return next((s for s in spans if needle.lower() in s.lower()), None)


def _periods(text: str) -> set[str]:
    return {a or b for a, b in _PERIOD_RE.findall(text)}


def _amounts(text: str) -> set[str]:
    cleaned = (re.sub(r"\s+", "", m).rstrip(".,") for m in _AMOUNT_RE.findall(text))
    return {re.sub(r"\.00$", "", m) for m in cleaned}


def _digit_count(value: str) -> int:
    return sum(ch.isdigit() for ch in value)


def derive_expected(clause: ClauseType, labels: ContractLabels) -> tuple[str, str] | None:
    """Return (expected_answer_contains, primary_span), or None if no unambiguous value."""
    spans = labels.spans[clause]
    if not spans:
        return None
    if clause == "governing_law":
        answer = labels.governing_law_answer
        span = _first_containing(spans, answer) if answer else None
        return (answer, span) if span else None
    if clause == "termination":
        periods = set().union(*(_periods(s) for s in spans))
        if len(periods) != 1:
            return None
        (period,) = periods
        if _digit_count(period) < MIN_PERIOD_DIGITS:
            return None
        span = next(s for s in spans if period in _periods(s))
        return period, span
    amounts = set().union(*(_amounts(s) for s in spans))
    if len(amounts) == 1:
        (amount,) = amounts
        if _digit_count(amount) < MIN_AMOUNT_DIGITS or not amount[-1].isdigit():
            return None
        span = next(s for s in spans if amount in _amounts(s))
        return amount, span
    if not amounts:
        span = next((s for s in spans if _FEES_RE.search(s)), None)
        return ("fee", span) if span else None
    return None


def potential_keys(labels: ContractLabels, quotas: Mapping[QuotaKey, int]) -> list[QuotaKey]:
    keys: list[QuotaKey] = []
    for clause, status, kind in quotas:
        has_spans = bool(labels.spans[clause])
        if status == "FOUND" and derive_expected(clause, labels) is not None:
            keys.append((clause, status, kind))
        elif status == "NOT_FOUND" and not has_spans and clause != "termination":
            keys.append((clause, status, kind))
    return keys


# --- text layout -------------------------------------------------------------------


def locate_span(text: str, span: str) -> tuple[int, int] | None:
    words = span.split()
    if not words:
        return None
    match = re.search(r"\s+".join(map(re.escape, words)), text)
    return (match.start(), match.end()) if match else None


def _snap_back(text: str, pos: int, floor: int) -> int:
    """Move pos back to the nearest whitespace, not before floor."""
    if pos >= len(text):
        return len(text)
    cut = max(text.rfind(" ", floor, pos), text.rfind("\n", floor, pos))
    return cut if cut > floor else pos


def make_window(text: str, start: int, end: int, window: int, anchor: float) -> tuple[int, int]:
    """[lo, hi) of about `window` chars containing [start, end), span at `anchor` fraction."""
    slack = max(window - (end - start), 0)
    lo = max(start - int(slack * anchor), 0)
    hi = min(lo + max(window, end - start), len(text))
    lo = max(min(lo, hi - window), 0)
    if lo > 0:
        nxt = min((i for i in (text.find(" ", lo, start), text.find("\n", lo, start)) if i != -1), default=lo)
        lo = nxt
    if hi < len(text):
        hi = max(_snap_back(text, hi, end), end)
    return lo, hi


def paginate(
    text: str,
    page_chars: int,
    protect: tuple[int, int] | None = None,
    split_at: int | None = None,
) -> list[str]:
    """Split into ~page_chars pages at whitespace, never cutting inside `protect`.

    `split_at` forces one extra cut (used to put a page break inside a clause).
    """
    cuts: list[int] = []
    pos = 0
    while len(text) - pos > page_chars:
        cut = _snap_back(text, pos + page_chars, pos + page_chars // 2)
        if protect and protect[0] < cut < protect[1]:
            cut = protect[0] if protect[0] > pos else protect[1]
        if cut >= len(text):
            break
        cuts.append(cut)
        pos = cut
    if split_at is not None:
        cuts = sorted({*cuts, split_at})
    bounds = [0, *cuts, len(text)]
    return [text[a:b].strip() for a, b in zip(bounds, bounds[1:]) if text[a:b].strip()]


def render_pages(pages: Sequence[str]) -> str:
    return "".join(f"[PAGE {i}]\n{page}\n" for i, page in enumerate(pages, start=1))


def pages_containing(document_text: str, span: str) -> list[int]:
    quote = normalize_text(span)
    return sorted(p for p, text in extract_page_spans(document_text).items() if quote in normalize_text(text))


# --- case construction ---------------------------------------------------------------


def build_case(
    case_id: str,
    labels: ContractLabels,
    text: str,
    key: QuotaKey,
    rng: random.Random,
) -> GoldenCase | None:
    """Build and self-check one case; None if this contract cannot serve this key."""
    clause, status, kind = key
    window, page_chars, anchor = STANDARD_WINDOW, STANDARD_PAGE, rng.uniform(0.15, 0.85)
    expected: str | None = None
    primary: str | None = None
    split_at: int | None = None

    if status == "NOT_FOUND":
        if kind == "distractor":
            match = _CAP_DISTRACTOR_RE.search(text) if clause == "liability_cap" else None
            if match is None:
                return None
            start, end = match.span()
        else:
            start = end = len(text) // 2
        lo, hi = make_window(text, start, end, window, 0.5)
        protect = None
    else:
        derived = derive_expected(clause, labels)
        if derived is None:
            return None
        expected, primary = derived
        located = locate_span(text, primary)
        if located is None:
            return None
        start, end = located
        if kind == "long":
            if len(text) < LONG_MIN_CONTRACT:
                return None
            window, page_chars, anchor = LONG_WINDOW, LONG_PAGE, 0.7
        elif kind == "cross_page" and end - start < MIN_CROSS_SPAN:
            return None
        lo, hi = make_window(text, start, end, window, anchor)
        protect = (start - lo, end - lo)
        if kind == "cross_page":
            middle = protect[0] + (protect[1] - protect[0]) // 2
            split_at = _snap_back(text[lo:hi], middle, protect[0] + 1)
            if not protect[0] < split_at < protect[1]:
                return None

    excerpt = text[lo:hi]
    document = render_pages(paginate(excerpt, page_chars, protect=protect, split_at=split_at))
    total_pages = len(extract_page_spans(document))

    page_note = ""
    if primary is not None and expected is not None:
        found_on = pages_containing(document, primary)
        stripped = normalize_text(_PAGE_MARKER_RE.sub(" ", document))
        if kind == "cross_page":
            if found_on or normalize_text(primary) not in stripped:
                return None
            page_note = "clause spans a page break"
        else:
            if not found_on:
                return None
            page_note = f"expected_page={found_on[0]}"
        if expected.lower() not in stripped:
            return None

    notes = f"CUAD v1 (CC BY 4.0): {labels.filename}; kind={kind}"
    return GoldenCase(
        id=case_id,
        clause_type=clause,
        document_text=document,
        total_pages=total_pages,
        expected_status=status,
        expected_answer_contains=expected,
        notes=f"{notes}; {page_note}" if page_note else notes,
    )


def build_golden_cases(
    source: CuadSource,
    quotas: Mapping[QuotaKey, int] = DEFAULT_QUOTAS,
    max_contracts: int = 15,
    seed: int = 7,
) -> tuple[list[GoldenCase], dict[QuotaKey, int]]:
    """Return (cases, unfilled quotas). At most one case per (contract, clause)."""
    available = source.contract_stems()
    labels = sorted((l for l in load_labels(source.read_labels()) if l.stem in available), key=lambda l: l.stem)
    rng = random.Random(seed)
    rng.shuffle(labels)

    supply = Counter(k for l in labels for k in potential_keys(l, quotas))
    # Contracts that can fill scarce quotas are visited first.
    labels.sort(key=lambda l: -sum(1 / supply[k] for k in potential_keys(l, quotas)))

    remaining = dict(quotas)
    cases: list[GoldenCase] = []
    used = 0
    for contract in labels:
        if used >= max_contracts or not any(remaining.values()):
            break
        wanted = [k for k in potential_keys(contract, quotas) if remaining[k] > 0]
        if not wanted:
            continue
        try:
            text = source.read_contract(contract.stem)
        except PrepError as exc:
            logger.warning("cuad_contract_skipped", extra={"stem": contract.stem, "error": str(exc)})
            continue
        if _PAGE_MARKER_RE.search(text):
            logger.warning("cuad_contract_skipped", extra={"stem": contract.stem, "error": "page marker in text"})
            continue

        contributed = 0
        for clause in CUAD_CATEGORY:
            for key in (k for k in wanted if k[0] == clause):
                case_id = f"cuad_{clause}_{key[1].lower()}_{key[2]}_{len(cases) + 1:02d}"
                case = build_case(case_id, contract, text, key, rng)
                if case is not None:
                    cases.append(case)
                    remaining[key] -= 1
                    contributed += 1
                    break
        used += contributed > 0

    unfilled = {k: v for k, v in remaining.items() if v > 0}
    return cases, unfilled


def write_jsonl(cases: Sequence[GoldenCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for case in cases:
            fh.write(case.model_dump_json() + "\n")


def format_summary(cases: Sequence[GoldenCase], unfilled: Mapping[QuotaKey, int], output: Path) -> str:
    counts = Counter((c.clause_type, c.expected_status, c.notes.split("kind=")[1].split(";")[0]) for c in cases)
    contracts = {c.notes.split(": ", 1)[1].split(";")[0] for c in cases}
    lines = [f"Wrote {len(cases)} cases from {len(contracts)} contracts -> {output}"]
    lines += [f"  {clause:<14} {status:<10} {kind:<11} {n}" for (clause, status, kind), n in sorted(counts.items())]
    lines += [f"  UNFILLED {k}: {v}" for k, v in unfilled.items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local-dir", type=Path, help="extracted CUAD_v1 folder (skips network)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-contracts", type=int, default=15)
    parser.add_argument("--min-cases", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    if not 1 <= args.max_contracts <= 15:
        parser.error("--max-contracts must be between 1 and 15")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    source: CuadSource = LocalSource(args.local_dir) if args.local_dir else HuggingFaceSource(args.cache_dir)
    cases, unfilled = build_golden_cases(source, max_contracts=args.max_contracts, seed=args.seed)
    if len(cases) < args.min_cases:
        logger.error("cuad_too_few_cases", extra={"cases": len(cases), "min_cases": args.min_cases})
        sys.stderr.write(f"only {len(cases)} cases built (< --min-cases {args.min_cases}); nothing written\n")
        return 1
    write_jsonl(cases, args.output)
    sys.stdout.write(format_summary(cases, unfilled, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

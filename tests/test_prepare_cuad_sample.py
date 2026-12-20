"""Offline tests for the CUAD sample builder and run_eval's --golden-set flag. No network."""

import csv
import io
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from evals.run_eval import DEFAULT_GOLDEN, build_arg_parser, load_golden_set, main
from scripts.prepare_cuad_sample import (
    CUAD_CATEGORY,
    GOVERNING_LAW_ANSWER_COL,
    ContractLabels,
    HuggingFaceSource,
    PrepError,
    QuotaKey,
    build_golden_cases,
    derive_expected,
    http_get,
    load_labels,
    locate_span,
    pages_containing,
    paginate,
    render_pages,
    write_jsonl,
)
from src.schemas import ClauseType
from src.validators import extract_page_spans

CUAD_GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "cuad_golden_set.jsonl"

GL_SPAN = "This Agreement shall be governed by the laws of the State of Ohio."
TFC_SPAN = (
    "Either party may terminate this Agreement for convenience upon sixty (60) days "
    "prior written notice to the other party at any time during the Term."
)
CAP_SPAN = (
    "In no event shall either party's aggregate liability under this Agreement exceed "
    "$250,000 for any and all claims."
)


def _filler(n: int, tag: str) -> str:
    return " ".join(f"Section {tag}{i}. The parties shall cooperate in good faith on item {i}." for i in range(n))


def _contract(*clauses: str, sections: int = 300) -> str:
    body = _filler(sections, "x").split(". ")
    step = max(len(body) // (len(clauses) + 1), 1)
    for i, clause in enumerate(clauses, start=1):
        body.insert(i * step, clause.rstrip("."))
    return ". ".join(body)


CONTRACTS: Mapping[str, tuple[str, Mapping[ClauseType, list[str]], str]] = {
    # stem: (text, spans, governing law answer)
    "Alpha_Services": (
        _contract(GL_SPAN, TFC_SPAN, "Each party bears liability for its own staff."),
        {"governing_law": [GL_SPAN], "termination": [TFC_SPAN], "liability_cap": []},
        "Ohio",
    ),
    "Beta_Supply": (
        _contract(CAP_SPAN, sections=400),
        {"governing_law": [], "termination": [], "liability_cap": [CAP_SPAN]},
        "",
    ),
    "Gamma_Broken": (
        "[PAGE 1] " + _contract(GL_SPAN),
        {"governing_law": [GL_SPAN], "termination": [], "liability_cap": []},
        "Ohio",
    ),
}


def _labels_csv(contracts: Mapping[str, tuple[str, Mapping[ClauseType, list[str]], str]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["Filename", *CUAD_CATEGORY.values(), GOVERNING_LAW_ANSWER_COL])
    writer.writeheader()
    for stem, (_, spans, answer) in contracts.items():
        row = {"Filename": f"{stem}.pdf", GOVERNING_LAW_ANSWER_COL: answer}
        row.update({col: repr(spans[clause]) for clause, col in CUAD_CATEGORY.items()})
        writer.writerow(row)
    return buf.getvalue()


class FakeSource:
    def __init__(self) -> None:
        self.reads: list[str] = []

    def read_labels(self) -> str:
        return _labels_csv(CONTRACTS)

    def contract_stems(self) -> frozenset[str]:
        return frozenset(CONTRACTS)

    def read_contract(self, stem: str) -> str:
        self.reads.append(stem)
        return CONTRACTS[stem][0]


def _labels(clause: ClauseType, spans: list[str], answer: str = "") -> ContractLabels:
    all_spans: dict[ClauseType, tuple[str, ...]] = {c: () for c in CUAD_CATEGORY}
    all_spans[clause] = tuple(spans)
    return ContractLabels(stem="s", filename="s.pdf", spans=all_spans, governing_law_answer=answer)


# --- labels & expected values -----------------------------------------------------


def test_load_labels_parses_spans_and_answer() -> None:
    labels = {l.stem: l for l in load_labels(_labels_csv(CONTRACTS))}
    assert labels["Alpha_Services"].spans["governing_law"] == (GL_SPAN,)
    assert labels["Alpha_Services"].governing_law_answer == "Ohio"
    assert labels["Beta_Supply"].spans["governing_law"] == ()


def test_load_labels_rejects_missing_columns() -> None:
    with pytest.raises(PrepError, match="missing columns"):
        load_labels("Filename,Governing Law\nx.pdf,[]\n")


@pytest.mark.parametrize(
    ("clause", "spans", "answer", "expected"),
    [
        ("governing_law", [GL_SPAN], "Ohio", "Ohio"),
        ("governing_law", [GL_SPAN], "Texas", None),
        ("termination", [TFC_SPAN], "", "60"),
        ("termination", ["terminate upon three (3) months notice"], "", None),
        ("termination", ["30 days notice", "or 90 days after expiry"], "", None),
        ("liability_cap", ["shall not exceed $1,000,000.00 in total"], "", "$1,000,000"),
        ("liability_cap", ["capped at $5m"], "", None),
        ("liability_cap", ["limited to the fees paid in the prior year"], "", "fee"),
        ("liability_cap", ["no consequential damages"], "", None),
        ("liability_cap", [], "", None),
    ],
    ids=["gl", "gl-answer-not-in-span", "term", "term-1-digit", "term-ambiguous",
         "cap-amount", "cap-short-amount", "cap-fees", "cap-underivable", "absent"],
)
def test_derive_expected(clause: ClauseType, spans: list[str], answer: str, expected: str | None) -> None:
    result = derive_expected(clause, _labels(clause, spans, answer))
    assert (result[0] if result else None) == expected


# --- layout ------------------------------------------------------------------------


def test_locate_span_tolerates_whitespace() -> None:
    text = "intro  This Agreement shall be\n governed   by the laws of the State of Ohio. tail"
    start, end = locate_span(text, GL_SPAN) or (0, 0)
    assert text[start:end].endswith("Ohio.") and text[start:].startswith("This")
    assert locate_span(text, "not present") is None


def test_paginate_protects_span_and_renders_parseable_markers() -> None:
    text = _contract(GL_SPAN, sections=100)
    start, end = locate_span(text, GL_SPAN) or (0, 0)
    doc = render_pages(paginate(text, 500, protect=(start, end)))
    pages = extract_page_spans(doc)
    assert list(pages) == list(range(1, len(pages) + 1)) and len(pages) > 3
    assert len(pages_containing(doc, GL_SPAN)) == 1


def test_paginate_split_at_puts_break_inside_span() -> None:
    text = _contract(TFC_SPAN, sections=60)
    start, end = locate_span(text, TFC_SPAN) or (0, 0)
    middle = text.index("upon", start)
    doc = render_pages(paginate(text, 800, protect=(start, end), split_at=middle))
    assert pages_containing(doc, TFC_SPAN) == []


# --- end-to-end build ------------------------------------------------------------


QUOTAS: Mapping[QuotaKey, int] = {
    ("governing_law", "FOUND", "standard"): 1,
    ("governing_law", "NOT_FOUND", "standard"): 1,
    ("termination", "FOUND", "cross_page"): 1,
    ("termination", "NOT_FOUND", "standard"): 1,
    ("liability_cap", "FOUND", "long"): 1,
    ("liability_cap", "NOT_FOUND", "distractor"): 1,
}


def test_build_golden_cases_from_fake_source(tmp_path: Path) -> None:
    source = FakeSource()
    cases, unfilled = build_golden_cases(source, quotas=QUOTAS, max_contracts=15, seed=1)

    kinds = {(c.clause_type, c.expected_status, c.notes.split("kind=")[1].split(";")[0]) for c in cases}
    assert kinds == set(QUOTAS) - {("termination", "NOT_FOUND", "standard")}
    # CUAD cannot provide termination negatives; that quota must stay unfilled.
    assert unfilled == {("termination", "NOT_FOUND", "standard"): 1}
    assert "Gamma_Broken" not in {c.notes.split(": ", 1)[1].split(".pdf")[0] for c in cases}

    for case in cases:
        pages = extract_page_spans(case.document_text)
        assert case.total_pages == len(pages) >= 1
        if case.expected_status == "NOT_FOUND":
            assert case.expected_answer_contains is None
            assert "Beta_Supply" in case.notes if case.clause_type == "governing_law" else "Alpha" in case.notes
        elif "cross_page" in case.notes:
            assert pages_containing(case.document_text, TFC_SPAN) == []
        else:
            page = int(case.notes.split("expected_page=")[1])
            span = GL_SPAN if case.clause_type == "governing_law" else CAP_SPAN
            assert pages_containing(case.document_text, span) == [page]

    long_case = next(c for c in cases if "kind=long" in c.notes)
    assert long_case.total_pages > 5 and long_case.expected_answer_contains == "$250,000"

    out = tmp_path / "set.jsonl"
    write_jsonl(cases, out)
    assert load_golden_set(out) == cases


def test_build_respects_max_contracts() -> None:
    source = FakeSource()
    cases, _ = build_golden_cases(source, quotas=QUOTAS, max_contracts=1, seed=1)
    assert len({c.notes.split(": ", 1)[1].split(";")[0] for c in cases}) == 1


# --- Hugging Face source (fake transport) --------------------------------------------


def test_hf_source_paginates_listing_and_caches(tmp_path: Path) -> None:
    calls: list[str] = []
    page2 = "https://huggingface.co/api/next-page"

    def fetch(url: str) -> tuple[bytes, str]:
        calls.append(url)
        if "/api/" in url and url != page2:
            body = [{"type": "file", "path": "CUAD_v1/full_contract_txt/Part_I/Alpha_Services.txt"}]
            return json.dumps(body).encode(), f'<{page2}>; rel="next"'
        if url == page2:
            body = [{"type": "file", "path": "CUAD_v1/full_contract_txt/Part_II/Beta_Supply.txt"}]
            return json.dumps(body).encode(), ""
        return b"contract body", ""

    source = HuggingFaceSource(tmp_path, fetch=fetch)
    assert source.contract_stems() == {"Alpha_Services", "Beta_Supply"}
    assert source.read_contract("Beta_Supply") == "contract body"
    n_calls = len(calls)

    again = HuggingFaceSource(tmp_path, fetch=fetch)
    assert again.read_contract("Beta_Supply") == "contract body"
    assert len(calls) == n_calls  # served from cache
    with pytest.raises(PrepError):
        again.read_contract("Unknown")


def test_http_get_refuses_non_hf_urls() -> None:
    with pytest.raises(PrepError, match="non-Hugging Face"):
        http_get("https://example.com/data.zip")


# --- committed CUAD golden set ---------------------------------------------------


def test_committed_cuad_golden_set_is_well_formed() -> None:
    cases = load_golden_set(CUAD_GOLDEN)
    assert len(cases) >= 25
    assert {c.expected_status for c in cases} >= {"FOUND", "NOT_FOUND"}
    assert {c.clause_type for c in cases} == set(CUAD_CATEGORY)
    assert not any(c.clause_type == "termination" and c.expected_status == "NOT_FOUND" for c in cases)
    for case in cases:
        assert case.notes.startswith("CUAD v1 (CC BY 4.0): ")
        pages = extract_page_spans(case.document_text)
        assert case.total_pages == len(pages) and list(pages) == list(range(1, len(pages) + 1))
        if "expected_page=" in case.notes:
            assert 1 <= int(case.notes.split("expected_page=")[1]) <= case.total_pages


# --- run_eval --golden-set ------------------------------------------------------------


def test_golden_set_flag_defaults_to_synthetic_set() -> None:
    assert build_arg_parser().parse_args([]).golden == DEFAULT_GOLDEN
    assert build_arg_parser().parse_args(["--golden-set", "x.jsonl"]).golden == Path("x.jsonl")
    assert build_arg_parser().parse_args(["--golden", "y.jsonl"]).golden == Path("y.jsonl")


@pytest.mark.parametrize("golden", [DEFAULT_GOLDEN, CUAD_GOLDEN], ids=["synthetic", "cuad"])
def test_run_eval_with_mock_on_golden_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], golden: Path
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    out = tmp_path / "run.json"

    assert main(["--golden-set", str(golden), "--output", str(out)]) == 0

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["extractor"] == "MockExtractor"
    assert payload["golden_set"] == golden.name
    assert payload["summary"]["total_cases"] == len(load_golden_set(golden)) == len(payload["cases"])
    assert "extractor=MockExtractor" in capsys.readouterr().out

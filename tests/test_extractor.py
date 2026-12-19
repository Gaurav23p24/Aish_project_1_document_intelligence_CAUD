import pytest

from src.extractor import (
    API_KEY_ENV,
    MOCK_DOCUMENT,
    MOCK_FOUND_GOVERNING_LAW,
    MODEL_ENV,
    GeminiExtractor,
    BaseExtractor,
    ExtractionConfigError,
    ExtractionError,
    ExtractionSchemaError,
    MockExtractor,
)
from src.schemas import ClauseExtraction


@pytest.fixture
def extractor() -> MockExtractor:
    return MockExtractor()


def test_mock_satisfies_protocol(extractor: MockExtractor) -> None:
    def run(e: BaseExtractor) -> ClauseExtraction:
        return e.extract(MOCK_DOCUMENT, "governing_law")

    assert run(extractor).status == "FOUND"


# --- valid extraction --------------------------------------------------------------


def test_found_extraction_is_valid(extractor: MockExtractor) -> None:
    result = extractor.extract(MOCK_DOCUMENT, "governing_law")
    assert isinstance(result, ClauseExtraction)
    assert result.status == "FOUND"
    assert result.answer == "State of Delaware"
    assert result.page_number == 1
    assert result.exact_quote is not None and result.exact_quote in MOCK_DOCUMENT


def test_not_found_extraction_is_valid(extractor: MockExtractor) -> None:
    result = extractor.extract(MOCK_DOCUMENT, "liability_cap")
    assert result.status == "NOT_FOUND"
    assert result.answer is None and result.exact_quote is None and result.page_number is None


def test_mock_is_deterministic(extractor: MockExtractor) -> None:
    assert extractor.extract(MOCK_DOCUMENT, "governing_law") == extractor.extract(
        MOCK_DOCUMENT, "governing_law"
    )
    assert extractor.calls == ["governing_law", "governing_law"]


# --- schema failure -------------------------------------------------------------


def test_malformed_response_raises_schema_error(extractor: MockExtractor) -> None:
    with pytest.raises(ExtractionSchemaError) as exc:
        extractor.extract(MOCK_DOCUMENT, "termination")
    assert isinstance(exc.value, ExtractionError)


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        "",
        '{"clause_type": "termination"}',
        MOCK_FOUND_GOVERNING_LAW.replace("}", ', "reasoning": "x"}'),
    ],
    ids=["non-json", "empty", "missing-fields", "extra-key"],
)
def test_invalid_payloads_raise_schema_error(raw: str) -> None:
    with pytest.raises(ExtractionSchemaError):
        MockExtractor({"governing_law": raw}).extract(MOCK_DOCUMENT, "governing_law")


def test_clause_type_mismatch_raises_schema_error() -> None:
    extractor = MockExtractor({"termination": MOCK_FOUND_GOVERNING_LAW})
    with pytest.raises(ExtractionSchemaError, match="mismatch"):
        extractor.extract(MOCK_DOCUMENT, "termination")


def test_parser_does_not_ground_quotes(extractor: MockExtractor) -> None:
    # Grounding is owned by src.validators; the parser must not duplicate it.
    other_doc = "This Agreement is governed by the laws of England and Wales."
    result = extractor.extract(other_doc, "governing_law")
    assert result.status == "FOUND"
    assert result.exact_quote is not None and result.exact_quote not in other_doc


def test_unconfigured_clause_raises_extraction_error() -> None:
    with pytest.raises(ExtractionError):
        MockExtractor({}).extract(MOCK_DOCUMENT, "governing_law")


# --- configuration -----------------------------------------------------------------


@pytest.mark.parametrize("missing", [API_KEY_ENV, MODEL_ENV])
def test_missing_env_var_fails_loudly(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    monkeypatch.setenv(API_KEY_ENV, "test-key-not-real")
    monkeypatch.setenv(MODEL_ENV, "test-model")
    monkeypatch.delenv(missing)
    with pytest.raises(ExtractionConfigError, match=missing):
        GeminiExtractor.from_env()


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_env_var_fails_loudly(monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
    monkeypatch.setenv(API_KEY_ENV, blank)
    monkeypatch.setenv(MODEL_ENV, "test-model")
    with pytest.raises(ExtractionConfigError, match=API_KEY_ENV):
        GeminiExtractor.from_env()

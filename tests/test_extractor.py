import json
from collections.abc import Callable

import httpx
import pytest

from src.extractor import (
    API_KEY_ENV,
    DEFAULT_GROQ_MODEL,
    GROQ_API_KEY_ENV,
    GROQ_MODEL_ENV,
    MOCK_DOCUMENT,
    MOCK_FOUND_GOVERNING_LAW,
    MODEL_ENV,
    GeminiExtractor,
    GroqExtractor,
    BaseExtractor,
    ExtractionConfigError,
    ExtractionError,
    ExtractionProviderError,
    ExtractionRateLimitError,
    ExtractionSchemaError,
    ExtractionTimeoutError,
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


# --- Groq adapter (mocked httpx transport; no network) ------------------------------

Handler = Callable[[httpx.Request], httpx.Response]


def _chat_response(content: str | None, finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )


class _Recorder:
    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self._responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _groq(handler: Handler, sleeps: list[float] | None = None, max_retries: int = 3) -> GroqExtractor:
    client = httpx.Client(
        base_url="https://api.groq.com/openai/v1",
        headers={"Authorization": "Bearer test-key-not-real"},
        transport=httpx.MockTransport(handler),
    )
    record = sleeps if sleeps is not None else []
    return GroqExtractor(client=client, model="test-model", max_retries=max_retries, sleep=record.append)


def test_groq_satisfies_protocol() -> None:
    extractor: BaseExtractor = _groq(_Recorder(_chat_response(MOCK_FOUND_GOVERNING_LAW)))
    assert extractor.extract(MOCK_DOCUMENT, "governing_law").status == "FOUND"


def test_groq_happy_path_parses_into_clause_extraction() -> None:
    recorder = _Recorder(_chat_response(MOCK_FOUND_GOVERNING_LAW))
    result = _groq(recorder).extract(MOCK_DOCUMENT, "governing_law")

    assert isinstance(result, ClauseExtraction)
    assert result.answer == "State of Delaware" and result.page_number == 1

    (request,) = recorder.requests
    assert request.method == "POST"
    assert request.url == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key-not-real"
    body = json.loads(request.content)
    assert body["model"] == "test-model"
    assert body["response_format"] == {"type": "json_object"}
    system, user = body["messages"]
    assert system["role"] == "system" and "JSON" in system["content"]
    assert "You extract a single clause from a legal contract." in system["content"]
    assert user["role"] == "user" and MOCK_DOCUMENT in user["content"]
    assert "Extract the governing_law clause." in user["content"]


@pytest.mark.parametrize(
    ("content", "finish_reason"),
    [
        ("not json", "stop"),
        (MOCK_FOUND_GOVERNING_LAW.replace("}", ', "reasoning": "x"}'), "stop"),
        (None, "stop"),
        (MOCK_FOUND_GOVERNING_LAW, "length"),
    ],
    ids=["non-json", "extra-key", "empty-content", "truncated"],
)
def test_groq_bad_content_raises_schema_error(content: str | None, finish_reason: str) -> None:
    extractor = _groq(_Recorder(_chat_response(content, finish_reason)))
    with pytest.raises(ExtractionSchemaError):
        extractor.extract(MOCK_DOCUMENT, "governing_law")


def test_groq_malformed_envelope_raises_schema_error() -> None:
    extractor = _groq(_Recorder(httpx.Response(200, json={"unexpected": True})))
    with pytest.raises(ExtractionSchemaError, match="envelope"):
        extractor.extract(MOCK_DOCUMENT, "governing_law")


def test_groq_clause_type_mismatch_raises_schema_error() -> None:
    extractor = _groq(_Recorder(_chat_response(MOCK_FOUND_GOVERNING_LAW)))
    with pytest.raises(ExtractionSchemaError, match="mismatch"):
        extractor.extract(MOCK_DOCUMENT, "termination")


def test_groq_429_retries_with_exponential_backoff_then_succeeds() -> None:
    sleeps: list[float] = []
    recorder = _Recorder(
        httpx.Response(429), httpx.Response(429), _chat_response(MOCK_FOUND_GOVERNING_LAW)
    )
    result = _groq(recorder, sleeps).extract(MOCK_DOCUMENT, "governing_law")

    assert result.status == "FOUND"
    assert len(recorder.requests) == 3
    assert sleeps == [1.0, 2.0]


def test_groq_429_honours_retry_after_with_cap() -> None:
    sleeps: list[float] = []
    recorder = _Recorder(
        httpx.Response(429, headers={"retry-after": "7"}),
        httpx.Response(429, headers={"retry-after": "9999"}),
        _chat_response(MOCK_FOUND_GOVERNING_LAW),
    )
    _groq(recorder, sleeps).extract(MOCK_DOCUMENT, "governing_law")
    assert sleeps == [7.0, 30.0]


def test_groq_persistent_429_raises_rate_limit_error_after_bounded_attempts() -> None:
    sleeps: list[float] = []
    recorder = _Recorder(*(httpx.Response(429) for _ in range(4)))
    with pytest.raises(ExtractionRateLimitError, match="4 attempt"):
        _groq(recorder, sleeps, max_retries=3).extract(MOCK_DOCUMENT, "governing_law")
    assert len(recorder.requests) == 4
    assert sleeps == [1.0, 2.0, 4.0]


@pytest.mark.parametrize("status", [400, 401, 500, 503])
def test_groq_non_200_raises_provider_error_without_retry(status: int) -> None:
    sleeps: list[float] = []
    recorder = _Recorder(httpx.Response(status, json={"error": {"message": "boom"}}))
    with pytest.raises(ExtractionProviderError, match=f"HTTP {status}") as exc:
        _groq(recorder, sleeps).extract(MOCK_DOCUMENT, "governing_law")
    assert isinstance(exc.value, ExtractionError)
    assert len(recorder.requests) == 1 and sleeps == []


def test_groq_timeout_raises_timeout_error() -> None:
    recorder = _Recorder(httpx.ReadTimeout("timed out"))
    with pytest.raises(ExtractionTimeoutError):
        _groq(recorder).extract(MOCK_DOCUMENT, "governing_law")
    assert len(recorder.requests) == 1


def test_groq_transport_error_raises_provider_error() -> None:
    recorder = _Recorder(httpx.ConnectError("connection refused"))
    with pytest.raises(ExtractionProviderError, match="ConnectError"):
        _groq(recorder).extract(MOCK_DOCUMENT, "governing_law")


def test_groq_from_env_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(GROQ_API_KEY_ENV, raising=False)
    with pytest.raises(ExtractionConfigError, match=GROQ_API_KEY_ENV):
        GroqExtractor.from_env()


@pytest.mark.parametrize(("env_model", "expected"), [(None, DEFAULT_GROQ_MODEL), ("  ", DEFAULT_GROQ_MODEL), ("custom-model", "custom-model")])
def test_groq_from_env_model_default(monkeypatch: pytest.MonkeyPatch, env_model: str | None, expected: str) -> None:
    monkeypatch.setenv(GROQ_API_KEY_ENV, "test-key-not-real")
    if env_model is None:
        monkeypatch.delenv(GROQ_MODEL_ENV, raising=False)
    else:
        monkeypatch.setenv(GROQ_MODEL_ENV, env_model)
    assert GroqExtractor.from_env()._model == expected

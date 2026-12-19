"""Unit tests for the local Ollama HTTPX embedding client."""

from __future__ import annotations

import json

import httpx
import pytest

from embeddings.ollama_embedder import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_URL,
    EmbeddingConfig,
    OllamaConnectionError,
    OllamaEmbedder,
    OllamaHTTPError,
    OllamaResponseError,
    OllamaTimeoutError,
)


def make_mock_client(handler) -> httpx.Client:
    """Create an HTTPX client backed by an in-memory MockTransport."""
    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport, timeout=5.0)


def test_default_configuration():
    embedder = OllamaEmbedder()

    assert embedder.model == DEFAULT_EMBEDDING_MODEL == "nomic-embed-text"
    assert embedder.base_url == DEFAULT_OLLAMA_URL == "http://localhost:11434"
    assert embedder.endpoint == "http://localhost:11434/api/embeddings"


def test_trailing_slash_is_normalized_in_base_url():
    embedder = OllamaEmbedder(base_url="http://localhost:11434/")

    assert embedder.base_url == "http://localhost:11434"
    assert embedder.endpoint == "http://localhost:11434/api/embeddings"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_url": ""},
        {"base_url": "localhost:11434"},
        {"base_url": "ftp://localhost:11434"},
        {"model": "   "},
        {"timeout": 0},
        {"timeout": -5.0},
        {"timeout": True},
        {"timeout": float("nan")},
    ],
)
def test_invalid_embedding_config_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        EmbeddingConfig(**kwargs)


def test_embed_text_posts_expected_payload_and_returns_float_vector():
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(200, json={"embedding": [1, 0.5, -0.25]})

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)
        vector = embedder.embed_text("Enterprise leave policy")

    assert vector == [1.0, 0.5, -0.25]
    assert all(isinstance(v, float) for v in vector)
    assert captured_requests == [
        {
            "method": "POST",
            "url": "http://localhost:11434/api/embeddings",
            "body": {
                "model": "nomic-embed-text",
                "prompt": "Enterprise leave policy",
            },
        }
    ]


def test_embed_text_uses_managed_httpx_client_when_none_injected(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3]})

    created_timeouts: list[httpx.Timeout] = []

    class PatchedClient(httpx.Client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)
            created_timeouts.append(self.timeout)

    monkeypatch.setattr(httpx, "Client", PatchedClient)

    embedder = OllamaEmbedder(model="mxbai-embed-large", timeout=12.5)
    vector = embedder.embed_text("Test managed client")

    assert vector == [0.1, 0.2, 0.3]
    assert len(created_timeouts) == 1
    assert created_timeouts[0].read == 12.5


@pytest.mark.parametrize("bad_input", ["", "   ", "\n\t", None, 123])
def test_embed_text_rejects_empty_or_non_string_input(bad_input):
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"embedding": [0.1, 0.2]})

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)
        with pytest.raises(ValueError):
            embedder.embed_text(bad_input)  # type: ignore[arg-type]

    assert called is False


def test_embed_batch_embeds_all_texts_in_order():
    prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        prompts.append(payload["prompt"])
        index = float(len(prompts))
        return httpx.Response(200, json={"embedding": [index, index + 0.5]})

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)
        vectors = embedder.embed_batch(["first chunk", "second chunk", "third chunk"])

    assert prompts == ["first chunk", "second chunk", "third chunk"]
    assert vectors == [
        [1.0, 1.5],
        [2.0, 2.5],
        [3.0, 3.5],
    ]


def test_embed_batch_empty_sequence_returns_empty_list():
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"embedding": [0.1]})

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)
        assert embedder.embed_batch([]) == []

    assert called is False


def test_embed_batch_rejects_string_input_and_empty_items_before_requests():
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"embedding": [0.1, 0.2]})

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)

        with pytest.raises(ValueError, match="sequence of strings"):
            embedder.embed_batch("not a list")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="index 1"):
            embedder.embed_batch(["valid text", "   "])

    assert called is False


def test_embed_batch_rejects_inconsistent_vector_dimensions():
    responses = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5],
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embedding": responses.pop(0)})

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)
        with pytest.raises(OllamaResponseError, match="Inconsistent embedding dimensions"):
            embedder.embed_batch(["chunk one", "chunk two"])


@pytest.mark.parametrize(
    "response_kwargs",
    [
        {"content": b"not-json", "headers": {"content-type": "text/plain"}},
        {"json": ["not", "an", "object"]},
        {"json": {}},
        {"json": {"embedding": None}},
        {"json": {"embedding": []}},
        {"json": {"embedding": [0.1, "bad", 0.3]}},
        {"json": {"embedding": [True, 0.2]}},
    ],
)
def test_invalid_response_payloads_raise_response_error(response_kwargs):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, **response_kwargs)

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)
        with pytest.raises(OllamaResponseError):
            embedder.embed_text("valid text")


def test_non_finite_embedding_values_raise_response_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b'{"embedding": [0.1, NaN, 0.3]}',
            headers={"content-type": "application/json"},
        )

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)
        with pytest.raises(OllamaResponseError, match="non-finite"):
            embedder.embed_text("valid text")


def test_http_error_raises_ollama_http_error_with_status_and_detail():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": "model 'nomic-embed-text' not found"},
        )

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)
        with pytest.raises(OllamaHTTPError) as exc_info:
            embedder.embed_text("valid text")

    assert exc_info.value.status_code == 404
    assert "404" in str(exc_info.value)
    assert "not found" in str(exc_info.value)


def test_connection_error_raises_ollama_connection_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)
        with pytest.raises(OllamaConnectionError, match="Failed to connect"):
            embedder.embed_text("valid text")


def test_timeout_error_raises_ollama_timeout_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Read timed out", request=request)

    with make_mock_client(handler) as client:
        embedder = OllamaEmbedder(client=client)
        with pytest.raises(OllamaTimeoutError, match="timed out"):
            embedder.embed_text("valid text")

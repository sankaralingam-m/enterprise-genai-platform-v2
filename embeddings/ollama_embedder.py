"""Reusable HTTPX client for generating embeddings via local Ollama."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx


DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_TIMEOUT = 60.0


class OllamaEmbedderError(Exception):
    """Base exception for Ollama embedding failures."""


class OllamaConnectionError(OllamaEmbedderError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaEmbedderError):
    """Raised when an embedding request to Ollama times out."""


class OllamaHTTPError(OllamaEmbedderError):
    """Raised when Ollama returns a non-success HTTP status code."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class OllamaResponseError(OllamaEmbedderError):
    """Raised when Ollama returns an invalid or inconsistent embedding payload."""


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for the local Ollama embedding client."""

    base_url: str = DEFAULT_OLLAMA_URL
    model: str = DEFAULT_EMBEDDING_MODEL
    timeout: float = DEFAULT_TIMEOUT

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValueError("base_url must be a non-empty string.")

        normalized_url = self.base_url.strip().rstrip("/")
        if not normalized_url.startswith(("http://", "https://")):
            raise ValueError(
                "base_url must start with 'http://' or 'https://'."
            )
        object.__setattr__(self, "base_url", normalized_url)

        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string.")
        object.__setattr__(self, "model", self.model.strip())

        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number.")
        object.__setattr__(self, "timeout", float(self.timeout))


def _validate_input_text(text: Any, index: int | None = None) -> str:
    """Ensure an embedding input is a non-empty string."""
    prefix = f"Input text at index {index}" if index is not None else "Input text"

    if not isinstance(text, str):
        raise ValueError(f"{prefix} must be a string.")

    if not text.strip():
        raise ValueError(f"{prefix} must not be empty.")

    return text


def _extract_http_error_detail(response: httpx.Response) -> str:
    """Extract a readable error message from an Ollama HTTP error response."""
    try:
        payload = response.json()
    except (ValueError, TypeError):
        payload = None

    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        detail = payload["error"].strip()
        if detail:
            return detail

    text = response.text.strip()
    return text or response.reason_phrase or "Unknown HTTP error"


def _validate_embedding_vector(payload: Any) -> list[float]:
    """Validate Ollama's JSON payload and return a non-empty float vector."""
    if not isinstance(payload, dict):
        raise OllamaResponseError(
            "Invalid Ollama embedding response: expected a JSON object."
        )

    if "embedding" not in payload:
        raise OllamaResponseError(
            "Invalid Ollama embedding response: missing 'embedding' field."
        )

    raw_vector = payload["embedding"]
    if not isinstance(raw_vector, list) or not raw_vector:
        raise OllamaResponseError(
            "Invalid Ollama embedding response: "
            "'embedding' must be a non-empty list."
        )

    vector: list[float] = []
    for index, value in enumerate(raw_vector):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise OllamaResponseError(
                "Invalid Ollama embedding response: "
                f"non-numeric or non-finite value at index {index}."
            )
        vector.append(float(value))

    return vector


class OllamaEmbedder:
    """Synchronous HTTPX client for Ollama's POST /api/embeddings endpoint."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = DEFAULT_TIMEOUT,
        *,
        config: EmbeddingConfig | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._config = config or EmbeddingConfig(
            base_url=base_url,
            model=model,
            timeout=timeout,
        )
        self._client = client

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    @property
    def base_url(self) -> str:
        return self._config.base_url

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def timeout(self) -> float:
        return self._config.timeout

    @property
    def endpoint(self) -> str:
        return f"{self._config.base_url}/api/embeddings"

    def _request_embedding(
        self,
        client: httpx.Client,
        text: str,
    ) -> list[float]:
        """Send a single POST /api/embeddings request and validate the vector."""
        try:
            response = client.post(
                self.endpoint,
                json={
                    "model": self.model,
                    "prompt": text,
                },
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama embedding request timed out after {self.timeout}s "
                f"for model '{self.model}'."
            ) from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            detail = _extract_http_error_detail(exc.response)
            raise OllamaHTTPError(
                f"Ollama embeddings request failed with HTTP {status_code}: "
                f"{detail}",
                status_code=status_code,
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama at {self.endpoint}: {exc}"
            ) from exc

        try:
            payload = response.json()
        except (ValueError, TypeError) as exc:
            raise OllamaResponseError(
                "Invalid JSON received from Ollama embeddings endpoint."
            ) from exc

        return _validate_embedding_vector(payload)

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single non-empty text string."""
        validated_text = _validate_input_text(text)

        if self._client is not None:
            return self._request_embedding(self._client, validated_text)

        with httpx.Client(timeout=self.timeout) as client:
            return self._request_embedding(client, validated_text)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of non-empty text strings."""
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise ValueError(
                "texts must be a sequence of strings, not a single string or bytes."
            )

        texts_list = list(texts)
        if not texts_list:
            return []

        validated_texts = [
            _validate_input_text(text, index=index)
            for index, text in enumerate(texts_list)
        ]

        embeddings: list[list[float]] = []

        def _collect(client: httpx.Client) -> None:
            expected_dim: int | None = None
            for index, item in enumerate(validated_texts):
                vector = self._request_embedding(client, item)
                if expected_dim is None:
                    expected_dim = len(vector)
                elif len(vector) != expected_dim:
                    raise OllamaResponseError(
                        "Inconsistent embedding dimensions in batch at index "
                        f"{index}: expected {expected_dim}, got {len(vector)}."
                    )
                embeddings.append(vector)

        if self._client is not None:
            _collect(self._client)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                _collect(client)

        return embeddings

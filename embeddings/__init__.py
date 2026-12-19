"""Local embedding client package for the enterprise GenAI platform."""

from embeddings.ollama_embedder import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_TIMEOUT,
    EmbeddingConfig,
    OllamaConnectionError,
    OllamaEmbedder,
    OllamaEmbedderError,
    OllamaHTTPError,
    OllamaResponseError,
    OllamaTimeoutError,
)

__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_TIMEOUT",
    "EmbeddingConfig",
    "OllamaConnectionError",
    "OllamaEmbedder",
    "OllamaEmbedderError",
    "OllamaHTTPError",
    "OllamaResponseError",
    "OllamaTimeoutError",
]

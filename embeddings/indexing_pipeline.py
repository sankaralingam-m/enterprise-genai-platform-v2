"""Reusable incremental embedding and Qdrant vector indexing pipeline."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from embeddings.ollama_embedder import OllamaEmbedder, OllamaEmbedderError
from storage.qdrant_store import (
    DEFAULT_VECTOR_SIZE,
    REQUIRED_PAYLOAD_FIELDS,
    QdrantStoreError,
    QdrantVectorStore,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "processed_chunks.json"
)
DEFAULT_BATCH_SIZE = 16

_STRING_FIELDS = (
    "chunk_id",
    "document_id",
    "department",
    "title",
    "version",
    "status",
    "classification",
    "effective_date",
    "source_path",
    "content",
)
_INT_FIELDS = ("chunk_index", "word_count")


class IndexingPipelineError(Exception):
    """Raised when the vector indexing pipeline encounters a fatal error."""


@dataclass(frozen=True)
class IndexingConfig:
    """Configuration for the incremental vector indexing pipeline."""

    batch_size: int = DEFAULT_BATCH_SIZE
    raise_on_error: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")


@dataclass(frozen=True)
class IndexingReport:
    """Structured summary of an incremental vector indexing run."""

    total_input_chunks: int
    indexed_chunks: int
    skipped_unchanged_chunks: int
    updated_chunks: int
    failed_chunks: int
    embedding_model: str
    vector_dimensions: int
    successful_run: bool
    errors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_processed_chunks(
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
) -> list[dict[str, Any]]:
    """Load and validate chunks from a processed_chunks.json file."""
    path = Path(chunks_path)
    if not path.is_file():
        raise IndexingPipelineError(
            "Processed chunks input file was not found."
        )

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IndexingPipelineError(
            "Failed to read or parse processed chunks JSON."
        ) from exc

    if not isinstance(data, dict) or not isinstance(data.get("chunks"), list):
        raise IndexingPipelineError(
            "Processed chunks JSON must be an object containing a 'chunks' list."
        )

    return data["chunks"]


def _normalize_chunk_payload(chunk: Any) -> dict[str, Any]:
    """Validate and normalize a chunk dict or DocumentChunk to payload format."""
    if isinstance(chunk, Mapping):
        raw: Mapping[str, Any] = chunk
    else:
        to_dict = getattr(chunk, "to_dict", None)
        if not callable(to_dict):
            raise ValueError(
                "Chunk must be a mapping or expose a to_dict() method."
            )
        mapped = to_dict()
        if not isinstance(mapped, Mapping):
            raise ValueError("Chunk to_dict() must return a mapping.")
        raw = mapped

    missing = [name for name in REQUIRED_PAYLOAD_FIELDS if name not in raw]
    if missing:
        raise ValueError(
            f"Chunk is missing required metadata fields: {', '.join(missing)}."
        )

    payload: dict[str, Any] = {}
    for field_name in _STRING_FIELDS:
        value = raw[field_name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")
        payload[field_name] = value.strip()

    for field_name in _INT_FIELDS:
        value = raw[field_name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"{field_name} must be a non-negative integer."
            )
        payload[field_name] = value

    return payload


def _validate_embedding_vector(
    vector: Any,
    expected_dimensions: int,
) -> list[float]:
    """Validate embedding vector type, dimensionality, and numeric values."""
    if isinstance(vector, (str, bytes, Mapping)) or not isinstance(
        vector, Sequence
    ):
        raise ValueError("Embedding vector must be a sequence of numbers.")

    if len(vector) != expected_dimensions:
        raise ValueError(
            f"Embedding vector dimension mismatch: expected "
            f"{expected_dimensions}, got {len(vector)}."
        )

    normalized: list[float] = []
    for index, value in enumerate(vector):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"Embedding vector contains non-numeric or non-finite value "
                f"at index {index}."
            )
        normalized.append(float(value))

    return normalized


class IndexingPipeline:
    """Incremental embedding and Qdrant vector indexing pipeline."""

    def __init__(
        self,
        embedder: Any | None = None,
        vector_store: Any | None = None,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        raise_on_error: bool = False,
        config: IndexingConfig | None = None,
    ) -> None:
        self._config = config or IndexingConfig(
            batch_size=batch_size,
            raise_on_error=raise_on_error,
        )
        self._embedder = embedder if embedder is not None else OllamaEmbedder()
        self._owns_vector_store = vector_store is None
        self._vector_store = (
            vector_store if vector_store is not None else QdrantVectorStore()
        )

    @property
    def config(self) -> IndexingConfig:
        return self._config

    @property
    def embedding_model(self) -> str:
        return str(getattr(self._embedder, "model", "unknown"))

    @property
    def vector_size(self) -> int:
        return int(getattr(self._vector_store, "vector_size", DEFAULT_VECTOR_SIZE))

    def _record_error(
        self,
        errors: list[dict[str, Any]],
        chunk_id: str | None,
        stage: str,
        message: str,
    ) -> None:
        errors.append(
            {
                "chunk_id": chunk_id,
                "stage": stage,
                "error": message,
            }
        )

    def index_chunks(
        self,
        chunks: Sequence[Mapping[str, Any] | Any],
    ) -> IndexingReport:
        """Incrementally embed and index chunks into the Qdrant vector store."""
        if isinstance(chunks, (str, bytes, Mapping)) or not isinstance(
            chunks, Sequence
        ):
            raise IndexingPipelineError(
                "chunks must be a sequence of chunk records."
            )

        total_input_chunks = len(chunks)
        indexed_chunks = 0
        skipped_unchanged_chunks = 0
        updated_chunks = 0
        failed_chunks = 0
        errors: list[dict[str, Any]] = []
        observed_dimensions: int | None = None

        if total_input_chunks == 0:
            return IndexingReport(
                total_input_chunks=0,
                indexed_chunks=0,
                skipped_unchanged_chunks=0,
                updated_chunks=0,
                failed_chunks=0,
                embedding_model=self.embedding_model,
                vector_dimensions=self.vector_size,
                successful_run=True,
                errors=[],
            )

        pending: list[tuple[dict[str, Any], str]] = []
        seen_in_run: dict[str, dict[str, Any]] = {}

        for index, raw_chunk in enumerate(chunks):
            chunk_id_hint = (
                raw_chunk.get("chunk_id")
                if isinstance(raw_chunk, Mapping)
                else getattr(raw_chunk, "chunk_id", None)
            )
            hint_str = chunk_id_hint if isinstance(chunk_id_hint, str) else None

            try:
                payload = _normalize_chunk_payload(raw_chunk)
            except ValueError as exc:
                if self._config.raise_on_error:
                    raise IndexingPipelineError(str(exc)) from exc
                failed_chunks += 1
                self._record_error(
                    errors,
                    hint_str,
                    "validation",
                    f"Chunk at index {index} failed validation: {exc}",
                )
                continue

            chunk_id = payload["chunk_id"]
            if chunk_id in seen_in_run:
                if seen_in_run[chunk_id] == payload:
                    skipped_unchanged_chunks += 1
                    continue
                if self._config.raise_on_error:
                    raise IndexingPipelineError(
                        f"Conflicting duplicate chunk_id '{chunk_id}' in input."
                    )
                failed_chunks += 1
                self._record_error(
                    errors,
                    chunk_id,
                    "validation",
                    f"Conflicting duplicate chunk_id '{chunk_id}' in input.",
                )
                continue

            seen_in_run[chunk_id] = payload

            try:
                existing = self._vector_store.get_chunk(chunk_id)
            except (QdrantStoreError, Exception) as exc:
                if self._config.raise_on_error:
                    raise IndexingPipelineError(
                        f"Failed to check existing state for chunk '{chunk_id}'."
                    ) from exc
                failed_chunks += 1
                self._record_error(
                    errors,
                    chunk_id,
                    "lookup",
                    str(exc),
                )
                continue

            if existing is None:
                pending.append((payload, "insert"))
            elif existing == payload:
                skipped_unchanged_chunks += 1
            else:
                pending.append((payload, "update"))

        batch_size = self._config.batch_size
        expected_dim = self.vector_size

        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            texts = [payload["content"] for payload, _ in batch]

            try:
                raw_vectors = self._embedder.embed_batch(texts)
            except (OllamaEmbedderError, Exception) as exc:
                if self._config.raise_on_error:
                    raise IndexingPipelineError(
                        f"Embedding batch failed: {exc}"
                    ) from exc
                failed_chunks += len(batch)
                for payload, _ in batch:
                    self._record_error(
                        errors,
                        payload["chunk_id"],
                        "embedding",
                        str(exc),
                    )
                continue

            if not isinstance(raw_vectors, Sequence) or isinstance(
                raw_vectors, (str, bytes, Mapping)
            ) or len(raw_vectors) != len(batch):
                msg = (
                    "Embedder returned an unexpected number of vectors for batch."
                )
                if self._config.raise_on_error:
                    raise IndexingPipelineError(msg)
                failed_chunks += len(batch)
                for payload, _ in batch:
                    self._record_error(
                        errors,
                        payload["chunk_id"],
                        "embedding_validation",
                        msg,
                    )
                continue

            valid_payloads: list[dict[str, Any]] = []
            valid_vectors: list[list[float]] = []
            valid_actions: list[str] = []

            for (payload, action), raw_vector in zip(batch, raw_vectors):
                try:
                    vector = _validate_embedding_vector(
                        raw_vector,
                        expected_dimensions=expected_dim,
                    )
                except ValueError as exc:
                    if self._config.raise_on_error:
                        raise IndexingPipelineError(str(exc)) from exc
                    failed_chunks += 1
                    self._record_error(
                        errors,
                        payload["chunk_id"],
                        "embedding_validation",
                        str(exc),
                    )
                    continue

                observed_dimensions = len(vector)
                valid_payloads.append(payload)
                valid_vectors.append(vector)
                valid_actions.append(action)

            if not valid_payloads:
                continue

            try:
                self._vector_store.upsert_chunks(valid_payloads, valid_vectors)
            except (QdrantStoreError, Exception) as exc:
                if self._config.raise_on_error:
                    raise IndexingPipelineError(
                        f"Qdrant storage upsert failed: {exc}"
                    ) from exc
                failed_chunks += len(valid_payloads)
                for payload in valid_payloads:
                    self._record_error(
                        errors,
                        payload["chunk_id"],
                        "storage",
                        str(exc),
                    )
                continue

            for action in valid_actions:
                if action == "insert":
                    indexed_chunks += 1
                else:
                    updated_chunks += 1

        return IndexingReport(
            total_input_chunks=total_input_chunks,
            indexed_chunks=indexed_chunks,
            skipped_unchanged_chunks=skipped_unchanged_chunks,
            updated_chunks=updated_chunks,
            failed_chunks=failed_chunks,
            embedding_model=self.embedding_model,
            vector_dimensions=(
                observed_dimensions
                if observed_dimensions is not None
                else expected_dim
            ),
            successful_run=failed_chunks == 0,
            errors=errors,
        )

    def index_file(
        self,
        chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
    ) -> IndexingReport:
        """Load chunks from processed_chunks.json and run incremental indexing."""
        chunks = load_processed_chunks(chunks_path)
        return self.index_chunks(chunks)

    def close(self) -> None:
        """Close the vector store if it was created by this pipeline."""
        if self._owns_vector_store and hasattr(self._vector_store, "close"):
            self._vector_store.close()

    def __enter__(self) -> IndexingPipeline:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def run_indexing(
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
    *,
    embedder: Any | None = None,
    vector_store: Any | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    raise_on_error: bool = False,
) -> IndexingReport:
    """Convenience function to run incremental indexing from processed_chunks.json."""
    with IndexingPipeline(
        embedder=embedder,
        vector_store=vector_store,
        batch_size=batch_size,
        raise_on_error=raise_on_error,
    ) as pipeline:
        return pipeline.index_file(chunks_path)

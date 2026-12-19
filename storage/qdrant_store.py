"""Reusable local persistent Qdrant vector store for enterprise RAG."""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORAGE_PATH = PROJECT_ROOT / "data" / "indexes" / "qdrant"
DEFAULT_COLLECTION_NAME = "enterprise_knowledge"
DEFAULT_VECTOR_SIZE = 768
DEFAULT_DISTANCE_METRIC = models.Distance.COSINE

_CHUNK_ID_NAMESPACE = uuid.UUID("7f3f9f60-9b4a-4b4e-8f52-9d7b8c1d4e20")

_STRING_PAYLOAD_FIELDS = (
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
_INT_PAYLOAD_FIELDS = (
    "chunk_index",
    "word_count",
)
REQUIRED_PAYLOAD_FIELDS = (
    "chunk_id",
    "document_id",
    "department",
    "title",
    "version",
    "status",
    "classification",
    "effective_date",
    "source_path",
    "chunk_index",
    "content",
    "word_count",
)


class QdrantStoreError(Exception):
    """Base exception for Qdrant vector store errors."""


class QdrantValidationError(QdrantStoreError, ValueError):
    """Raised when vectors, chunk payloads, or query parameters are invalid."""


class QdrantOperationError(QdrantStoreError):
    """Raised when an operation against the local Qdrant store fails."""


@dataclass(frozen=True)
class QdrantStoreConfig:
    """Configuration for the local persistent Qdrant vector store."""

    storage_path: Path = DEFAULT_STORAGE_PATH
    collection_name: str = DEFAULT_COLLECTION_NAME
    vector_size: int = DEFAULT_VECTOR_SIZE
    distance: models.Distance = DEFAULT_DISTANCE_METRIC

    def __post_init__(self) -> None:
        if isinstance(self.storage_path, str):
            if not self.storage_path.strip():
                raise QdrantValidationError(
                    "storage_path must be a non-empty path."
                )
            resolved_path = Path(self.storage_path)
        elif isinstance(self.storage_path, Path):
            if not str(self.storage_path).strip():
                raise QdrantValidationError(
                    "storage_path must be a non-empty path."
                )
            resolved_path = self.storage_path
        else:
            raise QdrantValidationError(
                "storage_path must be a string or Path."
            )
        object.__setattr__(self, "storage_path", resolved_path)

        normalized_collection = _validate_non_empty_str(
            self.collection_name,
            "collection_name",
        )
        object.__setattr__(self, "collection_name", normalized_collection)

        if (
            isinstance(self.vector_size, bool)
            or not isinstance(self.vector_size, int)
            or self.vector_size <= 0
        ):
            raise QdrantValidationError(
                "vector_size must be a positive integer."
            )

        if not isinstance(self.distance, models.Distance):
            raise QdrantValidationError(
                "distance must be a valid Qdrant Distance enum value."
            )


@dataclass(frozen=True)
class SearchResult:
    """A single semantic search match from Qdrant."""

    chunk_id: str
    content: str
    metadata: dict[str, Any]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    """Validate that a value is a non-empty string and strip surrounding whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise QdrantValidationError(
            f"{field_name} must be a non-empty string."
        )
    return value.strip()


def _validate_non_negative_int(value: Any, field_name: str) -> int:
    """Validate that a value is a non-negative integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise QdrantValidationError(
            f"{field_name} must be a non-negative integer."
        )
    return value


def _validate_vector(
    vector: Any,
    expected_size: int,
    label: str = "vector",
) -> list[float]:
    """Validate vector type, dimensionality, and finite numeric values."""
    if isinstance(vector, (str, bytes, Mapping)) or not isinstance(
        vector, Sequence
    ):
        raise QdrantValidationError(
            f"{label} must be a sequence of numeric values."
        )

    if len(vector) != expected_size:
        raise QdrantValidationError(
            f"{label} must have exactly {expected_size} dimensions, "
            f"got {len(vector)}."
        )

    normalized: list[float] = []
    for index, value in enumerate(vector):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise QdrantValidationError(
                f"{label} contains a non-numeric or non-finite value "
                f"at index {index}."
            )
        normalized.append(float(value))

    return normalized


def _extract_chunk_mapping(chunk: Any) -> Mapping[str, Any]:
    """Accept either a Mapping or a dataclass-like object with to_dict()."""
    if isinstance(chunk, Mapping):
        return chunk

    to_dict = getattr(chunk, "to_dict", None)
    if callable(to_dict):
        mapped = to_dict()
        if isinstance(mapped, Mapping):
            return mapped

    raise QdrantValidationError(
        "Each chunk must be a mapping or provide a to_dict() mapping."
    )


def _build_payload(chunk: Any) -> dict[str, Any]:
    """Validate required chunk metadata fields and return the Qdrant payload."""
    data = _extract_chunk_mapping(chunk)

    missing = [
        field for field in REQUIRED_PAYLOAD_FIELDS if field not in data
    ]
    if missing:
        raise QdrantValidationError(
            f"Chunk is missing required metadata fields: {', '.join(missing)}."
        )

    payload: dict[str, Any] = {}
    for field in _STRING_PAYLOAD_FIELDS:
        payload[field] = _validate_non_empty_str(data[field], field)

    for field in _INT_PAYLOAD_FIELDS:
        payload[field] = _validate_non_negative_int(data[field], field)

    return payload


def _chunk_id_to_point_id(chunk_id: str) -> str:
    """Deterministically map any chunk_id string to a valid Qdrant UUID."""
    return str(uuid.uuid5(_CHUNK_ID_NAMESPACE, chunk_id))


def _build_search_filter(
    department: str | None,
    status: str | None,
    classification: str | None,
) -> models.Filter | None:
    """Construct a Qdrant payload filter for optional metadata fields."""
    conditions: list[models.FieldCondition] = []

    for field_name, raw_value in (
        ("department", department),
        ("status", status),
        ("classification", classification),
    ):
        if raw_value is None:
            continue
        cleaned_value = _validate_non_empty_str(raw_value, field_name)
        conditions.append(
            models.FieldCondition(
                key=field_name,
                match=models.MatchValue(value=cleaned_value),
            )
        )

    if not conditions:
        return None

    return models.Filter(must=conditions)


def _format_search_result(point: models.ScoredPoint) -> SearchResult:
    """Convert a Qdrant ScoredPoint into a validated SearchResult."""
    payload = point.payload if isinstance(point.payload, Mapping) else None
    if payload is None:
        raise QdrantOperationError(
            "Qdrant search returned a point without payload metadata."
        )

    content = payload.get("content")
    chunk_id = payload.get("chunk_id")
    if not isinstance(content, str) or not isinstance(chunk_id, str):
        raise QdrantOperationError(
            "Qdrant search returned a point with incomplete payload metadata."
        )

    metadata = {
        key: value
        for key, value in payload.items()
        if key != "content"
    }

    return SearchResult(
        chunk_id=chunk_id,
        content=content,
        metadata=metadata,
        score=float(point.score),
    )


class QdrantVectorStore:
    """Local persistent Qdrant vector store for enterprise document chunks."""

    def __init__(
        self,
        storage_path: str | Path = DEFAULT_STORAGE_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        vector_size: int = DEFAULT_VECTOR_SIZE,
        *,
        config: QdrantStoreConfig | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self._config = config or QdrantStoreConfig(
            storage_path=storage_path,
            collection_name=collection_name,
            vector_size=vector_size,
        )
        self._closed = False

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            try:
                self._config.storage_path.mkdir(parents=True, exist_ok=True)
                self._client = QdrantClient(
                    path=str(self._config.storage_path)
                )
            except Exception as exc:
                raise QdrantOperationError(
                    "Failed to initialize local Qdrant storage."
                ) from exc
            self._owns_client = True

        self._ensure_collection()

    @property
    def config(self) -> QdrantStoreConfig:
        return self._config

    @property
    def storage_path(self) -> Path:
        return self._config.storage_path

    @property
    def collection_name(self) -> str:
        return self._config.collection_name

    @property
    def vector_size(self) -> int:
        return self._config.vector_size

    @property
    def distance(self) -> models.Distance:
        return self._config.distance

    def _ensure_open(self) -> None:
        if self._closed:
            raise QdrantOperationError(
                "Qdrant vector store client is closed."
            )

    def _ensure_collection(self) -> None:
        """Create the collection if missing, or verify its configuration."""
        try:
            exists = self._client.collection_exists(self.collection_name)
            if not exists:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=self.distance,
                    ),
                )
                return

            info = self._client.get_collection(self.collection_name)
        except Exception as exc:
            raise QdrantOperationError(
                f"Failed to verify or create Qdrant collection "
                f"'{self.collection_name}'."
            ) from exc

        vectors_config = info.config.params.vectors
        if isinstance(vectors_config, models.VectorParams):
            if (
                vectors_config.size != self.vector_size
                or vectors_config.distance != self.distance
            ):
                raise QdrantOperationError(
                    f"Existing Qdrant collection '{self.collection_name}' has "
                    f"incompatible vector configuration "
                    f"(size={vectors_config.size}, "
                    f"distance={vectors_config.distance})."
                )

    def upsert_chunk(
        self,
        chunk: Mapping[str, Any] | Any,
        vector: Sequence[float],
    ) -> str:
        """Insert or update a single chunk and its embedding vector."""
        payload = _build_payload(chunk)
        self.upsert_chunks([payload], [vector])
        return payload["chunk_id"]

    def upsert_chunks(
        self,
        chunks: Sequence[Mapping[str, Any] | Any],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        """Insert or update multiple chunks and vectors using stable chunk IDs."""
        self._ensure_open()

        if isinstance(chunks, (str, bytes, Mapping)) or not isinstance(
            chunks, Sequence
        ):
            raise QdrantValidationError("chunks must be a sequence.")

        if isinstance(vectors, (str, bytes, Mapping)) or not isinstance(
            vectors, Sequence
        ):
            raise QdrantValidationError("vectors must be a sequence.")

        if len(chunks) != len(vectors):
            raise QdrantValidationError(
                f"chunks and vectors must have the same length "
                f"({len(chunks)} != {len(vectors)})."
            )

        if not chunks:
            return 0

        points: list[models.PointStruct] = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            payload = _build_payload(chunk)
            validated_vector = _validate_vector(
                vector,
                self.vector_size,
                label=f"vector at index {index}",
            )
            points.append(
                models.PointStruct(
                    id=_chunk_id_to_point_id(payload["chunk_id"]),
                    vector=validated_vector,
                    payload=payload,
                )
            )

        try:
            self._client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
        except Exception as exc:
            raise QdrantOperationError(
                f"Failed to upsert chunks into Qdrant collection "
                f"'{self.collection_name}'."
            ) from exc

        return len(points)

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        """Retrieve a stored chunk payload by its stable chunk_id."""
        self._ensure_open()
        validated_chunk_id = _validate_non_empty_str(chunk_id, "chunk_id")
        point_id = _chunk_id_to_point_id(validated_chunk_id)

        try:
            records = self._client.retrieve(
                collection_name=self.collection_name,
                ids=[point_id],
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise QdrantOperationError(
                f"Failed to retrieve chunk from Qdrant collection "
                f"'{self.collection_name}'."
            ) from exc

        if not records or records[0].payload is None:
            return None

        return dict(records[0].payload)

    def delete_by_document_id(self, document_id: str) -> int:
        """Delete all stored chunks belonging to the given document_id."""
        self._ensure_open()
        validated_doc_id = _validate_non_empty_str(document_id, "document_id")

        doc_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=validated_doc_id),
                )
            ]
        )

        try:
            matching = self._client.count(
                collection_name=self.collection_name,
                count_filter=doc_filter,
                exact=True,
            ).count
            if matching == 0:
                return 0

            self._client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=doc_filter),
                wait=True,
            )
        except Exception as exc:
            raise QdrantOperationError(
                f"Failed to delete chunks for document '{validated_doc_id}' "
                f"from Qdrant collection '{self.collection_name}'."
            ) from exc

        return int(matching)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        *,
        department: str | None = None,
        status: str | None = None,
        classification: str | None = None,
    ) -> list[SearchResult]:
        """Run cosine similarity search with optional metadata filters."""
        self._ensure_open()

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise QdrantValidationError("top_k must be a positive integer.")

        validated_query = _validate_vector(
            query_vector,
            self.vector_size,
            label="query_vector",
        )
        query_filter = _build_search_filter(
            department=department,
            status=status,
            classification=classification,
        )

        try:
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=validated_query,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        except Exception as exc:
            raise QdrantOperationError(
                f"Failed to search Qdrant collection '{self.collection_name}'."
            ) from exc

        return [_format_search_result(point) for point in response.points]

    def count(self) -> int:
        """Return the total number of stored chunks in the collection."""
        self._ensure_open()
        try:
            result = self._client.count(
                collection_name=self.collection_name,
                exact=True,
            )
        except Exception as exc:
            raise QdrantOperationError(
                f"Failed to count points in Qdrant collection "
                f"'{self.collection_name}'."
            ) from exc

        return int(result.count)

    def close(self) -> None:
        """Close the owned QdrantClient and release local storage locks."""
        if not self._closed and self._owns_client:
            try:
                self._client.close()
            except Exception as exc:
                raise QdrantOperationError(
                    "Failed to close local Qdrant storage."
                ) from exc
        self._closed = True

    def __enter__(self) -> QdrantVectorStore:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

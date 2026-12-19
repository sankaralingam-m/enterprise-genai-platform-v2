"""Reusable hybrid retriever combining BM25 and Qdrant via Reciprocal Rank Fusion."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any


logger = logging.getLogger(__name__)

DEFAULT_RANK_CONSTANT = 60
DEFAULT_TOP_K = 5
_UNRANKED_SORT_SENTINEL = 10**12


class HybridRetrieverError(Exception):
    """Base exception for hybrid retrieval errors."""


class HybridValidationError(HybridRetrieverError, ValueError):
    """Raised when hybrid retriever configuration or query arguments are invalid."""


class HybridComponentError(HybridRetrieverError):
    """Structured failure from one of the required hybrid retrieval channels."""

    def __init__(self, component: str) -> None:
        if component not in {"bm25", "vector"}:
            raise ValueError("component must be 'bm25' or 'vector'")
        self.component = component
        self.code = "hybrid_component_failed"
        super().__init__(f"Hybrid retrieval failed for the {component} component.")

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "component": self.component,
            "message": str(self),
        }


def _validate_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise HybridValidationError(
            f"{field_name} must be a positive integer."
        )
    return value


def _validate_filter_value(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise HybridValidationError(
            f"{field_name} filter must be a non-empty string."
        )
    return value.strip()


def _validate_dependency(dep: Any, method_name: str, label: str) -> Any:
    if dep is None or not callable(getattr(dep, method_name, None)):
        raise HybridValidationError(
            f"{label} must provide a callable '{method_name}' method."
        )
    return dep


@dataclass(frozen=True)
class HybridRetrieverConfig:
    """Configuration for Reciprocal Rank Fusion hybrid retrieval."""

    rank_constant: int = DEFAULT_RANK_CONSTANT
    top_k: int = DEFAULT_TOP_K
    candidate_k: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "rank_constant",
            _validate_positive_int(self.rank_constant, "rank_constant"),
        )
        object.__setattr__(
            self,
            "top_k",
            _validate_positive_int(self.top_k, "top_k"),
        )
        if self.candidate_k is not None:
            object.__setattr__(
                self,
                "candidate_k",
                _validate_positive_int(self.candidate_k, "candidate_k"),
            )


@dataclass(frozen=True)
class HybridSearchResult:
    """A single fused search result returned by HybridRetriever."""

    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    bm25_rank: int | None
    vector_rank: int | None
    rrf_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _NormalizedHit:
    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]


def _extract_hit(raw_item: Any) -> _NormalizedHit | None:
    """Normalize a BM25SearchResult, SearchResult, or Mapping into a hit."""
    if raw_item is None:
        return None

    if isinstance(raw_item, Mapping):
        raw_chunk_id = raw_item.get("chunk_id")
        raw_content = raw_item.get("content")
        raw_metadata = raw_item.get("metadata")
        raw_doc_id = raw_item.get("document_id")
    else:
        raw_chunk_id = getattr(raw_item, "chunk_id", None)
        raw_content = getattr(raw_item, "content", None)
        raw_metadata = getattr(raw_item, "metadata", None)
        raw_doc_id = getattr(raw_item, "document_id", None)

    if not isinstance(raw_chunk_id, str) or not raw_chunk_id.strip():
        return None
    chunk_id = raw_chunk_id.strip()

    if not isinstance(raw_content, str):
        return None
    content = raw_content

    metadata: dict[str, Any] = (
        dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
    )

    if not isinstance(raw_doc_id, str) or not raw_doc_id.strip():
        raw_doc_id = metadata.get("document_id")
    document_id = (
        raw_doc_id.strip()
        if isinstance(raw_doc_id, str) and raw_doc_id.strip()
        else ""
    )

    metadata.setdefault("chunk_id", chunk_id)
    if document_id and not metadata.get("document_id"):
        metadata["document_id"] = document_id

    return _NormalizedHit(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        metadata=metadata,
    )


def _deduplicate_hits(raw_results: Any) -> list[_NormalizedHit]:
    """Extract valid hits and keep only the highest-ranked entry per chunk_id."""
    if raw_results is None or isinstance(raw_results, (str, bytes, Mapping)):
        return []
    if not isinstance(raw_results, Sequence):
        try:
            items = list(raw_results)
        except TypeError:
            return []
    else:
        items = list(raw_results)

    seen: set[str] = set()
    deduped: list[_NormalizedHit] = []
    for item in items:
        hit = _extract_hit(item)
        if hit is None or hit.chunk_id in seen:
            continue
        seen.add(hit.chunk_id)
        deduped.append(hit)
    return deduped


def _is_valid_vector(vector: Any) -> bool:
    """Verify an embedding vector is a non-empty sequence of finite numbers."""
    if isinstance(vector, (str, bytes, Mapping)) or not isinstance(
        vector, Sequence
    ):
        return False
    if not vector:
        return False
    return all(
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(val)
        for val in vector
    )


def _merge_metadata(
    primary: dict[str, Any],
    secondary: dict[str, Any],
) -> dict[str, Any]:
    """Preserve metadata from primary hit and backfill missing keys from secondary."""
    merged = dict(primary)
    for key, value in secondary.items():
        if key not in merged or merged[key] is None or merged[key] == "":
            merged[key] = value
    return merged


class HybridRetriever:
    """Combines BM25 keyword search and Qdrant vector search using RRF."""

    def __init__(
        self,
        bm25_retriever: Any,
        embedder: Any,
        vector_store: Any,
        *,
        rank_constant: int = DEFAULT_RANK_CONSTANT,
        top_k: int = DEFAULT_TOP_K,
        candidate_k: int | None = None,
        strict_component_errors: bool = False,
        config: HybridRetrieverConfig | None = None,
    ) -> None:
        if not isinstance(strict_component_errors, bool):
            raise HybridValidationError("strict_component_errors must be a boolean.")
        self._bm25_retriever = _validate_dependency(
            bm25_retriever, "search", "bm25_retriever"
        )
        self._embedder = _validate_dependency(
            embedder, "embed_text", "embedder"
        )
        self._vector_store = _validate_dependency(
            vector_store, "search", "vector_store"
        )
        self._strict_component_errors = strict_component_errors
        self._config = config or HybridRetrieverConfig(
            rank_constant=rank_constant,
            top_k=top_k,
            candidate_k=candidate_k,
        )

    @property
    def config(self) -> HybridRetrieverConfig:
        return self._config

    @property
    def rank_constant(self) -> int:
        return self._config.rank_constant

    @property
    def top_k(self) -> int:
        return self._config.top_k

    def _run_bm25_search(
        self,
        query: str,
        fetch_k: int,
        department: str | None,
        status: str | None,
        classification: str | None,
    ) -> list[_NormalizedHit]:
        try:
            raw_results = self._bm25_retriever.search(
                query,
                top_k=fetch_k,
                department=department,
                status=status,
                classification=classification,
            )
        except Exception as exc:
            if self._strict_component_errors:
                raise HybridComponentError("bm25") from exc
            logger.warning("BM25 retrieval failed; continuing without BM25: %s", exc)
            return []
        return _deduplicate_hits(raw_results)

    def _run_vector_search(
        self,
        query: str,
        fetch_k: int,
        department: str | None,
        status: str | None,
        classification: str | None,
    ) -> list[_NormalizedHit]:
        try:
            query_vector = self._embedder.embed_text(query)
        except Exception as exc:
            if self._strict_component_errors:
                raise HybridComponentError("vector") from exc
            logger.warning(
                "Query embedding failed; continuing without vector search: %s",
                exc,
            )
            return []

        if not _is_valid_vector(query_vector):
            if self._strict_component_errors:
                raise HybridComponentError("vector")
            logger.warning(
                "Embedder returned an invalid vector; continuing without vector search."
            )
            return []

        try:
            raw_results = self._vector_store.search(
                query_vector,
                top_k=fetch_k,
                department=department,
                status=status,
                classification=classification,
            )
        except Exception as exc:
            if self._strict_component_errors:
                raise HybridComponentError("vector") from exc
            logger.warning(
                "Vector store retrieval failed; continuing without vector search: %s",
                exc,
            )
            return []
        return _deduplicate_hits(raw_results)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        *,
        department: str | None = None,
        status: str | None = None,
        classification: str | None = None,
        rank_constant: int | None = None,
    ) -> list[HybridSearchResult]:
        """Run BM25 and vector retrieval and combine ranked results via RRF."""
        effective_top_k = (
            self._config.top_k
            if top_k is None
            else _validate_positive_int(top_k, "top_k")
        )
        effective_rank_constant = (
            self._config.rank_constant
            if rank_constant is None
            else _validate_positive_int(rank_constant, "rank_constant")
        )
        dept_filter = _validate_filter_value(department, "department")
        status_filter = _validate_filter_value(status, "status")
        classification_filter = _validate_filter_value(
            classification, "classification"
        )

        if not isinstance(query, str) or not query.strip():
            return []

        fetch_k = (
            max(effective_top_k, self._config.candidate_k)
            if self._config.candidate_k is not None
            else effective_top_k
        )

        bm25_hits = self._run_bm25_search(
            query, fetch_k, dept_filter, status_filter, classification_filter
        )
        vector_hits = self._run_vector_search(
            query, fetch_k, dept_filter, status_filter, classification_filter
        )

        if not bm25_hits and not vector_hits:
            return []

        fused: dict[str, dict[str, Any]] = {}

        for rank, hit in enumerate(bm25_hits, start=1):
            fused[hit.chunk_id] = {
                "chunk_id": hit.chunk_id,
                "document_id": hit.document_id,
                "content": hit.content,
                "metadata": dict(hit.metadata),
                "bm25_rank": rank,
                "vector_rank": None,
                "rrf_score": 1.0 / (effective_rank_constant + rank),
            }

        for rank, hit in enumerate(vector_hits, start=1):
            rrf_contribution = 1.0 / (effective_rank_constant + rank)
            existing = fused.get(hit.chunk_id)
            if existing is None:
                fused[hit.chunk_id] = {
                    "chunk_id": hit.chunk_id,
                    "document_id": hit.document_id,
                    "content": hit.content,
                    "metadata": dict(hit.metadata),
                    "bm25_rank": None,
                    "vector_rank": rank,
                    "rrf_score": rrf_contribution,
                }
            else:
                existing["vector_rank"] = rank
                existing["rrf_score"] += rrf_contribution
                if not existing["document_id"] and hit.document_id:
                    existing["document_id"] = hit.document_id
                if not existing["content"] and hit.content:
                    existing["content"] = hit.content
                existing["metadata"] = _merge_metadata(
                    existing["metadata"], hit.metadata
                )
                if existing["document_id"] and not existing["metadata"].get(
                    "document_id"
                ):
                    existing["metadata"]["document_id"] = existing["document_id"]

        def _sort_key(entry: dict[str, Any]) -> tuple[float, int, int, int, str]:
            bm25_r = entry["bm25_rank"]
            vector_r = entry["vector_rank"]
            bm25_sort = (
                bm25_r if bm25_r is not None else _UNRANKED_SORT_SENTINEL
            )
            vector_sort = (
                vector_r if vector_r is not None else _UNRANKED_SORT_SENTINEL
            )
            best_rank = min(bm25_sort, vector_sort)
            return (
                -entry["rrf_score"],
                best_rank,
                bm25_sort,
                vector_sort,
                entry["chunk_id"],
            )

        ranked_entries = sorted(fused.values(), key=_sort_key)[:effective_top_k]

        return [
            HybridSearchResult(
                chunk_id=entry["chunk_id"],
                document_id=entry["document_id"],
                content=entry["content"],
                metadata=entry["metadata"],
                bm25_rank=entry["bm25_rank"],
                vector_rank=entry["vector_rank"],
                rrf_score=entry["rrf_score"],
            )
            for entry in ranked_entries
        ]

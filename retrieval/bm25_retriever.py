"""Reusable Okapi BM25 keyword retriever for enterprise RAG chunks."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_CHUNKS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "processed_chunks.json"
)
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
DEFAULT_TOP_K = 5

_NUMBER_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


class BM25RetrieverError(Exception):
    """Base exception for BM25 keyword retriever errors."""


class BM25ValidationError(BM25RetrieverError, ValueError):
    """Raised when BM25 configuration or query arguments are invalid."""


def _validate_k1(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BM25ValidationError("k1 must be a finite non-negative number.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise BM25ValidationError("k1 must be a finite non-negative number.")
    return numeric


def _validate_b(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BM25ValidationError("b must be a finite number between 0 and 1.")
    numeric = float(value)
    if not math.isfinite(numeric) or not (0.0 <= numeric <= 1.0):
        raise BM25ValidationError("b must be a finite number between 0 and 1.")
    return numeric


def _validate_top_k(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BM25ValidationError("top_k must be a positive integer.")
    return value


def _validate_filter_value(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise BM25ValidationError(
            f"{field_name} filter must be a non-empty string."
        )
    return value.strip().casefold()


def tokenize(text: str) -> list[str]:
    """Normalize and tokenize text consistently for chunks and queries."""
    if not isinstance(text, str) or not text:
        return []
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = _NUMBER_COMMA_RE.sub("", normalized)
    return _TOKEN_RE.findall(normalized)


@dataclass(frozen=True)
class BM25Config:
    """Configuration for Okapi BM25 scoring and default retrieval limit."""

    k1: float = DEFAULT_K1
    b: float = DEFAULT_B
    top_k: int = DEFAULT_TOP_K

    def __post_init__(self) -> None:
        object.__setattr__(self, "k1", _validate_k1(self.k1))
        object.__setattr__(self, "b", _validate_b(self.b))
        object.__setattr__(self, "top_k", _validate_top_k(self.top_k))


@dataclass(frozen=True)
class BM25SearchResult:
    """A single ranked BM25 keyword search result."""

    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _IndexedChunk:
    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    term_freqs: Counter[str]
    doc_len: int
    department_norm: str | None
    status_norm: str | None
    classification_norm: str | None


def _extract_chunk_mapping(chunk: Any) -> Mapping[str, Any] | None:
    """Extract a mapping from a chunk dict or dataclass-like object."""
    if isinstance(chunk, Mapping):
        return chunk

    to_dict = getattr(chunk, "to_dict", None)
    if callable(to_dict):
        try:
            mapped = to_dict()
        except Exception:
            return None
        if isinstance(mapped, Mapping):
            return mapped

    return None


def _normalize_filter_field(
    data: Mapping[str, Any],
    metadata: Mapping[str, Any],
    field_name: str,
) -> str | None:
    raw = data.get(field_name)
    if raw is None:
        raw = metadata.get(field_name)
    if isinstance(raw, str) and raw.strip():
        return raw.strip().casefold()
    return None


def _build_indexed_chunk(raw_chunk: Any) -> _IndexedChunk | None:
    """Validate and normalize a single chunk; return None if malformed."""
    data = _extract_chunk_mapping(raw_chunk)
    if data is None:
        return None

    raw_chunk_id = data.get("chunk_id")
    if not isinstance(raw_chunk_id, str) or not raw_chunk_id.strip():
        return None
    chunk_id = raw_chunk_id.strip()

    raw_content = data.get("content")
    if not isinstance(raw_content, str) or not raw_content.strip():
        return None
    content = raw_content.strip()

    tokens = tokenize(content)
    if not tokens:
        return None

    nested_meta = data.get("metadata")
    metadata: dict[str, Any] = {}
    if isinstance(nested_meta, Mapping):
        for key, value in nested_meta.items():
            if isinstance(key, str) and key != "content":
                metadata[key] = value

    for key, value in data.items():
        if isinstance(key, str) and key not in ("content", "metadata"):
            metadata[key] = value

    raw_doc_id = data.get("document_id")
    if raw_doc_id is None:
        raw_doc_id = metadata.get("document_id")
    document_id = (
        raw_doc_id.strip()
        if isinstance(raw_doc_id, str) and raw_doc_id.strip()
        else ""
    )

    metadata["chunk_id"] = chunk_id
    if document_id:
        metadata["document_id"] = document_id

    return _IndexedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        metadata=metadata,
        term_freqs=Counter(tokens),
        doc_len=len(tokens),
        department_norm=_normalize_filter_field(data, metadata, "department"),
        status_norm=_normalize_filter_field(data, metadata, "status"),
        classification_norm=_normalize_filter_field(
            data, metadata, "classification"
        ),
    )


def _extract_chunk_sequence(chunks: Any) -> list[Any]:
    """Accept an iterable of chunks or a processed_chunks.json root mapping."""
    if chunks is None:
        return []
    if isinstance(chunks, Mapping):
        inner = chunks.get("chunks")
        if isinstance(inner, Iterable) and not isinstance(
            inner, (str, bytes, Mapping)
        ):
            return list(inner)
        return []
    if isinstance(chunks, (str, bytes)):
        return []
    if isinstance(chunks, Iterable):
        return list(chunks)
    return []


class BM25Retriever:
    """In-memory Okapi BM25 retriever over processed enterprise chunks."""

    def __init__(
        self,
        chunks: Iterable[Mapping[str, Any] | Any] | Mapping[str, Any] | None = None,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        top_k: int = DEFAULT_TOP_K,
        *,
        config: BM25Config | None = None,
    ) -> None:
        self._config = config or BM25Config(k1=k1, b=b, top_k=top_k)
        self._chunks: list[_IndexedChunk] = []
        self._skipped_count = 0
        self._postings: dict[str, list[int]] = defaultdict(list)
        self._idf: dict[str, float] = {}
        self._avgdl = 0.0

        self._build_index(_extract_chunk_sequence(chunks))

    @classmethod
    def from_json_file(
        cls,
        path: str | Path = DEFAULT_PROCESSED_CHUNKS_PATH,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        top_k: int = DEFAULT_TOP_K,
        *,
        config: BM25Config | None = None,
    ) -> BM25Retriever:
        """Load chunks from a processed_chunks.json file and build an index."""
        resolved = Path(path)
        if not resolved.is_file():
            raise BM25ValidationError(
                f"Processed chunks file not found: {resolved}"
            )

        try:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
        except Exception as exc:
            raise BM25ValidationError(
                f"Failed to parse processed chunks JSON from {resolved}."
            ) from exc

        if not isinstance(payload, (Mapping, list)):
            raise BM25ValidationError(
                "Processed chunks JSON must be an object or list of chunks."
            )

        return cls(
            chunks=payload,
            k1=k1,
            b=b,
            top_k=top_k,
            config=config,
        )

    @property
    def config(self) -> BM25Config:
        return self._config

    @property
    def k1(self) -> float:
        return self._config.k1

    @property
    def b(self) -> float:
        return self._config.b

    @property
    def top_k(self) -> int:
        return self._config.top_k

    @property
    def corpus_size(self) -> int:
        return len(self._chunks)

    @property
    def skipped_count(self) -> int:
        return self._skipped_count

    @property
    def average_doc_length(self) -> float:
        return self._avgdl

    def _build_index(self, raw_chunks: list[Any]) -> None:
        total_len = 0
        seen_ids: set[str] = set()

        for raw_chunk in raw_chunks:
            indexed = _build_indexed_chunk(raw_chunk)
            if indexed is None or indexed.chunk_id in seen_ids:
                self._skipped_count += 1
                continue

            doc_idx = len(self._chunks)
            seen_ids.add(indexed.chunk_id)
            self._chunks.append(indexed)
            total_len += indexed.doc_len

            for term in indexed.term_freqs:
                self._postings[term].append(doc_idx)

        corpus_size = len(self._chunks)
        if corpus_size == 0:
            self._avgdl = 0.0
            return

        self._avgdl = total_len / corpus_size

        # Standard non-negative Robertson-Sparck Jones IDF variant.
        for term, doc_indices in self._postings.items():
            df = len(doc_indices)
            self._idf[term] = math.log(
                1.0 + (corpus_size - df + 0.5) / (df + 0.5)
            )

    def _matches_filters(
        self,
        chunk: _IndexedChunk,
        department_norm: str | None,
        status_norm: str | None,
        classification_norm: str | None,
    ) -> bool:
        if (
            department_norm is not None
            and chunk.department_norm != department_norm
        ):
            return False
        if status_norm is not None and chunk.status_norm != status_norm:
            return False
        if (
            classification_norm is not None
            and chunk.classification_norm != classification_norm
        ):
            return False
        return True

    def search(
        self,
        query: str,
        top_k: int | None = None,
        *,
        department: str | None = None,
        status: str | None = None,
        classification: str | None = None,
    ) -> list[BM25SearchResult]:
        """Run BM25 keyword search with optional metadata filters."""
        effective_top_k = (
            self._config.top_k if top_k is None else _validate_top_k(top_k)
        )
        dept_filter = _validate_filter_value(department, "department")
        status_filter = _validate_filter_value(status, "status")
        classification_filter = _validate_filter_value(
            classification, "classification"
        )

        if not self._chunks or self._avgdl <= 0.0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        query_term_counts = Counter(query_tokens)
        candidate_indices: set[int] = set()
        for term in query_term_counts:
            if term in self._postings:
                candidate_indices.update(self._postings[term])

        if not candidate_indices:
            return []

        k1 = self._config.k1
        b = self._config.b
        avgdl = self._avgdl

        scored: list[tuple[float, str, int]] = []
        for doc_idx in candidate_indices:
            chunk = self._chunks[doc_idx]
            if not self._matches_filters(
                chunk, dept_filter, status_filter, classification_filter
            ):
                continue

            norm = k1 * (1.0 - b + b * (chunk.doc_len / avgdl))
            score = 0.0
            for term, q_tf in query_term_counts.items():
                tf = chunk.term_freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf[term]
                tf_weight = (tf * (k1 + 1.0)) / (tf + norm)
                score += q_tf * idf * tf_weight

            if score > 0.0:
                scored.append((score, chunk.chunk_id, doc_idx))

        scored.sort(key=lambda item: (-item[0], item[1], item[2]))

        results: list[BM25SearchResult] = []
        for score, _chunk_id, doc_idx in scored[:effective_top_k]:
            chunk = self._chunks[doc_idx]
            results.append(
                BM25SearchResult(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    content=chunk.content,
                    metadata=dict(chunk.metadata),
                    score=score,
                )
            )
        return results

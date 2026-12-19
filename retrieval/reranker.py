"""Lightweight deterministic reranking module for hybrid retrieval candidates."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from retrieval.bm25_retriever import tokenize


DEFAULT_TOP_K = 5
DEFAULT_LEXICAL_WEIGHT = 0.6
DEFAULT_RETRIEVAL_WEIGHT = 0.4

_COVERAGE_SUBWEIGHT = 0.60
_PHRASE_SUBWEIGHT = 0.25
_TF_SATURATION_SUBWEIGHT = 0.15
_TF_SATURATION_K = 2.0


class RerankerError(Exception):
    """Base exception for reranker errors."""


class RerankerValidationError(RerankerError, ValueError):
    """Raised when reranker configuration or arguments are invalid."""


def _validate_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RerankerValidationError(
            f"{field_name} must be a positive integer."
        )
    return value


def _validate_non_negative_weight(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RerankerValidationError(
            f"{field_name} must be a finite non-negative number."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise RerankerValidationError(
            f"{field_name} must be a finite non-negative number."
        )
    return numeric


def _extract_finite_score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _extract_optional_rank(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


@dataclass(frozen=True)
class RerankerConfig:
    """Configuration for deterministic lexical and retrieval score reranking."""

    top_k: int = DEFAULT_TOP_K
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT
    retrieval_weight: float = DEFAULT_RETRIEVAL_WEIGHT

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "top_k", _validate_positive_int(self.top_k, "top_k")
        )
        lex_w = _validate_non_negative_weight(
            self.lexical_weight, "lexical_weight"
        )
        ret_w = _validate_non_negative_weight(
            self.retrieval_weight, "retrieval_weight"
        )
        if lex_w + ret_w <= 0.0:
            raise RerankerValidationError(
                "lexical_weight + retrieval_weight must be greater than zero."
            )
        object.__setattr__(self, "lexical_weight", lex_w)
        object.__setattr__(self, "retrieval_weight", ret_w)


@dataclass(frozen=True)
class RerankedResult:
    """A reranked retrieval candidate preserving original fields and scores."""

    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    original_score: float
    lexical_score: float
    rerank_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _NormalizedCandidate:
    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    original_score: float
    bm25_rank: int | None
    vector_rank: int | None


def _extract_candidate(raw: Any) -> _NormalizedCandidate | None:
    """Extract and validate a candidate from a result object or mapping."""
    if raw is None:
        return None

    if isinstance(raw, Mapping):
        raw_chunk_id = raw.get("chunk_id")
        raw_doc_id = raw.get("document_id")
        raw_content = raw.get("content")
        raw_metadata = raw.get("metadata")
        raw_rrf = raw.get("rrf_score")
        raw_orig = raw.get("original_score")
        raw_score = raw.get("score")
        raw_bm25_rank = raw.get("bm25_rank")
        raw_vector_rank = raw.get("vector_rank")
    else:
        raw_chunk_id = getattr(raw, "chunk_id", None)
        raw_doc_id = getattr(raw, "document_id", None)
        raw_content = getattr(raw, "content", None)
        raw_metadata = getattr(raw, "metadata", None)
        raw_rrf = getattr(raw, "rrf_score", None)
        raw_orig = getattr(raw, "original_score", None)
        raw_score = getattr(raw, "score", None)
        raw_bm25_rank = getattr(raw, "bm25_rank", None)
        raw_vector_rank = getattr(raw, "vector_rank", None)

    if not isinstance(raw_chunk_id, str) or not raw_chunk_id.strip():
        return None
    chunk_id = raw_chunk_id.strip()

    if not isinstance(raw_content, str):
        return None

    metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}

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

    original_score: float | None = None
    for raw_val in (raw_rrf, raw_orig, raw_score):
        extracted = _extract_finite_score(raw_val)
        if extracted is not None:
            original_score = extracted
            break
    if original_score is None:
        original_score = 0.0

    return _NormalizedCandidate(
        chunk_id=chunk_id,
        document_id=document_id,
        content=raw_content,
        metadata=metadata,
        original_score=original_score,
        bm25_rank=_extract_optional_rank(raw_bm25_rank),
        vector_rank=_extract_optional_rank(raw_vector_rank),
    )


def _normalize_candidates(raw_candidates: Any) -> list[_NormalizedCandidate]:
    """Validate candidates and deduplicate by chunk_id, keeping best original_score."""
    if raw_candidates is None or isinstance(
        raw_candidates, (str, bytes, Mapping)
    ):
        return []
    if not isinstance(raw_candidates, Iterable):
        return []

    by_id: dict[str, _NormalizedCandidate] = {}
    for item in raw_candidates:
        candidate = _extract_candidate(item)
        if candidate is None:
            continue
        existing = by_id.get(candidate.chunk_id)
        if (
            existing is None
            or candidate.original_score > existing.original_score
        ):
            by_id[candidate.chunk_id] = candidate
    return list(by_id.values())


def _has_contiguous_subsequence(
    tokens: list[str],
    phrase_tokens: list[str],
) -> bool:
    """Return True when phrase_tokens appears contiguously inside tokens."""
    phrase_len = len(phrase_tokens)
    if phrase_len == 0 or phrase_len > len(tokens):
        return False
    for idx in range(len(tokens) - phrase_len + 1):
        if tokens[idx : idx + phrase_len] == phrase_tokens:
            return True
    return False


def _compute_lexical_score(
    query_tokens: list[str],
    unique_query_terms: set[str],
    content: str,
) -> float:
    """Compute bounded [0, 1] lexical relevance from coverage, phrase, and TF."""
    if not query_tokens or not unique_query_terms:
        return 0.0

    content_tokens = tokenize(content)
    if not content_tokens:
        return 0.0

    term_counts = Counter(content_tokens)
    matched_unique = sum(
        1 for term in unique_query_terms if term in term_counts
    )
    if matched_unique == 0:
        return 0.0

    coverage = matched_unique / len(unique_query_terms)
    phrase_match = (
        1.0
        if _has_contiguous_subsequence(content_tokens, query_tokens)
        else 0.0
    )
    matched_tf = sum(term_counts[term] for term in unique_query_terms)
    tf_saturation = matched_tf / (matched_tf + _TF_SATURATION_K)

    return (
        _COVERAGE_SUBWEIGHT * coverage
        + _PHRASE_SUBWEIGHT * phrase_match
        + _TF_SATURATION_SUBWEIGHT * tf_saturation
    )


class Reranker:
    """Transparent deterministic reranker combining lexical and retrieval scores."""

    def __init__(
        self,
        *,
        top_k: int = DEFAULT_TOP_K,
        lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
        retrieval_weight: float = DEFAULT_RETRIEVAL_WEIGHT,
        config: RerankerConfig | None = None,
    ) -> None:
        self._config = config or RerankerConfig(
            top_k=top_k,
            lexical_weight=lexical_weight,
            retrieval_weight=retrieval_weight,
        )

    @property
    def config(self) -> RerankerConfig:
        return self._config

    @property
    def top_k(self) -> int:
        return self._config.top_k

    @property
    def lexical_weight(self) -> float:
        return self._config.lexical_weight

    @property
    def retrieval_weight(self) -> float:
        return self._config.retrieval_weight

    def rerank(
        self,
        query: str,
        candidates: Iterable[Any] | None,
        top_k: int | None = None,
    ) -> list[RerankedResult]:
        """Reorder retrieval candidates by deterministic lexical + score fusion."""
        effective_top_k = (
            self._config.top_k
            if top_k is None
            else _validate_positive_int(top_k, "top_k")
        )

        if not isinstance(query, str) or not query.strip():
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        valid_candidates = _normalize_candidates(candidates)
        if not valid_candidates:
            return []

        unique_query_terms = set(query_tokens)
        max_retrieval_score = max(
            (max(0.0, item.original_score) for item in valid_candidates),
            default=0.0,
        )

        w_lex = self._config.lexical_weight
        w_ret = self._config.retrieval_weight
        weight_sum = w_lex + w_ret

        scored_results: list[RerankedResult] = []
        for candidate in valid_candidates:
            lexical_score = _compute_lexical_score(
                query_tokens, unique_query_terms, candidate.content
            )
            clamped_original = max(0.0, candidate.original_score)
            normalized_retrieval = (
                clamped_original / max_retrieval_score
                if max_retrieval_score > 0.0
                else 0.0
            )
            rerank_score = (
                w_lex * lexical_score + w_ret * normalized_retrieval
            ) / weight_sum

            scored_results.append(
                RerankedResult(
                    chunk_id=candidate.chunk_id,
                    document_id=candidate.document_id,
                    content=candidate.content,
                    metadata=dict(candidate.metadata),
                    original_score=candidate.original_score,
                    lexical_score=lexical_score,
                    rerank_score=rerank_score,
                    bm25_rank=candidate.bm25_rank,
                    vector_rank=candidate.vector_rank,
                )
            )

        scored_results.sort(
            key=lambda item: (
                -item.rerank_score,
                -item.lexical_score,
                -item.original_score,
                item.chunk_id,
            )
        )
        return scored_results[:effective_top_k]

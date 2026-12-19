"""Document-level ranking metrics with strict alignment and input validation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any


class MetricInputError(ValueError):
    """Raised for malformed rankings, labels, K values, or alignment."""


def _validate_document_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MetricInputError(f"{label} must be a non-empty document ID string")
    return value.strip()


def deduplicate_document_ids(document_ids: Iterable[str]) -> list[str]:
    """Keep first occurrence of each document ID, preserving rank order."""
    if isinstance(document_ids, (str, bytes)) or not isinstance(document_ids, Iterable):
        raise MetricInputError("document ranking must be an iterable of document IDs")
    unique: list[str] = []
    seen: set[str] = set()
    for value in document_ids:
        doc_id = _validate_document_id(value, "ranked document ID")
        if doc_id not in seen:
            unique.append(doc_id)
            seen.add(doc_id)
    return unique


def document_ranking_from_chunks(chunks: Iterable[Any]) -> list[dict[str, Any]]:
    """Collapse ranked chunk records into first-hit document ranks.

    Returns one record per document with all contributing chunk IDs retained.
    Missing document or chunk identifiers are treated as malformed output.
    """
    if isinstance(chunks, (str, bytes, dict)) or not isinstance(chunks, Iterable):
        raise MetricInputError("retrieval output must be an iterable of chunk records")
    documents: list[dict[str, Any]] = []
    by_doc: dict[str, dict[str, Any]] = {}
    for rank, chunk in enumerate(chunks, start=1):
        if isinstance(chunk, dict):
            fields = chunk
        else:
            fields = {
                name: getattr(chunk, name)
                for name in ("document_id", "chunk_id", "metadata", "score", "rrf_score", "rerank_score")
                if hasattr(chunk, name)
            }
        metadata = fields.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        doc_id = fields.get("document_id") or metadata.get("document_id")
        chunk_id = fields.get("chunk_id") or metadata.get("chunk_id")
        doc_id = _validate_document_id(doc_id, f"chunk at rank {rank} document_id")
        chunk_id = _validate_document_id(chunk_id, f"chunk at rank {rank} chunk_id")
        if doc_id not in by_doc:
            entry = {"document_id": doc_id, "rank": len(documents) + 1, "chunk_ids": [], "score": None}
            for score_name in ("score", "rrf_score", "rerank_score"):
                if score_name in fields:
                    entry["score"] = fields[score_name]
                    break
            by_doc[doc_id] = entry
            documents.append(entry)
        by_doc[doc_id]["chunk_ids"].append(chunk_id)
    return documents


def compute_ranking_metrics(
    gold_document_ids: Sequence[str],
    ranked_document_id_lists: Sequence[Sequence[str]],
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, dict[str, float]]:
    """Macro-average single-gold document Recall@K, Precision@K, and MRR@K."""
    if (
        isinstance(gold_document_ids, (str, bytes))
        or not isinstance(gold_document_ids, Sequence)
        or isinstance(ranked_document_id_lists, (str, bytes))
        or not isinstance(ranked_document_id_lists, Sequence)
    ):
        raise MetricInputError("gold labels and rankings must be sequences")
    if len(gold_document_ids) != len(ranked_document_id_lists):
        raise MetricInputError(
            "gold_document_ids and rankings must have equal lengths "
            f"({len(gold_document_ids)} != {len(ranked_document_id_lists)})"
        )
    if isinstance(k_values, (str, bytes)) or not isinstance(k_values, Sequence) or not k_values:
        raise MetricInputError("k_values must be a non-empty sequence of positive integers")
    validated_ks: list[int] = []
    for k in k_values:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise MetricInputError("each K must be a positive integer")
        if k in validated_ks:
            raise MetricInputError(f"duplicate K value: {k}")
        validated_ks.append(k)

    gold = [_validate_document_id(value, "gold document ID") for value in gold_document_ids]
    rankings: list[list[str]] = []
    for index, ranking in enumerate(ranked_document_id_lists):
        if isinstance(ranking, (str, bytes)) or not isinstance(ranking, Sequence):
            raise MetricInputError(f"ranking at index {index} must be a sequence")
        rankings.append(deduplicate_document_ids(ranking))

    result: dict[str, dict[str, float]] = {}
    for k in validated_ks:
        recall_sum = precision_sum = reciprocal_rank_sum = 0.0
        for index in range(len(gold)):
            target = gold[index]
            ranked = rankings[index]
            top_k = ranked[:k]
            hit_rank = next((rank for rank, doc_id in enumerate(top_k, 1) if doc_id == target), None)
            if hit_rank is not None:
                recall_sum += 1.0
                reciprocal_rank_sum += 1.0 / hit_rank
                precision_sum += 1.0 / k
        denominator = len(gold) or 1
        result[str(k)] = {
            "recall": recall_sum / denominator,
            "precision": precision_sum / denominator,
            "mrr": reciprocal_rank_sum / denominator,
        }
    return result


def summarize_unanswerable_rankings(
    ranked_document_id_lists: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Report retrieval presence for unanswerables without calling it success.

    No retrieved-document match is treated as an answerability label; actual
    abstention metrics remain unavailable until an answer policy exists.
    """
    if isinstance(ranked_document_id_lists, (str, bytes)) or not isinstance(
        ranked_document_id_lists, Sequence
    ):
        raise MetricInputError("unanswerable rankings must be a sequence")
    has_results: list[bool] = []
    for index, ranking in enumerate(ranked_document_id_lists):
        if isinstance(ranking, (str, bytes)) or not isinstance(ranking, Sequence):
            raise MetricInputError(f"ranking at index {index} must be a sequence")
        unique = deduplicate_document_ids(ranking)
        has_results.append(bool(unique))
    count = len(has_results)
    returned = sum(has_results)
    return {
        "question_count": count,
        "queries_with_any_retrieval": returned,
        "retrieval_any_document_rate": returned / count if count else 0.0,
        "abstention_metrics": None,
        "abstention_metrics_unavailable_reason": (
            "No answer-generation abstention policy or validated threshold is implemented."
        ),
    }

"""Unit tests for the deterministic lexical + score reranker."""

from __future__ import annotations

import pytest

from retrieval.bm25_retriever import BM25SearchResult
from retrieval.hybrid_retriever import HybridSearchResult
from retrieval.reranker import (
    RerankedResult,
    Reranker,
    RerankerConfig,
    RerankerValidationError,
)
from storage.qdrant_store import SearchResult


def _hybrid_candidate(
    chunk_id: str,
    content: str,
    rrf_score: float,
    *,
    document_id: str = "DOC-1",
    bm25_rank: int | None = 1,
    vector_rank: int | None = 1,
    department: str = "HR",
) -> HybridSearchResult:
    return HybridSearchResult(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        metadata={
            "chunk_id": chunk_id,
            "document_id": document_id,
            "department": department,
            "status": "active",
            "classification": "Internal",
        },
        bm25_rank=bm25_rank,
        vector_rank=vector_rank,
        rrf_score=rrf_score,
    )


def test_rerank_reorders_hybrid_candidates_and_preserves_fields() -> None:
    candidates = [
        _hybrid_candidate(
            "c-weak-lex",
            "General employee leave information and calendar dates.",
            rrf_score=0.032,
            document_id="HR-002",
            bm25_rank=1,
            vector_rank=3,
        ),
        _hybrid_candidate(
            "c-partial-lex",
            "Annual policy updates for leave requests and annual reviews.",
            rrf_score=0.030,
            document_id="HR-003",
            bm25_rank=2,
            vector_rank=2,
        ),
        _hybrid_candidate(
            "c-exact-phrase",
            "Full-time staff follow the annual leave policy for leave days.",
            rrf_score=0.028,
            document_id="HR-001",
            bm25_rank=3,
            vector_rank=1,
        ),
    ]

    reranker = Reranker()
    results = reranker.rerank("annual leave policy", candidates)

    assert [r.chunk_id for r in results] == [
        "c-exact-phrase",
        "c-partial-lex",
        "c-weak-lex",
    ]
    top = results[0]
    assert isinstance(top, RerankedResult)
    assert top.chunk_id == "c-exact-phrase"
    assert top.document_id == "HR-001"
    assert "annual leave policy" in top.content
    assert top.metadata["department"] == "HR"
    assert top.metadata["status"] == "active"
    assert top.original_score == pytest.approx(0.028)
    assert top.bm25_rank == 3
    assert top.vector_rank == 1
    assert 0.0 <= top.rerank_score <= 1.0

    as_dict = top.to_dict()
    assert set(as_dict.keys()) == {
        "chunk_id",
        "document_id",
        "content",
        "metadata",
        "original_score",
        "lexical_score",
        "rerank_score",
        "bm25_rank",
        "vector_rank",
    }


def test_exact_scoring_formula_matches_expected_math() -> None:
    # Query: "annual leave" -> 2 unique tokens
    # Candidate content: "Annual leave accrual and leave balance." -> 6 tokens
    # coverage = 2/2 = 1.0
    # phrase_match = 1.0 ("annual leave" contiguous)
    # matched_tf = 1 ("annual") + 2 ("leave") = 3 -> tf_sat = 3 / (3 + 2) = 0.6
    # lexical_score = 0.60*1.0 + 0.25*1.0 + 0.15*0.6 = 0.94
    # retrieval_norm = 0.016 / 0.032 = 0.5
    # rerank_score = (0.6 * 0.94 + 0.4 * 0.5) / 1.0 = 0.764
    candidates = [
        _hybrid_candidate("c-max-ret", "Unrelated text only.", rrf_score=0.032),
        _hybrid_candidate(
            "c-target",
            "Annual leave accrual and leave balance.",
            rrf_score=0.016,
        ),
    ]

    reranker = Reranker(lexical_weight=0.6, retrieval_weight=0.4)
    results = reranker.rerank("annual leave", candidates)

    by_id = {r.chunk_id: r for r in results}
    assert by_id["c-target"].lexical_score == pytest.approx(0.94)
    assert by_id["c-target"].rerank_score == pytest.approx(0.764)
    assert by_id["c-max-ret"].lexical_score == pytest.approx(0.0)
    assert by_id["c-max-ret"].rerank_score == pytest.approx(0.4)
    assert results[0].chunk_id == "c-target"


def test_accepts_bm25_vector_and_mapping_candidates() -> None:
    candidates = [
        BM25SearchResult(
            chunk_id="b1",
            document_id="DOC-B",
            content="Purchase order invoice matching.",
            metadata={"department": "Finance"},
            score=1.5,
        ),
        SearchResult(
            chunk_id="v1",
            content="Three-way purchase order invoice verification.",
            metadata={"document_id": "DOC-V", "department": "Finance"},
            score=0.9,
        ),
        {
            "chunk_id": "d1",
            "document_id": "DOC-D",
            "content": "Purchase order workflow.",
            "metadata": {"department": "Finance"},
            "rrf_score": 0.03,
        },
    ]

    reranker = Reranker()
    results = reranker.rerank("purchase order invoice", candidates)

    assert len(results) == 3
    assert {r.chunk_id for r in results} == {"b1", "v1", "d1"}
    by_id = {r.chunk_id: r for r in results}
    assert by_id["v1"].document_id == "DOC-V"
    assert by_id["b1"].original_score == pytest.approx(1.5)
    assert by_id["d1"].original_score == pytest.approx(0.03)


def test_configurable_top_k_weights_and_validation() -> None:
    candidates = [
        _hybrid_candidate("c1", "Expense policy", rrf_score=0.04),
        _hybrid_candidate("c2", "Expense reimbursement policy", rrf_score=0.02),
        _hybrid_candidate("c3", "General policy", rrf_score=0.03),
    ]

    # Pure retrieval score ordering (lexical_weight=0.0)
    ret_only = Reranker(
        config=RerankerConfig(top_k=2, lexical_weight=0.0, retrieval_weight=1.0)
    )
    res_ret = ret_only.rerank("expense reimbursement", candidates)
    assert [r.chunk_id for r in res_ret] == ["c1", "c3"]

    # Per-call top_k override
    res_all = ret_only.rerank("expense reimbursement", candidates, top_k=5)
    assert [r.chunk_id for r in res_all] == ["c1", "c3", "c2"]

    with pytest.raises(RerankerValidationError):
        RerankerConfig(top_k=0)
    with pytest.raises(RerankerValidationError):
        RerankerConfig(top_k=True)  # type: ignore[arg-type]
    with pytest.raises(RerankerValidationError):
        RerankerConfig(lexical_weight=-0.1)
    with pytest.raises(RerankerValidationError):
        RerankerConfig(lexical_weight=0.0, retrieval_weight=0.0)
    with pytest.raises(RerankerValidationError):
        ret_only.rerank("expense", candidates, top_k=0)


def test_empty_inputs_and_invalid_candidates_handled_safely() -> None:
    reranker = Reranker()
    valid = [_hybrid_candidate("c1", "Annual leave policy", rrf_score=0.03)]

    assert reranker.rerank("", valid) == []
    assert reranker.rerank("   \t\n ", valid) == []
    assert reranker.rerank("---###", valid) == []
    assert reranker.rerank(None, valid) == []  # type: ignore[arg-type]
    assert reranker.rerank("annual leave", []) == []
    assert reranker.rerank("annual leave", None) == []
    assert reranker.rerank("annual leave", "not-a-list") == []

    mixed_candidates = [
        None,
        "bad-item",
        {"document_id": "D1", "content": "missing chunk id"},
        {"chunk_id": "  ", "content": "blank chunk id"},
        {"chunk_id": "bad-content", "content": 123},
        {
            "chunk_id": "nan-score",
            "document_id": "D2",
            "content": "Annual leave policy guidelines",
            "rrf_score": float("nan"),
        },
        # Duplicate chunk_id keeps higher original score (0.05 > 0.01)
        {
            "chunk_id": "dup-id",
            "document_id": "D3",
            "content": "Annual leave",
            "rrf_score": 0.01,
        },
        {
            "chunk_id": "dup-id",
            "document_id": "D3",
            "content": "Annual leave",
            "rrf_score": 0.05,
        },
    ]

    results = reranker.rerank("annual leave", mixed_candidates)
    assert len(results) == 2
    by_id = {r.chunk_id: r for r in results}
    assert by_id["nan-score"].original_score == pytest.approx(0.0)
    assert by_id["dup-id"].original_score == pytest.approx(0.05)


def test_deterministic_ordering_and_tie_breaking() -> None:
    candidates = [
        _hybrid_candidate("chunk-b", "Compliance review checklist", rrf_score=0.02),
        _hybrid_candidate("chunk-a", "Compliance review checklist", rrf_score=0.02),
        _hybrid_candidate("chunk-c", "Compliance review checklist", rrf_score=0.02),
    ]

    r1 = Reranker()
    first = r1.rerank("compliance review", candidates)
    second = r1.rerank("compliance review", list(reversed(candidates)))

    assert first == second
    assert [r.chunk_id for r in first] == ["chunk-a", "chunk-b", "chunk-c"]

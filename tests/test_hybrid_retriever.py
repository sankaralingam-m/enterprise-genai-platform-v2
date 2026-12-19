"""Unit tests for HybridRetriever with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from embeddings.ollama_embedder import OllamaConnectionError
from retrieval.bm25_retriever import BM25SearchResult
from retrieval.hybrid_retriever import (
    HybridComponentError,
    HybridRetriever,
    HybridRetrieverConfig,
    HybridSearchResult,
    HybridValidationError,
)
from storage.qdrant_store import QdrantOperationError, SearchResult


def _bm25_hit(
    chunk_id: str,
    document_id: str = "DOC-1",
    content: str = "chunk content",
    score: float = 2.0,
    **extra_meta: object,
) -> BM25SearchResult:
    metadata: dict[str, object] = {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "department": "HR",
        "status": "active",
        "classification": "Internal",
    }
    metadata.update(extra_meta)
    return BM25SearchResult(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        metadata=metadata,
        score=score,
    )


def _vector_hit(
    chunk_id: str,
    document_id: str = "DOC-1",
    content: str = "chunk content",
    score: float = 0.9,
    **extra_meta: object,
) -> SearchResult:
    metadata: dict[str, object] = {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "department": "HR",
        "status": "active",
        "classification": "Internal",
    }
    metadata.update(extra_meta)
    return SearchResult(
        chunk_id=chunk_id,
        content=content,
        metadata=metadata,
        score=score,
    )


def _make_mocks(
    bm25_results: list[object] | None = None,
    vector_results: list[object] | None = None,
    embedding: list[float] | None = None,
) -> tuple[MagicMock, MagicMock, MagicMock]:
    bm25 = MagicMock()
    bm25.search.return_value = [] if bm25_results is None else bm25_results

    embedder = MagicMock()
    embedder.embed_text.return_value = (
        [0.1, 0.2, 0.3] if embedding is None else embedding
    )

    vector_store = MagicMock()
    vector_store.search.return_value = (
        [] if vector_results is None else vector_results
    )
    return bm25, embedder, vector_store


def test_bm25_only_results() -> None:
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[
            _bm25_hit("c1", "HR-001", "Annual leave policy"),
            _bm25_hit("c2", "HR-002", "Onboarding checklist"),
        ],
        vector_results=[],
    )
    hybrid = HybridRetriever(bm25, embedder, vector_store)

    results = hybrid.search("annual leave")

    assert len(results) == 2
    assert isinstance(results[0], HybridSearchResult)
    assert results[0].chunk_id == "c1"
    assert results[0].document_id == "HR-001"
    assert results[0].content == "Annual leave policy"
    assert results[0].metadata["department"] == "HR"
    assert results[0].bm25_rank == 1
    assert results[0].vector_rank is None
    assert results[0].rrf_score == pytest.approx(1.0 / 61.0)

    assert results[1].chunk_id == "c2"
    assert results[1].bm25_rank == 2
    assert results[1].vector_rank is None
    assert results[1].rrf_score == pytest.approx(1.0 / 62.0)

    as_dict = results[0].to_dict()
    assert set(as_dict.keys()) == {
        "chunk_id",
        "document_id",
        "content",
        "metadata",
        "bm25_rank",
        "vector_rank",
        "rrf_score",
    }


def test_vector_only_results() -> None:
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[],
        vector_results=[
            _vector_hit("v1", "FIN-001", "Expense reimbursement", title="FIN"),
            _vector_hit("v2", "FIN-002", "Purchase invoice"),
        ],
    )
    hybrid = HybridRetriever(bm25, embedder, vector_store)

    results = hybrid.search("travel claims")

    assert len(results) == 2
    assert results[0].chunk_id == "v1"
    assert results[0].document_id == "FIN-001"
    assert results[0].content == "Expense reimbursement"
    assert results[0].metadata["title"] == "FIN"
    assert results[0].bm25_rank is None
    assert results[0].vector_rank == 1
    assert results[0].rrf_score == pytest.approx(1.0 / 61.0)

    assert results[1].chunk_id == "v2"
    assert results[1].bm25_rank is None
    assert results[1].vector_rank == 2
    assert results[1].rrf_score == pytest.approx(1.0 / 62.0)


def test_shared_results_and_rrf_score_calculation() -> None:
    # c-shared appears at BM25 rank 2 and vector rank 3 -> 1/(60+2) + 1/(60+3)
    # c-bm25 appears at BM25 rank 1 only -> 1/(60+1)
    # c-vec appears at vector rank 1 only -> 1/(60+1)
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[
            _bm25_hit("c-bm25", "D1", "BM25 top", bm25_only_key="from-bm25"),
            _bm25_hit("c-shared", "D2", "Shared chunk", source="bm25"),
        ],
        vector_results=[
            _vector_hit("c-vec", "D3", "Vector top"),
            _vector_hit("c-vec-2", "D4", "Vector second"),
            _vector_hit(
                "c-shared",
                "D2",
                "Shared chunk",
                extra_vector_key="from-vector",
            ),
        ],
    )
    hybrid = HybridRetriever(bm25, embedder, vector_store, rank_constant=60)

    results = hybrid.search("policy", top_k=5)

    by_id = {r.chunk_id: r for r in results}
    assert len(results) == 4  # c-shared is NOT duplicated

    shared = by_id["c-shared"]
    assert shared.bm25_rank == 2
    assert shared.vector_rank == 3
    assert shared.rrf_score == pytest.approx((1.0 / 62.0) + (1.0 / 63.0))
    assert shared.metadata["source"] == "bm25"
    assert shared.metadata["extra_vector_key"] == "from-vector"

    assert results[0].chunk_id == "c-shared"
    assert results[0].rrf_score > by_id["c-bm25"].rrf_score


def test_ranking_behavior_combines_dual_signals() -> None:
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[
            _bm25_hit("c1", "D1", "Keyword rank 1"),
            _bm25_hit("c2", "D2", "Keyword rank 2"),
            _bm25_hit("c3", "D3", "Keyword rank 3"),
        ],
        vector_results=[
            _vector_hit("c4", "D4", "Vector rank 1"),
            _vector_hit("c2", "D2", "Keyword rank 2"),
            _vector_hit("c1", "D1", "Keyword rank 1"),
        ],
    )
    hybrid = HybridRetriever(bm25, embedder, vector_store)

    results = hybrid.search("query", top_k=4)

    # c1: 1/61 + 1/63 = 0.032266...
    # c2: 1/62 + 1/62 = 0.032258...
    # c4: 1/61        = 0.016393...
    # c3: 1/63        = 0.015873...
    assert [r.chunk_id for r in results] == ["c1", "c2", "c4", "c3"]
    assert results[0].rrf_score > results[1].rrf_score > results[2].rrf_score > results[3].rrf_score


def test_metadata_filter_propagation_and_validation() -> None:
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[_bm25_hit("c1")],
        vector_results=[_vector_hit("c1")],
    )
    hybrid = HybridRetriever(bm25, embedder, vector_store)

    hybrid.search(
        "leave policy",
        top_k=3,
        department=" HR ",
        status="active",
        classification="Internal",
    )

    bm25.search.assert_called_once_with(
        "leave policy",
        top_k=3,
        department="HR",
        status="active",
        classification="Internal",
    )
    embedder.embed_text.assert_called_once_with("leave policy")
    vector_store.search.assert_called_once_with(
        [0.1, 0.2, 0.3],
        top_k=3,
        department="HR",
        status="active",
        classification="Internal",
    )

    with pytest.raises(HybridValidationError):
        hybrid.search("leave", department="  ")
    with pytest.raises(HybridValidationError):
        hybrid.search("leave", status="")
    with pytest.raises(HybridValidationError):
        hybrid.search("leave", classification=" ")


def test_configurable_rank_constant_and_top_k() -> None:
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[
            _bm25_hit("c1"),
            _bm25_hit("c2"),
            _bm25_hit("c3"),
        ],
        vector_results=[
            _vector_hit("c2"),
            _vector_hit("c4"),
        ],
    )
    config = HybridRetrieverConfig(rank_constant=10, top_k=2, candidate_k=4)
    hybrid = HybridRetriever(bm25, embedder, vector_store, config=config)

    results = hybrid.search("policy")
    assert len(results) == 2
    assert results[0].chunk_id == "c2"
    assert results[0].rrf_score == pytest.approx((1.0 / 12.0) + (1.0 / 11.0))

    bm25.search.assert_called_with(
        "policy",
        top_k=4,
        department=None,
        status=None,
        classification=None,
    )

    overridden = hybrid.search("policy", top_k=3, rank_constant=1)
    assert len(overridden) == 3
    assert overridden[0].chunk_id == "c2"
    assert overridden[0].rrf_score == pytest.approx((1.0 / 3.0) + (1.0 / 2.0))

    with pytest.raises(HybridValidationError):
        HybridRetrieverConfig(rank_constant=0)
    with pytest.raises(HybridValidationError):
        HybridRetrieverConfig(top_k=-1)
    with pytest.raises(HybridValidationError):
        HybridRetrieverConfig(top_k=True)  # type: ignore[arg-type]
    with pytest.raises(HybridValidationError):
        hybrid.search("policy", top_k=0)
    with pytest.raises(HybridValidationError):
        hybrid.search("policy", rank_constant=0)


def test_empty_queries_and_empty_results() -> None:
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[],
        vector_results=[],
    )
    hybrid = HybridRetriever(bm25, embedder, vector_store)

    assert hybrid.search("") == []
    assert hybrid.search("   \n\t ") == []
    assert hybrid.search(None) == []  # type: ignore[arg-type]
    bm25.search.assert_not_called()
    embedder.embed_text.assert_not_called()
    vector_store.search.assert_not_called()

    assert hybrid.search("valid query with no hits") == []
    bm25.search.assert_called_once()
    embedder.embed_text.assert_called_once()
    vector_store.search.assert_called_once()


def test_duplicate_chunk_handling_within_and_across_lists() -> None:
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[
            _bm25_hit("dup-1", "D1", "First BM25"),
            _bm25_hit("dup-1", "D1", "Duplicate BM25 ignored"),
            _bm25_hit("b2", "D2", "Second unique BM25"),
        ],
        vector_results=[
            _vector_hit("dup-1", "D1", "First Vector"),
            _vector_hit("dup-1", "D1", "Duplicate Vector ignored"),
            _vector_hit("v2", "D3", "Second unique Vector"),
        ],
    )
    hybrid = HybridRetriever(bm25, embedder, vector_store, rank_constant=60)

    results = hybrid.search("query", top_k=5)

    assert [r.chunk_id for r in results] == ["dup-1", "b2", "v2"]
    assert results[0].bm25_rank == 1
    assert results[0].vector_rank == 1
    assert results[0].rrf_score == pytest.approx(2.0 / 61.0)
    assert results[1].bm25_rank == 2
    assert results[2].vector_rank == 2


def test_retriever_and_embedding_error_handling() -> None:
    # 1. Embedder failure -> graceful fallback to BM25 results
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[_bm25_hit("b1", "D1", "BM25 fallback")],
    )
    embedder.embed_text.side_effect = OllamaConnectionError("Ollama down")
    hybrid = HybridRetriever(bm25, embedder, vector_store)

    res = hybrid.search("query")
    assert [r.chunk_id for r in res] == ["b1"]
    assert res[0].bm25_rank == 1
    assert res[0].vector_rank is None
    vector_store.search.assert_not_called()

    # 2. Invalid embedding vector -> graceful fallback to BM25
    embedder.embed_text.side_effect = None
    embedder.embed_text.return_value = [float("nan"), 0.1]
    res_bad_vec = hybrid.search("query")
    assert [r.chunk_id for r in res_bad_vec] == ["b1"]
    vector_store.search.assert_not_called()

    # 3. Vector store error -> graceful fallback to BM25
    embedder.embed_text.return_value = [0.1, 0.2]
    vector_store.search.side_effect = QdrantOperationError("Qdrant unavailable")
    res_vec_err = hybrid.search("query")
    assert [r.chunk_id for r in res_vec_err] == ["b1"]

    # 4. BM25 error -> graceful fallback to vector results
    bm25.search.side_effect = RuntimeError("BM25 failure")
    vector_store.search.side_effect = None
    vector_store.search.return_value = [_vector_hit("v1", "D2", "Vector fallback")]
    res_bm25_err = hybrid.search("query")
    assert [r.chunk_id for r in res_bm25_err] == ["v1"]
    assert res_bm25_err[0].bm25_rank is None
    assert res_bm25_err[0].vector_rank == 1

    # 5. Both fail -> empty list safely
    vector_store.search.side_effect = RuntimeError("Vector failure")
    assert hybrid.search("query") == []

    # 6. Invalid injected dependencies raise HybridValidationError
    with pytest.raises(HybridValidationError):
        HybridRetriever(None, embedder, vector_store)
    with pytest.raises(HybridValidationError):
        HybridRetriever(bm25, None, vector_store)
    with pytest.raises(HybridValidationError):
        HybridRetriever(bm25, embedder, None)


def test_strict_hybrid_reports_bm25_failure_by_component() -> None:
    bm25, embedder, vector_store = _make_mocks(
        vector_results=[_vector_hit("v1", "D2", "Vector result")],
    )
    bm25.search.side_effect = RuntimeError("private BM25 diagnostic")
    hybrid = HybridRetriever(
        bm25, embedder, vector_store, strict_component_errors=True
    )

    with pytest.raises(HybridComponentError) as exc:
        hybrid.search("query")

    assert exc.value.component == "bm25"
    assert exc.value.to_dict() == {
        "code": "hybrid_component_failed",
        "component": "bm25",
        "message": "Hybrid retrieval failed for the bm25 component.",
    }
    assert "private BM25 diagnostic" not in exc.value.to_dict()["message"]
    embedder.embed_text.assert_not_called()


def test_strict_hybrid_reports_vector_failure_by_component() -> None:
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[_bm25_hit("b1", "D1", "BM25 result")],
    )
    vector_store.search.side_effect = RuntimeError("private vector diagnostic")
    hybrid = HybridRetriever(
        bm25, embedder, vector_store, strict_component_errors=True
    )

    with pytest.raises(HybridComponentError) as exc:
        hybrid.search("query")

    assert exc.value.component == "vector"
    assert exc.value.to_dict()["code"] == "hybrid_component_failed"
    assert "private vector diagnostic" not in exc.value.to_dict()["message"]
    bm25.search.assert_called_once()
    embedder.embed_text.assert_called_once_with("query")


def test_strict_hybrid_preserves_successful_rrf_results() -> None:
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[_bm25_hit("shared", "D1", "Shared result")],
        vector_results=[_vector_hit("shared", "D1", "Shared result")],
    )
    hybrid = HybridRetriever(
        bm25, embedder, vector_store, strict_component_errors=True
    )

    results = hybrid.search("query")

    assert len(results) == 1
    assert results[0].chunk_id == "shared"
    assert results[0].bm25_rank == 1
    assert results[0].vector_rank == 1
    assert results[0].rrf_score == pytest.approx(2.0 / 61.0)


def test_deterministic_tie_breaking() -> None:
    # Exact RRF score ties:
    # chunk-z (BM25 rank 1) and chunk-a (Vector rank 1) -> both score 1/61
    # chunk-m (BM25 rank 2) and chunk-b (Vector rank 2) -> both score 1/62
    bm25, embedder, vector_store = _make_mocks(
        bm25_results=[
            _bm25_hit("chunk-z", "DZ", "BM25 rank 1"),
            _bm25_hit("chunk-m", "DM", "BM25 rank 2"),
        ],
        vector_results=[
            _vector_hit("chunk-a", "DA", "Vector rank 1"),
            _vector_hit("chunk-b", "DB", "Vector rank 2"),
        ],
    )
    hybrid = HybridRetriever(bm25, embedder, vector_store)

    first = hybrid.search("tie query", top_k=4)
    second = hybrid.search("tie query", top_k=4)

    assert first == second
    assert [r.chunk_id for r in first] == [
        "chunk-z",
        "chunk-a",
        "chunk-m",
        "chunk-b",
    ]

    # When best rank & source also tie (e.g. two BM25-only vs vector-only or shared symmetric),
    # symmetric tie: (bm25=1, vec=2) vs (bm25=2, vec=1) -> same rrf_score & best_rank=1,
    # broken deterministically by bm25_rank then chunk_id.
    bm25_sym, embedder_sym, vector_sym = _make_mocks(
        bm25_results=[
            _bm25_hit("c-second-vec-first", "D1", "Doc 1"),
            _bm25_hit("c-bm25-first", "D2", "Doc 2"),
        ],
        vector_results=[
            _vector_hit("c-bm25-first", "D2", "Doc 2"),
            _vector_hit("c-second-vec-first", "D1", "Doc 1"),
        ],
    )
    # Adjust so c-second-vec-first is (bm25=2, vec=1) and c-bm25-first is (bm25=1, vec=2)
    bm25_sym.search.return_value = [
        _bm25_hit("c-bm25-first", "D2", "Doc 2"),
        _bm25_hit("c-second-vec-first", "D1", "Doc 1"),
    ]
    vector_sym.search.return_value = [
        _vector_hit("c-second-vec-first", "D1", "Doc 1"),
        _vector_hit("c-bm25-first", "D2", "Doc 2"),
    ]
    sym_hybrid = HybridRetriever(bm25_sym, embedder_sym, vector_sym)
    sym_res = sym_hybrid.search("sym", top_k=2)
    assert sym_res[0].rrf_score == pytest.approx(sym_res[1].rrf_score)
    assert [r.chunk_id for r in sym_res] == [
        "c-bm25-first",
        "c-second-vec-first",
    ]

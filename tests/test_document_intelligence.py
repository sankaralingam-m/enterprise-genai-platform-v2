"""Unit tests for metadata-aware scoring and version/conflict detection."""

from __future__ import annotations

import pytest

from retrieval.document_intelligence import (
    ConflictWarning,
    DocumentIntelligence,
    DocumentIntelligenceConfig,
    DocumentIntelligenceReport,
    DocumentIntelligenceValidationError,
    ScoredDocumentResult,
    parse_effective_date,
    parse_status,
    parse_version,
)
from retrieval.hybrid_retriever import HybridSearchResult
from retrieval.reranker import RerankedResult


def _hybrid_result(
    chunk_id: str,
    *,
    document_id: str = "HR-001",
    department: str = "HR",
    title: str = "Annual Leave Policy",
    version: object = "1.0",
    status: object = "active",
    effective_date: object = "2026-01-01",
    rrf_score: float = 0.03,
    content: str = "Policy content.",
) -> HybridSearchResult:
    return HybridSearchResult(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        metadata={
            "chunk_id": chunk_id,
            "document_id": document_id,
            "department": department,
            "title": title,
            "version": version,
            "status": status,
            "effective_date": effective_date,
            "classification": "Internal",
        },
        bm25_rank=1,
        vector_rank=2,
        rrf_score=rrf_score,
    )


def _reranked_result(
    chunk_id: str,
    *,
    document_id: str = "HR-001",
    department: str = "HR",
    title: str = "Annual Leave Policy",
    version: object = "1.0",
    status: object = "active",
    effective_date: object = "2026-01-01",
    original_score: float = 0.03,
    lexical_score: float = 0.8,
    rerank_score: float = 0.85,
    content: str = "Policy content.",
) -> RerankedResult:
    return RerankedResult(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        metadata={
            "chunk_id": chunk_id,
            "document_id": document_id,
            "department": department,
            "title": title,
            "version": version,
            "status": status,
            "effective_date": effective_date,
            "classification": "Internal",
        },
        original_score=original_score,
        lexical_score=lexical_score,
        rerank_score=rerank_score,
        bm25_rank=1,
        vector_rank=1,
    )


def test_accepts_hybrid_and_reranked_results_preserving_original_fields() -> None:
    hybrid_item = _hybrid_result("h1", document_id="FIN-001", rrf_score=0.032)
    reranked_item = _reranked_result(
        "r1",
        document_id="HR-001",
        original_score=0.030,
        lexical_score=0.75,
        rerank_score=0.80,
    )

    intel = DocumentIntelligence()
    report = intel.evaluate([hybrid_item, reranked_item])

    assert isinstance(report, DocumentIntelligenceReport)
    assert report.metadata_conflict_only is True
    assert len(report.results) == 2

    by_id = {item.chunk_id: item for item in report.results}

    h_out = by_id["h1"]
    assert isinstance(h_out, ScoredDocumentResult)
    assert h_out.document_id == "FIN-001"
    assert h_out.rrf_score == pytest.approx(0.032)
    assert h_out.original_score == pytest.approx(0.032)
    assert h_out.rerank_score is None
    assert h_out.bm25_rank == 1
    assert h_out.vector_rank == 2
    assert h_out.adjusted_score != h_out.rrf_score

    r_out = by_id["r1"]
    assert r_out.document_id == "HR-001"
    assert r_out.original_score == pytest.approx(0.030)
    assert r_out.rerank_score == pytest.approx(0.80)
    assert r_out.lexical_score == pytest.approx(0.75)
    assert r_out.adjusted_score != r_out.rerank_score
    assert r_out.metadata["classification"] == "Internal"


def test_status_priority_active_over_draft_over_archived() -> None:
    candidates = [
        _reranked_result(
            "c-archived",
            document_id="HR-001",
            status="archived",
            version="1.0",
            rerank_score=0.80,
        ),
        _reranked_result(
            "c-draft",
            document_id="HR-002",
            title="Draft Policy",
            status="draft",
            version="1.0",
            rerank_score=0.80,
        ),
        _reranked_result(
            "c-active",
            document_id="HR-003",
            title="Active Policy",
            status="active",
            version="1.0",
            rerank_score=0.80,
        ),
    ]

    intel = DocumentIntelligence()
    report = intel.evaluate(candidates)

    assert [r.chunk_id for r in report.results] == [
        "c-active",
        "c-draft",
        "c-archived",
    ]
    assert (
        report.results[0].metadata_score
        > report.results[1].metadata_score
        > report.results[2].metadata_score
    )
    assert (
        report.results[0].adjusted_score
        > report.results[1].adjusted_score
        > report.results[2].adjusted_score
    )
    # Original rerank scores remain untouched
    assert all(r.rerank_score == pytest.approx(0.80) for r in report.results)


def test_version_comparison_1_10_versus_1_9_and_recency_secondary_signal() -> None:
    assert parse_version("1.10") == (1, 10)
    assert parse_version("1.9") == (1, 9)
    assert parse_version("1.10") > parse_version("1.9")  # type: ignore[operator]
    assert parse_version("v2.0") == (2,)

    candidates = [
        _reranked_result(
            "c-v1-9",
            document_id="POL-1",
            version="1.9",
            status="active",
            effective_date="2026-01-01",
            rerank_score=0.80,
        ),
        _reranked_result(
            "c-v1-10",
            document_id="POL-1",
            version="1.10",
            status="active",
            effective_date="2026-01-01",
            rerank_score=0.80,
        ),
    ]

    intel = DocumentIntelligence()
    report = intel.evaluate(candidates)

    assert [r.chunk_id for r in report.results] == ["c-v1-10", "c-v1-9"]
    assert report.results[0].parsed_version == (1, 10)
    assert report.results[1].parsed_version == (1, 9)
    assert report.results[0].adjusted_score > report.results[1].adjusted_score

    # Equal version and status, newer effective_date wins as secondary signal
    date_candidates = [
        _reranked_result(
            "c-older-date",
            document_id="POL-2",
            version="1.0",
            status="active",
            effective_date="2025-01-01",
            rerank_score=0.80,
        ),
        _reranked_result(
            "c-newer-date",
            document_id="POL-3",
            title="Newer Policy",
            version="1.0",
            status="active",
            effective_date="2026-06-01",
            rerank_score=0.80,
        ),
    ]
    date_report = intel.evaluate(date_candidates)
    assert [r.chunk_id for r in date_report.results] == [
        "c-newer-date",
        "c-older-date",
    ]


def test_configurable_weights_top_k_and_exact_math() -> None:
    # Single active candidate with version="1.0" and valid effective_date:
    # norm_base = 1.0, st_score = 1.0, ver_score = 1.0, rec_score = 1.0
    # metadata_score = 1.0, adjusted_score = 1.0
    # Second candidate: archived (0.15), version="1.0" (0.5 after 2.0), older date (0.2)
    # base_score = 0.5 / 1.0 = 0.5
    candidates = [
        _reranked_result(
            "c-best",
            document_id="D1",
            status="active",
            version="2.0",
            effective_date="2026-06-01",
            rerank_score=1.0,
        ),
        _reranked_result(
            "c-old",
            document_id="D2",
            title="Other",
            status="archived",
            version="1.0",
            effective_date="2025-06-01",
            rerank_score=0.5,
        ),
    ]
    config = DocumentIntelligenceConfig(
        top_k=1,
        base_score_weight=0.70,
        metadata_weight=0.30,
        active_status_score=1.0,
        archived_status_score=0.15,
        status_subweight=0.70,
        version_subweight=0.15,
        recency_subweight=0.15,
    )
    intel = DocumentIntelligence(config=config)

    top_one = intel.evaluate(candidates)
    assert len(top_one.results) == 1
    assert top_one.results[0].chunk_id == "c-best"
    assert top_one.results[0].metadata_score == pytest.approx(1.0)
    assert top_one.results[0].adjusted_score == pytest.approx(1.0)

    all_res = intel.evaluate(candidates, top_k=5)
    assert len(all_res.results) == 2
    # c-old: st=0.15, ver=0.5 (rank 1 of 2), rec=0.2 -> meta = 0.7*0.15 + 0.15*0.5 + 0.15*0.2 = 0.21
    # adjusted = 0.7*0.5 + 0.3*0.21 = 0.413
    assert all_res.results[1].metadata_score == pytest.approx(0.21)
    assert all_res.results[1].adjusted_score == pytest.approx(0.413)

    with pytest.raises(DocumentIntelligenceValidationError):
        DocumentIntelligenceConfig(top_k=0)
    with pytest.raises(DocumentIntelligenceValidationError):
        DocumentIntelligenceConfig(base_score_weight=0.0, metadata_weight=0.0)
    with pytest.raises(DocumentIntelligenceValidationError):
        DocumentIntelligenceConfig(active_status_score=1.5)
    with pytest.raises(DocumentIntelligenceValidationError):
        DocumentIntelligenceConfig(status_subweight=0.0, version_subweight=0.0, recency_subweight=0.0)
    with pytest.raises(DocumentIntelligenceValidationError):
        intel.evaluate(candidates, top_k=0)


def test_detects_version_active_title_and_lifecycle_conflicts() -> None:
    candidates = [
        # Multiple active versions of HR-001 (1.0 and 2.0)
        _hybrid_result(
            "c1",
            document_id="HR-001",
            department="HR",
            title="Annual Leave Policy",
            version="1.0",
            status="active",
        ),
        _hybrid_result(
            "c2",
            document_id="HR-001",
            department="HR",
            title="Annual Leave Policy",
            version="2.0",
            status="active",
        ),
        # Title collision in HR department with different document_id + draft status
        _hybrid_result(
            "c3",
            document_id="HR-099",
            department="hr",
            title="annual leave policy",
            version="1.0",
            status="draft",
        ),
        # Archived version of FIN-001 alongside active FIN-001
        _hybrid_result(
            "c4",
            document_id="FIN-001",
            department="Finance",
            title="Expense Policy",
            version="1.0",
            status="archived",
        ),
        _hybrid_result(
            "c5",
            document_id="FIN-001",
            department="Finance",
            title="Expense Policy",
            version="2.0",
            status="active",
        ),
    ]

    intel = DocumentIntelligence()
    report = intel.evaluate(candidates, top_k=2)

    # Conflict detection inspects all candidates even when top_k slices output
    assert len(report.results) == 2
    assert report.has_conflicts is True
    assert report.metadata_conflict_only is True

    warning_types = {w.conflict_type for w in report.warnings}
    assert warning_types == {
        "multiple_versions_same_document",
        "multiple_active_versions",
        "title_collision_in_department",
        "draft_result_present",
        "archived_result_present",
    }

    for warning in report.warnings:
        assert isinstance(warning, ConflictWarning)
        assert warning.is_metadata_only is True
        assert "semantic" not in warning.message.lower()
        assert "contradiction" not in warning.message.lower()

    active_conflicts = [
        w for w in report.warnings if w.conflict_type == "multiple_active_versions"
    ]
    assert len(active_conflicts) == 1
    assert active_conflicts[0].document_ids == ("HR-001",)
    assert active_conflicts[0].chunk_ids == ("c1", "c2")

    title_conflicts = [
        w for w in report.warnings if w.conflict_type == "title_collision_in_department"
    ]
    assert len(title_conflicts) == 1
    assert title_conflicts[0].document_ids == ("HR-001", "HR-099")


def test_missing_malformed_and_inconsistent_metadata_handled_safely() -> None:
    assert parse_status(None) == "unknown"
    assert parse_status("Deprecated") == "unknown"
    assert parse_version("not-a-version") is None
    assert parse_version(True) is None
    assert parse_effective_date("2026-02-30") is None
    assert parse_effective_date("bad-date") is None

    intel = DocumentIntelligence()
    assert intel.evaluate([]).results == []
    assert intel.evaluate(None).results == []
    assert intel.evaluate("invalid").results == []

    mixed_candidates = [
        None,
        "bad-entry",
        {"document_id": "BAD", "content": "missing chunk_id"},
        {"chunk_id": "bad-content", "content": 123},
        {
            "chunk_id": "missing-meta",
            "content": "Valid chunk with missing metadata",
            "rrf_score": float("nan"),
        },
        {
            "chunk_id": "malformed-meta",
            "document_id": "DOC-X",
            "content": "Chunk with malformed metadata",
            "metadata": {
                "status": "Legacy",
                "version": "vNext",
                "effective_date": "2026-99-99",
                "department": 123,
                "title": None,
            },
            "rerank_score": 0.6,
        },
        # Duplicate chunk_id keeps higher base score (0.9 > 0.2)
        {"chunk_id": "dup", "content": "Duplicate", "rrf_score": 0.2},
        {"chunk_id": "dup", "content": "Duplicate", "rrf_score": 0.9},
    ]

    report = intel.evaluate(mixed_candidates)
    assert len(report.results) == 3
    by_id = {r.chunk_id: r for r in report.results}
    assert by_id["missing-meta"].status == "unknown"
    assert by_id["missing-meta"].parsed_version is None
    assert by_id["missing-meta"].parsed_effective_date is None
    assert by_id["missing-meta"].original_score == pytest.approx(0.0)
    assert by_id["malformed-meta"].status == "unknown"
    assert by_id["dup"].original_score == pytest.approx(0.9)


def test_deterministic_ordering_across_runs_and_permutations() -> None:
    candidates = [
        _reranked_result("chunk-c", document_id="D3", rerank_score=0.75),
        _reranked_result("chunk-a", document_id="D1", rerank_score=0.75),
        _reranked_result("chunk-b", document_id="D2", rerank_score=0.75),
    ]

    intel = DocumentIntelligence()
    first = intel.evaluate(candidates)
    second = intel.evaluate(list(reversed(candidates)))

    assert first.results == second.results
    assert first.warnings == second.warnings
    assert [r.chunk_id for r in first.results] == [
        "chunk-a",
        "chunk-b",
        "chunk-c",
    ]

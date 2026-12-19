"""Unit tests for the reusable Okapi BM25 keyword retriever."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pytest

from retrieval.bm25_retriever import (
    DEFAULT_PROCESSED_CHUNKS_PATH,
    BM25Config,
    BM25Retriever,
    BM25SearchResult,
    BM25ValidationError,
    tokenize,
)


@dataclass
class _StubChunkObject:
    chunk_id: str
    document_id: str
    department: str
    status: str
    classification: str
    content: str

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "department": self.department,
            "status": self.status,
            "classification": self.classification,
            "content": self.content,
        }


def _sample_chunks() -> list[dict[str, object]]:
    return [
        {
            "chunk_id": "c-hr-1",
            "document_id": "HR-001",
            "department": "HR",
            "title": "Annual Leave Policy",
            "version": "1.0",
            "status": "active",
            "classification": "Internal",
            "effective_date": "2026-01-01",
            "source_path": "hr/hr-001.md",
            "chunk_index": 0,
            "total_chunks": 1,
            "word_count": 14,
            "content": (
                "# Annual Leave Policy Full-time employees accrue 18 working "
                "days of annual leave per calendar year."
            ),
        },
        {
            "chunk_id": "c-hr-2",
            "document_id": "HR-004",
            "department": "HR",
            "title": "Learning and Development Support",
            "version": "1.0",
            "status": "active",
            "classification": "Internal",
            "effective_date": "2026-01-01",
            "source_path": "hr/hr-004.md",
            "chunk_index": 0,
            "total_chunks": 1,
            "word_count": 12,
            "content": (
                "Employees may request up to INR 30,000 per year for "
                "reimbursement of training."
            ),
        },
        {
            "chunk_id": "c-fin-1",
            "document_id": "FIN-001",
            "department": "Finance",
            "title": "Employee Expense Reimbursement",
            "version": "1.0",
            "status": "active",
            "classification": "Confidential",
            "effective_date": "2026-01-01",
            "source_path": "finance/fin-001.md",
            "chunk_index": 0,
            "total_chunks": 1,
            "word_count": 16,
            "content": (
                "Expense reimbursement claims require itemised receipts. "
                "Expense reimbursement above INR 25,000 needs Finance approval."
            ),
        },
        {
            "chunk_id": "c-fin-2",
            "document_id": "FIN-002",
            "department": "Finance",
            "title": "Purchase Invoice Processing",
            "version": "1.0",
            "status": "archived",
            "classification": "Internal",
            "effective_date": "2025-01-01",
            "source_path": "finance/fin-002.md",
            "chunk_index": 0,
            "total_chunks": 1,
            "word_count": 11,
            "content": (
                "Finance performs a three-way match for purchase-order "
                "invoices before supplier payment."
            ),
        },
    ]


def test_tokenize_normalizes_punctuation_case_and_numbers() -> None:
    assert tokenize("# Annual Leave Policy: INR 30,000 & three-way!") == [
        "annual",
        "leave",
        "policy",
        "inr",
        "30000",
        "three",
        "way",
    ]
    assert tokenize("   --- !!! ") == []
    assert tokenize("") == []


def test_exact_keyword_match_and_result_structure() -> None:
    retriever = BM25Retriever(_sample_chunks())

    results = retriever.search("30000")

    assert len(results) == 1
    match = results[0]
    assert isinstance(match, BM25SearchResult)
    assert match.chunk_id == "c-hr-2"
    assert match.document_id == "HR-004"
    assert "30,000" in match.content
    assert match.metadata["department"] == "HR"
    assert match.metadata["status"] == "active"
    assert match.metadata["classification"] == "Internal"
    assert match.score > 0.0

    as_dict = match.to_dict()
    assert set(as_dict.keys()) == {
        "chunk_id",
        "document_id",
        "content",
        "metadata",
        "score",
    }


def test_ranking_prefers_higher_term_frequency_and_more_query_terms() -> None:
    chunks = [
        {
            "chunk_id": "low-tf",
            "document_id": "DOC-1",
            "content": "Policy overview for travel expense and general rules.",
        },
        {
            "chunk_id": "high-tf",
            "document_id": "DOC-2",
            "content": (
                "Expense policy: expense claims and expense receipts "
                "must follow expense guidelines."
            ),
        },
        {
            "chunk_id": "both-terms",
            "document_id": "DOC-3",
            "content": (
                "Reimbursement policy for travel expense claims with "
                "approved expense receipts and reimbursement forms."
            ),
        },
    ]
    retriever = BM25Retriever(chunks)

    results = retriever.search("expense reimbursement")

    assert [r.chunk_id for r in results] == [
        "both-terms",
        "high-tf",
        "low-tf",
    ]
    assert results[0].score > results[1].score > results[2].score


def test_configurable_k1_and_b_parameters_affect_scoring() -> None:
    chunks = [
        {
            "chunk_id": "short-single",
            "document_id": "D1",
            "content": "audit policy",
        },
        {
            "chunk_id": "short-double",
            "document_id": "D2",
            "content": "audit audit",
        },
        {
            "chunk_id": "long-single",
            "document_id": "D3",
            "content": (
                "audit compliance standard operating procedure review "
                "documentation archive governance record"
            ),
        },
    ]

    low_k1 = BM25Retriever(chunks, k1=0.2, b=0.75)
    high_k1 = BM25Retriever(chunks, k1=2.0, b=0.75)

    low_scores = {r.chunk_id: r.score for r in low_k1.search("audit")}
    high_scores = {r.chunk_id: r.score for r in high_k1.search("audit")}

    low_tf_boost = low_scores["short-double"] / low_scores["short-single"]
    high_tf_boost = high_scores["short-double"] / high_scores["short-single"]
    assert high_tf_boost > low_tf_boost

    no_len_norm = BM25Retriever(chunks, k1=1.5, b=0.0)
    full_len_norm = BM25Retriever(chunks, k1=1.5, b=1.0)

    b0_scores = {r.chunk_id: r.score for r in no_len_norm.search("audit")}
    b1_scores = {r.chunk_id: r.score for r in full_len_norm.search("audit")}

    assert math.isclose(b0_scores["short-single"], b0_scores["long-single"])
    assert b1_scores["short-single"] > b1_scores["long-single"]


def test_invalid_bm25_configuration_raises_validation_error() -> None:
    with pytest.raises(BM25ValidationError):
        BM25Config(k1=-0.1)
    with pytest.raises(BM25ValidationError):
        BM25Config(k1=float("nan"))
    with pytest.raises(BM25ValidationError):
        BM25Config(b=-0.01)
    with pytest.raises(BM25ValidationError):
        BM25Config(b=1.2)
    with pytest.raises(BM25ValidationError):
        BM25Config(b=True)  # type: ignore[arg-type]
    with pytest.raises(BM25ValidationError):
        BM25Config(top_k=0)


def test_top_k_limits_and_validation() -> None:
    chunks = [
        {"chunk_id": f"c{i}", "document_id": f"D{i}", "content": "policy " * (i + 1)}
        for i in range(6)
    ]

    default_limited = BM25Retriever(chunks, top_k=2)
    assert len(default_limited.search("policy")) == 2
    assert len(default_limited.search("policy", top_k=4)) == 4
    assert len(default_limited.search("policy", top_k=20)) == 6

    with pytest.raises(BM25ValidationError):
        default_limited.search("policy", top_k=0)
    with pytest.raises(BM25ValidationError):
        default_limited.search("policy", top_k=-2)
    with pytest.raises(BM25ValidationError):
        default_limited.search("policy", top_k=True)  # type: ignore[arg-type]


def test_metadata_filters_for_department_status_and_classification() -> None:
    retriever = BM25Retriever(_sample_chunks())

    hr_only = retriever.search("reimbursement", department="hr")
    assert [r.chunk_id for r in hr_only] == ["c-hr-2"]

    finance_active = retriever.search(
        "finance",
        department="Finance",
        status="active",
    )
    assert [r.chunk_id for r in finance_active] == ["c-fin-1"]

    confidential = retriever.search(
        "reimbursement",
        classification="Confidential",
    )
    assert [r.chunk_id for r in confidential] == ["c-fin-1"]

    archived_internal = retriever.search(
        "finance",
        status="archived",
        classification="Internal",
    )
    assert [r.chunk_id for r in archived_internal] == ["c-fin-2"]

    no_match = retriever.search("finance", department="Legal")
    assert no_match == []

    with pytest.raises(BM25ValidationError):
        retriever.search("finance", department="   ")
    with pytest.raises(BM25ValidationError):
        retriever.search("finance", status="")
    with pytest.raises(BM25ValidationError):
        retriever.search("finance", classification=" ")


def test_empty_query_and_empty_corpus_return_empty_safely() -> None:
    retriever = BM25Retriever(_sample_chunks())
    assert retriever.search("") == []
    assert retriever.search("   \n\t  ") == []
    assert retriever.search("!!!---###") == []
    assert retriever.search(None) == []  # type: ignore[arg-type]
    assert retriever.search("nonexistentkeywordxyz") == []

    empty_retriever = BM25Retriever([])
    assert empty_retriever.corpus_size == 0
    assert empty_retriever.average_doc_length == 0.0
    assert empty_retriever.search("annual leave") == []

    none_retriever = BM25Retriever(None)
    assert none_retriever.corpus_size == 0
    assert none_retriever.search("annual leave") == []


def test_malformed_chunks_are_skipped_safely_and_objects_supported() -> None:
    malformed_and_valid = [
        None,
        "not-a-chunk",
        123,
        {"document_id": "BAD-1", "content": "missing chunk id"},
        {"chunk_id": "   ", "document_id": "BAD-2", "content": "blank id"},
        {"chunk_id": "bad-content-none", "document_id": "BAD-3", "content": None},
        {"chunk_id": "bad-content-int", "document_id": "BAD-4", "content": 42},
        {"chunk_id": "bad-content-punct", "document_id": "BAD-5", "content": "---"},
        {
            "chunk_id": "valid-dict",
            "content": "Emergency escalation procedure for security incidents.",
            "department": 999,
            "status": None,
        },
        # Duplicate chunk_id should be ignored deterministically
        {
            "chunk_id": "valid-dict",
            "content": "Duplicate chunk id content",
        },
        _StubChunkObject(
            chunk_id="valid-obj",
            document_id="SEC-001",
            department="Security",
            status="active",
            classification="Restricted",
            content="Security incident escalation and containment checklist.",
        ),
    ]

    retriever = BM25Retriever(malformed_and_valid)

    assert retriever.corpus_size == 2
    assert retriever.skipped_count == 9

    results = retriever.search("security escalation")
    assert {r.chunk_id for r in results} == {"valid-dict", "valid-obj"}

    # Chunk with invalid non-string department metadata should not match a dept filter.
    filtered = retriever.search("security escalation", department="Security")
    assert [r.chunk_id for r in filtered] == ["valid-obj"]


def test_deterministic_ranking_across_runs_and_input_permutations() -> None:
    base_chunks = [
        {
            "chunk_id": "chunk-b",
            "document_id": "DOC-B",
            "content": "quarterly compliance review checklist",
        },
        {
            "chunk_id": "chunk-a",
            "document_id": "DOC-A",
            "content": "quarterly compliance review checklist",
        },
        {
            "chunk_id": "chunk-c",
            "document_id": "DOC-C",
            "content": "quarterly review",
        },
    ]

    r1 = BM25Retriever(base_chunks)
    r2 = BM25Retriever(list(reversed(base_chunks)))

    res1_first = r1.search("quarterly compliance review")
    res1_second = r1.search("quarterly compliance review")
    res2_first = r2.search("quarterly compliance review")

    assert [r.chunk_id for r in res1_first] == ["chunk-a", "chunk-b", "chunk-c"]
    assert res1_first == res1_second
    assert [r.chunk_id for r in res2_first] == [r.chunk_id for r in res1_first]
    assert [r.score for r in res2_first] == pytest.approx(
        [r.score for r in res1_first]
    )


def test_from_json_file_reads_processed_chunks_and_handles_invalid_files(
    tmp_path: Path,
) -> None:
    retriever = BM25Retriever.from_json_file(DEFAULT_PROCESSED_CHUNKS_PATH)

    assert retriever.corpus_size > 0
    leave_results = retriever.search("annual leave 18 working days", top_k=3)
    assert leave_results
    assert leave_results[0].document_id == "HR-001"

    invoice_results = retriever.search(
        "three-way match purchase-order invoices",
        department="Finance",
        top_k=3,
    )
    assert invoice_results
    assert invoice_results[0].document_id == "FIN-002"

    missing_file = tmp_path / "does_not_exist.json"
    with pytest.raises(BM25ValidationError):
        BM25Retriever.from_json_file(missing_file)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(BM25ValidationError):
        BM25Retriever.from_json_file(bad_json)

    list_json = tmp_path / "list_chunks.json"
    list_json.write_text(
        json.dumps([{"chunk_id": "x1", "document_id": "D1", "content": "alpha beta"}]),
        encoding="utf-8",
    )
    list_retriever = BM25Retriever.from_json_file(list_json)
    assert list_retriever.corpus_size == 1
    assert list_retriever.search("alpha")[0].chunk_id == "x1"

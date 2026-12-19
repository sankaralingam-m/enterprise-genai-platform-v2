"""Focused, offline unit tests for evaluation dataset, metric, and report logic."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone

import pytest

import evaluation.runner as evaluation_runner
from evaluation.dataset import GroundTruthValidationError, load_and_prepare_ground_truth
from evaluation.metrics import (
    MetricInputError,
    compute_ranking_metrics,
    deduplicate_document_ids,
    document_ranking_from_chunks,
    summarize_unanswerable_rankings,
)
from evaluation.reporting import to_json_text, to_markdown, write_report_files
from retrieval.bm25_retriever import BM25SearchResult
from retrieval.hybrid_retriever import HybridComponentError
from retrieval.reranker import Reranker as RealReranker
from storage.qdrant_store import SearchResult


FIELDS = [
    "question_id", "question", "reference_answer", "answerable",
    "expected_source_document_id", "department", "difficulty",
]


def _write_dataset(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _row(question_id, question="What is leave?", *, answerable="true", source="HR-001", department="HR"):
    return {
        "question_id": question_id,
        "question": question,
        "reference_answer": "See policy.",
        "answerable": answerable,
        "expected_source_document_id": source,
        "department": department,
        "difficulty": "easy",
    }


def test_question_deduplication_normalization_and_consistency(tmp_path):
    path = tmp_path / "truth.csv"
    _write_dataset(path, [
        _row("q1", "  WHAT is   leave? "),
        _row("q2", "what is leave?"),
    ])
    dataset = load_and_prepare_ground_truth(path, {"HR-001"})
    assert dataset.total_source_rows == 2
    assert dataset.unique_question_count == 1
    assert dataset.available_questions[0].source_row_count == 2
    assert dataset.available_questions[0].question_ids == ("q1", "q2")


@pytest.mark.parametrize("changed", [
    {"answerable": "false"},
    {"department": "Finance"},
    {"source": "HR-002"},
])
def test_inconsistent_repeated_question_is_never_silently_discarded(tmp_path, changed):
    path = tmp_path / "truth.csv"
    second = _row("q2", "WHAT is leave?")
    field = {"source": "expected_source_document_id"}.get(next(iter(changed)), next(iter(changed)))
    second[field] = next(iter(changed.values()))
    _write_dataset(path, [_row("q1"), second])
    with pytest.raises(GroundTruthValidationError, match="Inconsistent"):
        load_and_prepare_ground_truth(path, {"HR-001", "HR-002"})


def test_available_and_unavailable_sources_are_reported_by_rows_and_documents(tmp_path):
    path = tmp_path / "truth.csv"
    _write_dataset(path, [
        _row("a1", answerable="true", source="HR-001"),
        _row("a2", answerable="true", source="HR-001"),
        _row("u1", "Can this be answered?", answerable="false", source="HR-001"),
        _row("x1", "Unavailable source question", source="IT-001"),
        _row("x2", "Unavailable source question", source="IT-001"),
    ])
    data = load_and_prepare_ground_truth(path, {"HR-001"})
    assert data.total_source_rows == 5
    assert data.available_questions[0].source_row_count == 2
    assert len(data.available_answerable_questions) == 1
    assert len(data.available_unanswerable_questions) == 1
    assert data.excluded_rows_count == 2
    assert data.unavailable_document_ids == ("IT-001",)


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    score: float = 1.0


def test_document_level_ranking_deduplicates_chunks_and_keeps_first_rank():
    ranked = document_ranking_from_chunks([
        Chunk("c1", "DOC-A", 0.8),
        Chunk("c2", "DOC-A", 0.7),
        Chunk("c3", "DOC-B", 0.6),
    ])
    assert [item["document_id"] for item in ranked] == ["DOC-A", "DOC-B"]
    assert [item["rank"] for item in ranked] == [1, 2]
    assert ranked[0]["chunk_ids"] == ["c1", "c2"]
    assert deduplicate_document_ids(["DOC-A", "DOC-A", "DOC-B"]) == ["DOC-A", "DOC-B"]


def test_recall_precision_and_mrr_are_document_level_and_correct():
    scores = compute_ranking_metrics(
        ["A", "B", "C"],
        [["X", "A", "A", "B"], ["B"], []],
        (1, 3),
    )
    assert scores["1"] == {"recall": pytest.approx(1 / 3), "precision": pytest.approx(1 / 3), "mrr": pytest.approx(1 / 3)}
    # Deduped first ranking is X,A,B so A is rank 2; B ranks first in query 2.
    assert scores["3"]["recall"] == pytest.approx(2 / 3)
    assert scores["3"]["precision"] == pytest.approx(2 / 9)
    assert scores["3"]["mrr"] == pytest.approx((1 / 2 + 1) / 3)


def test_empty_rankings_score_zero_and_unanswerable_is_not_a_success_metric():
    scores = compute_ranking_metrics(["A"], [[]], (1, 5))
    assert scores["1"] == {"recall": 0.0, "precision": 0.0, "mrr": 0.0}
    assert scores["5"] == {"recall": 0.0, "precision": 0.0, "mrr": 0.0}
    # Retrieving the expected source on an unanswerable item is only observed as
    # retrieval behavior; it produces no answerability or abstention score.
    observed = summarize_unanswerable_rankings([["A"], []])
    assert observed["queries_with_any_retrieval"] == 1
    assert observed["retrieval_any_document_rate"] == 0.5
    assert observed["abstention_metrics"] is None


def test_invalid_metric_lengths_ids_and_records_raise():
    with pytest.raises(MetricInputError, match="equal lengths"):
        compute_ranking_metrics(["A"], [], (1,))
    with pytest.raises(MetricInputError, match="positive integer"):
        compute_ranking_metrics(["A"], [[]], (0,))
    with pytest.raises(MetricInputError, match="document ID"):
        compute_ranking_metrics(["A"], [[None]], (1,))
    with pytest.raises(MetricInputError, match="chunk_id"):
        document_ranking_from_chunks([{"document_id": "DOC-A"}])


def test_report_json_markdown_and_timestamped_writes(tmp_path):
    report = {
        "run_timestamp_utc": "2026-01-01T00:00:00+00:00",
        "elapsed_seconds": 1.25,
        "dataset": {
            "sha256": "abc", "total_source_rows": 2, "unique_question_count": 1,
            "unique_answerable_question_count": 1, "unique_unanswerable_question_count": 0,
            "available_document_count": 1, "available_unique_question_count": 1,
            "available_source_row_count": 2, "available_rows_with_source_title_verbatim": 2,
            "available_answerable_question_count": 1, "available_unanswerable_question_count": 0,
            "excluded_rows_count": 0, "unavailable_document_ids": [],
        },
        "retrieval_configuration": {"embedding_model": "nomic-embed-text", "embedding_dimensions": 768, "k_values": [1], "candidate_k": 10},
        "metrics": {"bm25": {
            "answerable": {"1": {"recall": 1.0, "precision": 1.0, "mrr": 1.0}},
            "unanswerable": {"question_count": 0, "queries_with_any_retrieval": 0, "retrieval_any_document_rate": 0.0},
        }},
        "known_benchmark_limitations": ["title leakage"],
    }
    assert json.loads(to_json_text(report))["dataset"]["sha256"] == "abc"
    assert "Precision@K" in to_markdown(report)
    stamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    json_path, markdown_path = write_report_files(report, tmp_path, timestamp=stamp)
    assert json.loads(json_path.read_text(encoding="utf-8"))["dataset"]["sha256"] == "abc"
    assert "title leakage" in markdown_path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_report_files(report, tmp_path, timestamp=stamp)


def _runner_inputs(tmp_path):
    truth = tmp_path / "truth.csv"
    _write_dataset(truth, [
        _row("q1", "What is leave policy?", source="DOC-A"),
    ])
    chunks = tmp_path / "chunks.json"
    chunks.write_text(json.dumps({"chunks": [
        {"chunk_id": "chunk-a", "document_id": "DOC-A", "content": "leave policy leave policy"},
        {"chunk_id": "chunk-b", "document_id": "DOC-B", "content": "other material"},
    ]}), encoding="utf-8")
    return truth, chunks


def _install_offline_runner_fakes(monkeypatch, *, fail_bm25_call=None, fail_vector_call=None):
    state = {"bm25_calls": 0, "vector_calls": 0, "embed_calls": [], "rerank_calls": []}

    class FakeEmbedder:
        model = "offline-test-embedder"

        def __init__(self, **kwargs):
            pass

        def embed_text(self, text):
            state["embed_calls"].append(text)
            return [1.0, 2.0]

    class FakeBM25:
        def __init__(self, chunks):
            self.chunks = chunks

        def search(self, query, top_k=5, **kwargs):
            state["bm25_calls"] += 1
            if state["bm25_calls"] == fail_bm25_call:
                raise RuntimeError("offline simulated BM25 failure")
            return [BM25SearchResult(
                chunk_id="chunk-a", document_id="DOC-A", content="leave policy leave policy",
                metadata={}, score=0.9,
            )]

    class FakeStore:
        def __init__(self, **kwargs):
            self.vector_size = kwargs["vector_size"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def search(self, vector, top_k=5, **kwargs):
            state["vector_calls"] += 1
            if state["vector_calls"] == fail_vector_call:
                raise RuntimeError("offline simulated vector failure")
            return [SearchResult(
                chunk_id="chunk-b", content="other material",
                metadata={"document_id": "DOC-B"}, score=0.8,
            )]

    class FakeIndexingPipeline:
        def __init__(self, embedder, vector_store, **kwargs):
            self.embedder = embedder
            self.vector_store = vector_store

        def index_chunks(self, chunks):
            return type("Report", (), {
                "successful_run": True, "failed_chunks": 0,
                "embedding_model": self.embedder.model, "vector_dimensions": 2,
            })()

    class SpyReranker:
        def __init__(self, top_k):
            self.delegate = RealReranker(top_k=top_k)

        def rerank(self, query, candidates, top_k=None):
            state["rerank_calls"].append((query, len(candidates)))
            return self.delegate.rerank(query, candidates, top_k=top_k)

    monkeypatch.setattr(evaluation_runner, "OllamaEmbedder", FakeEmbedder)
    monkeypatch.setattr(evaluation_runner, "BM25Retriever", FakeBM25)
    monkeypatch.setattr(evaluation_runner, "QdrantVectorStore", FakeStore)
    monkeypatch.setattr(evaluation_runner, "IndexingPipeline", FakeIndexingPipeline)
    monkeypatch.setattr(evaluation_runner, "Reranker", SpyReranker)
    return state


def test_runner_wires_all_strategies_and_invokes_reranker_offline(tmp_path, monkeypatch):
    truth, chunks = _runner_inputs(tmp_path)
    state = _install_offline_runner_fakes(monkeypatch)

    report = evaluation_runner.run_evaluation(
        ground_truth_path=truth, chunks_path=chunks, output_dir=None,
        k_values=(1,), candidate_k=2,
    )

    question = report["per_question_results"][0]
    assert set(question["strategies"]) == {"bm25", "vector", "hybrid", "hybrid_reranked"}
    assert question["strategies"]["bm25"]["ranked_document_ids"] == ["DOC-A"]
    assert question["strategies"]["vector"]["ranked_document_ids"] == ["DOC-B"]
    assert question["strategies"]["hybrid"]["ranked_document_ids"] == ["DOC-A", "DOC-B"]
    assert question["strategies"]["hybrid_reranked"]["ranked_document_ids"] == ["DOC-A", "DOC-B"]
    assert state["bm25_calls"] == 2  # direct BM25 and the BM25 half of hybrid
    assert state["vector_calls"] == 2  # direct vector and the vector half of hybrid
    assert len(state["embed_calls"]) == 3  # indexing probe, vector query, hybrid query
    assert state["rerank_calls"] == [("What is leave policy?", 2)]


@pytest.mark.parametrize(
    ("failed_component", "kwargs"),
    [
        ("bm25", {"fail_bm25_call": 2}),
        ("vector", {"fail_vector_call": 2}),
    ],
)
def test_runner_reports_hybrid_component_failures_instead_of_scoring_partial_results(
    tmp_path, monkeypatch, failed_component, kwargs,
):
    truth, chunks = _runner_inputs(tmp_path)
    _install_offline_runner_fakes(monkeypatch, **kwargs)

    with pytest.raises(HybridComponentError) as exc:
        evaluation_runner.run_evaluation(
            ground_truth_path=truth, chunks_path=chunks, output_dir=None,
            k_values=(1,), candidate_k=2,
        )

    assert exc.value.component == failed_component
    assert exc.value.to_dict()["code"] == "hybrid_component_failed"

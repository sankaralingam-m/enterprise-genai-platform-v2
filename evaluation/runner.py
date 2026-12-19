"""Run BM25, vector, hybrid, and hybrid-reranked evaluation on real results.

Run with ``python -m evaluation.runner`` from the project root. Vector indexing
uses a temporary Qdrant directory and never opens the persistent production path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from embeddings.indexing_pipeline import IndexingPipeline, load_processed_chunks
from embeddings.ollama_embedder import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaEmbedder,
)
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridComponentError, HybridRetriever
from retrieval.reranker import Reranker
from storage.qdrant_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_STORAGE_PATH,
    QdrantVectorStore,
)

from evaluation.dataset import GroundTruthQuestion, load_and_prepare_ground_truth
from evaluation.metrics import (
    compute_ranking_metrics,
    document_ranking_from_chunks,
    summarize_unanswerable_rankings,
)
from evaluation.reporting import METRIC_DEFINITIONS, write_report_files


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GROUND_TRUTH_PATH = PROJECT_ROOT / "data" / "evaluation" / "rag_qa_ground_truth_240.csv"
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "processed_chunks.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "reports"
DEFAULT_K_VALUES = (1, 3, 5)
STRATEGY_NAMES = ("bm25", "vector", "hybrid", "hybrid_reranked")
KNOWN_LIMITATIONS = [
    "Only 46 unique available-source questions are in this benchmark (23 answerable and 23 unanswerable).",
    "All 115 available-source ground-truth rows contain their expected source title verbatim in the question; title matching can inflate retrieval scores and does not demonstrate generalization.",
    "The source has 240 rows; 125 rows across 25 unavailable document IDs are excluded from retrieval scoring.",
    "Answerable retrieval metrics use one expected source document per question; chunk-level relevance labels are unavailable.",
    "Unanswerable questions are reported separately; retrieval of a document is not treated as successful answering.",
    "This retrieval pipeline does not implement answer generation or an established abstention policy, so answer-abstention metrics are unavailable.",
]


class EvaluationComponentError(RuntimeError):
    """Structured failure from an individual evaluation retrieval component."""

    def __init__(self, component: str, stage: str) -> None:
        self.component = component
        self.stage = stage
        self.code = "evaluation_component_failed"
        super().__init__(f"Evaluation {component} retrieval failed during {stage}.")

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "component": self.component,
            "stage": self.stage,
            "message": str(self),
        }


def _chunk_id(chunk: Any) -> str:
    value = chunk.get("chunk_id") if isinstance(chunk, dict) else getattr(chunk, "chunk_id", None)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Processed corpus contains a chunk without a valid chunk_id")
    return value.strip()


def _document_id(chunk: Any) -> str:
    value = chunk.get("document_id") if isinstance(chunk, dict) else getattr(chunk, "document_id", None)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Processed corpus contains a chunk without a valid document_id")
    return value.strip()


def _hit_score(chunk: Any) -> float | None:
    for name in ("score", "rrf_score", "rerank_score"):
        value = chunk.get(name) if isinstance(chunk, dict) else getattr(chunk, name, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _serialize_ranked_chunks(chunks: list[Any]) -> list[dict[str, Any]]:
    serialized = []
    for rank, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata") if isinstance(chunk, dict) else getattr(chunk, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = {}
        document_id = chunk.get("document_id") if isinstance(chunk, dict) else getattr(chunk, "document_id", None)
        if not isinstance(document_id, str) or not document_id.strip():
            document_id = metadata.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Retrieved chunk contains no valid document_id")
        serialized.append({
            "chunk_rank": rank,
            "chunk_id": _chunk_id(chunk),
            "document_id": document_id.strip(),
            "score": _hit_score(chunk),
        })
    return serialized


def _evaluate_question(
    question: GroundTruthQuestion,
    bm25: BM25Retriever,
    embedder: OllamaEmbedder,
    vector_store: QdrantVectorStore,
    hybrid: HybridRetriever,
    reranker: Reranker,
    candidate_k: int,
) -> dict[str, Any]:
    text = question.question
    try:
        bm25_results = bm25.search(text, top_k=candidate_k)
    except Exception as exc:
        raise EvaluationComponentError("bm25", "keyword search") from exc
    try:
        vector = embedder.embed_text(text)
    except Exception as exc:
        raise EvaluationComponentError("vector", "query embedding") from exc
    try:
        vector_results = vector_store.search(vector, top_k=candidate_k)
    except Exception as exc:
        raise EvaluationComponentError("vector", "Qdrant search") from exc
    raw_results = {"bm25": bm25_results, "vector": vector_results}
    hybrid_results = hybrid.search(text, top_k=candidate_k)
    raw_results["hybrid"] = hybrid_results
    raw_results["hybrid_reranked"] = reranker.rerank(text, hybrid_results, top_k=candidate_k)

    strategies: dict[str, Any] = {}
    for name in STRATEGY_NAMES:
        chunks = raw_results[name]
        document_results = document_ranking_from_chunks(chunks)
        strategies[name] = {
            "ranked_documents": document_results,
            "ranked_document_ids": [item["document_id"] for item in document_results],
            "ranked_chunks": _serialize_ranked_chunks(chunks),
        }
    return {
        "normalized_question": question.normalized_question,
        "question": question.question,
        "question_ids": list(question.question_ids),
        "expected_source_document_id": question.expected_source_document_id,
        "answerable": question.answerable,
        "department": question.department,
        "source_row_count": question.source_row_count,
        "strategies": strategies,
    }


def run_evaluation(
    *,
    ground_truth_path: str | Path = DEFAULT_GROUND_TRUTH_PATH,
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
    output_dir: str | Path | None = DEFAULT_OUTPUT_DIR,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    candidate_k: int | None = None,
) -> dict[str, Any]:
    """Execute real retrieval against a disposable local Qdrant collection."""
    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc)
    dataset_path = Path(ground_truth_path)
    chunks = load_processed_chunks(chunks_path)
    if not chunks:
        raise ValueError("Processed corpus contains no chunks")
    chunk_ids = [_chunk_id(chunk) for chunk in chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Processed corpus contains duplicate chunk IDs")
    available_doc_ids = {_document_id(chunk) for chunk in chunks}
    prepared = load_and_prepare_ground_truth(dataset_path, available_doc_ids)
    max_k = max(k_values) if k_values else max(DEFAULT_K_VALUES)
    fetch_k = candidate_k if candidate_k is not None else max(max_k * 10, max_k)
    if isinstance(fetch_k, bool) or not isinstance(fetch_k, int) or fetch_k < max_k:
        raise ValueError("candidate_k must be an integer greater than or equal to max(k_values)")

    # Explicitly pin the embedding model requested for vector strategies.
    embedder = OllamaEmbedder(model=DEFAULT_EMBEDDING_MODEL, base_url=DEFAULT_OLLAMA_URL)
    probe = embedder.embed_text(chunks[0]["content"])
    dimensions = len(probe)
    if dimensions <= 0:
        raise ValueError("Embedding model returned an empty vector")

    bm25 = BM25Retriever(chunks)
    per_question: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="enterprise_retrieval_eval_") as temp_dir:
        temp_storage = Path(temp_dir) / "qdrant"
        collection_name = f"evaluation_{uuid.uuid4().hex[:12]}"
        if temp_storage.resolve() == DEFAULT_STORAGE_PATH.resolve():
            raise RuntimeError("Refusing to use the persistent production Qdrant path")
        if collection_name == DEFAULT_COLLECTION_NAME:
            raise RuntimeError("Refusing to use the production Qdrant collection")
        with QdrantVectorStore(
            storage_path=temp_storage,
            collection_name=collection_name,
            vector_size=dimensions,
        ) as store:
            indexing_report = IndexingPipeline(
                embedder=embedder,
                vector_store=store,
                batch_size=16,
                raise_on_error=True,
            ).index_chunks(chunks)
            if not indexing_report.successful_run or indexing_report.failed_chunks:
                raise RuntimeError("Temporary evaluation indexing did not complete successfully")
            hybrid = HybridRetriever(
                bm25,
                embedder,
                store,
                top_k=fetch_k,
                candidate_k=fetch_k,
                strict_component_errors=True,
            )
            reranker = Reranker(top_k=fetch_k)
            questions = (
                *prepared.available_answerable_questions,
                *prepared.available_unanswerable_questions,
            )
            for question in questions:
                per_question.append(_evaluate_question(
                    question, bm25, embedder, store, hybrid, reranker, fetch_k
                ))

    answerable_rows = [item for item in per_question if item["answerable"]]
    unanswerable_rows = [item for item in per_question if not item["answerable"]]
    metrics: dict[str, Any] = {}
    for strategy in STRATEGY_NAMES:
        metrics[strategy] = {"answerable": {}, "unanswerable": {}}
        gold = [item["expected_source_document_id"] for item in answerable_rows]
        rankings = [item["strategies"][strategy]["ranked_document_ids"] for item in answerable_rows]
        scores = compute_ranking_metrics(gold, rankings, k_values)
        metrics[strategy]["answerable"] = {
            k: {"recall": value["recall"], "precision": value["precision"], "mrr": value["mrr"]}
            for k, value in scores.items()
        }
        unanswerable_rankings = [
            item["strategies"][strategy]["ranked_document_ids"]
            for item in unanswerable_rows
        ]
        metrics[strategy]["unanswerable"] = summarize_unanswerable_rankings(
            unanswerable_rankings
        )

    dataset_bytes = dataset_path.read_bytes()
    titles_by_doc = {
        str(chunk.get("document_id")): str(chunk.get("title", ""))
        for chunk in chunks
        if isinstance(chunk, dict)
    }
    title_verbatim_rows = sum(
        question.source_row_count
        for question in prepared.available_questions
        if titles_by_doc.get(question.expected_source_document_id)
        and titles_by_doc[question.expected_source_document_id].casefold() in question.question.casefold()
    )
    report = {
        "schema_version": 1,
        "run_timestamp_utc": timestamp.isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "dataset": {
            "path": str(dataset_path.resolve()),
            "sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "total_source_rows": prepared.total_source_rows,
            "unique_question_count": prepared.unique_question_count,
            "unique_answerable_question_count": prepared.unique_answerable_question_count,
            "unique_unanswerable_question_count": prepared.unique_unanswerable_question_count,
            "available_document_count": len(available_doc_ids),
            "available_source_row_count": sum(q.source_row_count for q in prepared.available_questions),
            "available_rows_with_source_title_verbatim": title_verbatim_rows,
            "available_unique_question_count": len(prepared.available_questions),
            "available_answerable_question_count": len(prepared.available_answerable_questions),
            "available_unanswerable_question_count": len(prepared.available_unanswerable_questions),
            "excluded_unique_question_count": prepared.excluded_unique_question_count,
            "excluded_rows_count": prepared.excluded_rows_count,
            "unavailable_document_ids": list(prepared.unavailable_document_ids),
            "excluded_questions": [q.to_dict() for q in prepared.excluded_questions],
        },
        "retrieval_configuration": {
            "strategies": list(STRATEGY_NAMES),
            "k_values": list(k_values),
            "candidate_k": fetch_k,
            "processed_chunks_path": str(Path(chunks_path).resolve()),
            "processed_chunk_count": len(chunks),
            "bm25": {"implementation": "Okapi BM25", "top_k": fetch_k},
            "vector": {"implementation": "Qdrant cosine search", "top_k": fetch_k, "storage": "temporary directory", "collection": collection_name},
            "hybrid": {"implementation": "Reciprocal Rank Fusion", "candidate_k": fetch_k},
            "reranker": {"implementation": "existing deterministic Reranker", "top_k": fetch_k},
            "embedding_model": indexing_report.embedding_model,
            "embedding_dimensions": indexing_report.vector_dimensions,
            "ollama_base_url": DEFAULT_OLLAMA_URL,
        },
        "metric_definitions": METRIC_DEFINITIONS,
        "metrics": metrics,
        "per_question_results": per_question,
        "known_benchmark_limitations": KNOWN_LIMITATIONS,
    }
    if output_dir is not None:
        json_path, markdown_path = write_report_files(report, output_dir, timestamp=timestamp)
        report["report_files"] = {
            "json": str(json_path.resolve()),
            "markdown": str(markdown_path.resolve()),
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_K_VALUES))
    parser.add_argument("--candidate-k", type=int, default=None)
    args = parser.parse_args()
    try:
        report = run_evaluation(
            ground_truth_path=args.ground_truth,
            chunks_path=args.chunks,
            output_dir=args.output_dir,
            k_values=tuple(args.k),
            candidate_k=args.candidate_k,
        )
    except (EvaluationComponentError, HybridComponentError) as exc:
        print(json.dumps({"status": "failure", **exc.to_dict()}, sort_keys=True))
        return 1
    except Exception as exc:
        print(f"Evaluation failed ({type(exc).__name__}): {exc}")
        return 1
    print("Evaluation completed.")
    print(f"Available unique answerable questions: {report['dataset']['available_answerable_question_count']}")
    print(f"Available unique unanswerable questions: {report['dataset']['available_unanswerable_question_count']}")
    print(f"Excluded source rows: {report['dataset']['excluded_rows_count']}")
    print(f"Embedding model: {report['retrieval_configuration']['embedding_model']} ({report['retrieval_configuration']['embedding_dimensions']} dimensions)")
    for kind, path in report.get("report_files", {}).items():
        print(f"{kind.title()} report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

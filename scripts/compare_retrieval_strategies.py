"""Compare chunking and retrieval strategies on available ground-truth QA pairs."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embeddings.indexing_pipeline import (  # noqa: E402
    DEFAULT_CHUNKS_PATH,
    IndexingPipeline,
    IndexingPipelineError,
)
from embeddings.ollama_embedder import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaEmbedder,
    OllamaEmbedderError,
)
from ingestion.chunker import ChunkingConfig, chunk_document  # noqa: E402
from ingestion.markdown_parser import ParsedDocument  # noqa: E402
from storage.qdrant_store import (  # noqa: E402
    DEFAULT_COLLECTION_NAME,
    DEFAULT_STORAGE_PATH,
    DEFAULT_VECTOR_SIZE,
    QdrantStoreError,
    QdrantVectorStore,
)


GROUND_TRUTH_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "rag_qa_ground_truth_240.csv"
)
TOP_K = 5
EMBED_BATCH_SIZE = 16

STRATEGIES: tuple[tuple[str, int, int], ...] = (
    ("strategy_cmp_100_20", 100, 20),
    ("strategy_cmp_160_30", 160, 30),
    ("strategy_cmp_220_40", 220, 40),
)


@dataclass(frozen=True)
class GroundTruthItem:
    question_id: str
    question: str
    expected_source_document_id: str
    answerable: bool
    department: str
    difficulty: str


def load_source_documents(chunks_path: Path) -> list[ParsedDocument]:
    """Reconstruct ParsedDocument objects from processed_chunks.json."""
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Processed chunks not found: {chunks_path}")

    payload = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = payload.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("processed_chunks.json contains no chunks.")

    overlap = int(payload.get("chunking_config", {}).get("chunk_overlap", 0))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        grouped[chunk["document_id"]].append(chunk)

    documents: list[ParsedDocument] = []
    for doc_id in sorted(grouped):
        doc_chunks = sorted(grouped[doc_id], key=lambda item: item["chunk_index"])
        first = doc_chunks[0]

        if len(doc_chunks) == 1:
            content = first["content"]
        else:
            words = doc_chunks[0]["content"].split()
            for item in doc_chunks[1:]:
                next_words = item["content"].split()
                words.extend(next_words[overlap:])
            content = " ".join(words)

        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        documents.append(
            ParsedDocument(
                document_id=first["document_id"],
                department=first["department"],
                title=first["title"],
                version=first["version"],
                status=first["status"],
                effective_date=first["effective_date"],
                classification=first["classification"],
                owner=None,
                source_path=first["source_path"],
                content=content,
                content_hash=content_hash,
            )
        )

    return documents


def load_ground_truth(
    csv_path: Path,
    available_doc_ids: set[str],
) -> tuple[list[GroundTruthItem], int, set[str]]:
    """Load ground-truth questions and exclude unavailable source documents."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Ground-truth CSV not found: {csv_path}")

    required_columns = {
        "question_id",
        "question",
        "answerable",
        "expected_source_document_id",
        "department",
        "difficulty",
    }

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        missing_cols = required_columns - fieldnames
        if missing_cols:
            raise ValueError(
                "Ground-truth CSV is missing expected columns: "
                f"{', '.join(sorted(missing_cols))}"
            )

        evaluated: list[GroundTruthItem] = []
        excluded_count = 0
        excluded_doc_ids: set[str] = set()

        for row in reader:
            source_id = (row.get("expected_source_document_id") or "").strip()
            if not source_id:
                raise ValueError(
                    f"Row {row.get('question_id')} is missing "
                    "expected_source_document_id."
                )

            if source_id not in available_doc_ids:
                excluded_count += 1
                excluded_doc_ids.add(source_id)
                continue

            answerable_raw = (row.get("answerable") or "").strip().lower()
            if answerable_raw not in {"true", "false"}:
                raise ValueError(
                    f"Row {row.get('question_id')} has unexpected answerable "
                    f"value: {row.get('answerable')!r}"
                )

            evaluated.append(
                GroundTruthItem(
                    question_id=row["question_id"].strip(),
                    question=row["question"].strip(),
                    expected_source_document_id=source_id,
                    answerable=(answerable_raw == "true"),
                    department=row["department"].strip(),
                    difficulty=row["difficulty"].strip(),
                )
            )

    return evaluated, excluded_count, excluded_doc_ids


def embed_questions(
    embedder: OllamaEmbedder,
    questions: list[GroundTruthItem],
    batch_size: int = EMBED_BATCH_SIZE,
) -> list[list[float]]:
    """Embed evaluation questions in batches once for reuse across strategies."""
    vectors: list[list[float]] = []
    texts = [item.question for item in questions]
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        vectors.extend(embedder.embed_batch(batch))
    return vectors


def compute_retrieval_metrics(
    items: list[GroundTruthItem],
    retrieved_doc_id_lists: list[list[str]],
) -> tuple[float, float]:
    """Compute document-level Recall@5 and MRR@5 using first matching rank."""
    if not items:
        return 0.0, 0.0

    recall_hits = 0
    reciprocal_rank_sum = 0.0

    for item, doc_ids in zip(items, retrieved_doc_id_lists):
        target = item.expected_source_document_id
        first_rank: int | None = None
        for rank, doc_id in enumerate(doc_ids, start=1):
            if doc_id == target:
                first_rank = rank
                break

        if first_rank is not None:
            recall_hits += 1
            reciprocal_rank_sum += 1.0 / first_rank

    total = len(items)
    return recall_hits / total, reciprocal_rank_sum / total


def main() -> int:
    overall_start = time.perf_counter()

    try:
        documents = load_source_documents(DEFAULT_CHUNKS_PATH)
        available_doc_ids = {doc.document_id for doc in documents}
        questions, excluded_count, excluded_doc_ids = load_ground_truth(
            GROUND_TRUTH_PATH,
            available_doc_ids,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Status: FAILURE (Input inspection failed: {exc})")
        return 1

    answerable_indices = [
        idx for idx, item in enumerate(questions) if item.answerable
    ]
    unanswerable_count = len(questions) - len(answerable_indices)

    print("=== CORPUS & GROUND-TRUTH SUMMARY ===")
    print(f"Available corpus documents:          {len(documents)}")
    print(
        "Total ground-truth rows:             "
        f"{len(questions) + excluded_count}"
    )
    print(
        "Excluded (unavailable source docs):  "
        f"{excluded_count} (across {len(excluded_doc_ids)} missing documents)"
    )
    print(
        "Evaluated (available source docs):   "
        f"{len(questions)} "
        f"(answerable=true: {len(answerable_indices)}, "
        f"answerable=false: {unanswerable_count})"
    )
    print(f"Top-K:                               {TOP_K}")
    print(
        "Relevance rule:                      "
        "Document-level match (metadata['document_id'] == "
        "expected_source_document_id)"
    )
    print(
        "Recall@5 definition:                 "
        "Fraction of queries where expected_source_document_id appears "
        "in top 5 chunks"
    )
    print(
        "MRR@5 definition:                    "
        "Mean of 1 / first_matching_rank across top 5 chunks (0 if absent)"
    )

    if not questions:
        print("Status: FAILURE (No evaluable questions found.)")
        return 1

    embedder = OllamaEmbedder(
        model=DEFAULT_EMBEDDING_MODEL,
        base_url=DEFAULT_OLLAMA_URL,
    )

    try:
        query_vectors = embed_questions(embedder, questions)
    except OllamaEmbedderError as exc:
        print(f"Status: FAILURE (Failed to embed evaluation queries: {exc})")
        return 1

    strategy_summaries: list[dict[str, Any]] = []

    try:
        with tempfile.TemporaryDirectory(prefix="qdrant_strategy_cmp_") as temp_dir:
            for collection_name, chunk_size, chunk_overlap in STRATEGIES:
                strategy_start = time.perf_counter()
                temp_qdrant_path = Path(temp_dir) / collection_name

                if temp_qdrant_path.resolve() == DEFAULT_STORAGE_PATH.resolve():
                    raise RuntimeError("Refusing to touch production Qdrant path.")
                if collection_name == DEFAULT_COLLECTION_NAME:
                    raise RuntimeError(
                        "Refusing to touch production Qdrant collection."
                    )

                config = ChunkingConfig(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                strategy_chunks = []
                for doc in documents:
                    strategy_chunks.extend(chunk_document(doc, config))

                with QdrantVectorStore(
                    storage_path=temp_qdrant_path,
                    collection_name=collection_name,
                    vector_size=DEFAULT_VECTOR_SIZE,
                ) as store:
                    pipeline = IndexingPipeline(
                        embedder=embedder,
                        vector_store=store,
                        batch_size=EMBED_BATCH_SIZE,
                    )
                    report = pipeline.index_chunks(strategy_chunks)

                    if not report.successful_run or report.failed_chunks != 0:
                        raise IndexingPipelineError(
                            f"Strategy {chunk_size}/{chunk_overlap} had "
                            f"{report.failed_chunks} indexing failures."
                        )

                    retrieved_doc_id_lists: list[list[str]] = []
                    for q_vec in query_vectors:
                        results = store.search(q_vec, top_k=TOP_K)
                        retrieved_doc_id_lists.append(
                            [
                                str(res.metadata.get("document_id", ""))
                                for res in results
                            ]
                        )

                elapsed = time.perf_counter() - strategy_start

                recall_all, mrr_all = compute_retrieval_metrics(
                    questions,
                    retrieved_doc_id_lists,
                )
                answerable_items = [questions[i] for i in answerable_indices]
                answerable_retrieved = [
                    retrieved_doc_id_lists[i] for i in answerable_indices
                ]
                recall_ans, mrr_ans = compute_retrieval_metrics(
                    answerable_items,
                    answerable_retrieved,
                )

                strategy_summaries.append(
                    {
                        "strategy": f"{chunk_size}/{chunk_overlap}",
                        "collection": collection_name,
                        "total_chunks": len(strategy_chunks),
                        "avg_chunks_per_doc": len(strategy_chunks) / len(documents),
                        "vector_dimensions": report.vector_dimensions,
                        "indexing_failures": report.failed_chunks,
                        "recall_all": recall_all,
                        "mrr_all": mrr_all,
                        "recall_ans": recall_ans,
                        "mrr_ans": mrr_ans,
                        "elapsed_s": elapsed,
                    }
                )

    except (OllamaEmbedderError, QdrantStoreError, IndexingPipelineError) as exc:
        print(f"Status: FAILURE ({exc})")
        return 1
    except Exception as exc:
        print(f"Status: FAILURE (Unexpected comparison error: {exc})")
        return 1

    total_elapsed = time.perf_counter() - overall_start

    print("\n=== STRATEGY COMPARISON RESULTS ===")
    for summary in strategy_summaries:
        print(
            f"\nStrategy {summary['strategy']} "
            f"(collection={summary['collection']}):"
        )
        print(f"  Total chunks:               {summary['total_chunks']}")
        print(
            f"  Avg chunks per document:    {summary['avg_chunks_per_doc']:.2f}"
        )
        print(f"  Embedding dimensions:       {summary['vector_dimensions']}")
        print(f"  Indexing failures:          {summary['indexing_failures']}")
        print(
            f"  Recall@5 (all {len(questions)} avail):   "
            f"{summary['recall_all']:.4f}"
        )
        print(
            f"  MRR@5    (all {len(questions)} avail):   "
            f"{summary['mrr_all']:.4f}"
        )
        print(
            f"  Recall@5 (answerable={len(answerable_indices)}):  "
            f"{summary['recall_ans']:.4f}"
        )
        print(
            f"  MRR@5    (answerable={len(answerable_indices)}):  "
            f"{summary['mrr_ans']:.4f}"
        )
        print(f"  Execution time (s):         {summary['elapsed_s']:.2f}")

    print("\n=== LIMITATIONS ===")
    print(
        f"1. Incomplete corpus coverage: {excluded_count} of "
        f"{len(questions) + excluded_count} ground-truth rows reference "
        f"{len(excluded_doc_ids)} unavailable documents and were excluded."
    )
    print(
        f"2. Unanswerable subset: {unanswerable_count} of the {len(questions)} "
        "available-source questions have answerable=false; metrics are reported "
        "both overall and for the answerable=true subset."
    )
    print(
        "3. Short document lengths: Available documents are ~158-174 words each, "
        "so 220/40 produces 1 chunk per document while 100/20 produces 2 chunks "
        "per document."
    )
    print(
        "4. Document-level relevance: Ground truth specifies only "
        "expected_source_document_id (not chunk/span IDs), so multiple chunks "
        "from the same document can appear in top_k=5 and only the first matching "
        "rank is scored."
    )
    print(f"\nTotal execution time: {total_elapsed:.2f}s")
    print("Status: SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Live integration test for IndexingPipeline over all processed chunks."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embeddings.indexing_pipeline import (  # noqa: E402
    DEFAULT_CHUNKS_PATH,
    IndexingPipeline,
    IndexingPipelineError,
    IndexingReport,
    load_processed_chunks,
)
from embeddings.ollama_embedder import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaEmbedder,
    OllamaEmbedderError,
)
from storage.qdrant_store import (  # noqa: E402
    DEFAULT_COLLECTION_NAME,
    DEFAULT_STORAGE_PATH,
    DEFAULT_VECTOR_SIZE,
    QdrantStoreError,
    QdrantVectorStore,
)


TEST_COLLECTION_NAME = "full_corpus_test"
BATCH_SIZE = 5
SEARCH_QUERY = "employee annual leave policy"
TOP_K = 5


def print_report(label: str, report: IndexingReport) -> None:
    """Print structured indexing report fields."""
    print(f"=== {label} ===")
    print(f"Total chunks:      {report.total_input_chunks}")
    print(f"Indexed chunks:    {report.indexed_chunks}")
    print(f"Skipped chunks:    {report.skipped_unchanged_chunks}")
    print(f"Updated chunks:    {report.updated_chunks}")
    print(f"Failed chunks:     {report.failed_chunks}")
    print(f"Model name:        {report.embedding_model}")
    print(f"Vector dimensions: {report.vector_dimensions}")


def main() -> int:
    try:
        chunks = load_processed_chunks(DEFAULT_CHUNKS_PATH)
    except IndexingPipelineError as exc:
        print(f"Status: FAILURE (Could not load processed chunks: {exc})")
        return 1

    if not chunks:
        print("Status: FAILURE (No processed chunks available to index.)")
        return 1

    embedder = OllamaEmbedder(
        model=DEFAULT_EMBEDDING_MODEL,
        base_url=DEFAULT_OLLAMA_URL,
    )

    try:
        with tempfile.TemporaryDirectory(prefix="qdrant_full_corpus_") as temp_dir:
            temp_qdrant_path = Path(temp_dir) / "qdrant"

            if temp_qdrant_path.resolve() == DEFAULT_STORAGE_PATH.resolve():
                raise RuntimeError("Refusing to use production Qdrant storage path.")
            if TEST_COLLECTION_NAME == DEFAULT_COLLECTION_NAME:
                raise RuntimeError("Refusing to use production Qdrant collection.")

            with QdrantVectorStore(
                storage_path=temp_qdrant_path,
                collection_name=TEST_COLLECTION_NAME,
                vector_size=DEFAULT_VECTOR_SIZE,
            ) as store:
                pipeline = IndexingPipeline(
                    embedder=embedder,
                    vector_store=store,
                    batch_size=BATCH_SIZE,
                )

                first_report = pipeline.index_file(DEFAULT_CHUNKS_PATH)
                print_report("FIRST INDEXING PASS", first_report)

                if not first_report.successful_run or first_report.failed_chunks != 0:
                    print(
                        "Status: FAILURE "
                        f"(First indexing pass had {first_report.failed_chunks} "
                        f"failed chunks: {first_report.errors})"
                    )
                    return 1

                stored_count_first = store.count()
                print(f"Qdrant stored count (after pass 1): {stored_count_first}")
                if stored_count_first != first_report.indexed_chunks:
                    print(
                        "Status: FAILURE "
                        f"(Qdrant count {stored_count_first} != indexed_chunks "
                        f"{first_report.indexed_chunks})"
                    )
                    return 1

                query_vector = embedder.embed_text(SEARCH_QUERY)
                results = store.search(query_vector, top_k=TOP_K)

                if not results:
                    print("Status: FAILURE (Semantic search returned no results.)")
                    return 1

                print(f"\n=== SEMANTIC SEARCH ({SEARCH_QUERY!r}, top_k={TOP_K}) ===")
                for rank, result in enumerate(results, start=1):
                    if not result.content.strip() or not math.isfinite(result.score):
                        print(
                            f"Status: FAILURE (Invalid search result at rank {rank}.)"
                        )
                        return 1
                    doc_id = result.metadata.get("document_id", "UNKNOWN")
                    title = result.metadata.get("title", "UNKNOWN")
                    print(
                        f"  {rank}. document_id={doc_id} | title={title} | "
                        f"score={result.score:.4f}"
                    )

                second_report = pipeline.index_file(DEFAULT_CHUNKS_PATH)
                print()
                print_report("SECOND INDEXING PASS (INCREMENTAL)", second_report)

                stored_count_second = store.count()
                print(
                    f"Qdrant stored count (after pass 2): {stored_count_second}"
                )

                if (
                    not second_report.successful_run
                    or second_report.indexed_chunks != 0
                    or second_report.updated_chunks != 0
                    or second_report.failed_chunks != 0
                    or second_report.skipped_unchanged_chunks
                    != first_report.indexed_chunks
                    or stored_count_second != stored_count_first
                ):
                    print(
                        "Status: FAILURE (Second pass did not skip all unchanged "
                        "chunks cleanly without duplicates.)"
                    )
                    return 1

        print("\nStatus: SUCCESS")
        return 0

    except (OllamaEmbedderError, QdrantStoreError, IndexingPipelineError) as exc:
        print(f"Status: FAILURE ({exc})")
        return 1
    except Exception as exc:
        print(f"Status: FAILURE (Unexpected error: {exc})")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

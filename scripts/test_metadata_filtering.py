"""Live integration test for Qdrant metadata filtering over the indexed corpus."""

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
    SearchResult,
)


TEST_COLLECTION_NAME = "metadata_filter_test"
BATCH_SIZE = 5
TOP_K = 5


def verify_and_print_search(
    label: str,
    query: str,
    results: list[SearchResult],
    *,
    expected_department: str | None = None,
    expected_status: str | None = None,
) -> bool:
    """Print search results and verify every item matches requested filters."""
    applied_filters = {
        key: value
        for key, value in (
            ("department", expected_department),
            ("status", expected_status),
        )
        if value is not None
    }

    print(f"\n=== {label} ===")
    print(f"Query:           {query!r}")
    print(f"Applied filters: {applied_filters or 'None'}")
    print(f"Result count:    {len(results)}")

    if not results:
        print("Verification:    FAILED (expected at least one result)")
        return False

    for rank, result in enumerate(results, start=1):
        doc_id = result.metadata.get("document_id", "UNKNOWN")
        department = result.metadata.get("department", "UNKNOWN")
        status = result.metadata.get("status", "UNKNOWN")

        print(
            f"  {rank}. document_id={doc_id} | department={department} | "
            f"status={status} | score={result.score:.4f}"
        )

        if not result.content.strip() or not math.isfinite(result.score):
            print(
                f"Verification:    FAILED (invalid content/score at rank {rank})"
            )
            return False

        if expected_department is not None and department != expected_department:
            print(
                f"Verification:    FAILED (expected department="
                f"{expected_department!r}, got {department!r})"
            )
            return False

        if expected_status is not None and status != expected_status:
            print(
                f"Verification:    FAILED (expected status="
                f"{expected_status!r}, got {status!r})"
            )
            return False

    print("Verification:    PASSED")
    return True


def main() -> int:
    embedder = OllamaEmbedder(
        model=DEFAULT_EMBEDDING_MODEL,
        base_url=DEFAULT_OLLAMA_URL,
    )

    try:
        with tempfile.TemporaryDirectory(prefix="qdrant_metadata_test_") as temp_dir:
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
                report = pipeline.index_file(DEFAULT_CHUNKS_PATH)

                print("=== INDEXING SUMMARY ===")
                print(f"Model:           {report.embedding_model}")
                print(f"Collection:      {TEST_COLLECTION_NAME}")
                print(f"Total chunks:    {report.total_input_chunks}")
                print(f"Indexed chunks:  {report.indexed_chunks}")
                print(f"Failed chunks:   {report.failed_chunks}")

                if not report.successful_run or report.indexed_chunks == 0:
                    print("Status: FAILURE (Corpus indexing did not succeed.)")
                    return 1

                test_cases = [
                    {
                        "label": "UNFILTERED SEMANTIC SEARCH",
                        "query": "employee policy and procedures",
                        "department": None,
                        "status": None,
                    },
                    {
                        "label": "DEPARTMENT FILTER: HR",
                        "query": "annual leave and onboarding",
                        "department": "HR",
                        "status": None,
                    },
                    {
                        "label": "DEPARTMENT FILTER: Finance",
                        "query": "expense reimbursement and close calendar",
                        "department": "Finance",
                        "status": None,
                    },
                    {
                        "label": "STATUS FILTER: active",
                        "query": "employee policy and procedures",
                        "department": None,
                        "status": "active",
                    },
                    {
                        "label": "COMBINED FILTER: department=HR, status=active",
                        "query": "employee annual leave policy",
                        "department": "HR",
                        "status": "active",
                    },
                ]

                for case in test_cases:
                    query_vector = embedder.embed_text(case["query"])
                    results = store.search(
                        query_vector,
                        top_k=TOP_K,
                        department=case["department"],
                        status=case["status"],
                    )
                    ok = verify_and_print_search(
                        case["label"],
                        case["query"],
                        results,
                        expected_department=case["department"],
                        expected_status=case["status"],
                    )
                    if not ok:
                        print("\nStatus: FAILURE")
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

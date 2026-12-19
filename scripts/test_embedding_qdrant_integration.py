"""Safe live integration test connecting OllamaEmbedder and QdrantVectorStore."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embeddings.ollama_embedder import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaEmbedder,
    OllamaEmbedderError,
)
from storage.qdrant_store import (  # noqa: E402
    DEFAULT_COLLECTION_NAME,
    DEFAULT_STORAGE_PATH,
    QdrantStoreError,
    QdrantVectorStore,
)


CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "processed_chunks.json"
TEST_COLLECTION_NAME = "integration_test_knowledge"
MAX_CHUNKS = 5
SEARCH_QUERY = "employee annual leave policy"
TOP_K = 5


def load_sample_chunks(chunks_path: Path, limit: int = MAX_CHUNKS) -> list[dict]:
    """Load up to `limit` real chunks from processed_chunks.json."""
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Processed chunks file not found: {chunks_path}")

    data = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = data.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("processed_chunks.json contains no chunks.")

    return chunks[:limit]


def main() -> int:
    try:
        chunks = load_sample_chunks(CHUNKS_PATH, limit=MAX_CHUNKS)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Status: FAILURE (Could not load processed chunks: {exc})")
        return 1

    embedder = OllamaEmbedder(
        model=DEFAULT_EMBEDDING_MODEL,
        base_url=DEFAULT_OLLAMA_URL,
    )

    try:
        chunk_texts = [chunk["content"] for chunk in chunks]
        chunk_vectors = embedder.embed_batch(chunk_texts)
        query_vector = embedder.embed_text(SEARCH_QUERY)
    except OllamaEmbedderError as exc:
        print(f"Status: FAILURE (Ollama embedding error: {exc})")
        return 1
    except KeyError as exc:
        print(f"Status: FAILURE (Chunk missing expected field: {exc})")
        return 1

    vector_dimensions = len(chunk_vectors[0]) if chunk_vectors else 0

    try:
        with tempfile.TemporaryDirectory(prefix="qdrant_integration_") as temp_dir:
            temp_qdrant_path = Path(temp_dir) / "qdrant"

            if temp_qdrant_path.resolve() == DEFAULT_STORAGE_PATH.resolve():
                raise RuntimeError("Refusing to write to production Qdrant path.")
            if TEST_COLLECTION_NAME == DEFAULT_COLLECTION_NAME:
                raise RuntimeError(
                    "Refusing to write to production Qdrant collection."
                )

            with QdrantVectorStore(
                storage_path=temp_qdrant_path,
                collection_name=TEST_COLLECTION_NAME,
                vector_size=vector_dimensions,
            ) as store:
                indexed_count = store.upsert_chunks(chunks, chunk_vectors)
                results = store.search(query_vector, top_k=TOP_K)

            if not results:
                print("Status: FAILURE (Qdrant search returned no results.)")
                return 1

            for idx, result in enumerate(results, start=1):
                if not isinstance(result.content, str) or not result.content.strip():
                    print(
                        f"Status: FAILURE (Result {idx} has empty content.)"
                    )
                    return 1
                if not math.isfinite(result.score) or not (
                    -1.0001 <= result.score <= 1.0001
                ):
                    print(
                        f"Status: FAILURE (Result {idx} has invalid score: "
                        f"{result.score})"
                    )
                    return 1

            print(f"Model: {embedder.model}")
            print(f"Collection: {TEST_COLLECTION_NAME}")
            print(f"Indexed chunks: {indexed_count}")
            print(f"Vector dimensions: {vector_dimensions}")
            print(f"Search query: {SEARCH_QUERY!r}")
            print(f"Returned results: {len(results)}")

            for rank, result in enumerate(results, start=1):
                doc_id = result.metadata.get("document_id", "UNKNOWN")
                title = result.metadata.get("title", "UNKNOWN")
                snippet = result.content[:90].replace("\n", " ")
                print(
                    f"  {rank}. document_id={doc_id} | title={title} | "
                    f"score={result.score:.4f} | content={snippet!r}"
                )

            print("Status: SUCCESS")
            return 0

    except QdrantStoreError as exc:
        print(f"Status: FAILURE (Qdrant storage error: {exc})")
        return 1
    except Exception as exc:
        print(f"Status: FAILURE (Unexpected integration error: {exc})")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

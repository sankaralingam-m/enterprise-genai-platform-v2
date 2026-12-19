"""Unit tests for embeddings/indexing_pipeline.py."""

from __future__ import annotations

import hashlib
import json

import pytest

from embeddings.indexing_pipeline import (
    IndexingConfig,
    IndexingPipeline,
    IndexingPipelineError,
    run_indexing,
)
from embeddings.ollama_embedder import OllamaConnectionError
from storage.qdrant_store import (
    DEFAULT_VECTOR_SIZE,
    QdrantOperationError,
    QdrantVectorStore,
)


class MockEmbedder:
    """Deterministic in-memory mock embedder matching OllamaEmbedder's interface."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        dimensions: int = DEFAULT_VECTOR_SIZE,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.calls: list[list[str]] = []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [0.0] * self.dimensions
            vec[0] = float(digest[0]) / 255.0 + 0.01
            vec[1] = float(digest[1]) / 255.0 + 0.01
            vectors.append(vec)
        return vectors


def make_chunk(
    chunk_id: str = "chunk-001",
    document_id: str = "HR-001",
    department: str = "HR",
    title: str = "Annual Leave Policy",
    version: str = "1.0",
    status: str = "active",
    classification: str = "Internal",
    effective_date: str = "2026-01-01",
    source_path: str = "hr/hr-001.md",
    chunk_index: int = 0,
    content: str = "Employees receive 18 days of annual leave per year.",
    word_count: int = 9,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "department": department,
        "title": title,
        "version": version,
        "status": status,
        "classification": classification,
        "effective_date": effective_date,
        "source_path": source_path,
        "chunk_index": chunk_index,
        "total_chunks": 1,
        "word_count": word_count,
        "content": content,
    }


def write_chunks_file(path, chunks: list[dict]) -> None:
    payload = {
        "schema_version": 1,
        "generated_at": "2026-12-15T00:00:00+00:00",
        "chunking_config": {"chunk_size": 220, "chunk_overlap": 40},
        "total_chunks": len(chunks),
        "chunks": chunks,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_invalid_indexing_config_raises_value_error():
    with pytest.raises(ValueError):
        IndexingConfig(batch_size=0)

    with pytest.raises(ValueError):
        IndexingConfig(batch_size=-2)

    with pytest.raises(ValueError):
        IndexingConfig(batch_size=True)  # type: ignore[arg-type]


def test_initial_indexing_from_processed_chunks_json_with_batching(tmp_path):
    chunks = [
        make_chunk(
            chunk_id=f"chunk-{i}",
            document_id=f"HR-00{i}",
            content=f"Policy content number {i}.",
            word_count=4,
        )
        for i in range(5)
    ]
    chunks_file = tmp_path / "processed_chunks.json"
    write_chunks_file(chunks_file, chunks)

    embedder = MockEmbedder()
    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        report = run_indexing(
            chunks_file,
            embedder=embedder,
            vector_store=store,
            batch_size=2,
        )

        assert report.total_input_chunks == 5
        assert report.indexed_chunks == 5
        assert report.skipped_unchanged_chunks == 0
        assert report.updated_chunks == 0
        assert report.failed_chunks == 0
        assert report.embedding_model == "nomic-embed-text"
        assert report.vector_dimensions == 768
        assert report.successful_run is True
        assert report.errors == []

        assert [len(batch) for batch in embedder.calls] == [2, 2, 1]
        assert store.count() == 5

        stored = store.get_chunk("chunk-0")
        assert stored is not None
        assert stored["content"] == "Policy content number 0."
        assert stored["document_id"] == "HR-000"


def test_repeated_indexing_skips_unchanged_chunks_without_duplicates(tmp_path):
    chunks = [
        make_chunk(chunk_id="chunk-1", content="First policy chunk."),
        make_chunk(chunk_id="chunk-2", content="Second policy chunk."),
    ]
    embedder = MockEmbedder()

    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        pipeline = IndexingPipeline(embedder=embedder, vector_store=store)

        first = pipeline.index_chunks(chunks)
        assert first.indexed_chunks == 2
        assert first.skipped_unchanged_chunks == 0
        assert store.count() == 2

        embedder.calls.clear()
        second = pipeline.index_chunks(chunks)

        assert second.total_input_chunks == 2
        assert second.indexed_chunks == 0
        assert second.skipped_unchanged_chunks == 2
        assert second.updated_chunks == 0
        assert second.failed_chunks == 0
        assert second.successful_run is True
        assert embedder.calls == []
        assert store.count() == 2


def test_changed_chunk_updates_existing_record_and_inserts_new(tmp_path):
    initial = [
        make_chunk(chunk_id="chunk-1", content="Leave policy v1."),
        make_chunk(chunk_id="chunk-2", content="Onboarding checklist v1."),
    ]
    updated = [
        make_chunk(chunk_id="chunk-1", content="Leave policy v1."),
        make_chunk(
            chunk_id="chunk-2",
            version="2.0",
            content="Updated onboarding checklist v2.",
            word_count=4,
        ),
        make_chunk(chunk_id="chunk-3", document_id="IT-001", content="VPN policy."),
    ]

    embedder = MockEmbedder()
    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        pipeline = IndexingPipeline(embedder=embedder, vector_store=store)
        pipeline.index_chunks(initial)
        embedder.calls.clear()

        report = pipeline.index_chunks(updated)

        assert report.total_input_chunks == 3
        assert report.indexed_chunks == 1
        assert report.skipped_unchanged_chunks == 1
        assert report.updated_chunks == 1
        assert report.failed_chunks == 0
        assert report.successful_run is True
        assert embedder.calls == [["Updated onboarding checklist v2.", "VPN policy."]]
        assert store.count() == 3

        stored_updated = store.get_chunk("chunk-2")
        assert stored_updated is not None
        assert stored_updated["version"] == "2.0"
        assert stored_updated["content"] == "Updated onboarding checklist v2."


def test_empty_input_returns_zero_report_without_embedder_calls(tmp_path):
    embedder = MockEmbedder()
    chunks_file = tmp_path / "empty_chunks.json"
    write_chunks_file(chunks_file, [])

    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        pipeline = IndexingPipeline(embedder=embedder, vector_store=store)
        empty_mem = pipeline.index_chunks([])
        empty_disk = pipeline.index_file(chunks_file)

        for report in (empty_mem, empty_disk):
            assert report.total_input_chunks == 0
            assert report.indexed_chunks == 0
            assert report.skipped_unchanged_chunks == 0
            assert report.updated_chunks == 0
            assert report.failed_chunks == 0
            assert report.embedding_model == "nomic-embed-text"
            assert report.vector_dimensions == 768
            assert report.successful_run is True

        assert embedder.calls == []
        assert store.count() == 0


def test_invalid_embedding_dimensions_rejected_before_storing(tmp_path):
    bad_embedder = MockEmbedder(dimensions=512)
    chunks = [make_chunk(chunk_id="chunk-1")]

    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        pipeline = IndexingPipeline(embedder=bad_embedder, vector_store=store)
        report = pipeline.index_chunks(chunks)

        assert report.total_input_chunks == 1
        assert report.indexed_chunks == 0
        assert report.failed_chunks == 1
        assert report.successful_run is False
        assert "dimension mismatch" in report.errors[0]["error"]
        assert store.count() == 0

        strict_pipeline = IndexingPipeline(
            embedder=bad_embedder,
            vector_store=store,
            raise_on_error=True,
        )
        with pytest.raises(IndexingPipelineError, match="dimension mismatch"):
            strict_pipeline.index_chunks(chunks)


def test_embedding_and_qdrant_error_handling_and_malformed_chunks(tmp_path):
    class FailingEmbedder:
        model = "nomic-embed-text"

        def embed_batch(self, texts):
            raise OllamaConnectionError("Connection refused")

    chunks = [
        make_chunk(chunk_id="valid-1"),
        {"chunk_id": "broken-1", "content": "Missing metadata"},
    ]

    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        pipeline = IndexingPipeline(embedder=FailingEmbedder(), vector_store=store)
        report = pipeline.index_chunks(chunks)

        assert report.total_input_chunks == 2
        assert report.indexed_chunks == 0
        assert report.failed_chunks == 2
        assert report.successful_run is False
        assert {e["stage"] for e in report.errors} == {"validation", "embedding"}
        assert store.count() == 0


def test_qdrant_upsert_error_is_recorded_in_report(tmp_path, monkeypatch):
    embedder = MockEmbedder()
    chunks = [make_chunk(chunk_id="chunk-1")]

    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        def failing_upsert(*args, **kwargs):
            raise QdrantOperationError("Failed to upsert chunks.")

        monkeypatch.setattr(store, "upsert_chunks", failing_upsert)
        pipeline = IndexingPipeline(embedder=embedder, vector_store=store)
        report = pipeline.index_chunks(chunks)

        assert report.total_input_chunks == 1
        assert report.indexed_chunks == 0
        assert report.failed_chunks == 1
        assert report.successful_run is False
        assert report.errors[0]["stage"] == "storage"


def test_missing_or_corrupt_chunks_file_raises_pipeline_error(tmp_path):
    embedder = MockEmbedder()
    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        pipeline = IndexingPipeline(embedder=embedder, vector_store=store)

        with pytest.raises(IndexingPipelineError, match="not found"):
            pipeline.index_file(tmp_path / "missing.json")

        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{not-valid-json", encoding="utf-8")
        with pytest.raises(IndexingPipelineError, match="parse"):
            pipeline.index_file(bad_json)

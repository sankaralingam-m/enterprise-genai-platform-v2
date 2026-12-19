"""Unit and local persistence tests for storage/qdrant_store.py."""

from __future__ import annotations

import pytest
from qdrant_client import QdrantClient, models

from ingestion.chunker import DocumentChunk
from storage.qdrant_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DISTANCE_METRIC,
    DEFAULT_STORAGE_PATH,
    DEFAULT_VECTOR_SIZE,
    REQUIRED_PAYLOAD_FIELDS,
    QdrantOperationError,
    QdrantStoreConfig,
    QdrantValidationError,
    QdrantVectorStore,
)


def make_unit_vector(dim_index: int, size: int = DEFAULT_VECTOR_SIZE) -> list[float]:
    """Create a normalized 768-d basis vector pointing along dim_index."""
    vector = [0.0] * size
    vector[dim_index] = 1.0
    return vector


def make_chunk(
    chunk_id: str = "a1b2c3d4e5f60718293a4b5c",
    document_id: str = "HR-001",
    department: str = "HR",
    title: str = "Annual Leave Policy",
    version: str = "1.0",
    status: str = "active",
    classification: str = "Internal",
    effective_date: str = "2026-01-01",
    source_path: str = "hr/hr-001_annual_leave.md",
    chunk_index: int = 0,
    content: str = "Employees receive twenty days of annual leave per year.",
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
        "content": content,
        "word_count": word_count,
    }


def test_default_configuration_values():
    config = QdrantStoreConfig()

    assert config.storage_path.as_posix().endswith("data/indexes/qdrant")
    assert config.storage_path == DEFAULT_STORAGE_PATH
    assert config.collection_name == DEFAULT_COLLECTION_NAME == "enterprise_knowledge"
    assert config.vector_size == DEFAULT_VECTOR_SIZE == 768
    assert config.distance == DEFAULT_DISTANCE_METRIC == models.Distance.COSINE


def test_collection_auto_creation_and_persistence_across_reopen(tmp_path):
    qdrant_dir = tmp_path / "qdrant"

    with QdrantVectorStore(storage_path=qdrant_dir) as store:
        assert store.count() == 0
        chunk = make_chunk()
        store.upsert_chunk(chunk, make_unit_vector(0))
        assert store.count() == 1

    # Re-opening the same persistent path must preserve the existing collection and points.
    with QdrantVectorStore(storage_path=qdrant_dir) as reopened:
        assert reopened.count() == 1
        retrieved = reopened.get_chunk(chunk["chunk_id"])
        assert retrieved is not None
        assert set(retrieved.keys()) == set(REQUIRED_PAYLOAD_FIELDS)
        assert retrieved["content"] == chunk["content"]
        assert retrieved["document_id"] == "HR-001"


def test_insertion_accepts_document_chunk_dataclass_and_retrieves_metadata(tmp_path):
    chunk_obj = DocumentChunk(
        chunk_id="1234567890abcdef12345678",
        document_id="IT-002",
        department="IT",
        title="Password Policy",
        version="2.1",
        status="active",
        classification="Confidential",
        effective_date="2026-02-15",
        source_path="it/it-002_password_policy.md",
        chunk_index=1,
        total_chunks=3,
        word_count=8,
        content="All enterprise accounts require multi-factor authentication enabled.",
    )

    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        returned_id = store.upsert_chunk(chunk_obj, make_unit_vector(1))

        assert returned_id == chunk_obj.chunk_id
        assert store.count() == 1

        stored = store.get_chunk(chunk_obj.chunk_id)
        assert stored == make_chunk(
            chunk_id=chunk_obj.chunk_id,
            document_id="IT-002",
            department="IT",
            title="Password Policy",
            version="2.1",
            status="active",
            classification="Confidential",
            effective_date="2026-02-15",
            source_path="it/it-002_password_policy.md",
            chunk_index=1,
            content=chunk_obj.content,
            word_count=8,
        )


def test_upserting_duplicate_chunk_ids_updates_without_duplication(tmp_path):
    chunk_id = "deadbeefcafebabe00112233"

    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        store.upsert_chunk(
            make_chunk(
                chunk_id=chunk_id,
                version="1.0",
                content="Original policy content.",
                word_count=3,
            ),
            make_unit_vector(0),
        )
        assert store.count() == 1

        store.upsert_chunk(
            make_chunk(
                chunk_id=chunk_id,
                version="2.0",
                content="Updated annual leave policy content.",
                word_count=5,
            ),
            make_unit_vector(2),
        )

        assert store.count() == 1
        retrieved = store.get_chunk(chunk_id)
        assert retrieved is not None
        assert retrieved["version"] == "2.0"
        assert retrieved["content"] == "Updated annual leave policy content."

        results = store.search(make_unit_vector(2), top_k=5)
        assert len(results) == 1
        assert results[0].chunk_id == chunk_id
        assert results[0].score == pytest.approx(1.0)


def test_delete_by_document_id_removes_only_matching_document(tmp_path):
    chunks = [
        make_chunk(chunk_id="hr-chunk-0", document_id="HR-001", chunk_index=0),
        make_chunk(chunk_id="hr-chunk-1", document_id="HR-001", chunk_index=1),
        make_chunk(
            chunk_id="fin-chunk-0",
            document_id="FIN-001",
            department="Finance",
            title="Expense Reimbursement",
            chunk_index=0,
        ),
    ]
    vectors = [make_unit_vector(0), make_unit_vector(1), make_unit_vector(2)]

    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        assert store.upsert_chunks(chunks, vectors) == 3
        assert store.count() == 3

        deleted = store.delete_by_document_id("HR-001")
        assert deleted == 2
        assert store.count() == 1
        assert store.get_chunk("hr-chunk-0") is None
        assert store.get_chunk("hr-chunk-1") is None
        assert store.get_chunk("fin-chunk-0") is not None

        assert store.delete_by_document_id("NON-EXISTENT") == 0


def test_semantic_search_ranking_and_top_k(tmp_path):
    chunks = [
        make_chunk(
            chunk_id="chunk-exact",
            document_id="HR-001",
            content="Exact match chunk.",
        ),
        make_chunk(
            chunk_id="chunk-close",
            document_id="HR-002",
            content="Close match chunk.",
        ),
        make_chunk(
            chunk_id="chunk-orthogonal",
            document_id="HR-003",
            content="Orthogonal chunk.",
        ),
    ]

    exact_vec = make_unit_vector(0)
    close_vec = [0.0] * DEFAULT_VECTOR_SIZE
    close_vec[0] = 0.8
    close_vec[1] = 0.6
    orthogonal_vec = make_unit_vector(2)

    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        store.upsert_chunks(chunks, [exact_vec, close_vec, orthogonal_vec])

        top_two = store.search(make_unit_vector(0), top_k=2)

    assert len(top_two) == 2
    assert [r.chunk_id for r in top_two] == ["chunk-exact", "chunk-close"]
    assert top_two[0].content == "Exact match chunk."
    assert top_two[0].score > top_two[1].score
    assert top_two[0].score == pytest.approx(1.0)
    assert top_two[1].score == pytest.approx(0.8)
    assert top_two[0].metadata["document_id"] == "HR-001"
    assert "content" not in top_two[0].metadata


def test_metadata_filters_for_department_status_and_classification(tmp_path):
    chunks = [
        make_chunk(
            chunk_id="c1",
            document_id="HR-001",
            department="HR",
            status="active",
            classification="Internal",
            content="HR active internal policy.",
        ),
        make_chunk(
            chunk_id="c2",
            document_id="HR-002",
            department="HR",
            status="archived",
            classification="Internal",
            content="HR archived internal policy.",
        ),
        make_chunk(
            chunk_id="c3",
            document_id="IT-001",
            department="IT",
            status="active",
            classification="Confidential",
            content="IT active confidential policy.",
        ),
    ]
    vectors = [make_unit_vector(0), make_unit_vector(0), make_unit_vector(0)]

    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        store.upsert_chunks(chunks, vectors)

        hr_only = store.search(make_unit_vector(0), top_k=5, department="HR")
        assert {r.chunk_id for r in hr_only} == {"c1", "c2"}

        active_only = store.search(make_unit_vector(0), top_k=5, status="active")
        assert {r.chunk_id for r in active_only} == {"c1", "c3"}

        confidential_only = store.search(
            make_unit_vector(0),
            top_k=5,
            classification="Confidential",
        )
        assert [r.chunk_id for r in confidential_only] == ["c3"]

        combined = store.search(
            make_unit_vector(0),
            top_k=5,
            department="HR",
            status="active",
            classification="Internal",
        )
        assert [r.chunk_id for r in combined] == ["c1"]

        no_match = store.search(
            make_unit_vector(0),
            top_k=5,
            department="Legal",
        )
        assert no_match == []


def test_invalid_vector_dimensions_and_values_raise_validation_error(tmp_path):
    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        chunk = make_chunk()

        with pytest.raises(QdrantValidationError, match="768 dimensions"):
            store.upsert_chunk(chunk, [0.1, 0.2, 0.3])

        bad_nan = make_unit_vector(0)
        bad_nan[10] = float("nan")
        with pytest.raises(QdrantValidationError, match="non-finite"):
            store.upsert_chunk(chunk, bad_nan)

        bad_bool = make_unit_vector(0)
        bad_bool[0] = True  # type: ignore[call-overload]
        with pytest.raises(QdrantValidationError, match="non-numeric"):
            store.upsert_chunk(chunk, bad_bool)

        with pytest.raises(QdrantValidationError, match="768 dimensions"):
            store.search([1.0, 0.0], top_k=3)

        assert store.count() == 0


def test_malformed_inputs_and_atomic_batch_validation(tmp_path):
    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        missing_field = make_chunk()
        del missing_field["department"]
        with pytest.raises(QdrantValidationError, match="department"):
            store.upsert_chunk(missing_field, make_unit_vector(0))

        empty_field = make_chunk(title="   ")
        with pytest.raises(QdrantValidationError, match="title"):
            store.upsert_chunk(empty_field, make_unit_vector(0))

        negative_index = make_chunk(chunk_index=-1)
        with pytest.raises(QdrantValidationError, match="chunk_index"):
            store.upsert_chunk(negative_index, make_unit_vector(0))

        bool_word_count = make_chunk(word_count=True)  # type: ignore[arg-type]
        with pytest.raises(QdrantValidationError, match="word_count"):
            store.upsert_chunk(bool_word_count, make_unit_vector(0))

        # Second item is invalid: nothing in the batch should be inserted.
        with pytest.raises(QdrantValidationError):
            store.upsert_chunks(
                [make_chunk(chunk_id="valid-1"), make_chunk(content="")],
                [make_unit_vector(0), make_unit_vector(1)],
            )
        assert store.count() == 0

        with pytest.raises(QdrantValidationError, match="same length"):
            store.upsert_chunks([make_chunk()], [])

        with pytest.raises(QdrantValidationError, match="top_k"):
            store.search(make_unit_vector(0), top_k=0)

        with pytest.raises(QdrantValidationError, match="department"):
            store.search(make_unit_vector(0), department="  ")

        with pytest.raises(QdrantValidationError, match="document_id"):
            store.delete_by_document_id("   ")


def test_storage_initialization_error_does_not_expose_filesystem_path(tmp_path):
    blocking_file = tmp_path / "not_a_directory"
    blocking_file.write_text("occupied", encoding="utf-8")

    with pytest.raises(QdrantOperationError) as exc_info:
        QdrantVectorStore(storage_path=blocking_file)

    message = str(exc_info.value)
    assert str(tmp_path) not in message
    assert "not_a_directory" not in message


def test_incompatible_existing_collection_raises_without_overwriting(tmp_path):
    qdrant_dir = tmp_path / "qdrant"
    raw_client = QdrantClient(path=str(qdrant_dir))
    raw_client.create_collection(
        collection_name=DEFAULT_COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=128,
            distance=models.Distance.COSINE,
        ),
    )
    raw_client.close()

    with pytest.raises(QdrantOperationError, match="incompatible"):
        QdrantVectorStore(storage_path=qdrant_dir)


def test_qdrant_client_operation_error_is_wrapped_cleanly(tmp_path, monkeypatch):
    with QdrantVectorStore(storage_path=tmp_path / "qdrant") as store:
        def failing_query(*args, **kwargs):
            raise RuntimeError(f"internal failure at {tmp_path}")

        monkeypatch.setattr(store._client, "query_points", failing_query)

        with pytest.raises(QdrantOperationError) as exc_info:
            store.search(make_unit_vector(0))

        assert str(tmp_path) not in str(exc_info.value)

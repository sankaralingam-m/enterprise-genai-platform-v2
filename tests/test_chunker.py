
import pytest

from ingestion.chunker import (
    ChunkingConfig,
    chunk_document,
    split_into_chunks,
)
from ingestion.markdown_parser import ParsedDocument


def test_empty_text_returns_no_chunks():
    assert split_into_chunks("") == []


def test_short_text_returns_one_chunk():
    text = "one two three four"

    chunks = split_into_chunks(
        text,
        ChunkingConfig(chunk_size=10, chunk_overlap=2),
    )

    assert chunks == [text]


def test_long_text_splits_with_overlap():
    words = [f"word{i}" for i in range(10)]
    text = " ".join(words)

    chunks = split_into_chunks(
        text,
        ChunkingConfig(chunk_size=4, chunk_overlap=1),
    )

    assert len(chunks) == 3
    assert chunks[0].split() == words[0:4]
    assert chunks[1].split() == words[3:7]
    assert chunks[2].split() == words[6:10]


def test_invalid_chunk_configuration():
    with pytest.raises(ValueError):
        ChunkingConfig(chunk_size=10, chunk_overlap=10)

    with pytest.raises(ValueError):
        ChunkingConfig(chunk_size=10, chunk_overlap=-1)


def test_chunk_preserves_document_metadata():
    document = ParsedDocument(
        document_id="TEST-001",
        department="HR",
        title="Test Document",
        version="1.0",
        status="active",
        effective_date="2026-01-01",
        classification="Internal",
        owner="HR Operations",
        source_path="test.md",
        content=" ".join(f"word{i}" for i in range(10)),
        content_hash="test-hash",
    )

    chunks = chunk_document(
        document,
        ChunkingConfig(chunk_size=4, chunk_overlap=1),
    )

    assert len(chunks) == 3

    for chunk in chunks:
        assert chunk.document_id == "TEST-001"
        assert chunk.department == "HR"
        assert chunk.version == "1.0"
        assert chunk.classification == "Internal"
        assert chunk.total_chunks == 3


def test_chunk_size_is_never_exceeded():
    text = " ".join(f"word{i}" for i in range(100))

    chunks = split_into_chunks(
        text,
        ChunkingConfig(chunk_size=15, chunk_overlap=3),
    )

    assert all(len(chunk.split()) <= 15 for chunk in chunks)

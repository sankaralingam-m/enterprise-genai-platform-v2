
"""Configurable word-based chunking for enterprise RAG documents."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

from ingestion.markdown_parser import ParsedDocument


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = 220
    chunk_overlap: int = 40

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")


@dataclass
class DocumentChunk:
    chunk_id: str
    document_id: str
    department: str
    title: str
    version: str
    status: str
    classification: str
    effective_date: str
    source_path: str
    chunk_index: int
    total_chunks: int
    word_count: int
    content: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_into_chunks(
    text: str,
    config: ChunkingConfig | None = None,
) -> list[str]:
    """Split text into overlapping word-based chunks."""
    config = config or ChunkingConfig()

    words = text.split()

    if not words:
        return []

    step = config.chunk_size - config.chunk_overlap
    chunks: list[str] = []

    for start in range(0, len(words), step):
        end = min(start + config.chunk_size, len(words))
        chunk = " ".join(words[start:end])

        if chunk:
            chunks.append(chunk)

        if end == len(words):
            break

    return chunks


def chunk_document(
    document: ParsedDocument,
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """Create chunks and preserve document-level metadata."""
    config = config or ChunkingConfig()

    text_chunks = split_into_chunks(document.content, config)
    total_chunks = len(text_chunks)

    result: list[DocumentChunk] = []

    for index, content in enumerate(text_chunks):
        identity = (
            f"{document.document_id}|{document.version}|"
            f"{index}|{content}"
        )

        chunk_id = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()[:24]

        result.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=document.document_id,
                department=document.department,
                title=document.title,
                version=document.version,
                status=document.status,
                classification=document.classification,
                effective_date=document.effective_date,
                source_path=document.source_path,
                chunk_index=index,
                total_chunks=total_chunks,
                word_count=len(content.split()),
                content=content,
            )
        )

    return result


def main() -> None:
    """Validate chunking against every available Markdown document."""
    from pathlib import Path

    from ingestion.markdown_parser import parse_markdown_file

    project_root = Path(__file__).resolve().parent.parent
    corpus_root = project_root / "data" / "raw" / "knowledge_corpus"

    config = ChunkingConfig(
        chunk_size=220,
        chunk_overlap=40,
    )

    files = sorted(corpus_root.rglob("*.md"))

    total_chunks = 0
    total_words = 0

    print("=" * 65)
    print("DOCUMENT CHUNKING VALIDATION")
    print(f"Chunk size: {config.chunk_size} words")
    print(f"Overlap:    {config.chunk_overlap} words")
    print("=" * 65)

    for file_path in files:
        document = parse_markdown_file(file_path)
        chunks = chunk_document(document, config)

        total_chunks += len(chunks)
        total_words += sum(chunk.word_count for chunk in chunks)

        print(
            f"[OK] {document.document_id}: "
            f"{len(chunks)} chunks | "
            f"{len(document.content.split())} source words"
        )

    print("-" * 65)
    print(f"Documents processed: {len(files)}")
    print(f"Total chunks:        {total_chunks}")
    print(f"Words in chunks:     {total_words}")
    print("=" * 65)


if __name__ == "__main__":
    main()


"""Markdown document parser for the enterprise RAG ingestion pipeline."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


REQUIRED_METADATA = {
    "document_id",
    "department",
    "title",
    "version",
    "status",
    "effective_date",
    "classification",
}


@dataclass
class ParsedDocument:
    document_id: str
    department: str
    title: str
    version: str
    status: str
    effective_date: str
    classification: str
    owner: str | None
    source_path: str
    content: str
    content_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_text(text: str) -> str:
    """Normalize line endings and unnecessary whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    """Extract simple key-value YAML-style frontmatter."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    if not normalized.startswith("---\n"):
        raise ValueError("Document must begin with YAML frontmatter.")

    parts = normalized.split("\n---", 1)

    if len(parts) != 2:
        raise ValueError("Frontmatter closing delimiter is missing.")

    metadata_block = parts[0][4:]
    content = parts[1]

    metadata: dict[str, str] = {}

    for line_number, line in enumerate(metadata_block.splitlines(), start=1):
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        if ":" not in line:
            raise ValueError(
                f"Invalid frontmatter entry on line {line_number}: {line}"
            )

        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip().strip("\"'")

        if not key:
            raise ValueError(
                f"Empty metadata key on line {line_number}."
            )

        metadata[key] = value

    return metadata, normalize_text(content)


def parse_markdown_file(file_path: str | Path) -> ParsedDocument:
    """Parse one Markdown file into a validated document object."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    raw_text = path.read_text(encoding="utf-8-sig")
    metadata, content = parse_frontmatter(raw_text)

    missing = REQUIRED_METADATA - metadata.keys()

    if missing:
        raise ValueError(
            f"{path.name} is missing metadata: {', '.join(sorted(missing))}"
        )

    if not content:
        raise ValueError(f"{path.name} contains no document content.")

    if metadata["status"].lower() not in {"active", "draft", "archived"}:
        raise ValueError(
            f"{path.name} has unsupported status: {metadata['status']}"
        )

    content_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    return ParsedDocument(
        document_id=metadata["document_id"],
        department=metadata["department"],
        title=metadata["title"],
        version=metadata["version"],
        status=metadata["status"].lower(),
        effective_date=metadata["effective_date"],
        classification=metadata["classification"],
        owner=metadata.get("owner"),
        source_path=path.as_posix(),
        content=content,
        content_hash=content_hash,
    )


def main() -> None:
    """Run a small parser validation against the supplied corpus."""
    project_root = Path(__file__).resolve().parent.parent
    corpus_root = project_root / "data" / "raw" / "knowledge_corpus"

    files = sorted(corpus_root.rglob("*.md"))

    print("=" * 60)
    print("MARKDOWN PARSER VALIDATION")
    print("=" * 60)

    successful = 0
    failed = 0

    for file_path in files:
        try:
            document = parse_markdown_file(file_path)
            successful += 1

            print(
                f"[OK] {document.document_id} | "
                f"{document.department} | "
                f"{document.title} | "
                f"v{document.version}"
            )

        except Exception as exc:
            failed += 1
            print(f"[ERROR] {file_path.name}: {exc}")

    print("-" * 60)
    print(f"Total Markdown files: {len(files)}")
    print(f"Successfully parsed:  {successful}")
    print(f"Failed:               {failed}")
    print("=" * 60)


if __name__ == "__main__":
    main()


"""Reusable incremental ingestion pipeline for enterprise RAG."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ingestion.chunker import ChunkingConfig, chunk_document
from ingestion.manifest_manager import (
    CORPUS_ROOT,
    MANIFEST_PATH,
    reconcile_manifest,
)
from ingestion.markdown_parser import parse_markdown_file


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
STATE_PATH = PROCESSED_DIR / "ingestion_state.json"
CHUNKS_PATH = PROCESSED_DIR / "processed_chunks.json"

PIPELINE_REPORT_PATH = (
    PROJECT_ROOT / "data" / "reports" / "ingestion_report.json"
)


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON using a temporary file and atomic replacement."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)

            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False,
            )

            file.write("\n")

        os.replace(temporary_path, path)

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


def load_previous_state(state_path: Path | None = None) -> dict:
    """Load previous ingestion state or return an empty state."""

    path = Path(state_path) if state_path else STATE_PATH

    if not path.exists():
        return {"documents": {}}

    try:
        state = json.loads(path.read_text(encoding="utf-8"))

    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(
            f"Cannot read previous ingestion state: {exc}. "
            "Preserve the file and investigate before continuing."
        ) from exc

    if (
        not isinstance(state, dict)
        or not isinstance(state.get("documents"), dict)
    ):
        raise ValueError("Ingestion state has an invalid structure.")

    return state


def load_previous_chunks(chunks_path: Path | None = None) -> list[dict]:
    """Load and validate the previous chunk index."""

    path = Path(chunks_path) if chunks_path else CHUNKS_PATH

    if not path.exists():
        return []

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(
            f"Cannot read previous chunk index: {exc}. "
            "Preserve the file and investigate before continuing."
        ) from exc

    if not isinstance(data, dict):
        raise ValueError("Previous chunk index must be a JSON object.")

    chunks = data.get("chunks")

    if not isinstance(chunks, list):
        raise ValueError(
            "Previous chunk index has an invalid or missing chunks list."
        )

    for index, chunk in enumerate(chunks):
        if (
            not isinstance(chunk, dict)
            or not isinstance(chunk.get("document_id"), str)
            or not chunk["document_id"].strip()
        ):
            raise ValueError(
                f"Previous chunk at position {index} "
                "has invalid document metadata."
            )

    return chunks


def validate_manifest_metadata(document, record: dict) -> list[str]:
    """Check that Markdown metadata agrees with the manifest."""

    fields = [
        "document_id",
        "department",
        "title",
        "version",
        "status",
        "classification",
        "effective_date",
    ]

    mismatches = []

    for field in fields:
        if field not in record:
            mismatches.append(f"Manifest is missing field: {field}")
            continue

        manifest_value = str(record[field]).strip()
        document_value = str(getattr(document, field)).strip()

        if field in {"department", "status", "classification"}:
            equal = manifest_value.casefold() == document_value.casefold()
        else:
            equal = manifest_value == document_value

        if not equal:
            mismatches.append(
                f"{field}: manifest={manifest_value!r}, "
                f"markdown={document_value!r}"
            )

    return mismatches


def classify_document_change(
    previous: dict | None,
    document,
    relative_path: str,
) -> tuple[str, bool]:
    """Classify a document as added, unchanged, or changed."""

    if previous is None:
        return "added", False

    unchanged = (
        previous.get("content_hash") == document.content_hash
        and previous.get("version") == document.version
        and previous.get("source_path") == relative_path
        and previous.get("status") == document.status
    )

    if unchanged:
        return "unchanged", False

    version_changed = previous.get("version") != document.version

    return "changed", version_changed


def run_ingestion(
    chunk_config: ChunkingConfig | None = None,
    *,
    manifest_path: Path | None = None,
    corpus_root: Path | None = None,
    state_path: Path | None = None,
    chunks_path: Path | None = None,
    report_path: Path | None = None,
) -> dict:
    """
    Reconcile, parse, chunk, and incrementally track documents.

    Unavailable documents retain their previous chunks.
    Available documents receive freshly generated chunks.
    Confirmed removals are excluded from the new index.

    Optional paths allow isolated tests using temporary directories.
    """

    config = chunk_config or ChunkingConfig()

    manifest_path = Path(manifest_path or MANIFEST_PATH)
    corpus_root = Path(corpus_root or CORPUS_ROOT)
    state_path = Path(state_path or STATE_PATH)
    chunks_path = Path(chunks_path or CHUNKS_PATH)
    report_path = Path(report_path or PIPELINE_REPORT_PATH)

    previous_state = load_previous_state(state_path)
    previous_documents = previous_state["documents"]

    # Load the previous chunk index before processing anything.
    # A corrupt existing index must not be silently overwritten.
    previous_chunks = load_previous_chunks(chunks_path)

    reconciliation = reconcile_manifest(
        manifest_path,
        corpus_root,
    )

    current_documents = {}
    all_chunks = []
    errors = []
    metadata_mismatches = []

    added = []
    changed = []
    unchanged = []
    version_changed = []

    eligible_records = [
        record
        for record in reconciliation["documents"]
        if record["reconciliation_status"] == "found"
    ]

    for record in eligible_records:
        document_id = record["document_id"]
        relative_path = record["local_path"]
        source_path = corpus_root / relative_path

        try:
            document = parse_markdown_file(source_path)

            mismatches = validate_manifest_metadata(
                document,
                record,
            )

            if mismatches:
                metadata_mismatches.append({
                    "document_id": document_id,
                    "source_path": relative_path,
                    "mismatches": mismatches,
                })
                continue

            previous = previous_documents.get(document_id)

            change_status, has_version_changed = (
                classify_document_change(
                    previous,
                    document,
                    relative_path,
                )
            )

            if change_status == "added":
                added.append(document_id)

            elif change_status == "unchanged":
                unchanged.append(document_id)

            else:
                changed.append(document_id)

                if has_version_changed:
                    version_changed.append({
                        "document_id": document_id,
                        "previous_version": previous.get("version"),
                        "current_version": document.version,
                    })

            document_chunks = chunk_document(
                document,
                config,
            )

            current_documents[document_id] = {
                "document_id": document.document_id,
                "department": document.department,
                "title": document.title,
                "version": document.version,
                "status": document.status,
                "classification": document.classification,
                "effective_date": document.effective_date,
                "source_path": relative_path,
                "content_hash": document.content_hash,
                "change_status": change_status,
                "chunk_count": len(document_chunks),
            }

            all_chunks.extend(
                chunk.to_dict() for chunk in document_chunks
            )

        except Exception as exc:
            errors.append({
                "document_id": document_id,
                "source_path": relative_path,
                "error": str(exc),
            })

    # Missing or ambiguous manifest entries are not proof of deletion.
    unavailable_records = [
        record
        for record in reconciliation["documents"]
        if record["reconciliation_status"] != "found"
    ]

    unavailable_ids = {
        record["document_id"] for record in unavailable_records
    }

    reconciliation_complete = (
        reconciliation["missing"] == 0
        and reconciliation["duplicate_filename"] == 0
    )

    processing_complete = (
        not errors
        and not metadata_mismatches
        and len(current_documents) == len(eligible_records)
    )

    successful_run = processing_complete

    confirmed_removed = []

    if reconciliation_complete and processing_complete:
        confirmed_removed = sorted(
            set(previous_documents) - set(current_documents)
        )

    # Retain metadata for previously indexed unavailable documents.
    retained_unavailable = {
        document_id: previous_documents[document_id]
        for document_id in unavailable_ids
        if document_id in previous_documents
    }

    next_documents = {
        **retained_unavailable,
        **current_documents,
    }

    # Preserve old chunks only for unavailable documents.
    # All available documents use freshly generated chunks.
    preserved_chunks = [
        chunk
        for chunk in previous_chunks
        if chunk["document_id"] in unavailable_ids
        and chunk["document_id"] in retained_unavailable
    ]

    # Combine newly generated chunks and retained old chunks.
    combined_chunks = all_chunks + preserved_chunks

    # Guard against duplicate chunk IDs in the combined index.
    unique_chunks = []
    seen_chunk_ids = set()

    for chunk in combined_chunks:
        chunk_id = chunk.get("chunk_id")

        if chunk_id is not None:
            if chunk_id in seen_chunk_ids:
                continue

            seen_chunk_ids.add(chunk_id)

        unique_chunks.append(chunk)

    final_chunks = unique_chunks

    if successful_run:
        now = datetime.now(timezone.utc).isoformat()

        state = {
            "schema_version": 1,
            "updated_at": now,
            "chunking_config": {
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
            },
            "documents": next_documents,
        }

        chunks_data = {
            "schema_version": 1,
            "generated_at": now,
            "chunking_config": {
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
            },
            "total_chunks": len(final_chunks),
            "chunks": final_chunks,
        }

        atomic_write_json(chunks_path, chunks_data)
        atomic_write_json(state_path, state)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "successful_run": successful_run,
        "chunking_config": {
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
        },
        "manifest_summary": {
            "total_records": reconciliation["total_manifest_records"],
            "found": reconciliation["found"],
            "missing": reconciliation["missing"],
            "duplicate_filename": reconciliation["duplicate_filename"],
        },
        "ingestion_summary": {
            "eligible_documents": len(eligible_records),
            "processed_documents": len(current_documents),
            "total_chunks": len(final_chunks),
            "added": added,
            "changed": changed,
            "unchanged": unchanged,
            "removed": confirmed_removed,
            "unavailable_document_ids": sorted(unavailable_ids),
            "preserved_unavailable_chunks": len(preserved_chunks),
            "version_changed": version_changed,
        },
        "metadata_mismatches": metadata_mismatches,
        "errors": errors,
        "outputs_written": successful_run,
    }

    atomic_write_json(report_path, report)

    return report


def main() -> None:
    config = ChunkingConfig(
        chunk_size=220,
        chunk_overlap=40,
    )

    report = run_ingestion(config)

    print("=" * 60)
    print("ENTERPRISE DOCUMENT INGESTION PIPELINE")
    print("=" * 60)

    print(f"Successful run: {report['successful_run']}")

    manifest = report["manifest_summary"]

    print("\nMANIFEST")
    print(f"Total records: {manifest['total_records']}")
    print(f"Available:     {manifest['found']}")
    print(f"Missing:       {manifest['missing']}")
    print(f"Duplicates:    {manifest['duplicate_filename']}")

    summary = report["ingestion_summary"]

    print("\nINGESTION")
    print(f"Eligible documents:  {summary['eligible_documents']}")
    print(f"Processed documents: {summary['processed_documents']}")
    print(f"Total chunks:        {summary['total_chunks']}")
    print(f"Added:               {len(summary['added'])}")
    print(f"Changed:             {len(summary['changed'])}")
    print(f"Unchanged:           {len(summary['unchanged'])}")
    print(f"Removed:             {len(summary['removed'])}")
    print(f"Unavailable:         {len(summary['unavailable_document_ids'])}")
    print(
        "Preserved chunks:    "
        f"{summary['preserved_unavailable_chunks']}"
    )
    print(f"Version changes:     {len(summary['version_changed'])}")

    print("\nVALIDATION")
    print(f"Metadata mismatches: {len(report['metadata_mismatches'])}")
    print(f"Errors:              {len(report['errors'])}")

    if report["outputs_written"]:
        print("\nOUTPUT FILES")
        print(f"Chunks: {CHUNKS_PATH}")
        print(f"State:  {STATE_PATH}")

    else:
        print("\nWARNING: Outputs were not updated.")
        print("Resolve the errors or metadata mismatches first.")

    print(f"Report: {PIPELINE_REPORT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()


import csv
import json

from ingestion.pipeline import run_ingestion


def write_document(corpus_root, document_id, filename, title, content):
    folder = corpus_root / "hr"
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / filename
    path.write_text(
        f"""---
document_id: {document_id}
department: HR
title: {title}
version: 1.0
status: active
effective_date: 2026-01-01
classification: Internal
owner: HR Operations
---

# {title}

{content}
""",
        encoding="utf-8",
    )
    return filename


def write_manifest(manifest_path, records):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "document_id",
        "department",
        "title",
        "version",
        "status",
        "path",
        "classification",
        "effective_date",
    ]

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def manifest_record(document_id, filename, title):
    return {
        "document_id": document_id,
        "department": "HR",
        "title": title,
        "version": "1.0",
        "status": "active",
        "path": f"01_knowledge_corpus/hr/{filename}",
        "classification": "Internal",
        "effective_date": "2026-01-01",
    }


def run_test_pipeline(tmp_path, corpus_root, manifest_path):
    return run_ingestion(
        manifest_path=manifest_path,
        corpus_root=corpus_root,
        state_path=tmp_path / "processed" / "ingestion_state.json",
        chunks_path=tmp_path / "processed" / "processed_chunks.json",
        report_path=tmp_path / "reports" / "pipeline_report.json",
    )


def test_unavailable_document_is_not_confirmed_removed(tmp_path):
    corpus_root = tmp_path / "corpus"
    manifest_path = tmp_path / "manifest" / "corpus_manifest.csv"

    filename = write_document(
        corpus_root,
        "HR-001",
        "hr-001.md",
        "Annual Leave Policy",
        "Employees receive annual leave under company policy.",
    )

    write_manifest(
        manifest_path,
        [
            manifest_record("HR-001", filename, "Annual Leave Policy"),
            manifest_record(
                "HR-002",
                "hr-002_missing.md",
                "Onboarding Checklist",
            ),
        ],
    )

    first = run_test_pipeline(tmp_path, corpus_root, manifest_path)

    assert first["successful_run"] is True
    assert len(first["ingestion_summary"]["added"]) == 1

    state_path = tmp_path / "processed" / "ingestion_state.json"

    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["documents"]["HR-002"] = {
        "document_id": "HR-002",
        "version": "1.0",
        "content_hash": "previous-hash",
        "source_path": "hr/hr-002_missing.md",
        "status": "active",
    }
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    second = run_test_pipeline(tmp_path, corpus_root, manifest_path)

    summary = second["ingestion_summary"]

    assert second["successful_run"] is True
    assert "HR-002" in summary["unavailable_document_ids"]
    assert "HR-002" not in summary["removed"]

    updated_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert "HR-002" in updated_state["documents"]


def test_complete_manifest_can_confirm_removed_document(tmp_path):
    corpus_root = tmp_path / "corpus"
    manifest_path = tmp_path / "manifest" / "corpus_manifest.csv"

    filename = write_document(
        corpus_root,
        "HR-001",
        "hr-001.md",
        "Annual Leave Policy",
        "Employees receive annual leave under company policy.",
    )

    write_manifest(
        manifest_path,
        [manifest_record("HR-001", filename, "Annual Leave Policy")],
    )

    first = run_test_pipeline(tmp_path, corpus_root, manifest_path)

    assert first["successful_run"] is True

    state_path = tmp_path / "processed" / "ingestion_state.json"

    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["documents"]["HR-OLD"] = {
        "document_id": "HR-OLD",
        "version": "1.0",
        "content_hash": "old-hash",
        "source_path": "hr/hr-old.md",
        "status": "archived",
    }
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    second = run_test_pipeline(tmp_path, corpus_root, manifest_path)

    summary = second["ingestion_summary"]

    assert second["successful_run"] is True
    assert "HR-OLD" in summary["removed"]

    updated_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert "HR-OLD" not in updated_state["documents"]


def test_unavailable_document_retains_previous_chunks(tmp_path):
    corpus_root = tmp_path / "corpus"
    manifest_path = tmp_path / "manifest" / "corpus_manifest.csv"

    filename_1 = write_document(
        corpus_root,
        "HR-001",
        "hr-001.md",
        "Annual Leave Policy",
        "Employees receive annual leave under company policy.",
    )

    filename_2 = write_document(
        corpus_root,
        "HR-002",
        "hr-002.md",
        "Onboarding Checklist",
        "Managers must complete the employee onboarding checklist.",
    )

    write_manifest(
        manifest_path,
        [
            manifest_record("HR-001", filename_1, "Annual Leave Policy"),
            manifest_record("HR-002", filename_2, "Onboarding Checklist"),
        ],
    )

    first = run_test_pipeline(tmp_path, corpus_root, manifest_path)

    assert first["successful_run"] is True

    chunks_path = tmp_path / "processed" / "processed_chunks.json"

    original_data = json.loads(chunks_path.read_text(encoding="utf-8"))

    original_hr002_chunks = [
        chunk
        for chunk in original_data["chunks"]
        if chunk["document_id"] == "HR-002"
    ]

    assert original_hr002_chunks

    # Simulate the source file becoming unavailable while its
    # manifest record remains present.
    (corpus_root / "hr" / filename_2).unlink()

    second = run_test_pipeline(tmp_path, corpus_root, manifest_path)

    assert second["successful_run"] is True

    updated_data = json.loads(chunks_path.read_text(encoding="utf-8"))

    updated_hr002_chunks = [
        chunk
        for chunk in updated_data["chunks"]
        if chunk["document_id"] == "HR-002"
    ]

    # The old chunks must survive unchanged.
    assert updated_hr002_chunks == original_hr002_chunks

    # The available document must still be indexed.
    assert any(
        chunk["document_id"] == "HR-001"
        for chunk in updated_data["chunks"]
    )

    assert (
        second["ingestion_summary"]["preserved_unavailable_chunks"]
        == len(original_hr002_chunks)
    )

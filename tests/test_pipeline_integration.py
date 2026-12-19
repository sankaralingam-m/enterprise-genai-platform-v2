
import csv
import json

from ingestion.pipeline import run_ingestion


def create_document(
    corpus_root,
    document_id="HR-001",
    version="1.0",
    content="Employees receive annual leave according to company policy.",
):
    department_folder = corpus_root / "hr"
    department_folder.mkdir(parents=True, exist_ok=True)

    filename = "hr-001_annual_leave_policy.md"
    document_path = department_folder / filename

    document_path.write_text(
        f"""---
document_id: {document_id}
department: HR
title: Annual Leave Policy
version: {version}
status: active
effective_date: 2026-01-01
classification: Internal
owner: HR Operations
---

# Annual Leave Policy

{content}
""",
        encoding="utf-8",
    )

    return filename


def create_manifest(manifest_path, filename, version="1.0"):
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
        writer.writerow(
            {
                "document_id": "HR-001",
                "department": "HR",
                "title": "Annual Leave Policy",
                "version": version,
                "status": "active",
                "path": f"01_knowledge_corpus/hr/{filename}",
                "classification": "Internal",
                "effective_date": "2026-01-01",
            }
        )


def run_test_pipeline(tmp_path, filename, version="1.0"):
    corpus_root = tmp_path / "corpus"
    manifest_path = tmp_path / "manifest" / "corpus_manifest.csv"

    state_path = tmp_path / "processed" / "ingestion_state.json"
    chunks_path = tmp_path / "processed" / "chunks.json"
    report_path = tmp_path / "reports" / "pipeline_report.json"

    create_document(corpus_root, version=version)
    create_manifest(manifest_path, filename, version)

    result = run_ingestion(
        manifest_path=manifest_path,
        corpus_root=corpus_root,
        state_path=state_path,
        chunks_path=chunks_path,
        report_path=report_path,
    )

    return result, state_path, chunks_path, report_path


def test_initial_ingestion_adds_document(tmp_path):
    filename = "hr-001_annual_leave_policy.md"

    result, state_path, chunks_path, report_path = run_test_pipeline(
        tmp_path, filename
    )

    ingestion = result["ingestion_summary"]

    assert result["successful_run"] is True
    assert len(ingestion["added"]) == 1
    assert ingestion["processed_documents"] == 1
    assert state_path.exists()
    assert chunks_path.exists()
    assert report_path.exists()

    chunks_data = json.loads(chunks_path.read_text(encoding="utf-8"))
    assert len(chunks_data["chunks"]) >= 1


def test_second_ingestion_detects_unchanged_document(tmp_path):
    filename = "hr-001_annual_leave_policy.md"

    first, state_path, chunks_path, report_path = run_test_pipeline(
        tmp_path, filename
    )

    second = run_ingestion(
        manifest_path=tmp_path / "manifest" / "corpus_manifest.csv",
        corpus_root=tmp_path / "corpus",
        state_path=state_path,
        chunks_path=chunks_path,
        report_path=report_path,
    )

    first_summary = first["ingestion_summary"]
    second_summary = second["ingestion_summary"]

    assert len(first_summary["added"]) == 1
    assert len(second_summary["added"]) == 0
    assert len(second_summary["unchanged"]) == 1
    assert len(second_summary["changed"]) == 0


def test_changed_content_is_reindexed(tmp_path):
    filename = "hr-001_annual_leave_policy.md"

    _, state_path, chunks_path, report_path = run_test_pipeline(
        tmp_path, filename
    )

    document_path = tmp_path / "corpus" / "hr" / filename
    original = document_path.read_text(encoding="utf-8")

    document_path.write_text(
        original.replace(
            "Employees receive annual leave according to company policy.",
            "Employees receive twenty-five days of annual leave.",
        ),
        encoding="utf-8",
    )

    result = run_ingestion(
        manifest_path=tmp_path / "manifest" / "corpus_manifest.csv",
        corpus_root=tmp_path / "corpus",
        state_path=state_path,
        chunks_path=chunks_path,
        report_path=report_path,
    )

    ingestion = result["ingestion_summary"]

    assert len(ingestion["changed"]) == 1
    assert len(ingestion["added"]) == 0
    assert result["successful_run"] is True

    chunks_data = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = chunks_data["chunks"]

    assert any(
        "twenty-five days" in chunk["content"]
        for chunk in chunks
    )


def test_version_change_is_recorded(tmp_path):
    filename = "hr-001_annual_leave_policy.md"

    _, state_path, chunks_path, report_path = run_test_pipeline(
        tmp_path, filename
    )

    document_path = tmp_path / "corpus" / "hr" / filename
    content = document_path.read_text(encoding="utf-8")

    document_path.write_text(
        content.replace("version: 1.0", "version: 2.0"),
        encoding="utf-8",
    )

    manifest_path = tmp_path / "manifest" / "corpus_manifest.csv"
    create_manifest(manifest_path, filename, version="2.0")

    result = run_ingestion(
        manifest_path=manifest_path,
        corpus_root=tmp_path / "corpus",
        state_path=state_path,
        chunks_path=chunks_path,
        report_path=report_path,
    )

    ingestion = result["ingestion_summary"]

    assert len(ingestion["changed"]) == 1
    assert len(ingestion["version_changed"]) == 1
    assert ingestion["version_changed"][0]["previous_version"] == "1.0"
    assert ingestion["version_changed"][0]["current_version"] == "2.0"
    assert result["successful_run"] is True

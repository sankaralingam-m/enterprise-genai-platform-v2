
import csv

from ingestion.manifest_manager import reconcile_manifest


def test_manifest_reconciliation(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    (corpus / "hr-001_policy.md").write_text(
        "# HR Policy\nTest content",
        encoding="utf-8",
    )

    manifest = tmp_path / "manifest.csv"

    rows = [
        {
            "document_id": "HR-001",
            "department": "HR",
            "title": "HR Policy",
            "version": "1.0",
            "status": "active",
            "path": "01_knowledge_corpus/hr-001_policy.md",
            "classification": "Internal",
            "effective_date": "2026-01-01",
        },
        {
            "document_id": "IT-001",
            "department": "IT",
            "title": "IT Policy",
            "version": "1.0",
            "status": "active",
            "path": "01_knowledge_corpus/it-001_policy.md",
            "classification": "Internal",
            "effective_date": "2026-01-01",
        },
    ]

    with manifest.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    report = reconcile_manifest(manifest, corpus)

    assert report["total_manifest_records"] == 2
    assert report["found"] == 1
    assert report["missing"] == 1
    assert report["duplicate_filename"] == 0


def test_duplicate_filename_detection(tmp_path):
    corpus = tmp_path / "corpus"

    (corpus / "hr").mkdir(parents=True)
    (corpus / "backup").mkdir()

    (corpus / "hr" / "policy.md").write_text(
        "First",
        encoding="utf-8",
    )

    (corpus / "backup" / "policy.md").write_text(
        "Second",
        encoding="utf-8",
    )

    manifest = tmp_path / "manifest.csv"

    rows = [
        {
            "document_id": "HR-001",
            "department": "HR",
            "title": "Policy",
            "version": "1.0",
            "status": "active",
            "path": "policy.md",
            "classification": "Internal",
            "effective_date": "2026-01-01",
        }
    ]

    with manifest.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    report = reconcile_manifest(manifest, corpus)

    assert report["duplicate_filename"] == 1
    assert report["found"] == 0

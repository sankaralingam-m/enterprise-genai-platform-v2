
from ingestion.pipeline import (
    classify_document_change,
    validate_manifest_metadata,
)
from ingestion.markdown_parser import ParsedDocument


def make_document(
    version="1.0",
    content_hash="test-hash",
    status="active",
):
    return ParsedDocument(
        document_id="HR-001",
        department="HR",
        title="Annual Leave Policy",
        version=version,
        status=status,
        effective_date="2026-01-01",
        classification="Internal",
        owner="HR Operations",
        source_path="hr-001.md",
        content="Example policy content.",
        content_hash=content_hash,
    )


def make_manifest_record():
    return {
        "document_id": "HR-001",
        "department": "HR",
        "title": "Annual Leave Policy",
        "version": "1.0",
        "status": "active",
        "classification": "Internal",
        "effective_date": "2026-01-01",
    }


def make_previous_record(
    version="1.0",
    content_hash="test-hash",
    source_path="hr-001.md",
    status="active",
):
    return {
        "document_id": "HR-001",
        "version": version,
        "content_hash": content_hash,
        "source_path": source_path,
        "status": status,
    }


def test_manifest_metadata_validation_accepts_matching_fields():
    document = make_document()
    record = make_manifest_record()

    assert validate_manifest_metadata(document, record) == []


def test_manifest_metadata_validation_detects_mismatch():
    document = make_document()
    record = make_manifest_record()
    record["department"] = "Finance"

    mismatches = validate_manifest_metadata(document, record)

    assert len(mismatches) == 1
    assert "department" in mismatches[0]


def test_new_document_is_classified_as_added():
    document = make_document()

    result = classify_document_change(
        None,
        document,
        "hr-001.md",
    )

    assert result == ("added", False)


def test_identical_document_is_classified_as_unchanged():
    document = make_document()
    previous = make_previous_record()

    result = classify_document_change(
        previous,
        document,
        "hr-001.md",
    )

    assert result == ("unchanged", False)


def test_changed_content_is_classified_as_changed():
    document = make_document(content_hash="new-hash")
    previous = make_previous_record(content_hash="old-hash")

    result = classify_document_change(
        previous,
        document,
        "hr-001.md",
    )

    assert result == ("changed", False)


def test_version_change_is_detected():
    document = make_document(version="2.0")
    previous = make_previous_record(version="1.0")

    result = classify_document_change(
        previous,
        document,
        "hr-001.md",
    )

    assert result == ("changed", True)


def test_source_path_change_is_classified_as_changed():
    document = make_document()
    previous = make_previous_record(source_path="old-folder/hr-001.md")

    result = classify_document_change(
        previous,
        document,
        "hr-001.md",
    )

    assert result == ("changed", False)


def test_status_change_is_classified_as_changed():
    document = make_document(status="archived")
    previous = make_previous_record(status="active")

    result = classify_document_change(
        previous,
        document,
        "hr-001.md",
    )

    assert result == ("changed", False)


import csv
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest" / "corpus_manifest.csv"
CORPUS_ROOT = PROJECT_ROOT / "data" / "raw" / "knowledge_corpus"
REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "manifest_reconciliation.json"


def reconcile_manifest(manifest_path: Path, corpus_root: Path) -> dict:
    manifest_path = Path(manifest_path)
    corpus_root = Path(corpus_root)

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    if not corpus_root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_root}")

    file_index = {}

    for file_path in corpus_root.rglob("*.md"):
        file_index.setdefault(file_path.name.lower(), []).append(file_path)

    results = []

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required_columns = {
            "document_id",
            "department",
            "title",
            "version",
            "status",
            "path",
            "classification",
            "effective_date",
        }

        missing_columns = required_columns - set(reader.fieldnames or [])

        if missing_columns:
            raise ValueError(
                f"Manifest is missing columns: {sorted(missing_columns)}"
            )

        for row in reader:
            filename = Path(row["path"].replace("\\", "/")).name
            matches = file_index.get(filename.lower(), [])

            if len(matches) == 1:
                result_status = "found"
                local_path = str(matches[0].relative_to(corpus_root))

            elif len(matches) == 0:
                result_status = "missing"
                local_path = None

            else:
                result_status = "duplicate_filename"
                local_path = [
                    str(path.relative_to(corpus_root))
                    for path in matches
                ]

            results.append({
                "document_id": row["document_id"],
                "department": row["department"],
                "title": row["title"],
                "version": row["version"],
                "status": row["status"],
                "classification": row["classification"],
                "effective_date": row["effective_date"],
                "manifest_path": row["path"],
                "local_path": local_path,
                "reconciliation_status": result_status,
            })

    counts = Counter(
        item["reconciliation_status"] for item in results
    )

    department_summary = {}

    for department in sorted({item["department"] for item in results}):
        items = [
            item for item in results
            if item["department"] == department
        ]

        department_summary[department] = {
            "total": len(items),
            "found": sum(
                item["reconciliation_status"] == "found" for item in items
            ),
            "missing": sum(
                item["reconciliation_status"] == "missing" for item in items
            ),
            "duplicate_filename": sum(
                item["reconciliation_status"] == "duplicate_filename"
                for item in items
            ),
        }

    return {
        "manifest_file": str(manifest_path),
        "corpus_directory": str(corpus_root),
        "total_manifest_records": len(results),
        "local_markdown_files": sum(
            len(paths) for paths in file_index.values()
        ),
        "found": counts["found"],
        "missing": counts["missing"],
        "duplicate_filename": counts["duplicate_filename"],
        "department_summary": department_summary,
        "documents": results,
    }


def main():
    report = reconcile_manifest(MANIFEST_PATH, CORPUS_ROOT)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("MANIFEST RECONCILIATION COMPLETE")
    print("-" * 40)
    print(f"Manifest records: {report['total_manifest_records']}")
    print(f"Local Markdown files: {report['local_markdown_files']}")
    print(f"Found: {report['found']}")
    print(f"Missing: {report['missing']}")
    print(f"Duplicate filename matches: {report['duplicate_filename']}")

    print("\nDEPARTMENT SUMMARY")

    for department, values in report["department_summary"].items():
        print(
            f"{department}: {values['found']}/{values['total']} found, "
            f"{values['missing']} missing"
        )

    print(f"\nDetailed report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()

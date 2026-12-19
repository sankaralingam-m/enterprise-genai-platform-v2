"""Stable JSON and human-readable rendering for retrieval evaluations."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


METRIC_DEFINITIONS = {
    "recall_at_k": "For one expected document, 1 if it appears in the first K unique ranked document IDs, otherwise 0; macro-averaged over unique answerable questions.",
    "precision_at_k": "For one expected document, 1/K if it appears in the first K unique ranked document IDs, otherwise 0; macro-averaged over unique answerable questions.",
    "mrr_at_k": "Reciprocal rank of the expected document within the first K unique ranked document IDs, or 0 if absent; macro-averaged over unique answerable questions.",
    "document_deduplication": "Chunks are collapsed by document_id before ranking; a document rank is its first chunk occurrence.",
}


def to_json_text(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def to_markdown(report: dict[str, Any]) -> str:
    dataset = report["dataset"]
    lines = [
        "# Retrieval evaluation report",
        "",
        f"- Run timestamp (UTC): `{report['run_timestamp_utc']}`",
        f"- Elapsed seconds: `{report['elapsed_seconds']:.3f}`",
        f"- Dataset SHA256: `{dataset['sha256']}`",
        "",
        "## Dataset audit",
        "",
        f"- Source rows: {dataset['total_source_rows']}",
        f"- Unique questions across source: {dataset['unique_question_count']}",
        f"- Unique answerable / unanswerable across source: {dataset['unique_answerable_question_count']} / {dataset['unique_unanswerable_question_count']}",
        f"- Available documents: {dataset['available_document_count']}",
        f"- Available source rows with source title verbatim: {dataset['available_rows_with_source_title_verbatim']}/{dataset['available_source_row_count']}",
        f"- Available unique questions: {dataset['available_unique_question_count']} (answerable {dataset['available_answerable_question_count']}, unanswerable {dataset['available_unanswerable_question_count']})",
        f"- Excluded source rows: {dataset['excluded_rows_count']}",
        f"- Unavailable source document IDs ({len(dataset['unavailable_document_ids'])}): {', '.join(dataset['unavailable_document_ids'])}",
        "",
        "## Answerable retrieval metrics",
        "",
        "Scores use unique questions and unique document ranks. Repeated source rows do not receive extra weight.",
        "",
        "| Strategy | K | Recall@K | Precision@K | MRR@K |",
        "|---|---:|---:|---:|---:|",
    ]
    for strategy, data in report["metrics"].items():
        for k, scores in data["answerable"].items():
            lines.append(
                f"| {strategy} | {k} | {scores['recall']:.4f} | {scores['precision']:.4f} | {scores['mrr']:.4f} |"
            )
    lines.extend(["", "## Unanswerable retrieval behavior", ""])
    for strategy, data in report["metrics"].items():
        unanswerable = data["unanswerable"]
        lines.append(
            f"- **{strategy}:** {unanswerable['queries_with_any_retrieval']}/{unanswerable['question_count']} queries returned at least one document ({unanswerable['retrieval_any_document_rate']:.4f}). This is retrieval behavior, not answer success or validated abstention."
        )
    lines.extend([
        "",
        "Abstention metrics: **unavailable**. This project evaluates retrieval and has no established answer-abstention policy or threshold.",
        "",
        "## Configuration and limitations",
        "",
        f"- Embedding model: `{report['retrieval_configuration']['embedding_model']}`",
        f"- Embedding dimensions: `{report['retrieval_configuration']['embedding_dimensions']}`",
        f"- K values: `{', '.join(map(str, report['retrieval_configuration']['k_values']))}`",
        f"- Candidate K: `{report['retrieval_configuration']['candidate_k']}`",
        "- Vector index: temporary Qdrant directory; the persistent production collection is not used.",
    ])
    lines.extend(f"- {item}" for item in report["known_benchmark_limitations"])
    return "\n".join(lines) + "\n"


def write_report_files(
    report: dict[str, Any],
    output_dir: str | Path,
    *,
    timestamp: datetime | None = None,
) -> tuple[Path, Path]:
    """Write new timestamped reports without overwriting any existing file."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stamp = (timestamp or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = output / f"retrieval_evaluation_{stamp}.json"
    markdown_path = output / f"retrieval_evaluation_{stamp}.md"
    # Exclusive creation makes accidental report replacement impossible.
    with json_path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(to_json_text(report))
    try:
        with markdown_path.open("x", encoding="utf-8", newline="") as handle:
            handle.write(to_markdown(report))
    except Exception:
        json_path.unlink(missing_ok=True)
        raise
    return json_path, markdown_path

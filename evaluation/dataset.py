"""Ground-truth loading, validation, normalization, and availability audit."""

from __future__ import annotations

import csv
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class GroundTruthValidationError(ValueError):
    """Raised when ground-truth rows are missing or disagree on labels."""


def normalize_question(question: str) -> str:
    """Normalize Unicode, case, and whitespace for exact-question grouping."""
    if not isinstance(question, str):
        raise GroundTruthValidationError("question must be a string")
    normalized = unicodedata.normalize("NFKC", question)
    return " ".join(normalized.split()).casefold()


@dataclass(frozen=True)
class GroundTruthQuestion:
    normalized_question: str
    question: str
    question_ids: tuple[str, ...]
    expected_source_document_id: str
    answerable: bool
    department: str
    difficulty: str
    source_row_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PreparedDataset:
    total_source_rows: int
    unique_question_count: int
    unique_answerable_question_count: int
    unique_unanswerable_question_count: int
    available_questions: tuple[GroundTruthQuestion, ...]
    excluded_questions: tuple[GroundTruthQuestion, ...]
    excluded_rows_count: int
    unavailable_document_ids: tuple[str, ...]

    @property
    def available_answerable_questions(self) -> tuple[GroundTruthQuestion, ...]:
        return tuple(q for q in self.available_questions if q.answerable)

    @property
    def available_unanswerable_questions(self) -> tuple[GroundTruthQuestion, ...]:
        return tuple(q for q in self.available_questions if not q.answerable)

    @property
    def excluded_unique_question_count(self) -> int:
        return len(self.excluded_questions)


_REQUIRED_COLUMNS = {
    "question_id", "question", "answerable", "expected_source_document_id",
    "department", "difficulty",
}


def load_and_prepare_ground_truth(
    csv_path: str | Path,
    available_document_ids: set[str] | frozenset[str],
) -> PreparedDataset:
    """Validate all source rows, deduplicate normalized questions, and audit gaps.

    Duplicate questions must agree on answerability, department, and expected
    source. Inconsistency raises with the affected IDs; rows are never dropped
    to make an evaluation succeed.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth dataset not found: {path}")
    if not isinstance(available_document_ids, (set, frozenset)):
        raise GroundTruthValidationError("available_document_ids must be a set")
    if any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in available_document_ids):
        raise GroundTruthValidationError("available document IDs must be non-empty strings")

    grouped: dict[str, list[dict[str, Any]]] = {}
    total_rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = _REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise GroundTruthValidationError(
                f"Ground-truth dataset missing columns: {', '.join(sorted(missing))}"
            )
        for row_number, row in enumerate(reader, start=2):
            total_rows += 1
            question = (row.get("question") or "").strip()
            normalized = normalize_question(question)
            question_id = (row.get("question_id") or "").strip()
            source_id = (row.get("expected_source_document_id") or "").strip()
            department = (row.get("department") or "").strip()
            difficulty = (row.get("difficulty") or "").strip()
            answerable_raw = (row.get("answerable") or "").strip().casefold()
            if not question or not normalized:
                raise GroundTruthValidationError(f"Row {row_number} has an empty question")
            if not question_id:
                raise GroundTruthValidationError(f"Row {row_number} has an empty question_id")
            if not source_id:
                raise GroundTruthValidationError(f"Row {row_number} has no expected source document ID")
            if not department or not difficulty:
                raise GroundTruthValidationError(f"Row {row_number} has empty department or difficulty")
            if answerable_raw not in {"true", "false"}:
                raise GroundTruthValidationError(
                    f"Row {row_number} has invalid answerable value {answerable_raw!r}"
                )
            grouped.setdefault(normalized, []).append({
                "question": question,
                "question_id": question_id,
                "expected_source_document_id": source_id,
                "answerable": answerable_raw == "true",
                "department": department,
                "difficulty": difficulty,
                "row_number": row_number,
            })

    if total_rows == 0:
        raise GroundTruthValidationError("Ground-truth dataset contains no rows")

    unique_questions: list[GroundTruthQuestion] = []
    for normalized, rows in grouped.items():
        for field in ("answerable", "department", "expected_source_document_id"):
            observed = {row[field] for row in rows}
            if len(observed) != 1:
                ids = ", ".join(row["question_id"] for row in rows)
                raise GroundTruthValidationError(
                    f"Inconsistent {field} for normalized question IDs: {ids}"
                )
        first = rows[0]
        unique_questions.append(GroundTruthQuestion(
            normalized_question=normalized,
            question=first["question"],
            question_ids=tuple(row["question_id"] for row in rows),
            expected_source_document_id=first["expected_source_document_id"],
            answerable=first["answerable"],
            department=first["department"],
            difficulty=first["difficulty"],
            source_row_count=len(rows),
        ))

    available = tuple(q for q in unique_questions if q.expected_source_document_id in available_document_ids)
    excluded = tuple(q for q in unique_questions if q.expected_source_document_id not in available_document_ids)
    excluded_rows = sum(q.source_row_count for q in excluded)
    return PreparedDataset(
        total_source_rows=total_rows,
        unique_question_count=len(unique_questions),
        unique_answerable_question_count=sum(q.answerable for q in unique_questions),
        unique_unanswerable_question_count=sum(not q.answerable for q in unique_questions),
        available_questions=available,
        excluded_questions=excluded,
        excluded_rows_count=excluded_rows,
        unavailable_document_ids=tuple(sorted({q.expected_source_document_id for q in excluded})),
    )

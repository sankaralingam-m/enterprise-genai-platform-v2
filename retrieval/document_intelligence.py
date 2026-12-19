"""Metadata-aware relevance scoring and document version/conflict detection."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any


DEFAULT_BASE_SCORE_WEIGHT = 0.70
DEFAULT_METADATA_WEIGHT = 0.30

DEFAULT_ACTIVE_STATUS_SCORE = 1.00
DEFAULT_DRAFT_STATUS_SCORE = 0.45
DEFAULT_ARCHIVED_STATUS_SCORE = 0.15
DEFAULT_UNKNOWN_STATUS_SCORE = 0.50

DEFAULT_STATUS_SUBWEIGHT = 0.70
DEFAULT_VERSION_SUBWEIGHT = 0.15
DEFAULT_RECENCY_SUBWEIGHT = 0.15

_KNOWN_STATUSES = frozenset({"active", "draft", "archived"})
_VERSION_RE = re.compile(r"^[vV]?(\d+(?:\.\d+)*)$")


class DocumentIntelligenceError(Exception):
    """Base exception for document intelligence errors."""


class DocumentIntelligenceValidationError(DocumentIntelligenceError, ValueError):
    """Raised when configuration or input parameters are invalid."""


def _validate_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DocumentIntelligenceValidationError(
            f"{field_name} must be a positive integer."
        )
    return value


def _validate_non_negative_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DocumentIntelligenceValidationError(
            f"{field_name} must be a finite non-negative number."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise DocumentIntelligenceValidationError(
            f"{field_name} must be a finite non-negative number."
        )
    return numeric


def _validate_unit_score(value: Any, field_name: str) -> float:
    numeric = _validate_non_negative_float(value, field_name)
    if numeric > 1.0:
        raise DocumentIntelligenceValidationError(
            f"{field_name} must be between 0.0 and 1.0."
        )
    return numeric


def _extract_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _extract_optional_rank(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _clean_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else ""


def parse_status(raw_status: Any) -> str:
    """Safely normalize status into active, draft, archived, or unknown."""
    cleaned = _clean_str(raw_status).lower()
    return cleaned if cleaned in _KNOWN_STATUSES else "unknown"


def parse_version(raw_version: Any) -> tuple[int, ...] | None:
    """Parse dotted numeric version strings (e.g., '1.10' -> (1, 10))."""
    if isinstance(raw_version, bool):
        return None
    if isinstance(raw_version, int) and raw_version >= 0:
        return (raw_version,)
    if not isinstance(raw_version, str):
        return None

    cleaned = raw_version.strip()
    if not cleaned:
        return None

    match = _VERSION_RE.match(cleaned)
    if not match:
        return None

    parts = [int(segment) for segment in match.group(1).split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def parse_effective_date(raw_date: Any) -> date | None:
    """Safely parse ISO date or datetime strings into a date object."""
    if isinstance(raw_date, datetime):
        return raw_date.date()
    if isinstance(raw_date, date):
        return raw_date
    if not isinstance(raw_date, str):
        return None

    cleaned = raw_date.strip()
    if not cleaned:
        return None

    try:
        return date.fromisoformat(cleaned)
    except ValueError:
        pass

    try:
        normalized = cleaned.replace("Z", "+00:00")
        return datetime.fromisoformat(normalized).date()
    except ValueError:
        return None


@dataclass(frozen=True)
class DocumentIntelligenceConfig:
    """Configurable weights and status priorities for metadata scoring."""

    top_k: int | None = None
    base_score_weight: float = DEFAULT_BASE_SCORE_WEIGHT
    metadata_weight: float = DEFAULT_METADATA_WEIGHT
    active_status_score: float = DEFAULT_ACTIVE_STATUS_SCORE
    draft_status_score: float = DEFAULT_DRAFT_STATUS_SCORE
    archived_status_score: float = DEFAULT_ARCHIVED_STATUS_SCORE
    unknown_status_score: float = DEFAULT_UNKNOWN_STATUS_SCORE
    status_subweight: float = DEFAULT_STATUS_SUBWEIGHT
    version_subweight: float = DEFAULT_VERSION_SUBWEIGHT
    recency_subweight: float = DEFAULT_RECENCY_SUBWEIGHT

    def __post_init__(self) -> None:
        if self.top_k is not None:
            object.__setattr__(
                self, "top_k", _validate_positive_int(self.top_k, "top_k")
            )

        base_w = _validate_non_negative_float(
            self.base_score_weight, "base_score_weight"
        )
        meta_w = _validate_non_negative_float(
            self.metadata_weight, "metadata_weight"
        )
        if base_w + meta_w <= 0.0:
            raise DocumentIntelligenceValidationError(
                "base_score_weight + metadata_weight must be greater than zero."
            )
        object.__setattr__(self, "base_score_weight", base_w)
        object.__setattr__(self, "metadata_weight", meta_w)

        object.__setattr__(
            self,
            "active_status_score",
            _validate_unit_score(self.active_status_score, "active_status_score"),
        )
        object.__setattr__(
            self,
            "draft_status_score",
            _validate_unit_score(self.draft_status_score, "draft_status_score"),
        )
        object.__setattr__(
            self,
            "archived_status_score",
            _validate_unit_score(
                self.archived_status_score, "archived_status_score"
            ),
        )
        object.__setattr__(
            self,
            "unknown_status_score",
            _validate_unit_score(
                self.unknown_status_score, "unknown_status_score"
            ),
        )

        st_w = _validate_non_negative_float(
            self.status_subweight, "status_subweight"
        )
        ver_w = _validate_non_negative_float(
            self.version_subweight, "version_subweight"
        )
        rec_w = _validate_non_negative_float(
            self.recency_subweight, "recency_subweight"
        )
        if st_w + ver_w + rec_w <= 0.0:
            raise DocumentIntelligenceValidationError(
                "status_subweight + version_subweight + recency_subweight "
                "must be greater than zero."
            )
        object.__setattr__(self, "status_subweight", st_w)
        object.__setattr__(self, "version_subweight", ver_w)
        object.__setattr__(self, "recency_subweight", rec_w)


@dataclass(frozen=True)
class ScoredDocumentResult:
    """Retrieval candidate enriched with parsed metadata and adjusted score."""

    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    original_score: float
    rerank_score: float | None
    rrf_score: float | None
    lexical_score: float | None
    bm25_rank: int | None
    vector_rank: int | None
    status: str
    parsed_version: tuple[int, ...] | None
    parsed_effective_date: str | None
    metadata_score: float
    adjusted_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConflictWarning:
    """Structured metadata-only warning for lifecycle or version conflicts."""

    conflict_type: str
    severity: str
    message: str
    document_ids: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    metadata_summary: dict[str, Any]
    is_metadata_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocumentIntelligenceReport:
    """Combined output of metadata-aware scoring and conflict detection."""

    results: list[ScoredDocumentResult]
    warnings: list[ConflictWarning]
    has_conflicts: bool
    metadata_conflict_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [item.to_dict() for item in self.results],
            "warnings": [warning.to_dict() for warning in self.warnings],
            "has_conflicts": self.has_conflicts,
            "metadata_conflict_only": self.metadata_conflict_only,
        }


@dataclass(frozen=True)
class _ParsedCandidate:
    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    original_score: float
    rerank_score: float | None
    rrf_score: float | None
    lexical_score: float | None
    bm25_rank: int | None
    vector_rank: int | None
    base_score: float
    status: str
    raw_version: str
    parsed_version: tuple[int, ...] | None
    effective_date: date | None
    department: str
    title: str


def _get_field(raw: Any, field: str) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(field)
    return getattr(raw, field, None)


def _extract_candidate(raw: Any) -> _ParsedCandidate | None:
    """Safely extract fields from HybridSearchResult, RerankedResult, or Mapping."""
    if raw is None:
        return None

    chunk_id = _clean_str(_get_field(raw, "chunk_id"))
    if not chunk_id:
        return None

    raw_content = _get_field(raw, "content")
    if not isinstance(raw_content, str):
        return None

    raw_metadata = _get_field(raw, "metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}

    document_id = _clean_str(_get_field(raw, "document_id"))
    if not document_id:
        document_id = _clean_str(metadata.get("document_id"))

    metadata.setdefault("chunk_id", chunk_id)
    if document_id and not metadata.get("document_id"):
        metadata["document_id"] = document_id

    rerank_score = _extract_finite_float(_get_field(raw, "rerank_score"))
    rrf_score = _extract_finite_float(_get_field(raw, "rrf_score"))
    explicit_original = _extract_finite_float(_get_field(raw, "original_score"))
    generic_score = _extract_finite_float(_get_field(raw, "score"))
    lexical_score = _extract_finite_float(_get_field(raw, "lexical_score"))

    if explicit_original is not None:
        original_score = explicit_original
    elif rrf_score is not None:
        original_score = rrf_score
    elif generic_score is not None:
        original_score = generic_score
    elif rerank_score is not None:
        original_score = rerank_score
    else:
        original_score = 0.0

    if rerank_score is not None:
        base_score = rerank_score
    elif rrf_score is not None:
        base_score = rrf_score
    else:
        base_score = original_score

    raw_status = metadata.get("status")
    if raw_status is None:
        raw_status = _get_field(raw, "status")

    raw_version_val = metadata.get("version")
    if raw_version_val is None:
        raw_version_val = _get_field(raw, "version")

    raw_date = metadata.get("effective_date")
    if raw_date is None:
        raw_date = _get_field(raw, "effective_date")

    raw_dept = metadata.get("department")
    if raw_dept is None:
        raw_dept = _get_field(raw, "department")

    raw_title = metadata.get("title")
    if raw_title is None:
        raw_title = _get_field(raw, "title")

    return _ParsedCandidate(
        chunk_id=chunk_id,
        document_id=document_id,
        content=raw_content,
        metadata=metadata,
        original_score=original_score,
        rerank_score=rerank_score,
        rrf_score=rrf_score,
        lexical_score=lexical_score,
        bm25_rank=_extract_optional_rank(_get_field(raw, "bm25_rank")),
        vector_rank=_extract_optional_rank(_get_field(raw, "vector_rank")),
        base_score=max(0.0, base_score),
        status=parse_status(raw_status),
        raw_version=_clean_str(raw_version_val),
        parsed_version=parse_version(raw_version_val),
        effective_date=parse_effective_date(raw_date),
        department=_clean_str(raw_dept),
        title=_clean_str(raw_title),
    )


def _normalize_candidates(raw_candidates: Any) -> list[_ParsedCandidate]:
    """Validate candidates and deduplicate by chunk_id, keeping best base_score."""
    if raw_candidates is None or isinstance(
        raw_candidates, (str, bytes, Mapping)
    ):
        return []
    if not isinstance(raw_candidates, Iterable):
        return []

    by_id: dict[str, _ParsedCandidate] = {}
    for item in raw_candidates:
        parsed = _extract_candidate(item)
        if parsed is None:
            continue
        existing = by_id.get(parsed.chunk_id)
        if existing is None or parsed.base_score > existing.base_score:
            by_id[parsed.chunk_id] = parsed
    return list(by_id.values())


def _compute_version_scores(
    candidates: list[_ParsedCandidate],
) -> dict[tuple[int, ...], float]:
    distinct_versions = sorted(
        {c.parsed_version for c in candidates if c.parsed_version is not None}
    )
    count = len(distinct_versions)
    if count == 0:
        return {}
    if count == 1:
        return {distinct_versions[0]: 1.0}
    return {
        version: (idx + 1) / count
        for idx, version in enumerate(distinct_versions)
    }


def _compute_recency_scores(
    candidates: list[_ParsedCandidate],
) -> dict[date, float]:
    distinct_dates = sorted(
        {c.effective_date for c in candidates if c.effective_date is not None}
    )
    if not distinct_dates:
        return {}
    if len(distinct_dates) == 1:
        return {distinct_dates[0]: 1.0}

    min_date = distinct_dates[0]
    span_days = (distinct_dates[-1] - min_date).days
    if span_days <= 0:
        return {d: 1.0 for d in distinct_dates}

    return {
        d: 0.2 + 0.8 * ((d - min_date).days / span_days)
        for d in distinct_dates
    }


def _version_identity(candidate: _ParsedCandidate) -> str | None:
    if candidate.parsed_version is not None:
        return ".".join(str(part) for part in candidate.parsed_version)
    if candidate.raw_version:
        return candidate.raw_version.lower()
    return None


def detect_metadata_conflicts(
    candidates: Iterable[_ParsedCandidate],
) -> list[ConflictWarning]:
    """Detect lifecycle, version, and title collisions from metadata alone."""
    candidate_list = list(candidates)
    if not candidate_list:
        return []

    warnings: list[ConflictWarning] = []

    by_doc_id: dict[str, list[_ParsedCandidate]] = defaultdict(list)
    by_dept_title: dict[tuple[str, str], list[_ParsedCandidate]] = defaultdict(list)
    draft_items: list[_ParsedCandidate] = []
    archived_items: list[_ParsedCandidate] = []

    for item in candidate_list:
        if item.document_id:
            by_doc_id[item.document_id].append(item)
        if item.department and item.title:
            by_dept_title[(item.department.lower(), item.title.lower())].append(
                item
            )
        if item.status == "draft":
            draft_items.append(item)
        elif item.status == "archived":
            archived_items.append(item)

    for doc_id in sorted(by_doc_id):
        group = by_doc_id[doc_id]
        versions = sorted(
            {
                ver
                for item in group
                if (ver := _version_identity(item)) is not None
            }
        )
        if len(versions) > 1:
            warnings.append(
                ConflictWarning(
                    conflict_type="multiple_versions_same_document",
                    severity="medium",
                    message=(
                        f"Metadata indicates multiple versions ({', '.join(versions)}) "
                        f"for document_id '{doc_id}'."
                    ),
                    document_ids=(doc_id,),
                    chunk_ids=tuple(sorted(item.chunk_id for item in group)),
                    metadata_summary={
                        "document_id": doc_id,
                        "versions": versions,
                        "statuses": sorted({item.status for item in group}),
                    },
                )
            )

        active_group = [item for item in group if item.status == "active"]
        active_versions = sorted(
            {
                ver
                for item in active_group
                if (ver := _version_identity(item)) is not None
            }
        )
        if len(active_versions) > 1:
            warnings.append(
                ConflictWarning(
                    conflict_type="multiple_active_versions",
                    severity="high",
                    message=(
                        f"Metadata indicates multiple active versions "
                        f"({', '.join(active_versions)}) for document_id '{doc_id}'."
                    ),
                    document_ids=(doc_id,),
                    chunk_ids=tuple(
                        sorted(item.chunk_id for item in active_group)
                    ),
                    metadata_summary={
                        "document_id": doc_id,
                        "active_versions": active_versions,
                    },
                )
            )

    for dept_norm, title_norm in sorted(by_dept_title):
        group = by_dept_title[(dept_norm, title_norm)]
        distinct_doc_ids = sorted(
            {item.document_id for item in group if item.document_id}
        )
        if len(distinct_doc_ids) > 1:
            warnings.append(
                ConflictWarning(
                    conflict_type="title_collision_in_department",
                    severity="medium",
                    message=(
                        f"Metadata shows multiple document IDs "
                        f"({', '.join(distinct_doc_ids)}) sharing title "
                        f"'{group[0].title}' in department '{group[0].department}'."
                    ),
                    document_ids=tuple(distinct_doc_ids),
                    chunk_ids=tuple(sorted(item.chunk_id for item in group)),
                    metadata_summary={
                        "department": group[0].department,
                        "title": group[0].title,
                        "document_ids": distinct_doc_ids,
                        "statuses": sorted({item.status for item in group}),
                    },
                )
            )

    if draft_items:
        warnings.append(
            ConflictWarning(
                conflict_type="draft_result_present",
                severity="low",
                message=(
                    f"Retrieved {len(draft_items)} draft chunk(s) based on "
                    "document status metadata."
                ),
                document_ids=tuple(
                    sorted({i.document_id for i in draft_items if i.document_id})
                ),
                chunk_ids=tuple(sorted(i.chunk_id for i in draft_items)),
                metadata_summary={"status": "draft", "count": len(draft_items)},
            )
        )

    if archived_items:
        warnings.append(
            ConflictWarning(
                conflict_type="archived_result_present",
                severity="medium",
                message=(
                    f"Retrieved {len(archived_items)} archived chunk(s) based on "
                    "document status metadata."
                ),
                document_ids=tuple(
                    sorted(
                        {i.document_id for i in archived_items if i.document_id}
                    )
                ),
                chunk_ids=tuple(sorted(i.chunk_id for i in archived_items)),
                metadata_summary={
                    "status": "archived",
                    "count": len(archived_items),
                },
            )
        )

    warnings.sort(
        key=lambda w: (w.conflict_type, w.document_ids, w.chunk_ids)
    )
    return warnings


class DocumentIntelligence:
    """Applies metadata-aware scoring and detects metadata-level conflicts."""

    def __init__(
        self,
        *,
        top_k: int | None = None,
        base_score_weight: float = DEFAULT_BASE_SCORE_WEIGHT,
        metadata_weight: float = DEFAULT_METADATA_WEIGHT,
        active_status_score: float = DEFAULT_ACTIVE_STATUS_SCORE,
        draft_status_score: float = DEFAULT_DRAFT_STATUS_SCORE,
        archived_status_score: float = DEFAULT_ARCHIVED_STATUS_SCORE,
        unknown_status_score: float = DEFAULT_UNKNOWN_STATUS_SCORE,
        status_subweight: float = DEFAULT_STATUS_SUBWEIGHT,
        version_subweight: float = DEFAULT_VERSION_SUBWEIGHT,
        recency_subweight: float = DEFAULT_RECENCY_SUBWEIGHT,
        config: DocumentIntelligenceConfig | None = None,
    ) -> None:
        self._config = config or DocumentIntelligenceConfig(
            top_k=top_k,
            base_score_weight=base_score_weight,
            metadata_weight=metadata_weight,
            active_status_score=active_status_score,
            draft_status_score=draft_status_score,
            archived_status_score=archived_status_score,
            unknown_status_score=unknown_status_score,
            status_subweight=status_subweight,
            version_subweight=version_subweight,
            recency_subweight=recency_subweight,
        )

    @property
    def config(self) -> DocumentIntelligenceConfig:
        return self._config

    def _status_score(self, status: str) -> float:
        if status == "active":
            return self._config.active_status_score
        if status == "draft":
            return self._config.draft_status_score
        if status == "archived":
            return self._config.archived_status_score
        return self._config.unknown_status_score

    def evaluate(
        self,
        candidates: Iterable[Any] | None,
        top_k: int | None = None,
    ) -> DocumentIntelligenceReport:
        """Score candidates with metadata awareness and report metadata conflicts."""
        effective_top_k = (
            self._config.top_k
            if top_k is None
            else _validate_positive_int(top_k, "top_k")
        )

        parsed_candidates = _normalize_candidates(candidates)
        if not parsed_candidates:
            return DocumentIntelligenceReport(
                results=[],
                warnings=[],
                has_conflicts=False,
                metadata_conflict_only=True,
            )

        warnings = detect_metadata_conflicts(parsed_candidates)

        max_base = max(
            (item.base_score for item in parsed_candidates),
            default=0.0,
        )
        version_scores = _compute_version_scores(parsed_candidates)
        recency_scores = _compute_recency_scores(parsed_candidates)

        st_w = self._config.status_subweight
        ver_w = self._config.version_subweight
        rec_w = self._config.recency_subweight
        meta_sub_sum = st_w + ver_w + rec_w

        base_w = self._config.base_score_weight
        meta_w = self._config.metadata_weight
        total_w = base_w + meta_w

        scored_entries: list[tuple[tuple[Any, ...], ScoredDocumentResult]] = []
        for item in parsed_candidates:
            norm_base = item.base_score / max_base if max_base > 0.0 else 0.0
            st_score = self._status_score(item.status)
            ver_score = (
                version_scores.get(item.parsed_version, 0.0)
                if item.parsed_version is not None
                else 0.0
            )
            rec_score = (
                recency_scores.get(item.effective_date, 0.0)
                if item.effective_date is not None
                else 0.0
            )

            metadata_score = (
                st_w * st_score + ver_w * ver_score + rec_w * rec_score
            ) / meta_sub_sum
            adjusted_score = (
                base_w * norm_base + meta_w * metadata_score
            ) / total_w

            result = ScoredDocumentResult(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                content=item.content,
                metadata=dict(item.metadata),
                original_score=item.original_score,
                rerank_score=item.rerank_score,
                rrf_score=item.rrf_score,
                lexical_score=item.lexical_score,
                bm25_rank=item.bm25_rank,
                vector_rank=item.vector_rank,
                status=item.status,
                parsed_version=item.parsed_version,
                parsed_effective_date=(
                    item.effective_date.isoformat()
                    if item.effective_date is not None
                    else None
                ),
                metadata_score=metadata_score,
                adjusted_score=adjusted_score,
            )
            sort_key = (
                -adjusted_score,
                -item.base_score,
                -st_score,
                item.chunk_id,
            )
            scored_entries.append((sort_key, result))

        scored_entries.sort(key=lambda pair: pair[0])
        ordered_results = [pair[1] for pair in scored_entries]
        if effective_top_k is not None:
            ordered_results = ordered_results[:effective_top_k]

        return DocumentIntelligenceReport(
            results=ordered_results,
            warnings=warnings,
            has_conflicts=bool(warnings),
            metadata_conflict_only=True,
        )

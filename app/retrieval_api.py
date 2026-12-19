"""Injectable FastAPI integration for advanced document retrieval."""

from __future__ import annotations

import inspect
from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from retrieval.access_control import (
    AccessAuthorizationError,
    AccessContext,
    AccessPolicy,
)


class VectorAdapterError(RuntimeError):
    """A safe, stage-specific error raised by the query-to-vector adapter."""

    def __init__(self, stage: str) -> None:
        self.stage = stage
        super().__init__(f"Vector retrieval failed during {stage}.")


class QueryVectorRetriever:
    """Adapt ``embed_text`` plus Qdrant ``search(vector, ...)`` to query search.

    Both dependencies are injected. This adapter does not construct, open, or
    write to a Qdrant collection.
    """

    def __init__(self, embedder: Any, vector_store: Any) -> None:
        if not callable(getattr(embedder, "embed_text", None)):
            raise ValueError("embedder must provide embed_text(text)")
        if not callable(getattr(vector_store, "search", None)):
            raise ValueError("vector_store must provide search(vector, top_k=...)")
        self._embedder = embedder
        self._vector_store = vector_store

    def search(self, query: str, top_k: int = 5) -> list[Any]:
        try:
            vector = self._embedder.embed_text(query)
        except Exception as exc:
            raise VectorAdapterError("query embedding") from exc
        try:
            return self._vector_store.search(vector, top_k=top_k)
        except Exception as exc:
            raise VectorAdapterError("vector-store search") from exc


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    strategy: Literal["bm25", "vector", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=100)
    rerank: bool = False


class RetrievalResult(BaseModel):
    chunk_id: str
    document_id: str = ""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
    original_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    adjusted_score: float | None = None
    bm25_rank: int | None = None
    vector_rank: int | None = None
    status: str | None = None


class RetrievalResponse(BaseModel):
    strategy: Literal["bm25", "vector", "hybrid"]
    results: list[RetrievalResult]
    warnings: list[dict[str, Any]] = Field(default_factory=list)


def _as_mapping(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return dict(item)
    converter = getattr(item, "to_dict", None)
    if callable(converter):
        value = converter()
        if isinstance(value, dict):
            return dict(value)
    if is_dataclass(item):
        return asdict(item)
    fields = (
        "chunk_id", "document_id", "content", "metadata", "score",
        "original_score", "rrf_score", "rerank_score", "adjusted_score",
        "bm25_rank", "vector_rank", "status",
    )
    return {name: getattr(item, name) for name in fields if hasattr(item, name)}


def _stable_identity(item: Any) -> tuple[str, str] | None:
    """Return (document_id, chunk_id), allowing Qdrant's payload metadata form."""
    mapped = _as_mapping(item)
    metadata = mapped.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    document_id = mapped.get("document_id") or metadata.get("document_id")
    chunk_id = mapped.get("chunk_id") or metadata.get("chunk_id")
    if not isinstance(document_id, str) or not document_id.strip():
        return None
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        return None
    return document_id.strip(), chunk_id.strip()


_TRANSFORM_SCORE_FIELDS = (
    "score", "original_score", "rrf_score", "rerank_score", "lexical_score",
    "adjusted_score", "metadata_score", "bm25_rank", "vector_rank", "status",
    "parsed_version", "parsed_effective_date",
)


def _retain_authorized_subset(
    transformed: Any,
    authorized_before: list[Any],
    policy: AccessPolicy,
    principal: AccessContext | dict[str, Any],
) -> list[dict[str, Any]]:
    """Keep only prior authorized identities and original content/metadata.

    Transformations may change ranking fields, but cannot replace the source
    content or permission-bearing metadata associated with an authorized hit.
    """
    if transformed is None:
        return []
    try:
        transformed_items = list(transformed)
    except TypeError:
        return []

    prior: dict[tuple[str, str], dict[str, Any]] = {}
    for item in authorized_before:
        identity = _stable_identity(item)
        if identity is None:
            continue
        source = _as_mapping(item)
        source["document_id"], source["chunk_id"] = identity
        prior[identity] = source

    retained: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in transformed_items:
        identity = _stable_identity(item)
        if identity is None or identity not in prior or identity in seen:
            continue
        seen.add(identity)
        candidate = dict(prior[identity])
        output = _as_mapping(item)
        for name in _TRANSFORM_SCORE_FIELDS:
            if name in output:
                candidate[name] = output[name]
        retained.append(candidate)
    # Re-evaluate the source permission metadata after each transformation.
    return policy.filter_results(retained, principal)


class AdvancedRetrievalService:
    """Orchestrates injected retrievers and filters before content processing."""

    def __init__(
        self,
        *,
        policy: AccessPolicy,
        bm25: Any = None,
        vector: Any = None,
        hybrid: Any = None,
        reranker: Any = None,
        document_intelligence: Any = None,
    ) -> None:
        self.policy = policy
        self.bm25 = bm25
        self.vector = vector
        self.hybrid = hybrid
        self.reranker = reranker
        self.document_intelligence = document_intelligence

    def search(
        self,
        request: RetrievalRequest,
        principal: AccessContext | dict[str, Any],
    ) -> RetrievalResponse:
        component = {"bm25": self.bm25, "vector": self.vector, "hybrid": self.hybrid}[request.strategy]
        if component is None or not callable(getattr(component, "search", None)):
            raise RuntimeError(f"{request.strategy} retrieval is not configured")
        query = request.query.strip()
        if not query:
            raise ValueError("query cannot contain only whitespace")
        if request.strategy == "bm25":
            candidates = component.search(query, top_k=request.top_k)
        elif request.strategy == "vector":
            candidates = component.search(query, top_k=request.top_k)
        else:
            candidates = component.search(query, top_k=request.top_k)

        # Authorization is applied to raw candidates before content is reranked,
        # scored, or serialized. Metadata only supplies document attributes.
        authorized = self.policy.filter_results(candidates, principal)
        authorized = [item for item in authorized if _stable_identity(item) is not None]
        if request.rerank:
            if self.reranker is None:
                raise RuntimeError("reranking is not configured")
            transformed = self.reranker.rerank(query, authorized, top_k=request.top_k)
            authorized = _retain_authorized_subset(
                transformed, authorized, self.policy, principal
            )
        warnings: list[dict[str, Any]] = []
        if self.document_intelligence is not None:
            report = self.document_intelligence.evaluate(authorized, top_k=request.top_k)
            authorized = _retain_authorized_subset(
                report.results, authorized, self.policy, principal
            )
            warnings = [
                warning.to_dict() if callable(getattr(warning, "to_dict", None)) else _as_mapping(warning)
                for warning in report.warnings
            ]
        return RetrievalResponse(
            strategy=request.strategy,
            results=[RetrievalResult(**_as_mapping(item)) for item in authorized],
            warnings=warnings,
        )


router = APIRouter()


async def _resolve_principal(request: Request) -> AccessContext | dict[str, Any]:
    resolver: Callable[..., Any] | None = getattr(request.app.state, "retrieval_principal_resolver", None)
    if not callable(resolver):
        raise HTTPException(status_code=401, detail={"code": "authentication_required", "message": "A trusted principal resolver is not configured."})
    try:
        principal = resolver(request)
        if inspect.isawaitable(principal):
            principal = await principal
    except HTTPException as exc:
        # Resolver-provided details are not assumed safe for client disclosure.
        status_code = exc.status_code if exc.status_code in (401, 403) else 401
        raise HTTPException(
            status_code=status_code,
            detail={"code": "authentication_failed", "message": "The principal could not be resolved."},
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=401, detail={"code": "authentication_failed", "message": "The principal could not be resolved."}) from exc
    return principal


@router.post("/retrieval/search", response_model=RetrievalResponse)
async def retrieve(payload: RetrievalRequest, request: Request) -> RetrievalResponse:
    service: AdvancedRetrievalService | None = getattr(request.app.state, "advanced_retrieval_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail={"code": "retrieval_unavailable", "message": "Retrieval service is not configured."})
    principal = await _resolve_principal(request)
    try:
        return service.search(payload, principal)
    except AccessAuthorizationError as exc:
        status = 401 if exc.error.code == "missing_principal" else 403
        raise HTTPException(status_code=status, detail=exc.to_dict()) from exc
    except ValueError as exc:
        # Request-schema validation happens before this handler; component errors
        # must not echo arbitrary backend messages to the caller.
        raise HTTPException(status_code=502, detail={"code": "retrieval_failed", "message": "Retrieval could not be completed."}) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail={"code": "retrieval_component_unavailable", "message": "A retrieval component is unavailable."}) from exc
    except Exception as exc:
        # Do not expose backend exception details or any candidate content.
        raise HTTPException(status_code=502, detail={"code": "retrieval_failed", "message": "Retrieval could not be completed."}) from exc

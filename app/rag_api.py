"""Injectable FastAPI integration for Advanced RAG question answering."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from app.retrieval_api import _resolve_principal
from rag.conversation_memory import (
    ConversationLimitError,
    ConversationMemoryManager,
    ConversationSessionNotFoundError,
    ConversationValidationError,
    MAX_SESSION_ID_LENGTH,
)
from rag.service import (
    RAGGenerationError,
    RAGRetrievalError,
    RAGService,
    RAGValidationError,
)
from retrieval.access_control import AccessAuthorizationError


class RAGAnswerRequest(BaseModel):
    """Validated request schema for ``POST /rag/answer``.

    Intentionally excludes caller identity, role, or department fields.
    Authorization principals are resolved exclusively server-side via
    ``app.state.retrieval_principal_resolver``.
    """

    query: str = Field(min_length=1, max_length=4000)
    strategy: Literal["bm25", "vector", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=100)
    rerank: bool = False
    session_id: str | None = Field(default=None, min_length=1, max_length=MAX_SESSION_ID_LENGTH)
    create_session: bool = False

    @field_validator("query")
    @classmethod
    def _reject_whitespace_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query cannot contain only whitespace")
        return value

    @field_validator("session_id")
    @classmethod
    def _reject_whitespace_session_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("session_id cannot contain only whitespace")
        return value


class RAGCitationResponse(BaseModel):
    """Structured citation metadata returned for a grounded answer."""

    source_ref: str
    index: int
    chunk_id: str
    document_id: str
    title: str | None = None
    version: str | None = None
    status: str | None = None
    effective_date: str | None = None
    source_path: str | None = None
    department: str | None = None
    classification: str | None = None
    chunk_index: int | None = None
    truncated: bool = False


class RAGAnswerResponse(BaseModel):
    """Structured response schema for ``POST /rag/answer``."""

    answer: str
    citations: list[RAGCitationResponse] = Field(default_factory=list)
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    abstained: bool
    abstention_reason: str | None = None
    model: str | None = None
    strategy: Literal["bm25", "vector", "hybrid"] | None = None
    session_id: str | None = None


class RAGSessionCreateResponse(BaseModel):
    """Structured response schema for ``POST /rag/sessions``."""

    session_id: str
    expires_at: float


class RAGSessionClearResponse(BaseModel):
    """Structured response schema for ``DELETE /rag/sessions/{session_id}``."""

    session_id: str
    cleared: bool


router = APIRouter()


def _get_conversation_memory(request: Request) -> ConversationMemoryManager:
    service: RAGService | None = getattr(request.app.state, "rag_service", None)
    memory = service.conversation_memory if service is not None else None
    if memory is None:
        memory = getattr(request.app.state, "conversation_memory", None)
    if memory is None:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "conversation_memory_unavailable",
                "message": "Conversation memory is not configured.",
            },
        )
    return memory


@router.post("/rag/sessions", response_model=RAGSessionCreateResponse)
async def create_rag_session(request: Request) -> RAGSessionCreateResponse:
    """Create a new conversation session bound to the server-resolved principal."""
    memory = _get_conversation_memory(request)
    principal = await _resolve_principal(request)
    try:
        session = memory.create_session(principal=principal)
    except AccessAuthorizationError as exc:
        status_code = 401 if exc.error.code == "missing_principal" else 403
        raise HTTPException(status_code=status_code, detail=exc.to_dict()) from exc
    except ConversationLimitError as exc:
        raise HTTPException(status_code=429, detail=exc.to_dict()) from exc
    except ConversationValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.to_dict()) from exc
    return RAGSessionCreateResponse(
        session_id=session.session_id,
        expires_at=session.expires_at,
    )


@router.delete("/rag/sessions/{session_id}", response_model=RAGSessionClearResponse)
async def clear_rag_session(
    session_id: str,
    request: Request,
) -> RAGSessionClearResponse:
    """Clear an owned conversation session."""
    memory = _get_conversation_memory(request)
    principal = await _resolve_principal(request)
    try:
        cleared = memory.clear_session(session_id, principal=principal)
    except AccessAuthorizationError as exc:
        status_code = 401 if exc.error.code == "missing_principal" else 403
        raise HTTPException(status_code=status_code, detail=exc.to_dict()) from exc
    except ConversationValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.to_dict()) from exc
    return RAGSessionClearResponse(session_id=session_id, cleared=cleared)


@router.post("/rag/answer", response_model=RAGAnswerResponse)
async def answer_question(
    payload: RAGAnswerRequest,
    request: Request,
) -> RAGAnswerResponse:
    """Answer a question using authorized retrieval, ContextBuilder, and local LLM."""
    service: RAGService | None = getattr(request.app.state, "rag_service", None)
    if service is None:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "rag_unavailable",
                "message": "RAG service is not configured.",
            },
        )

    principal = await _resolve_principal(request)

    try:
        # RAGService.answer executes synchronous retrieval in a worker thread.
        result = await service.answer(
            payload.query,
            principal=principal,
            strategy=payload.strategy,
            top_k=payload.top_k,
            rerank=payload.rerank,
            session_id=payload.session_id,
            create_session=payload.create_session,
        )
    except AccessAuthorizationError as exc:
        status_code = 401 if exc.error.code == "missing_principal" else 403
        raise HTTPException(status_code=status_code, detail=exc.to_dict()) from exc
    except ConversationSessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.to_dict()) from exc
    except ConversationLimitError as exc:
        raise HTTPException(status_code=429, detail=exc.to_dict()) from exc
    except ConversationValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.to_dict()) from exc
    except RAGValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "invalid_request",
                "message": "Invalid RAG request parameters.",
            },
        ) from exc
    except RAGRetrievalError as exc:
        raise HTTPException(status_code=502, detail=exc.to_dict()) from exc
    except RAGGenerationError as exc:
        raise HTTPException(status_code=502, detail=exc.to_dict()) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "code": "rag_failed",
                "message": "RAG answer generation could not be completed.",
            },
        ) from exc

    return RAGAnswerResponse(**result.to_dict())

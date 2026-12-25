"""Safe, explicit composition and lifecycle management for Advanced RAG.

Security notes:
    - Production authentication is NOT implemented in this module.
    - The optional development-only Customer Support principal resolver is
      DISABLED by default and requires explicit opt-in via ``ENABLE_DEV_AUTH``.
    - Initialization never runs document ingestion and never silently creates
      an empty Qdrant collection as a ready knowledge base.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from app.config import (
    EXPECTED_VECTOR_SIZE,
    OLLAMA_BASE_URL,
    OLLAMA_EMBEDDING_MODEL,
    PROCESSED_CHUNKS_PATH,
    QDRANT_COLLECTION_NAME,
    QDRANT_STORAGE_PATH,
    RAG_HYBRID_CANDIDATE_K,
    RAG_MAX_CONTEXT_CHARS,
    RAG_MAX_SOURCE_CHARS,
    RAG_MODEL,
)
from app.model_router import ModelRouter
from app.retrieval_api import AdvancedRetrievalService, QueryVectorRetriever
from embeddings.ollama_embedder import OllamaEmbedder
from rag.context_builder import ContextBuilder
from rag.service import RAGService
from retrieval.access_control import AccessContext, AccessPolicy
from retrieval.bm25_retriever import BM25Retriever
from retrieval.document_intelligence import DocumentIntelligence
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import Reranker
from storage.qdrant_store import QdrantVectorStore


logger = logging.getLogger(__name__)

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes"})

DEFAULT_ROLE_CLASSIFICATION_LIMITS: dict[str, str] = {
    "employee": "internal",
    "legal": "confidential",
    "admin": "restricted",
}

# Approved development-only principal (never enabled by default).
DEV_CUSTOMER_SUPPORT_PRINCIPAL = AccessContext(
    user_id="dev-customer-support",
    roles=frozenset({"employee"}),
    permitted_departments=frozenset({"customer support"}),
)


class RAGInitializationError(RuntimeError):
    """Structured, safe error raised when RAG runtime initialization fails."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _env_flag(name: str) -> bool:
    raw = os.getenv(name, "")
    return raw.strip().lower() in _TRUTHY_ENV_VALUES


def is_dev_auth_enabled() -> bool:
    """Return True only when development-only authentication is explicitly opted in."""
    return _env_flag("ENABLE_DEV_AUTH")


def is_rag_startup_enabled() -> bool:
    """Return True only when automatic RAG startup initialization is opted in."""
    return _env_flag("ENABLE_RAG_ON_STARTUP")


def create_dev_customer_support_resolver() -> Callable[[Any], AccessContext]:
    """Return a DEVELOPMENT-ONLY fixed Customer Support principal resolver.

    WARNING:
        This is NOT production authentication. It ignores all request fields,
        headers, and payloads and returns a fixed low-privilege Customer Support
        development principal. Enable only via explicit ``ENABLE_DEV_AUTH=true``.
    """

    def _resolve(_request: Any) -> AccessContext:
        return DEV_CUSTOMER_SUPPORT_PRINCIPAL

    return _resolve


def _model_available(target: str, available_names: set[str], *, allow_latest_alias: bool) -> bool:
    if target in available_names:
        return True
    if allow_latest_alias and ":" not in target:
        return f"{target}:latest" in available_names
    return False


@dataclass(frozen=True)
class RAGBootstrapConfig:
    """Configuration for composing the local Advanced RAG runtime."""

    ollama_base_url: str = OLLAMA_BASE_URL
    rag_model: str = RAG_MODEL
    embedding_model: str = OLLAMA_EMBEDDING_MODEL
    qdrant_storage_path: Path = QDRANT_STORAGE_PATH
    qdrant_collection_name: str = QDRANT_COLLECTION_NAME
    expected_vector_size: int = EXPECTED_VECTOR_SIZE
    processed_chunks_path: Path = PROCESSED_CHUNKS_PATH
    max_context_chars: int = RAG_MAX_CONTEXT_CHARS
    max_source_chars: int = RAG_MAX_SOURCE_CHARS
    hybrid_candidate_k: int = RAG_HYBRID_CANDIDATE_K
    role_classification_limits: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_ROLE_CLASSIFICATION_LIMITS)
    )
    verify_models: bool = True
    verify_embedding_dimensions: bool = True

    @classmethod
    def from_env(cls) -> RAGBootstrapConfig:
        """Build configuration from current environment variables."""
        return cls(
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", OLLAMA_BASE_URL),
            rag_model=os.getenv("RAG_MODEL", RAG_MODEL),
            embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", OLLAMA_EMBEDDING_MODEL),
            qdrant_storage_path=Path(
                os.getenv("QDRANT_STORAGE_PATH", str(QDRANT_STORAGE_PATH))
            ),
            qdrant_collection_name=os.getenv(
                "QDRANT_COLLECTION_NAME", QDRANT_COLLECTION_NAME
            ),
            expected_vector_size=int(
                os.getenv("EXPECTED_VECTOR_SIZE", str(EXPECTED_VECTOR_SIZE))
            ),
            processed_chunks_path=Path(
                os.getenv("PROCESSED_CHUNKS_PATH", str(PROCESSED_CHUNKS_PATH))
            ),
            max_context_chars=int(
                os.getenv("RAG_MAX_CONTEXT_CHARS", str(RAG_MAX_CONTEXT_CHARS))
            ),
            max_source_chars=int(
                os.getenv("RAG_MAX_SOURCE_CHARS", str(RAG_MAX_SOURCE_CHARS))
            ),
            hybrid_candidate_k=int(
                os.getenv("RAG_HYBRID_CANDIDATE_K", str(RAG_HYBRID_CANDIDATE_K))
            ),
        )


class RAGRuntime:
    """Holds composed RAG services and closes owned persistent resources."""

    def __init__(
        self,
        *,
        retrieval_service: AdvancedRetrievalService,
        rag_service: RAGService,
        bm25_retriever: Any,
        embedder: Any,
        vector_store: Any,
        hybrid_retriever: Any,
        model_router: Any,
        owned_resources: Sequence[Any] = (),
    ) -> None:
        self.retrieval_service = retrieval_service
        self.rag_service = rag_service
        self.bm25_retriever = bm25_retriever
        self.embedder = embedder
        self.vector_store = vector_store
        self.hybrid_retriever = hybrid_retriever
        self.model_router = model_router
        self._owned_resources = list(owned_resources)
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Close all owned persistent resources idempotently (LIFO order)."""
        if self._closed:
            return
        self._closed = True
        for resource in reversed(self._owned_resources):
            closer = getattr(resource, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    logger.warning("Failed to close RAG runtime resource cleanly.")


def _close_resources(resources: Sequence[Any]) -> None:
    for resource in reversed(resources):
        closer = getattr(resource, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:
                logger.warning("Failed to close partial RAG resource cleanly.")


async def build_rag_runtime(
    config: RAGBootstrapConfig | None = None,
    *,
    bm25_retriever: Any = None,
    embedder: Any = None,
    vector_store: Any = None,
    qdrant_client_factory: Callable[[Path], Any] | None = None,
    model_router: Any = None,
    policy: AccessPolicy | None = None,
    reranker: Any = None,
    document_intelligence: Any = None,
    context_builder: ContextBuilder | None = None,
) -> RAGRuntime:
    """Safely construct, validate, and connect all existing RAG components.

    Does NOT run ingestion, does NOT create empty Qdrant collections, and does
    NOT perform LLM generation. Closes any owned resources if initialization fails.
    """
    cfg = config or RAGBootstrapConfig.from_env()
    owned_resources: list[Any] = []

    try:
        # 1. BM25 keyword retriever (must be backed by non-empty processed chunks).
        if bm25_retriever is None:
            chunks_path = Path(cfg.processed_chunks_path)
            if not chunks_path.is_file():
                raise RAGInitializationError(
                    "missing_processed_chunks",
                    f"Processed chunks file not found: {chunks_path}",
                )
            try:
                bm25_retriever = BM25Retriever.from_json_file(chunks_path)
            except Exception as exc:
                raise RAGInitializationError(
                    "bm25_initialization_failed",
                    "Failed to initialize BM25 retriever from processed chunks.",
                ) from exc

        corpus_size = getattr(bm25_retriever, "corpus_size", None)
        if isinstance(corpus_size, int) and corpus_size <= 0:
            raise RAGInitializationError(
                "empty_bm25_corpus",
                "BM25 corpus is empty; refusing to mark RAG service ready.",
            )

        # 2. ModelRouter and Ollama model availability (GET /api/tags only, no generation).
        active_router = model_router if model_router is not None else ModelRouter()
        if cfg.verify_models:
            try:
                models = await active_router.list_models()
            except Exception as exc:
                raise RAGInitializationError(
                    "ollama_unavailable",
                    "Local Ollama service is unavailable.",
                ) from exc

            available_names = {
                item["name"]
                for item in (models or [])
                if isinstance(item, Mapping) and isinstance(item.get("name"), str)
            }
            if not _model_available(
                cfg.rag_model, available_names, allow_latest_alias=False
            ):
                raise RAGInitializationError(
                    "missing_rag_model",
                    f"Required RAG model '{cfg.rag_model}' is not available in Ollama.",
                )
            if not _model_available(
                cfg.embedding_model, available_names, allow_latest_alias=True
            ):
                raise RAGInitializationError(
                    "missing_embedding_model",
                    f"Required embedding model '{cfg.embedding_model}' is not available in Ollama.",
                )

        # 3. Ollama embedder and optional embedding dimension probe.
        if embedder is None:
            embedder = OllamaEmbedder(
                model=cfg.embedding_model,
                base_url=cfg.ollama_base_url,
            )

        if cfg.verify_embedding_dimensions:
            try:
                probe_vector = await asyncio.to_thread(
                    embedder.embed_text, "dimension check"
                )
            except Exception as exc:
                raise RAGInitializationError(
                    "embedder_unavailable",
                    "Failed to verify embedding model via Ollama.",
                ) from exc

            if (
                isinstance(probe_vector, (str, bytes, Mapping))
                or not isinstance(probe_vector, Sequence)
                or len(probe_vector) != cfg.expected_vector_size
            ):
                actual_dim = (
                    len(probe_vector)
                    if isinstance(probe_vector, Sequence)
                    and not isinstance(probe_vector, (str, bytes))
                    else "invalid"
                )
                raise RAGInitializationError(
                    "embedding_dimension_mismatch",
                    f"Embedding dimension mismatch: expected {cfg.expected_vector_size}, got {actual_dim}.",
                )

        # 4. Persistent Qdrant vector store (must already exist and contain points).
        if vector_store is None:
            storage_path = Path(cfg.qdrant_storage_path)
            if not storage_path.is_dir():
                raise RAGInitializationError(
                    "missing_qdrant_storage",
                    f"Qdrant storage directory not found: {storage_path}",
                )
            client_factory = qdrant_client_factory or (
                lambda path: QdrantClient(path=str(path))
            )
            try:
                raw_client = client_factory(storage_path)
            except Exception as exc:
                raise RAGInitializationError(
                    "qdrant_unavailable",
                    "Failed to open local persistent Qdrant storage.",
                ) from exc
            owned_resources.append(raw_client)

            try:
                exists = raw_client.collection_exists(cfg.qdrant_collection_name)
            except Exception as exc:
                raise RAGInitializationError(
                    "qdrant_unavailable",
                    "Failed to inspect Qdrant collection state.",
                ) from exc

            if not exists:
                raise RAGInitializationError(
                    "missing_qdrant_collection",
                    f"Qdrant collection '{cfg.qdrant_collection_name}' does not exist.",
                )

            try:
                vector_store = QdrantVectorStore(
                    storage_path=storage_path,
                    collection_name=cfg.qdrant_collection_name,
                    vector_size=cfg.expected_vector_size,
                    client=raw_client,
                )
            except Exception as exc:
                raise RAGInitializationError(
                    "qdrant_configuration_error",
                    "Qdrant collection failed vector configuration validation.",
                ) from exc
            owned_resources.append(vector_store)

        store_vector_size = getattr(vector_store, "vector_size", None)
        if store_vector_size != cfg.expected_vector_size:
            raise RAGInitializationError(
                "vector_dimension_mismatch",
                f"Vector store dimension mismatch: expected {cfg.expected_vector_size}, got {store_vector_size}.",
            )

        try:
            indexed_count = vector_store.count()
        except Exception as exc:
            raise RAGInitializationError(
                "qdrant_unavailable",
                "Failed to count indexed chunks in Qdrant collection.",
            ) from exc

        if not isinstance(indexed_count, int) or isinstance(indexed_count, bool) or indexed_count <= 0:
            raise RAGInitializationError(
                "empty_qdrant_collection",
                "Qdrant collection contains no indexed chunks; refusing to mark RAG service ready.",
            )

        # 5. Compose existing Module 2 retrieval + access control + RAG modules.
        vector_adapter = QueryVectorRetriever(embedder, vector_store)
        hybrid_retriever = HybridRetriever(
            bm25_retriever=bm25_retriever,
            embedder=embedder,
            vector_store=vector_store,
            candidate_k=cfg.hybrid_candidate_k,
        )
        access_policy = policy or AccessPolicy(cfg.role_classification_limits)
        active_reranker = reranker if reranker is not None else Reranker()
        active_intelligence = (
            document_intelligence
            if document_intelligence is not None
            else DocumentIntelligence()
        )
        retrieval_service = AdvancedRetrievalService(
            policy=access_policy,
            bm25=bm25_retriever,
            vector=vector_adapter,
            hybrid=hybrid_retriever,
            reranker=active_reranker,
            document_intelligence=active_intelligence,
        )
        active_context_builder = context_builder or ContextBuilder(
            max_context_chars=cfg.max_context_chars,
            max_source_chars=cfg.max_source_chars,
        )
        rag_service = RAGService(
            retrieval_service=retrieval_service,
            model_router=active_router,
            context_builder=active_context_builder,
            default_model=cfg.rag_model,
        )

        return RAGRuntime(
            retrieval_service=retrieval_service,
            rag_service=rag_service,
            bm25_retriever=bm25_retriever,
            embedder=embedder,
            vector_store=vector_store,
            hybrid_retriever=hybrid_retriever,
            model_router=active_router,
            owned_resources=owned_resources,
        )
    except RAGInitializationError:
        _close_resources(owned_resources)
        raise
    except Exception as exc:
        _close_resources(owned_resources)
        raise RAGInitializationError(
            "rag_initialization_failed",
            "RAG runtime initialization failed.",
        ) from exc

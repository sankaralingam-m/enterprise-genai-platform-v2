import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.bootstrap import (
    DEV_CUSTOMER_SUPPORT_PRINCIPAL,
    RAGBootstrapConfig,
    RAGInitializationError,
    build_rag_runtime,
    create_dev_customer_support_resolver,
    is_dev_auth_enabled,
)
from app.main import app
from retrieval.access_control import AccessContext


@pytest.fixture(autouse=True)
def restore_app_state():
    prev = {
        "rag_service": getattr(app.state, "rag_service", None),
        "rag_runtime": getattr(app.state, "rag_runtime", None),
        "advanced_retrieval_service": getattr(
            app.state, "advanced_retrieval_service", None
        ),
        "retrieval_principal_resolver": getattr(
            app.state, "retrieval_principal_resolver", None
        ),
    }
    try:
        yield
    finally:
        for key, value in prev.items():
            setattr(app.state, key, value)


class FakeBM25:
    def __init__(self, corpus_size: int = 23):
        self.corpus_size = corpus_size

    def search(self, query, top_k=5, **kwargs):
        return []


class FakeEmbedder:
    def __init__(self, dim: int = 768, error: Exception | None = None):
        self.dim = dim
        self.error = error
        self.probes = 0

    def embed_text(self, text: str):
        self.probes += 1
        if self.error is not None:
            raise self.error
        return [0.1] * self.dim


class FakeVectorStore:
    def __init__(self, vector_size: int = 768, count: int = 23):
        self.vector_size = vector_size
        self._count = count
        self.closed = False

    def count(self) -> int:
        return self._count

    def search(self, vector, top_k=5, **kwargs):
        return []

    def close(self) -> None:
        self.closed = True


class FakeQdrantClient:
    def __init__(self, exists: bool = False):
        self.exists = exists
        self.closed = False

    def collection_exists(self, name: str) -> bool:
        return self.exists

    def close(self) -> None:
        self.closed = True


class FakeModelRouter:
    def __init__(self, models=None, error: Exception | None = None):
        self.models = (
            models
            if models is not None
            else [
                {"name": "qwen2.5:3b"},
                {"name": "nomic-embed-text:latest"},
            ]
        )
        self.error = error
        self.generate_called = False

    async def list_models(self):
        if self.error is not None:
            raise self.error
        return self.models

    async def generate(self, prompt: str, model: str | None = None):
        self.generate_called = True
        raise AssertionError("Initialization must never call generate()")


def test_successful_runtime_construction_and_no_llm_generation():
    router = FakeModelRouter()
    embedder = FakeEmbedder(dim=768)
    store = FakeVectorStore(vector_size=768, count=23)
    runtime = asyncio.run(
        build_rag_runtime(
            RAGBootstrapConfig(expected_vector_size=768),
            bm25_retriever=FakeBM25(corpus_size=23),
            embedder=embedder,
            vector_store=store,
            model_router=router,
        )
    )

    assert runtime.retrieval_service is not None
    assert runtime.rag_service is not None
    assert runtime.hybrid_retriever is not None
    assert router.generate_called is False
    assert embedder.probes == 1
    runtime.close()
    assert runtime.closed is True


def test_missing_processed_chunks_file_fails_safely(tmp_path: Path):
    missing_chunks = tmp_path / "does_not_exist.json"
    with pytest.raises(RAGInitializationError) as exc_info:
        asyncio.run(
            build_rag_runtime(
                RAGBootstrapConfig(processed_chunks_path=missing_chunks),
                embedder=FakeEmbedder(),
                vector_store=FakeVectorStore(),
                model_router=FakeModelRouter(),
            )
        )
    assert exc_info.value.code == "missing_processed_chunks"


def test_empty_qdrant_collection_refused():
    with pytest.raises(RAGInitializationError) as exc_info:
        asyncio.run(
            build_rag_runtime(
                RAGBootstrapConfig(expected_vector_size=768),
                bm25_retriever=FakeBM25(),
                embedder=FakeEmbedder(dim=768),
                vector_store=FakeVectorStore(vector_size=768, count=0),
                model_router=FakeModelRouter(),
            )
        )
    assert exc_info.value.code == "empty_qdrant_collection"


def test_missing_qdrant_collection_not_created_and_client_closed(tmp_path: Path):
    storage_dir = tmp_path / "qdrant"
    storage_dir.mkdir()
    fake_client = FakeQdrantClient(exists=False)

    with pytest.raises(RAGInitializationError) as exc_info:
        asyncio.run(
            build_rag_runtime(
                RAGBootstrapConfig(qdrant_storage_path=storage_dir),
                bm25_retriever=FakeBM25(),
                embedder=FakeEmbedder(dim=768),
                qdrant_client_factory=lambda _path: fake_client,
                model_router=FakeModelRouter(),
            )
        )

    assert exc_info.value.code == "missing_qdrant_collection"
    assert fake_client.closed is True


def test_embedding_and_vector_dimension_mismatch():
    with pytest.raises(RAGInitializationError) as emb_exc:
        asyncio.run(
            build_rag_runtime(
                RAGBootstrapConfig(expected_vector_size=768),
                bm25_retriever=FakeBM25(),
                embedder=FakeEmbedder(dim=384),
                vector_store=FakeVectorStore(vector_size=768, count=23),
                model_router=FakeModelRouter(),
            )
        )
    assert emb_exc.value.code == "embedding_dimension_mismatch"

    with pytest.raises(RAGInitializationError) as store_exc:
        asyncio.run(
            build_rag_runtime(
                RAGBootstrapConfig(expected_vector_size=768),
                bm25_retriever=FakeBM25(),
                embedder=FakeEmbedder(dim=768),
                vector_store=FakeVectorStore(vector_size=384, count=23),
                model_router=FakeModelRouter(),
            )
        )
    assert store_exc.value.code == "vector_dimension_mismatch"


def test_missing_ollama_or_required_model_fails_safely():
    with pytest.raises(RAGInitializationError) as conn_exc:
        asyncio.run(
            build_rag_runtime(
                RAGBootstrapConfig(),
                bm25_retriever=FakeBM25(),
                embedder=FakeEmbedder(),
                vector_store=FakeVectorStore(),
                model_router=FakeModelRouter(error=ConnectionError("down")),
            )
        )
    assert conn_exc.value.code == "ollama_unavailable"

    with pytest.raises(RAGInitializationError) as model_exc:
        asyncio.run(
            build_rag_runtime(
                RAGBootstrapConfig(rag_model="qwen2.5:3b"),
                bm25_retriever=FakeBM25(),
                embedder=FakeEmbedder(),
                vector_store=FakeVectorStore(),
                model_router=FakeModelRouter(models=[{"name": "nomic-embed-text:latest"}]),
            )
        )
    assert model_exc.value.code == "missing_rag_model"


def test_dev_auth_disabled_by_default_and_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("ENABLE_DEV_AUTH", raising=False)
    monkeypatch.delenv("ENABLE_RAG_ON_STARTUP", raising=False)
    assert is_dev_auth_enabled() is False

    app.state.retrieval_principal_resolver = None
    app.state.rag_service = None
    with TestClient(app):
        assert app.state.retrieval_principal_resolver is None
        assert app.state.rag_service is None

    monkeypatch.setenv("ENABLE_DEV_AUTH", "true")
    assert is_dev_auth_enabled() is True
    resolver = create_dev_customer_support_resolver()
    assert resolver({"roles": ["admin"]}) == DEV_CUSTOMER_SUPPORT_PRINCIPAL

    with TestClient(app):
        assert app.state.retrieval_principal_resolver is not None
        principal = app.state.retrieval_principal_resolver(object())
        assert principal == DEV_CUSTOMER_SUPPORT_PRINCIPAL
        assert principal.permitted_departments == frozenset({"customer support"})
    assert app.state.retrieval_principal_resolver is None


def test_lifespan_preserves_injected_dependencies_and_closes_runtime(monkeypatch):
    custom_principal = AccessContext("host-user", frozenset({"admin"}), frozenset({"hr"}))
    sentinel_service = object()
    app.state.retrieval_principal_resolver = lambda _req: custom_principal
    app.state.rag_service = sentinel_service

    monkeypatch.setenv("ENABLE_DEV_AUTH", "true")
    monkeypatch.setenv("ENABLE_RAG_ON_STARTUP", "true")

    with TestClient(app):
        assert app.state.rag_service is sentinel_service
        assert app.state.retrieval_principal_resolver(object()) == custom_principal

    # Runtime-owned shutdown must NOT clear caller-injected dependencies.
    assert app.state.rag_service is sentinel_service
    assert app.state.retrieval_principal_resolver(object()) == custom_principal

    # Verify idempotent cleanup of owned resources.
    closed_order = []

    class OwnedResource:
        def __init__(self, label: str):
            self.label = label

        def close(self):
            closed_order.append(self.label)

    from app.bootstrap import RAGRuntime

    runtime = RAGRuntime(
        retrieval_service=sentinel_service,  # type: ignore[arg-type]
        rag_service=sentinel_service,  # type: ignore[arg-type]
        bm25_retriever=None,
        embedder=None,
        vector_store=None,
        hybrid_retriever=None,
        model_router=None,
        owned_resources=[OwnedResource("client"), OwnedResource("store")],
    )
    runtime.close()
    runtime.close()
    assert closed_order == ["store", "client"]

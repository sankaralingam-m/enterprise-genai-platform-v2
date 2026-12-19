from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException

from app.main import app
from app.retrieval_api import (
    AdvancedRetrievalService,
    QueryVectorRetriever,
    RetrievalRequest,
    VectorAdapterError,
)
from retrieval.document_intelligence import DocumentIntelligence
from retrieval.access_control import AccessContext, AccessPolicy


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    content: str
    metadata: dict
    score: float


class MockRetriever:
    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error

    def search(self, query, top_k=5):
        if self.error:
            raise self.error
        return self.results[:top_k]


class MockReranker:
    def __init__(self):
        self.called = False

    def rerank(self, query, candidates, top_k):
        self.called = True
        return list(candidates)[:top_k]


class InjectingReranker:
    def __init__(self, injected):
        self.injected = injected

    def rerank(self, query, candidates, top_k):
        return [*candidates, self.injected]


class InjectingIntelligence:
    def __init__(self, injected):
        self.injected = injected

    def evaluate(self, candidates, top_k):
        return SimpleNamespace(results=[*candidates, self.injected], warnings=[])


def setup(service, principal=AccessContext("user-1", frozenset({"employee"}), frozenset({"finance"}))):
    app.state.advanced_retrieval_service = service
    app.state.retrieval_principal_resolver = lambda request: principal
    return TestClient(app)


def test_bm25_endpoint_success_and_schema():
    hit = Hit("c1", "d1", "Expense claim guidance", {"department": "finance", "classification": "internal"}, 1.3)
    service = AdvancedRetrievalService(policy=AccessPolicy({"employee": "internal"}), bm25=MockRetriever([hit]))
    response = setup(service).post("/retrieval/search", json={"query": "expense claim", "strategy": "bm25"})
    assert response.status_code == 200
    assert response.json()["results"][0]["content"] == hit.content
    assert response.json()["results"][0]["score"] == 1.3


def test_each_strategy_and_optional_scoring_pipeline_are_selectable():
    hit = Hit("c1", "d1", "Expense claim guidance", {
        "department": "finance", "classification": "internal", "status": "active",
    }, 1.3)
    retrievers = {name: MockRetriever([hit]) for name in ("bm25", "vector", "hybrid")}
    reranker = MockReranker()
    service = AdvancedRetrievalService(
        policy=AccessPolicy({"employee": "internal"}),
        bm25=retrievers["bm25"], vector=retrievers["vector"], hybrid=retrievers["hybrid"],
        reranker=reranker, document_intelligence=DocumentIntelligence(),
    )
    principal = AccessContext("user-1", frozenset({"employee"}), frozenset({"finance"}))
    for strategy in retrievers:
        response = service.search(
            RetrievalRequest(
                query="expense claim", strategy=strategy, rerank=(strategy == "hybrid"),
            ),
            principal,
        )
        assert response.results[0].chunk_id == "c1"
        assert response.results[0].adjusted_score is not None
    assert reranker.called


def test_validation_rejects_invalid_strategy_and_top_k():
    client = setup(AdvancedRetrievalService(policy=AccessPolicy({"employee": "internal"}), bm25=MockRetriever()))
    assert client.post("/retrieval/search", json={"query": "hello", "strategy": "other"}).status_code == 422
    assert client.post("/retrieval/search", json={"query": "hello", "top_k": 0}).status_code == 422


def test_authorization_filters_denied_content_before_response():
    allowed = Hit("ok", "d1", "Allowed text", {"department": "finance", "classification": "internal"}, 1.0)
    denied = Hit("secret", "d2", "DO NOT RETURN", {"department": "legal", "classification": "internal", "roles": ["admin"]}, 2.0)
    service = AdvancedRetrievalService(policy=AccessPolicy({"employee": "internal"}), bm25=MockRetriever([allowed, denied]))
    response = setup(service).post("/retrieval/search", json={"query": "policy", "strategy": "bm25"})
    assert response.status_code == 200
    assert "DO NOT RETURN" not in response.text
    assert [item["chunk_id"] for item in response.json()["results"]] == ["ok"]


def test_untrusted_role_is_denied_with_structured_error():
    principal = {"user_id": "u", "roles": ["unknown"], "permitted_departments": ["finance"]}
    service = AdvancedRetrievalService(policy=AccessPolicy({"employee": "internal"}), bm25=MockRetriever())
    response = setup(service, principal).post("/retrieval/search", json={"query": "x", "strategy": "bm25"})
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "invalid_role"


def test_missing_service_and_retrieval_failure_are_safe():
    app.state.advanced_retrieval_service = None
    app.state.retrieval_principal_resolver = lambda request: AccessContext("u", frozenset({"employee"}), frozenset({"finance"}))
    client = TestClient(app)
    assert client.post("/retrieval/search", json={"query": "x"}).status_code == 503
    service = AdvancedRetrievalService(policy=AccessPolicy({"employee": "internal"}), bm25=MockRetriever(error=OSError("private backend detail")))
    response = setup(service).post("/retrieval/search", json={"query": "x", "strategy": "bm25"})
    assert response.status_code == 502
    assert "private backend detail" not in response.text


def test_authentication_resolver_required():
    app.state.advanced_retrieval_service = AdvancedRetrievalService(policy=AccessPolicy({"employee": "internal"}), bm25=MockRetriever())
    app.state.retrieval_principal_resolver = None
    response = TestClient(app).post("/retrieval/search", json={"query": "x", "strategy": "bm25"})
    assert response.status_code == 401


def test_forged_principal_fields_in_request_body_are_ignored():
    denied = Hit("secret", "d2", "CONFIDENTIAL CONTENT", {
        "department": "finance", "classification": "restricted",
    }, 2.0)
    service = AdvancedRetrievalService(
        policy=AccessPolicy({"employee": "internal", "admin": "restricted"}),
        bm25=MockRetriever([denied]),
    )
    response = setup(service).post("/retrieval/search", json={
        "query": "secret", "strategy": "bm25",
        "principal": {"user_id": "attacker", "roles": ["admin"], "permitted_departments": ["finance"]},
    })
    assert response.status_code == 200
    assert response.json()["results"] == []
    assert "CONFIDENTIAL CONTENT" not in response.text


def test_resolver_returning_none_fails_closed():
    service = AdvancedRetrievalService(
        policy=AccessPolicy({"employee": "internal"}),
        bm25=MockRetriever([Hit("c1", "d1", "private", {"department": "finance", "classification": "internal"}, 1)]),
    )
    app.state.advanced_retrieval_service = service
    app.state.retrieval_principal_resolver = lambda request: None
    response = TestClient(app).post("/retrieval/search", json={"query": "x", "strategy": "bm25"})
    assert response.status_code == 401
    assert "private" not in response.text


def test_resolver_exception_is_sanitized():
    service = AdvancedRetrievalService(policy=AccessPolicy({"employee": "internal"}), bm25=MockRetriever())
    app.state.advanced_retrieval_service = service

    def resolver(request):
        raise RuntimeError("SENSITIVE PRINCIPAL DETAIL")

    app.state.retrieval_principal_resolver = resolver
    response = TestClient(app).post("/retrieval/search", json={"query": "x", "strategy": "bm25"})
    assert response.status_code == 401
    assert "SENSITIVE PRINCIPAL DETAIL" not in response.text


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_internal_value_and_runtime_errors_are_sanitized(error_type):
    service = AdvancedRetrievalService(
        policy=AccessPolicy({"employee": "internal"}),
        bm25=MockRetriever(error=error_type("SIMULATED SENSITIVE DOCUMENT TEXT")),
    )
    response = setup(service).post("/retrieval/search", json={"query": "x", "strategy": "bm25"})
    assert response.status_code in (502, 503)
    assert "SIMULATED SENSITIVE DOCUMENT TEXT" not in response.text


@pytest.mark.parametrize("transformer", ["reranker", "document_intelligence"])
def test_transformer_cannot_introduce_unauthorized_candidate(transformer):
    allowed = Hit("allowed", "doc-1", "Allowed content", {
        "department": "finance", "classification": "internal",
    }, 1.0)
    injected = Hit("secret", "doc-2", "INJECTED SECRET CONTENT", {
        "department": "legal", "classification": "restricted",
    }, 10.0)
    kwargs = {
        "policy": AccessPolicy({"employee": "internal"}),
        "bm25": MockRetriever([allowed]),
    }
    if transformer == "reranker":
        kwargs["reranker"] = InjectingReranker(injected)
    else:
        kwargs["document_intelligence"] = InjectingIntelligence(injected)
    response = setup(AdvancedRetrievalService(**kwargs)).post(
        "/retrieval/search", json={"query": "allowed", "strategy": "bm25", "rerank": transformer == "reranker"},
    )
    assert response.status_code == 200
    assert [item["chunk_id"] for item in response.json()["results"]] == ["allowed"]
    assert "INJECTED SECRET CONTENT" not in response.text


def test_vector_adapter_embeds_query_and_calls_qdrant_interface():
    vector = [0.1, 0.2, 0.3]
    result = Hit("c1", "d1", "Vector result", {
        "department": "finance", "classification": "internal",
    }, 0.9)

    class Embedder:
        def __init__(self):
            self.queries = []

        def embed_text(self, query):
            self.queries.append(query)
            return vector

    class Store:
        def __init__(self):
            self.calls = []

        def search(self, query_vector, top_k=5):
            self.calls.append((query_vector, top_k))
            return [result]

    embedder, store = Embedder(), Store()
    adapter = QueryVectorRetriever(embedder, store)
    assert adapter.search("find policy", top_k=4) == [result]
    assert embedder.queries == ["find policy"]
    assert store.calls == [(vector, 4)]


@pytest.mark.parametrize(("failure", "expected_stage"), [
    ("embed", "query embedding"), ("store", "vector-store search"),
])
def test_vector_adapter_propagates_controlled_failures(failure, expected_stage):
    class Embedder:
        def embed_text(self, query):
            if failure == "embed":
                raise RuntimeError("secret embedder failure")
            return [0.1]

    class Store:
        def search(self, query_vector, top_k=5):
            if failure == "store":
                raise RuntimeError("secret store failure")
            return []

    with pytest.raises(VectorAdapterError) as exc:
        QueryVectorRetriever(Embedder(), Store()).search("query")
    assert exc.value.stage == expected_stage

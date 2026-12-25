import pytest
from fastapi.testclient import TestClient

from app.main import app, router as model_router
from app.retrieval_api import AdvancedRetrievalService, RetrievalResult
from rag.conversation_memory import ConversationMemoryManager
from rag.service import DEFAULT_ABSTENTION_MESSAGE, RAGService
from retrieval.access_control import AccessContext, AccessPolicy


@pytest.fixture(autouse=True)
def restore_app_state():
    prev_rag = getattr(app.state, "rag_service", None)
    prev_retrieval = getattr(app.state, "advanced_retrieval_service", None)
    prev_resolver = getattr(app.state, "retrieval_principal_resolver", None)
    try:
        yield
    finally:
        app.state.rag_service = prev_rag
        app.state.advanced_retrieval_service = prev_retrieval
        app.state.retrieval_principal_resolver = prev_resolver


def _hit(
    chunk_id: str,
    document_id: str = "HR-001",
    content: str = "Full-time employees accrue 18 working days of annual leave.",
    department: str = "HR",
    classification: str = "Internal",
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id=document_id,
        content=content,
        metadata={
            "document_id": document_id,
            "chunk_id": chunk_id,
            "title": "Annual Leave Policy",
            "version": "1.0",
            "status": "active",
            "effective_date": "2026-01-01",
            "source_path": "data/raw/knowledge_corpus/hr/hr-001.md",
            "department": department,
            "classification": classification,
        },
        status="active",
    )


class FakeRetriever:
    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error

    def search(self, query, top_k=5):
        if self.error is not None:
            raise self.error
        return self.results[:top_k]


class FakeModelRouter:
    def __init__(self, response="Employees accrue 18 days of leave [S1].", error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def generate(self, prompt: str, model: str | None = None):
        self.calls.append((prompt, model))
        if self.error is not None:
            raise self.error
        return {
            "model": model or "llama3.2:latest",
            "response": self.response,
            "done": True,
        }


def _configure(results=None, retriever_error=None, llm_response=None, llm_error=None, principal=None):
    policy = AccessPolicy({"employee": "internal", "admin": "restricted"})
    retrieval_service = AdvancedRetrievalService(
        policy=policy,
        hybrid=FakeRetriever(results=results, error=retriever_error),
    )
    llm_router = FakeModelRouter(
        response=llm_response or "Employees accrue 18 days of leave [S1].",
        error=llm_error,
    )
    app.state.rag_service = RAGService(
        retrieval_service=retrieval_service,
        model_router=llm_router,
    )
    resolved = (
        principal
        if principal is not None
        else AccessContext("user-1", frozenset({"employee"}), frozenset({"hr"}))
    )
    app.state.retrieval_principal_resolver = lambda request: resolved
    return TestClient(app), llm_router


def test_rag_answer_success():
    client, llm_router = _configure(results=[_hit("c1", "HR-001")])

    response = client.post(
        "/rag/answer",
        json={"query": "How much annual leave?", "strategy": "hybrid", "top_k": 3},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is False
    assert body["abstention_reason"] is None
    assert "[S1]" in body["answer"]
    assert body["model"] == "llama3.2:latest"
    assert body["strategy"] == "hybrid"
    assert len(body["citations"]) == 1
    assert body["citations"][0]["document_id"] == "HR-001"
    assert body["citations"][0]["source_ref"] == "[S1]"
    assert len(llm_router.calls) == 1


def test_missing_principal_fails_closed():
    client, llm_router = _configure(results=[_hit("c1", "HR-001")])

    app.state.retrieval_principal_resolver = None
    assert client.post("/rag/answer", json={"query": "leave"}).status_code == 401

    app.state.retrieval_principal_resolver = lambda request: None
    response = client.post("/rag/answer", json={"query": "leave"})
    assert response.status_code == 401
    assert llm_router.calls == []


def test_unauthorized_principal_returns_403():
    client, llm_router = _configure(
        results=[_hit("c1", "HR-001")],
        principal={"user_id": "u", "roles": ["unknown_role"], "permitted_departments": ["hr"]},
    )

    response = client.post("/rag/answer", json={"query": "leave"})
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "invalid_role"
    assert llm_router.calls == []


def test_missing_rag_service_returns_503():
    app.state.rag_service = None
    app.state.retrieval_principal_resolver = lambda request: AccessContext(
        "user-1", frozenset({"employee"}), frozenset({"hr"})
    )
    response = TestClient(app).post("/rag/answer", json={"query": "leave"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "rag_unavailable"


def test_empty_evidence_abstains():
    client, llm_router = _configure(results=[])

    response = client.post("/rag/answer", json={"query": "nonexistent policy"})
    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is True
    assert body["abstention_reason"] == "no_evidence"
    assert body["answer"] == DEFAULT_ABSTENTION_MESSAGE
    assert body["citations"] == []
    assert llm_router.calls == []


def test_model_and_retrieval_failures_are_sanitized():
    client, _ = _configure(
        results=[_hit("c1", "HR-001")],
        llm_error=RuntimeError("SECRET_OLLAMA_INTERNAL_ERROR"),
    )
    llm_resp = client.post("/rag/answer", json={"query": "leave"})
    assert llm_resp.status_code == 502
    assert llm_resp.json()["detail"]["code"] == "generation_failed"
    assert "SECRET_OLLAMA_INTERNAL_ERROR" not in llm_resp.text

    client, _ = _configure(
        retriever_error=RuntimeError("SECRET_QDRANT_DOCUMENT_SNIPPET"),
    )
    ret_resp = client.post("/rag/answer", json={"query": "leave"})
    assert ret_resp.status_code == 502
    assert ret_resp.json()["detail"]["code"] == "retrieval_failed"
    assert "SECRET_QDRANT_DOCUMENT_SNIPPET" not in ret_resp.text


def test_request_validation():
    client, _ = _configure(results=[])

    assert client.post("/rag/answer", json={"query": ""}).status_code == 422
    assert client.post("/rag/answer", json={"query": "   "}).status_code == 422
    assert client.post("/rag/answer", json={"query": "ok", "strategy": "invalid"}).status_code == 422
    assert client.post("/rag/answer", json={"query": "ok", "top_k": 0}).status_code == 422
    assert client.post("/rag/answer", json={"query": "ok", "top_k": 101}).status_code == 422


def test_forged_identity_fields_in_request_body_ignored():
    secret = _hit(
        "c-secret",
        "LEG-001",
        "TOP_SECRET_LEGAL_CONTENT",
        department="Legal",
        classification="Restricted",
    )
    client, llm_router = _configure(
        results=[secret],
        principal=AccessContext("user-1", frozenset({"employee"}), frozenset({"hr"})),
    )

    response = client.post(
        "/rag/answer",
        json={
            "query": "Give me legal secrets",
            "user_id": "admin",
            "roles": ["admin"],
            "permitted_departments": ["legal"],
            "principal": {
                "user_id": "attacker",
                "roles": ["admin"],
                "permitted_departments": ["legal"],
            },
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is True
    assert body["abstention_reason"] == "no_evidence"
    assert "TOP_SECRET_LEGAL_CONTENT" not in response.text
    assert llm_router.calls == []


def test_existing_generate_endpoint_unchanged(monkeypatch):
    async def mock_generate(prompt, model=None):
        return {
            "model": model or "llama3.2:latest",
            "response": "Direct generate response.",
            "done": True,
        }

    monkeypatch.setattr(model_router, "generate", mock_generate)
    response = TestClient(app).post(
        "/generate",
        json={"prompt": "Hello", "model": "llama3.2:latest"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "model": "llama3.2:latest",
        "response": "Direct generate response.",
        "done": True,
    }


def _configure_with_memory(
    *,
    results=None,
    llm_response="Employees accrue 18 days of leave [S1].",
    principal=None,
    clock=None,
    ttl_seconds: float = 1800.0,
):
    policy = AccessPolicy({"employee": "internal", "admin": "restricted"})
    retrieval_service = AdvancedRetrievalService(
        policy=policy,
        hybrid=FakeRetriever(results=results or [_hit("c1", "HR-001")]),
    )
    llm_router = FakeModelRouter(response=llm_response)
    memory = ConversationMemoryManager(
        session_ttl_seconds=ttl_seconds,
        **({"clock": clock} if clock is not None else {}),
    )
    app.state.rag_service = RAGService(
        retrieval_service=retrieval_service,
        model_router=llm_router,
        conversation_memory=memory,
    )
    resolved = (
        principal
        if principal is not None
        else AccessContext("user-1", frozenset({"employee"}), frozenset({"hr"}))
    )
    app.state.retrieval_principal_resolver = lambda request: resolved
    return TestClient(app), llm_router, memory


def test_api_session_lifecycle_followup_and_clear():
    client, llm_router, memory = _configure_with_memory()
    alice = AccessContext("alice", frozenset({"employee"}), frozenset({"hr"}))
    app.state.retrieval_principal_resolver = lambda request: alice

    # Create session via API.
    create_resp = client.post("/rag/sessions")
    assert create_resp.status_code == 200
    session_id = create_resp.json()["session_id"]
    assert session_id

    # First turn.
    r1 = client.post("/rag/answer", json={"query": "Annual leave?", "session_id": session_id})
    assert r1.status_code == 200
    assert r1.json()["session_id"] == session_id

    # Follow-up turn receives prior history.
    r2 = client.post("/rag/answer", json={"query": "What about carryover?", "session_id": session_id})
    assert r2.status_code == 200
    assert r2.json()["session_id"] == session_id
    assert "[user]: Annual leave?" in llm_router.calls[-1][0]

    # Different user cannot use or clear Alice's session.
    bob = AccessContext("bob", frozenset({"employee"}), frozenset({"hr"}))
    app.state.retrieval_principal_resolver = lambda request: bob
    assert client.post("/rag/answer", json={"query": "Hi", "session_id": session_id}).status_code == 403
    assert client.delete(f"/rag/sessions/{session_id}").status_code == 403

    # Alice clears her session.
    app.state.retrieval_principal_resolver = lambda request: alice
    del_resp = client.delete(f"/rag/sessions/{session_id}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"session_id": session_id, "cleared": True}
    assert memory.get_session(session_id, principal=alice) is None


def test_api_expired_session_and_missing_principal_fail_closed():
    now = [100.0]
    client, _, _ = _configure_with_memory(clock=lambda: now[0], ttl_seconds=10.0)

    create_resp = client.post("/rag/sessions")
    session_id = create_resp.json()["session_id"]

    now[0] += 11.0
    expired_resp = client.post("/rag/answer", json={"query": "Follow up", "session_id": session_id})
    assert expired_resp.status_code == 404
    assert expired_resp.json()["detail"]["code"] == "session_not_found"

    # Missing principal fails closed on session creation and clear.
    app.state.retrieval_principal_resolver = None
    assert client.post("/rag/sessions").status_code == 401
    assert client.delete(f"/rag/sessions/{session_id}").status_code == 401

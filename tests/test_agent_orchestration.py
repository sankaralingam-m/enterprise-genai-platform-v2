import asyncio

import pytest
from fastapi.testclient import TestClient

from agents.orchestrator import (
    AgentError, AgentOrchestrator, Tool, ToolArguments, ToolRegistry,
    register_demo_tool, register_enterprise_tools,
)
from app.main import app
from app.retrieval_api import AdvancedRetrievalService, RetrievalResult
from retrieval.access_control import AccessContext, AccessPolicy


def principal(user="alice", role="employee"):
    return AccessContext(user, frozenset({role}), frozenset({"hr"}))


class Search:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k=5):
        self.calls.append(query)
        return [
            RetrievalResult(chunk_id="c1", document_id="d1", content="Allowed",
                            metadata={"department": "hr", "classification": "internal"}),
            RetrievalResult(chunk_id="c2", document_id="d2", content="Secret",
                            metadata={"department": "legal", "classification": "restricted"}),
        ]


@pytest.fixture
def agent():
    search = Search()
    retrieval = AdvancedRetrievalService(policy=AccessPolicy({"employee": "internal"}), hybrid=search)
    registry = ToolRegistry()
    register_enterprise_tools(registry, retrieval)
    records = {}
    register_demo_tool(registry, records)
    now = [0.0]
    service = AgentOrchestrator(registry, {
        "employee": {"knowledge.search", "classification.read", "demo.record", "agent.approve"},
        "limited": {"classification.read"},
    }, clock=lambda: now[0], approval_ttl=10)
    return service, search, records, now


def run(service, tool, args, who=None, approval=None):
    return asyncio.run(service.execute(tool, args, who or principal(), approval))


def test_read_tools_and_document_authorization(agent):
    service, search, records, _ = agent
    result = run(service, "knowledge_search", {"query": "leave"})
    assert result["status"] == "success"
    assert [r["content"] for r in result["result"]["results"]] == ["Allowed"]
    assert search.calls == ["leave"] and not records
    guidance = run(service, "classification_guidance", {"classification": "internal"})
    assert guidance["result"]["classification"] == "internal"
    with pytest.raises(AgentError, match="unexpected_approval"):
        run(service, "classification_guidance", {"classification": "internal"}, approval="fake")


@pytest.mark.parametrize(("tool", "args", "who", "code"), [
    ("unknown", {}, principal(), "unknown_tool"),
    ("knowledge_search", {"query": "x", "top_k": "2"}, principal(), "invalid_arguments"),
    ("knowledge_search", {"query": "x", "roles": ["admin"]}, principal(), "invalid_arguments"),
    ("knowledge_search", {"query": "x"}, principal(role="limited"), "unauthorized"),
    ("knowledge_search", {"query": "x"}, principal(role="unknown"), "unauthorized"),
])
def test_rejects_invalid_and_unauthorized_calls(agent, tool, args, who, code):
    service, search, _, _ = agent
    with pytest.raises(AgentError, match=code):
        run(service, tool, args, who)
    assert not search.calls
    assert service.audit_snapshot()[-1]["outcome"] == code


def test_approval_bound_single_use_and_expiration(agent):
    service, _, records, now = agent
    pending = run(service, "demo_record", {"label": "private"})
    token = pending["approval_id"]
    assert pending["status"] == "approval_required" and not records
    with pytest.raises(AgentError, match="approval_not_available"):
        run(service, "demo_record", {"label": "private"}, approval=token)
    with pytest.raises(AgentError, match="unauthorized"):
        service.approve(token, principal(), human_verified=False)
    with pytest.raises(AgentError, match="approval_mismatch"):
        service.approve(token, principal("bob"), human_verified=True)
    service.approve(token, principal(), human_verified=True)
    with pytest.raises(AgentError, match="approval_mismatch"):
        run(service, "demo_record", {"label": "changed"}, approval=token)
    assert run(service, "demo_record", {"label": "private"}, approval=token)["status"] == "success"
    with pytest.raises(AgentError, match="approval_not_available"):
        run(service, "demo_record", {"label": "private"}, approval=token)
    assert records == {"alice": ["private"]}
    expired = run(service, "demo_record", {"label": "later"})["approval_id"]
    now[0] = 11
    with pytest.raises(AgentError, match="approval_expired_or_unknown"):
        service.approve(expired, principal(), human_verified=True)
    assert all("private" not in str(entry["arguments"]) for entry in service.audit_snapshot())
    events = [entry for entry in service.audit_snapshot() if entry["request_id"] == pending["request_id"]]
    assert {entry["approval"] for entry in events} >= {"pending", "approved", "consumed"}
    assert all(entry["tool"] == "demo_record" for entry in events)


def test_missing_principal_and_timeout_fail_closed(agent):
    service, search, _, _ = agent
    with pytest.raises(AgentError, match="unauthorized"):
        asyncio.run(service.execute("knowledge_search", {"query": "private"}, None))
    assert not search.calls

    async def slow(args, who):
        await asyncio.sleep(1)

    registry = ToolRegistry()
    registry.register(Tool("slow", ToolArguments, "run", True, slow))
    bounded = AgentOrchestrator(registry, {"employee": {"run"}}, timeout=0.01)
    with pytest.raises(AgentError, match="tool_failed"):
        run(bounded, "slow", {})
    assert bounded.audit_snapshot()[-1]["outcome"] == "tool_failed"


def test_tool_failure_is_sanitized_and_logged():
    async def fail(args, who):
        raise RuntimeError("secret detail")
    registry = ToolRegistry()
    registry.register(Tool("fail", ToolArguments, "run", True, fail))
    with pytest.raises(ValueError):
        registry.register(Tool("fail", ToolArguments, "run", True, fail))
    service = AgentOrchestrator(registry, {"employee": {"run"}})
    with pytest.raises(AgentError, match="tool_failed"):
        run(service, "fail", {})
    entry = service.audit_snapshot()[-1]
    assert entry["principal_id"] == "alice" and entry["outcome"] == "tool_failed"
    assert "secret detail" not in str(entry)


def test_api_requires_server_resolver_and_human_verifier(agent, monkeypatch):
    service, _, records, _ = agent
    monkeypatch.setitem(app.state._state, "agent_orchestrator", service)
    monkeypatch.setattr(app.state, "retrieval_principal_resolver", lambda request: principal())
    monkeypatch.setitem(app.state._state, "human_approval_verifier", None)
    with TestClient(app) as client:
        assert client.post("/agent/execute", json={"tool": "demo_record", "arguments": {"label": "x"}, "principal": "admin"}).status_code == 422
        response = client.post("/agent/execute", json={"tool": "demo_record", "arguments": {"label": "x"}})
        token = response.json()["approval_id"]
        assert client.post(f"/agent/approvals/{token}").status_code == 403
        monkeypatch.setattr(app.state, "human_approval_verifier", lambda req, p, token, details: details["arguments"] == {"label": "x"})
        assert client.post(f"/agent/approvals/{token}").status_code == 200
        assert not records

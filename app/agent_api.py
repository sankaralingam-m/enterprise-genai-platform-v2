"""Explicit tool execution and human approval endpoints."""
import inspect
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from agents.orchestrator import AgentError
from app.retrieval_api import _resolve_principal

router = APIRouter()


class ExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str = Field(min_length=1, max_length=80)
    arguments: dict[str, Any]
    approval_id: str | None = Field(default=None, max_length=128)


def _agent(request: Request):
    service = getattr(request.app.state, "agent_orchestrator", None)
    if service is None:
        raise HTTPException(503, detail={"code": "agent_unavailable"})
    return service


def _http_error(exc: AgentError) -> HTTPException:
    status = 403 if exc.code in {"unauthorized", "approval_mismatch"} else (
        502 if exc.code in {"tool_failed", "internal_error"} else 400
    )
    return HTTPException(status, detail={"code": exc.code})


@router.post("/agent/execute")
async def execute_tool(payload: ExecuteRequest, request: Request):
    service = _agent(request)
    principal = await _resolve_principal(request)
    try:
        return await service.execute(payload.tool, payload.arguments, principal, payload.approval_id)
    except AgentError as exc:
        raise _http_error(exc) from exc


@router.post("/agent/approvals/{approval_id}")
async def approve_tool(approval_id: str, request: Request):
    service = _agent(request)
    principal = await _resolve_principal(request)
    verifier = getattr(request.app.state, "human_approval_verifier", None)
    if not callable(verifier):
        raise HTTPException(403, detail={"code": "human_approval_unavailable"})
    try:
        details = service.approval_details(approval_id, principal)
        verified = verifier(request, principal, approval_id, details)
        if inspect.isawaitable(verified):
            verified = await verified
        service.approve(approval_id, principal, human_verified=verified is True)
        return {"status": "approved"}
    except AgentError as exc:
        raise _http_error(exc) from exc
    except Exception as exc:
        raise HTTPException(403, detail={"code": "human_approval_failed"}) from exc

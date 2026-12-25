"""Bounded, explicitly registered tools and in-memory approval records."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import secrets
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.retrieval_api import RetrievalRequest
from retrieval.access_control import AccessAuthorizationError, AccessContext, AccessPolicy


class AgentError(Exception):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchArguments(ToolArguments):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


class GuidanceArguments(ToolArguments):
    classification: Literal["public", "internal", "confidential", "restricted"]


class DemoArguments(ToolArguments):
    label: str = Field(min_length=1, max_length=80)


Handler = Callable[[ToolArguments, AccessContext], Awaitable[Any]]


@dataclass(frozen=True)
class Tool:
    name: str
    schema: type[ToolArguments]
    permission: str
    read_only: bool
    handler: Handler


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if (not tool.name.isidentifier() or tool.name in self._tools
                or not tool.permission or not issubclass(tool.schema, ToolArguments)
                or not inspect.iscoroutinefunction(tool.handler)):
            raise ValueError("Invalid or duplicate tool registration")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise AgentError("unknown_tool")
        return self._tools[name]


@dataclass
class _Approval:
    principal_id: str
    request_id: str
    digest: str
    expires: float
    name: str
    arguments: dict[str, Any]
    status: str = "pending"


class AgentOrchestrator:
    """Execute one registered tool per request. All grants come from server config."""

    def __init__(self, registry: ToolRegistry, role_permissions: Mapping[str, set[str]],
                 *, timeout: float = 10, approval_ttl: float = 120,
                 clock: Callable[[], float] = time.monotonic, capacity: int = 1000):
        if timeout <= 0 or approval_ttl <= 0 or capacity < 1:
            raise ValueError("Invalid agent limits")
        self.registry = registry
        self._permissions = {r.casefold(): frozenset(p) for r, p in role_permissions.items()}
        self._timeout, self._ttl, self._clock, self._capacity = timeout, approval_ttl, clock, capacity
        self._approvals: dict[str, _Approval] = {}
        self._audit: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def _principal(self, principal: Any) -> AccessContext:
        try:
            p = AccessPolicy._normalize_context(principal)
        except AccessAuthorizationError as exc:
            raise AgentError("unauthorized") from exc
        if any(role not in self._permissions for role in p.roles):
            raise AgentError("unauthorized")
        return p

    def _allowed(self, principal: AccessContext, permission: str) -> bool:
        return any(permission in self._permissions[r] for r in principal.roles)

    def _log(self, rid: str, principal: str, name: str, args: ToolArguments | None,
             authorization: str, approval: str, outcome: str) -> None:
        # Record field names only. Search queries and labels can contain secrets.
        entry = {"request_id": rid, "principal_id": principal, "tool": name,
                 "arguments": {k: "[redacted]" for k in type(args).model_fields} if args else {},
                 "authorization": authorization, "approval": approval, "outcome": outcome,
                 "timestamp": time.time()}
        with self._lock:
            self._audit.append(entry)

    def audit_snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item, arguments=dict(item["arguments"])) for item in self._audit]

    @staticmethod
    def _digest(name: str, args: ToolArguments) -> str:
        data = json.dumps([name, args.model_dump()], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()

    def _validated(self, name: str, arguments: Any, principal: Any):
        p = self._principal(principal)
        tool = self.registry.get(name)
        if not self._allowed(p, tool.permission):
            raise AgentError("unauthorized")
        try:
            args = tool.schema.model_validate(arguments)
        except (ValidationError, TypeError, ValueError) as exc:
            raise AgentError("invalid_arguments") from exc
        return p, tool, args

    async def execute(self, name: str, arguments: Any, principal: Any,
                      approval_id: str | None = None) -> dict[str, Any]:
        rid = uuid.uuid4().hex
        pid, args, auth, approval = "unknown", None, "denied", "none"
        try:
            pid = self._principal(principal).user_id
            p, tool, args = self._validated(name, arguments, principal)
            pid, auth = p.user_id, "allowed"
            if not tool.read_only:
                if approval_id is None:
                    with self._lock:
                        now = self._clock()
                        self._approvals = {k: v for k, v in self._approvals.items() if v.expires > now}
                        if len(self._approvals) >= self._capacity:
                            raise AgentError("approval_capacity")
                        approval_id = secrets.token_urlsafe(32)
                        self._approvals[approval_id] = _Approval(
                            p.user_id, rid, self._digest(name, args), now + self._ttl,
                            name, args.model_dump(),
                        )
                    approval = "pending"
                    self._log(rid, pid, name, args, auth, approval, "approval_required")
                    return {"request_id": rid, "status": "approval_required", "approval_id": approval_id}
                with self._lock:
                    record = self._approvals.get(approval_id)
                    if not record or record.expires <= self._clock():
                        raise AgentError("approval_expired_or_unknown")
                    if record.principal_id != p.user_id or record.digest != self._digest(name, args):
                        raise AgentError("approval_mismatch")
                    if record.status != "approved":
                        raise AgentError("approval_not_available")
                    record.status = "consumed"
                    rid = record.request_id
                approval = "consumed"
            elif approval_id is not None:
                raise AgentError("unexpected_approval")
            try:
                result = await asyncio.wait_for(tool.handler(args, p), self._timeout)
            except Exception as exc:
                raise AgentError("tool_failed") from exc
            self._log(rid, pid, name, args, auth, approval, "success")
            return {"request_id": rid, "status": "success", "result": result}
        except AgentError as exc:
            self._log(rid, pid, name if name in self.registry._tools else "unknown",
                      args, auth, approval, exc.code)
            raise
        except Exception as exc:
            self._log(rid, pid, "unknown", args, auth, approval, "internal_error")
            raise AgentError("internal_error") from exc

    def approval_details(self, approval_id: str, principal: Any) -> dict[str, Any]:
        p = self._principal(principal)
        if not self._allowed(p, "agent.approve"):
            raise AgentError("unauthorized")
        with self._lock:
            record = self._approvals.get(approval_id)
            if not record or record.expires <= self._clock():
                raise AgentError("approval_expired_or_unknown")
            if record.principal_id != p.user_id or record.status != "pending":
                raise AgentError("approval_mismatch")
            return {"tool": record.name, "arguments": copy.deepcopy(record.arguments), "digest": record.digest}

    def approve(self, approval_id: str, principal: Any, *, human_verified: bool) -> None:
        """Called only after the host verifies an explicit human approval."""
        rid, pid, name = uuid.uuid4().hex, "unknown", "approval"
        try:
            p = self._principal(principal)
            pid = p.user_id
            if human_verified is not True or not self._allowed(p, "agent.approve"):
                raise AgentError("unauthorized")
            with self._lock:
                record = self._approvals.get(approval_id)
                if not record or record.expires <= self._clock():
                    raise AgentError("approval_expired_or_unknown")
                if record.principal_id != pid:
                    raise AgentError("approval_mismatch")
                rid, name = record.request_id, record.name
                if record.status != "pending":
                    raise AgentError("approval_not_available")
                record.status = "approved"
            self._log(rid, pid, name, None, "allowed", "approved", "success")
        except Exception as exc:
            self._log(rid, pid, name, None, "denied", "rejected", "approval_failed")
            if isinstance(exc, AgentError):
                raise
            raise AgentError("unauthorized") from exc


def register_enterprise_tools(registry: ToolRegistry, retrieval_service: Any) -> None:
    async def search(args: SearchArguments, principal: AccessContext):
        request = RetrievalRequest(query=args.query, top_k=args.top_k, strategy="hybrid")
        response = await asyncio.to_thread(retrieval_service.search, request, principal)
        return response.model_dump()

    async def guidance(args: GuidanceArguments, principal: AccessContext):
        descriptions = {"public": "Approved for public distribution.",
                        "internal": "For internal use.",
                        "confidential": "Restricted to authorized business users.",
                        "restricted": "Requires the highest configured clearance."}
        return {"classification": args.classification, "guidance": descriptions[args.classification]}

    registry.register(Tool("knowledge_search", SearchArguments, "knowledge.search", True, search))
    registry.register(Tool("classification_guidance", GuidanceArguments, "classification.read", True, guidance))


def register_demo_tool(registry: ToolRegistry, records: dict[str, list[str]]) -> None:
    """Optional in-memory demonstration. No external business operation is performed."""
    async def record(args: DemoArguments, principal: AccessContext):
        if sum(map(len, records.values())) >= 100:
            raise RuntimeError("Demonstration capacity reached")
        records.setdefault(principal.user_id, []).append(args.label)
        return {"recorded": True}
    registry.register(Tool("demo_record", DemoArguments, "demo.record", False, record))

"""Application-level authorization for retrieval candidates.

Authentication and trustworthy construction of :class:`AccessContext` belong to
the calling application. Document metadata is treated only as a set of claims
about a document and never as evidence of a user's identity or permissions.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


CLASSIFICATION_LEVELS = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}


@dataclass(frozen=True)
class AuthorizationErrorDetail:
    code: str
    message: str


class AccessAuthorizationError(Exception):
    """Structured fail-closed authorization error."""

    def __init__(self, code: str, message: str) -> None:
        self.error = AuthorizationErrorDetail(code=code, message=message)
        super().__init__(message)

    def to_dict(self) -> dict[str, str]:
        return {"code": self.error.code, "message": self.error.message}


@dataclass(frozen=True)
class AccessContext:
    """Principal data supplied by a trusted authentication/application layer."""

    user_id: str
    roles: frozenset[str]
    permitted_departments: frozenset[str]


class AccessPolicy:
    """Role based classification ceiling plus principal department grants."""

    def __init__(self, role_classification_limits: Mapping[str, str]) -> None:
        if not isinstance(role_classification_limits, Mapping) or not role_classification_limits:
            raise ValueError("role_classification_limits must be a non-empty mapping")
        normalized: dict[str, str] = {}
        for role, classification in role_classification_limits.items():
            if not isinstance(role, str) or not role.strip():
                raise ValueError("role names must be non-empty strings")
            if not isinstance(classification, str) or classification.lower() not in CLASSIFICATION_LEVELS:
                raise ValueError(f"invalid classification limit for role {role!r}")
            normalized[role.strip().casefold()] = classification.lower()
        self._role_limits = normalized

    @staticmethod
    def _normalize_context(context: AccessContext | Mapping[str, Any] | None) -> AccessContext:
        if context is None:
            raise AccessAuthorizationError("missing_principal", "Authorization principal is required.")
        if isinstance(context, Mapping):
            user_id = context.get("user_id")
            roles = context.get("roles")
            departments = context.get("permitted_departments")
        elif isinstance(context, AccessContext):
            user_id, roles, departments = context.user_id, context.roles, context.permitted_departments
        else:
            raise AccessAuthorizationError("invalid_principal", "Authorization principal has an invalid type.")
        if not isinstance(user_id, str) or not user_id.strip():
            raise AccessAuthorizationError("invalid_principal", "Authorization principal requires a valid user_id.")
        def names(value: Any) -> frozenset[str] | None:
            if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
                return None
            values = list(value)
            if not values or any(not isinstance(item, str) or not item.strip() for item in values):
                return None
            return frozenset(item.strip().casefold() for item in values)
        normalized_roles = names(roles)
        normalized_departments = names(departments)
        if normalized_roles is None or normalized_departments is None:
            raise AccessAuthorizationError("invalid_principal", "Principal roles and permitted_departments must be non-empty collections of names.")
        return AccessContext(user_id.strip(), normalized_roles, normalized_departments)

    def authorize(self, result: Any, principal: AccessContext | Mapping[str, Any] | None) -> bool:
        """Return whether a candidate is authorized; malformed claims are denied."""
        context = self._normalize_context(principal)
        if any(role not in self._role_limits for role in context.roles):
            raise AccessAuthorizationError("invalid_role", "Principal contains an unrecognized role.")
        role_limits = [self._role_limits[role] for role in context.roles if role in self._role_limits]
        if not role_limits:
            return False
        metadata = result.get("metadata") if isinstance(result, Mapping) else getattr(result, "metadata", None)
        if not isinstance(metadata, Mapping):
            return False
        department = metadata.get("department")
        classification = metadata.get("classification")
        if not isinstance(department, str) or not department.strip():
            return False
        if not isinstance(classification, str) or classification.strip().casefold() not in CLASSIFICATION_LEVELS:
            return False
        if department.strip().casefold() not in context.permitted_departments:
            return False
        doc_level = CLASSIFICATION_LEVELS[classification.strip().casefold()]
        return doc_level <= max(CLASSIFICATION_LEVELS[level] for level in role_limits)

    def filter_results(self, results: Iterable[Any], principal: AccessContext | Mapping[str, Any] | None) -> list[Any]:
        """Apply identical authorization to BM25, vector, or fused candidates."""
        context = self._normalize_context(principal)
        if any(role not in self._role_limits for role in context.roles):
            raise AccessAuthorizationError("invalid_role", "Principal contains an unrecognized role.")
        if isinstance(results, (str, bytes, Mapping)) or not isinstance(results, Iterable):
            raise AccessAuthorizationError("invalid_results", "Retrieval results must be an iterable of candidates.")
        return [item for item in results if self.authorize(item, context)]


class AccessControlledRetriever:
    """Application boundary that filters candidates before returning them."""

    def __init__(self, retriever: Any, policy: AccessPolicy) -> None:
        if not callable(getattr(retriever, "search", None)):
            raise ValueError("retriever must provide a callable search method")
        if not isinstance(policy, AccessPolicy):
            raise ValueError("policy must be an AccessPolicy")
        self._retriever = retriever
        self._policy = policy

    def search(self, query: str, *, principal: AccessContext | Mapping[str, Any] | None, **kwargs: Any) -> list[Any]:
        # Validate principal before invoking retrieval; filter again at the output boundary.
        self._policy._normalize_context(principal)
        candidates = self._retriever.search(query, **kwargs)
        return self._policy.filter_results(candidates, principal)

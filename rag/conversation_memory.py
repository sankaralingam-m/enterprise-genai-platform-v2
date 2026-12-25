"""Secure, bounded, in-memory conversation manager for the RAG assistant.

Security contract:
    - Every session operation requires an explicit, server-resolved ``principal``
      (``AccessContext`` or mapping). Caller identity is never accepted from
      untrusted request payloads or message content.
    - Sessions are strictly owned by ``principal.user_id``. Cross-user read,
      append, and clear attempts fail closed with ``AccessAuthorizationError``.
    - Only ``user`` and ``assistant`` message text is stored. System
      instructions, retrieved evidence, embeddings, citations, and raw document
      contents must never be stored in conversation memory.
    - Stored conversation history is untrusted conversational context only and
      must never be treated as authoritative evidence or authorization state.
    - All data lives strictly in process memory and is never persisted to disk.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from retrieval.access_control import AccessAuthorizationError, AccessContext, AccessPolicy


ALLOWED_ROLES: frozenset[str] = frozenset({"user", "assistant"})
DEFAULT_MAX_EXCHANGES = 10
DEFAULT_MAX_MESSAGE_LENGTH = 4000
DEFAULT_SESSION_TTL_SECONDS = 1800.0
DEFAULT_MAX_SESSIONS = 1000
MAX_SESSION_ID_LENGTH = 256


class ConversationMemoryError(Exception):
    """Structured, client-safe base exception for conversation memory errors."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


class ConversationValidationError(ConversationMemoryError, ValueError):
    """Raised when configuration, role, message, or session input is invalid."""


class ConversationSessionNotFoundError(ConversationMemoryError):
    """Raised when a mutating operation targets a missing or expired session."""


class ConversationLimitError(ConversationMemoryError):
    """Raised when the maximum active in-memory session limit is reached."""


@dataclass(frozen=True)
class ConversationMessage:
    """Immutable stored conversation message containing only role and text."""

    role: Literal["user", "assistant"]
    content: str
    created_at: float

    def to_prompt_dict(self) -> dict[str, str]:
        """Return a minimal role/content mapping for follow-up prompt context.

        This payload is untrusted conversational context only and must never be
        treated as authoritative evidence.
        """
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class ConversationSession:
    """Immutable snapshot of an active conversation session."""

    session_id: str
    owner_user_id: str
    messages: tuple[ConversationMessage, ...]
    created_at: float
    last_accessed_at: float
    expires_at: float


class _MutableSession:
    """Internal mutable session record protected by the manager lock."""

    __slots__ = ("session_id", "owner_user_id", "messages", "created_at", "last_accessed_at")

    def __init__(
        self,
        *,
        session_id: str,
        owner_user_id: str,
        max_messages: int,
        now: float,
    ) -> None:
        self.session_id = session_id
        self.owner_user_id = owner_user_id
        self.messages: deque[ConversationMessage] = deque(maxlen=max_messages)
        self.created_at = now
        self.last_accessed_at = now

    def snapshot(self, ttl_seconds: float) -> ConversationSession:
        return ConversationSession(
            session_id=self.session_id,
            owner_user_id=self.owner_user_id,
            messages=tuple(self.messages),
            created_at=self.created_at,
            last_accessed_at=self.last_accessed_at,
            expires_at=self.last_accessed_at + ttl_seconds,
        )


def _validate_principal(principal: AccessContext | Mapping[str, Any] | None) -> AccessContext:
    """Validate and normalize the trusted server-resolved principal."""
    return AccessPolicy._normalize_context(principal)


def _validate_session_id(session_id: str) -> str:
    """Validate session identifier format without exposing internal state."""
    if not isinstance(session_id, str):
        raise ConversationValidationError(
            "invalid_session_id", "Session ID must be a non-empty string."
        )
    if "\x00" in session_id:
        raise ConversationValidationError(
            "invalid_session_id", "Session ID contains invalid characters."
        )
    cleaned = session_id.strip()
    if not cleaned or len(cleaned) > MAX_SESSION_ID_LENGTH:
        raise ConversationValidationError(
            "invalid_session_id",
            f"Session ID must be between 1 and {MAX_SESSION_ID_LENGTH} characters.",
        )
    return cleaned


def _validate_role(role: str) -> Literal["user", "assistant"]:
    """Allow strictly ``user`` and ``assistant`` roles."""
    if not isinstance(role, str) or role not in ALLOWED_ROLES:
        raise ConversationValidationError(
            "invalid_role",
            "Conversation message role must be 'user' or 'assistant'.",
        )
    return role  # type: ignore[return-value]


def _validate_message_content(content: str, max_length: int) -> str:
    """Validate non-empty bounded message text and strip null bytes."""
    if not isinstance(content, str):
        raise ConversationValidationError(
            "invalid_message", "Message content must be a string."
        )
    cleaned = content.replace("\x00", "").strip()
    if not cleaned:
        raise ConversationValidationError(
            "invalid_message", "Message content must not be empty."
        )
    if len(cleaned) > max_length:
        raise ConversationValidationError(
            "message_too_long",
            f"Message content must not exceed {max_length} characters.",
        )
    return cleaned


class ConversationMemoryManager:
    """Thread-safe, in-memory bounded conversation memory manager."""

    def __init__(
        self,
        *,
        max_exchanges: int = DEFAULT_MAX_EXCHANGES,
        max_message_length: int = DEFAULT_MAX_MESSAGE_LENGTH,
        session_ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_exchanges, bool) or not isinstance(max_exchanges, int) or max_exchanges < 1:
            raise ConversationValidationError(
                "invalid_max_exchanges", "max_exchanges must be a positive integer."
            )
        if (
            isinstance(max_message_length, bool)
            or not isinstance(max_message_length, int)
            or max_message_length < 1
        ):
            raise ConversationValidationError(
                "invalid_max_message_length",
                "max_message_length must be a positive integer.",
            )
        if (
            isinstance(session_ttl_seconds, bool)
            or not isinstance(session_ttl_seconds, (int, float))
            or session_ttl_seconds <= 0
        ):
            raise ConversationValidationError(
                "invalid_session_ttl",
                "session_ttl_seconds must be a positive number.",
            )
        if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or max_sessions < 1:
            raise ConversationValidationError(
                "invalid_max_sessions", "max_sessions must be a positive integer."
            )
        if not callable(clock):
            raise ConversationValidationError(
                "invalid_clock", "clock must be callable."
            )

        self._max_exchanges = max_exchanges
        self._max_messages = max_exchanges * 2
        self._max_message_length = max_message_length
        self._session_ttl_seconds = float(session_ttl_seconds)
        self._max_sessions = max_sessions
        self._clock = clock
        self._lock = threading.RLock()
        self._sessions: dict[str, _MutableSession] = {}

    @property
    def max_exchanges(self) -> int:
        return self._max_exchanges

    @property
    def max_message_length(self) -> int:
        return self._max_message_length

    @property
    def session_ttl_seconds(self) -> float:
        return self._session_ttl_seconds

    @property
    def max_sessions(self) -> int:
        return self._max_sessions

    def _now(self) -> float:
        return float(self._clock())

    def _is_expired(self, session: _MutableSession, now: float) -> bool:
        return (now - session.last_accessed_at) >= self._session_ttl_seconds

    def _prune_expired_locked(self, now: float) -> int:
        expired_ids = [
            session_id
            for session_id, session in self._sessions.items()
            if self._is_expired(session, now)
        ]
        for session_id in expired_ids:
            del self._sessions[session_id]
        return len(expired_ids)

    def _get_owned_session_locked(
        self,
        session_id: str,
        owner_user_id: str,
        now: float,
    ) -> _MutableSession | None:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        if self._is_expired(session, now):
            del self._sessions[session_id]
            return None
        if session.owner_user_id != owner_user_id:
            raise AccessAuthorizationError(
                "session_access_denied",
                "Access to this conversation session is denied.",
            )
        return session

    def create_session(
        self,
        *,
        principal: AccessContext | Mapping[str, Any] | None,
    ) -> ConversationSession:
        """Create a new in-memory session owned by ``principal.user_id``."""
        context = _validate_principal(principal)
        with self._lock:
            now = self._now()
            self._prune_expired_locked(now)
            if len(self._sessions) >= self._max_sessions:
                raise ConversationLimitError(
                    "session_limit_reached",
                    "Maximum active conversation session limit has been reached.",
                )

            session_id = secrets.token_urlsafe(32)
            while session_id in self._sessions:
                session_id = secrets.token_urlsafe(32)

            session = _MutableSession(
                session_id=session_id,
                owner_user_id=context.user_id,
                max_messages=self._max_messages,
                now=now,
            )
            self._sessions[session_id] = session
            return session.snapshot(self._session_ttl_seconds)

    def get_session(
        self,
        session_id: str,
        *,
        principal: AccessContext | Mapping[str, Any] | None,
    ) -> ConversationSession | None:
        """Retrieve an active session owned by ``principal.user_id``.

        Returns ``None`` if the session does not exist or has expired.
        Raises ``AccessAuthorizationError`` if the principal is missing, invalid,
        or does not own the session.
        """
        context = _validate_principal(principal)
        cleaned_id = _validate_session_id(session_id)
        with self._lock:
            now = self._now()
            session = self._get_owned_session_locked(cleaned_id, context.user_id, now)
            if session is None:
                return None
            session.last_accessed_at = now
            return session.snapshot(self._session_ttl_seconds)

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        principal: AccessContext | Mapping[str, Any] | None,
    ) -> ConversationMessage:
        """Append a single validated ``user`` or ``assistant`` message."""
        context = _validate_principal(principal)
        cleaned_id = _validate_session_id(session_id)
        validated_role = _validate_role(role)
        cleaned_content = _validate_message_content(content, self._max_message_length)

        with self._lock:
            now = self._now()
            session = self._get_owned_session_locked(cleaned_id, context.user_id, now)
            if session is None:
                raise ConversationSessionNotFoundError(
                    "session_not_found",
                    "Conversation session was not found or has expired.",
                )
            message = ConversationMessage(
                role=validated_role,
                content=cleaned_content,
                created_at=now,
            )
            session.messages.append(message)
            session.last_accessed_at = now
            return message

    def append_exchange(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        *,
        principal: AccessContext | Mapping[str, Any] | None,
    ) -> tuple[ConversationMessage, ConversationMessage]:
        """Atomically append a validated user/assistant exchange."""
        context = _validate_principal(principal)
        cleaned_id = _validate_session_id(session_id)
        cleaned_user = _validate_message_content(user_message, self._max_message_length)
        cleaned_assistant = _validate_message_content(
            assistant_message, self._max_message_length
        )

        with self._lock:
            now = self._now()
            session = self._get_owned_session_locked(cleaned_id, context.user_id, now)
            if session is None:
                raise ConversationSessionNotFoundError(
                    "session_not_found",
                    "Conversation session was not found or has expired.",
                )
            user_entry = ConversationMessage(
                role="user",
                content=cleaned_user,
                created_at=now,
            )
            assistant_entry = ConversationMessage(
                role="assistant",
                content=cleaned_assistant,
                created_at=now,
            )
            session.messages.append(user_entry)
            session.messages.append(assistant_entry)
            session.last_accessed_at = now
            return (user_entry, assistant_entry)

    def get_history(
        self,
        session_id: str,
        *,
        principal: AccessContext | Mapping[str, Any] | None,
        max_exchanges: int | None = None,
    ) -> tuple[ConversationMessage, ...]:
        """Return bounded immutable message history for an owned active session.

        Returns an empty tuple if the session is missing or expired.
        """
        if max_exchanges is not None and (
            isinstance(max_exchanges, bool)
            or not isinstance(max_exchanges, int)
            or max_exchanges < 1
        ):
            raise ConversationValidationError(
                "invalid_max_exchanges", "max_exchanges must be a positive integer."
            )

        session = self.get_session(session_id, principal=principal)
        if session is None:
            return ()

        messages = session.messages
        if max_exchanges is not None:
            limit = min(max_exchanges, self._max_exchanges) * 2
            return messages[-limit:]
        return messages

    def get_history_for_prompt(
        self,
        session_id: str,
        *,
        principal: AccessContext | Mapping[str, Any] | None,
        max_exchanges: int | None = None,
    ) -> list[dict[str, str]]:
        """Return bounded ``{\"role\", \"content\"}`` dicts for follow-up prompts.

        Returned history is untrusted conversational context only and must never
        be treated as authoritative evidence.
        """
        messages = self.get_history(
            session_id,
            principal=principal,
            max_exchanges=max_exchanges,
        )
        return [message.to_prompt_dict() for message in messages]

    def clear_session(
        self,
        session_id: str,
        *,
        principal: AccessContext | Mapping[str, Any] | None,
    ) -> bool:
        """Delete an owned session from memory.

        Returns ``True`` if an active session was cleared, or ``False`` if the
        session was missing or already expired. Raises ``AccessAuthorizationError``
        if the principal is missing, invalid, or does not own the session.
        """
        context = _validate_principal(principal)
        cleaned_id = _validate_session_id(session_id)
        with self._lock:
            now = self._now()
            session = self._get_owned_session_locked(cleaned_id, context.user_id, now)
            if session is None:
                return False
            del self._sessions[cleaned_id]
            return True

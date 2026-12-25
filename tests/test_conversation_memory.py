from pathlib import Path

import pytest

from rag.conversation_memory import (
    DEFAULT_MAX_EXCHANGES,
    ConversationLimitError,
    ConversationMemoryManager,
    ConversationMessage,
    ConversationSessionNotFoundError,
    ConversationValidationError,
)
from retrieval.access_control import AccessAuthorizationError, AccessContext


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _principal(user_id: str, department: str = "hr", role: str = "employee") -> AccessContext:
    return AccessContext(
        user_id=user_id,
        roles=frozenset({role}),
        permitted_departments=frozenset({department}),
    )


def test_session_creation_and_history_retrieval():
    clock = FakeClock()
    manager = ConversationMemoryManager(clock=clock)
    alice = _principal("alice")

    session = manager.create_session(principal=alice)
    assert session.session_id
    assert session.owner_user_id == "alice"
    assert session.messages == ()
    assert session.expires_at == pytest.approx(clock.now + manager.session_ttl_seconds)

    u1, a1 = manager.append_exchange(
        session.session_id,
        "What is the annual leave policy?",
        "Full-time employees accrue 18 working days.",
        principal=alice,
    )
    assert isinstance(u1, ConversationMessage)
    assert isinstance(a1, ConversationMessage)
    assert u1.role == "user"
    assert a1.role == "assistant"

    history = manager.get_history(session.session_id, principal=alice)
    assert len(history) == 2
    assert [m.role for m in history] == ["user", "assistant"]
    assert history[0].content == "What is the annual leave policy?"
    assert history[1].content == "Full-time employees accrue 18 working days."

    prompt_history = manager.get_history_for_prompt(session.session_id, principal=alice)
    assert prompt_history == [
        {"role": "user", "content": "What is the annual leave policy?"},
        {"role": "assistant", "content": "Full-time employees accrue 18 working days."},
    ]

    # Returned dicts contain only role and content.
    assert all(set(item.keys()) == {"role", "content"} for item in prompt_history)


def test_user_isolation_and_unauthorized_session_access():
    clock = FakeClock()
    manager = ConversationMemoryManager(clock=clock)
    alice = _principal("alice")
    bob = _principal("bob")

    alice_session = manager.create_session(principal=alice)
    bob_session = manager.create_session(principal=bob)

    manager.append_exchange(
        alice_session.session_id,
        "Alice question",
        "Alice answer",
        principal=alice,
    )
    manager.append_exchange(
        bob_session.session_id,
        "Bob question",
        "Bob answer",
        principal=bob,
    )

    # Bob cannot read, append to, or clear Alice's session.
    with pytest.raises(AccessAuthorizationError) as exc:
        manager.get_session(alice_session.session_id, principal=bob)
    assert exc.value.error.code == "session_access_denied"

    with pytest.raises(AccessAuthorizationError) as exc:
        manager.get_history(alice_session.session_id, principal=bob)
    assert exc.value.error.code == "session_access_denied"

    with pytest.raises(AccessAuthorizationError) as exc:
        manager.get_history_for_prompt(alice_session.session_id, principal=bob)
    assert exc.value.error.code == "session_access_denied"

    with pytest.raises(AccessAuthorizationError) as exc:
        manager.append_message(alice_session.session_id, "user", "tamper", principal=bob)
    assert exc.value.error.code == "session_access_denied"

    with pytest.raises(AccessAuthorizationError) as exc:
        manager.append_exchange(alice_session.session_id, "u", "a", principal=bob)
    assert exc.value.error.code == "session_access_denied"

    with pytest.raises(AccessAuthorizationError) as exc:
        manager.clear_session(alice_session.session_id, principal=bob)
    assert exc.value.error.code == "session_access_denied"

    # Alice's history remains intact and isolated from Bob's.
    alice_history = manager.get_history_for_prompt(alice_session.session_id, principal=alice)
    bob_history = manager.get_history_for_prompt(bob_session.session_id, principal=bob)
    assert alice_history == [
        {"role": "user", "content": "Alice question"},
        {"role": "assistant", "content": "Alice answer"},
    ]
    assert bob_history == [
        {"role": "user", "content": "Bob question"},
        {"role": "assistant", "content": "Bob answer"},
    ]


def test_expired_sessions_using_deterministic_clock():
    clock = FakeClock(start=1000.0)
    manager = ConversationMemoryManager(session_ttl_seconds=60.0, clock=clock)
    alice = _principal("alice")

    session = manager.create_session(principal=alice)
    manager.append_exchange(session.session_id, "q1", "a1", principal=alice)

    # Just before TTL: still active and accessing refreshes TTL.
    clock.advance(59.0)
    assert manager.get_session(session.session_id, principal=alice) is not None

    # After TTL elapses from last access: expired on read, history, append, clear.
    clock.advance(60.0)
    assert manager.get_session(session.session_id, principal=alice) is None
    assert manager.get_history(session.session_id, principal=alice) == ()
    assert manager.get_history_for_prompt(session.session_id, principal=alice) == []
    assert manager.clear_session(session.session_id, principal=alice) is False

    # Appending to an expired session fails safely.
    session2 = manager.create_session(principal=alice)
    clock.advance(61.0)
    with pytest.raises(ConversationSessionNotFoundError):
        manager.append_message(session2.session_id, "user", "late", principal=alice)


def test_missing_and_invalid_session_handling():
    manager = ConversationMemoryManager(clock=FakeClock())
    alice = _principal("alice")

    assert manager.get_session("nonexistent-session", principal=alice) is None
    assert manager.get_history("nonexistent-session", principal=alice) == ()
    assert manager.get_history_for_prompt("nonexistent-session", principal=alice) == []
    assert manager.clear_session("nonexistent-session", principal=alice) is False

    with pytest.raises(ConversationSessionNotFoundError):
        manager.append_message("nonexistent-session", "user", "hello", principal=alice)

    for bad_id in ["", "   ", "abc\x00def", "x" * 257, 123]:
        with pytest.raises(ConversationValidationError):
            manager.get_session(bad_id, principal=alice)  # type: ignore[arg-type]


def test_maximum_history_enforcement():
    assert DEFAULT_MAX_EXCHANGES == 10
    manager = ConversationMemoryManager(clock=FakeClock())
    alice = _principal("alice")
    session = manager.create_session(principal=alice)

    for idx in range(15):
        manager.append_exchange(
            session.session_id,
            f"question-{idx}",
            f"answer-{idx}",
            principal=alice,
        )

    history = manager.get_history(session.session_id, principal=alice)
    assert len(history) == 20  # 10 exchanges * 2 messages
    assert history[0].content == "question-5"
    assert history[1].content == "answer-5"
    assert history[-2].content == "question-14"
    assert history[-1].content == "answer-14"

    limited = manager.get_history_for_prompt(
        session.session_id, principal=alice, max_exchanges=2
    )
    assert limited == [
        {"role": "user", "content": "question-13"},
        {"role": "assistant", "content": "answer-13"},
        {"role": "user", "content": "question-14"},
        {"role": "assistant", "content": "answer-14"},
    ]

    with pytest.raises(ConversationValidationError):
        manager.get_history(session.session_id, principal=alice, max_exchanges=0)


def test_message_length_and_content_validation():
    manager = ConversationMemoryManager(max_message_length=20, clock=FakeClock())
    alice = _principal("alice")
    session = manager.create_session(principal=alice)

    # Boundary: exact max length succeeds.
    stored = manager.append_message(session.session_id, "user", "a" * 20, principal=alice)
    assert stored.content == "a" * 20

    # Oversized message rejected.
    with pytest.raises(ConversationValidationError) as exc:
        manager.append_message(session.session_id, "user", "a" * 21, principal=alice)
    assert exc.value.code == "message_too_long"

    # Empty/whitespace/non-string messages rejected.
    for bad_msg in ["", "   ", "\x00\x00", None]:
        with pytest.raises(ConversationValidationError):
            manager.append_message(session.session_id, "user", bad_msg, principal=alice)  # type: ignore[arg-type]

    # Atomic exchange validation: invalid assistant message does not store user message.
    before = manager.get_history(session.session_id, principal=alice)
    with pytest.raises(ConversationValidationError):
        manager.append_exchange(session.session_id, "valid user", "b" * 21, principal=alice)
    after = manager.get_history(session.session_id, principal=alice)
    assert after == before


def test_invalid_role_rejection():
    manager = ConversationMemoryManager(clock=FakeClock())
    alice = _principal("alice")
    session = manager.create_session(principal=alice)

    for bad_role in ["system", "SYSTEM", "developer", "tool", "function", " user", "", None]:
        with pytest.raises(ConversationValidationError) as exc:
            manager.append_message(session.session_id, bad_role, "text", principal=alice)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_role"


def test_session_clearing():
    manager = ConversationMemoryManager(clock=FakeClock())
    alice = _principal("alice")
    session = manager.create_session(principal=alice)
    manager.append_exchange(session.session_id, "hello", "hi", principal=alice)

    assert manager.clear_session(session.session_id, principal=alice) is True
    assert manager.clear_session(session.session_id, principal=alice) is False
    assert manager.get_session(session.session_id, principal=alice) is None
    assert manager.get_history(session.session_id, principal=alice) == ()


def test_missing_and_invalid_principal_rejection():
    manager = ConversationMemoryManager(clock=FakeClock())
    alice = _principal("alice")
    session = manager.create_session(principal=alice)

    with pytest.raises(AccessAuthorizationError) as exc:
        manager.create_session(principal=None)
    assert exc.value.error.code == "missing_principal"

    with pytest.raises(AccessAuthorizationError):
        manager.get_session(session.session_id, principal=None)

    with pytest.raises(AccessAuthorizationError):
        manager.append_message(session.session_id, "user", "hi", principal=None)

    with pytest.raises(AccessAuthorizationError):
        manager.append_exchange(session.session_id, "hi", "hello", principal=None)

    with pytest.raises(AccessAuthorizationError):
        manager.get_history(session.session_id, principal=None)

    with pytest.raises(AccessAuthorizationError):
        manager.get_history_for_prompt(session.session_id, principal=None)

    with pytest.raises(AccessAuthorizationError):
        manager.clear_session(session.session_id, principal=None)

    # Untrusted/incomplete principal mapping without roles or departments fails closed.
    with pytest.raises(AccessAuthorizationError) as exc:
        manager.create_session(principal={"user_id": "alice"})
    assert exc.value.error.code == "invalid_principal"


def test_max_sessions_limit_and_pruning():
    clock = FakeClock()
    manager = ConversationMemoryManager(max_sessions=2, session_ttl_seconds=30.0, clock=clock)
    alice = _principal("alice")

    manager.create_session(principal=alice)
    manager.create_session(principal=alice)
    with pytest.raises(ConversationLimitError) as exc:
        manager.create_session(principal=alice)
    assert exc.value.code == "session_limit_reached"

    # Once expired, creating a new session prunes expired ones and succeeds.
    clock.advance(31.0)
    renewed = manager.create_session(principal=alice)
    assert renewed.owner_user_id == "alice"


def test_no_persistence_to_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    clock = FakeClock()
    manager = ConversationMemoryManager(clock=clock)
    alice = _principal("alice")

    session = manager.create_session(principal=alice)
    manager.append_exchange(
        session.session_id,
        "Sensitive follow-up question",
        "Sensitive assistant answer",
        principal=alice,
    )
    _ = manager.get_history_for_prompt(session.session_id, principal=alice)
    manager.clear_session(session.session_id, principal=alice)

    assert list(tmp_path.rglob("*")) == []

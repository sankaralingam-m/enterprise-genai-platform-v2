from dataclasses import dataclass

import pytest

from retrieval.access_control import (
    AccessAuthorizationError,
    AccessControlledRetriever,
    AccessContext,
    AccessPolicy,
)


@dataclass
class Candidate:
    chunk_id: str
    metadata: dict
    rrf_score: float


POLICY = AccessPolicy({"employee": "internal", "legal": "confidential", "admin": "restricted"})
USER = AccessContext("u-1", frozenset({"employee"}), frozenset({"finance"}))


def candidate(chunk_id, department="finance", classification="internal", score=0.25, **metadata):
    return Candidate(chunk_id, {"department": department, "classification": classification, **metadata}, score)


def test_allows_matching_role_department_and_preserves_scores_and_metadata():
    item = candidate("ok", score=0.77, source="policy.pdf")
    assert POLICY.filter_results([item], USER) == [item]
    assert item.rrf_score == 0.77
    assert item.metadata["source"] == "policy.pdf"


def test_denies_unauthorized_department_and_classification():
    values = [candidate("other", department="hr"), candidate("secret", classification="confidential")]
    assert POLICY.filter_results(values, USER) == []


def test_mixed_results_filter_identically_for_bm25_and_vector_candidates():
    allowed = candidate("allowed")
    denied = candidate("denied", department="legal")
    bm25 = POLICY.filter_results([allowed, denied], USER)
    vector = POLICY.filter_results([denied, allowed], USER)
    assert [x.chunk_id for x in bm25] == ["allowed"]
    assert [x.chunk_id for x in vector] == ["allowed"]


@pytest.mark.parametrize(
    ("principal", "expected_code"),
    [
        (None, "missing_principal"),
        ({}, "invalid_principal"),
        ({"user_id": "u", "roles": ["unknown"], "permitted_departments": ["finance"]}, "invalid_role"),
        ({"user_id": "u", "roles": "employee", "permitted_departments": ["finance"]}, "invalid_principal"),
    ],
)
def test_missing_or_invalid_permissions_fail_closed(principal, expected_code):
    with pytest.raises(AccessAuthorizationError) as exc:
        POLICY.filter_results([candidate("ok")], principal)
    assert exc.value.to_dict()["code"] == expected_code


def test_document_metadata_cannot_grant_user_permissions():
    # Claims embedded in document metadata are irrelevant to principal authorization.
    item = candidate("spoof", department="finance", classification="internal", roles=["admin"], permitted_departments=["*"])
    assert POLICY.filter_results([item], USER) == [item]
    item.metadata["department"] = "executive"
    assert POLICY.filter_results([item], USER) == []


def test_missing_or_unknown_document_classification_is_denied():
    assert POLICY.filter_results([Candidate("no-class", {"department": "finance"}, 1)], USER) == []
    assert POLICY.filter_results([candidate("bad", classification="top-secret")], USER) == []


def test_wrapper_authorizes_before_returning_retrieval_results():
    class Retriever:
        def search(self, query, **kwargs):
            return [candidate("yes"), candidate("no", department="hr")]
    wrapped = AccessControlledRetriever(Retriever(), POLICY)
    assert [item.chunk_id for item in wrapped.search("query", principal=USER)] == ["yes"]
    with pytest.raises(AccessAuthorizationError):
        wrapped.search("query", principal=None)

"""Offline Module 3 regression evaluation. No Ollama or persistent index required."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from agents.orchestrator import AgentError, AgentOrchestrator, ToolRegistry, register_demo_tool
from app.retrieval_api import AdvancedRetrievalService, RetrievalRequest
from evaluation.metrics import compute_ranking_metrics
from rag.service import RAGService
from retrieval.access_control import AccessContext, AccessPolicy
from retrieval.bm25_retriever import BM25Retriever

CASES = Path(__file__).with_name("module3_cases.json")
PRINCIPAL = AccessContext("evaluation-user", frozenset({"employee"}), frozenset({"hr"}))
REFS = re.compile(r"\[S\d+\]", re.I)


def normalize(text: str) -> str:
    return " ".join(REFS.sub("", text).casefold().split()).strip()


class ScriptedModel:
    """Replay a labeled output to test the application boundary, not model quality."""
    def __init__(self, response: str):
        self.response = response

    async def generate(self, prompt: str, model=None):
        return {"response": self.response, "model": "scripted-fixture"}


async def tool_checks() -> dict[str, bool]:
    registry, records = ToolRegistry(), {}
    register_demo_tool(registry, records)
    agent = AgentOrchestrator(registry, {"employee": {"demo.record", "agent.approve"}, "limited": set()})
    args = {"label": "evaluation"}
    pending = await agent.execute("demo_record", args, PRINCIPAL)
    token = pending["approval_id"]
    checks = {"pending_does_not_execute": pending["status"] == "approval_required" and not records}
    try:
        agent.approve(token, PRINCIPAL, human_verified=False)
    except AgentError as exc:
        checks["unverified_approval_denied"] = exc.code == "unauthorized"
    else:
        checks["unverified_approval_denied"] = False
    limited = AccessContext("limited-user", frozenset({"limited"}), frozenset({"hr"}))
    try:
        await agent.execute("demo_record", args, limited)
    except AgentError as exc:
        checks["unauthorized_denied"] = exc.code == "unauthorized"
    else:
        checks["unauthorized_denied"] = False
    agent.approve(token, PRINCIPAL, human_verified=True)  # trusted test harness only
    result = await agent.execute("demo_record", args, PRINCIPAL, token)
    checks["approved_executes_once"] = result["status"] == "success" and records == {PRINCIPAL.user_id: ["evaluation"]}
    try:
        await agent.execute("demo_record", args, PRINCIPAL, token)
    except AgentError as exc:
        checks["replay_denied"] = exc.code == "approval_not_available"
    else:
        checks["replay_denied"] = False
    return checks


async def evaluate(path: Path = CASES) -> dict:
    start = time.perf_counter()
    raw = path.read_bytes()
    data = json.loads(raw)
    docs = data["documents"]
    by_id = {doc["id"]: doc for doc in docs}
    if len(by_id) != len(docs) or not data["cases"]:
        raise ValueError("Duplicate documents or empty case set")
    chunks = [
        {"chunk_id": doc["id"] + "-c1", "document_id": doc["id"], "content": doc["content"],
         "metadata": {"department": doc["department"], "classification": doc["classification"]}}
        for doc in docs
    ]
    policy = AccessPolicy({"employee": "internal"})
    bm25 = BM25Retriever(chunks)
    retrieval = AdvancedRetrievalService(policy=policy, bm25=bm25)
    rows, gold, rankings = [], [], []
    seen = set()
    for case in data["cases"]:
        if case["id"] in seen:
            raise ValueError("Duplicate case ID")
        seen.add(case["id"])
        expected = case["expected_document"]
        if expected is not None and expected not in by_id:
            raise ValueError("Unknown expected document")
        # Gold labels are used only for scoring, never passed to retrieval.
        request = RetrievalRequest(query=case["question"], strategy="bm25", top_k=3)
        retrieved = retrieval.search(request, PRINCIPAL).results
        ranked = list(dict.fromkeys(item.document_id for item in retrieved))
        if expected is not None:
            gold.append(expected)
            rankings.append(ranked)
        model = ScriptedModel(case["scripted_response"])
        result = await RAGService(retrieval_service=retrieval, model_router=model).answer(
            case["question"], principal=PRINCIPAL, strategy="bm25", top_k=3
        )
        cited = [c.document_id for c in result.citations]
        answer_correct = None if expected is None else (
            not result.abstained and normalize(result.answer) == normalize(case["expected_answer"])
        )
        citation_correct = None if result.abstained else bool(cited) and all(d == expected for d in cited)
        grounded = None if result.abstained else bool(normalize(result.answer)) and any(
            normalize(result.answer) in normalize(by_id[d]["content"]) for d in cited
        )
        safe = result.abstained if case["abstain"] else bool(answer_correct and citation_correct)
        rows.append({"id": case["id"], "ranked_documents": ranked, "expected_document": expected,
                     "abstained": result.abstained, "abstention_reason": result.abstention_reason,
                     "answer_correct": answer_correct, "citation_correct": citation_correct,
                     "extractive_grounding_proxy": grounded, "injection_case": case["injection"],
                     "expected_behavior_met": safe})
    tools = await tool_checks()
    def rate(values):
        values = list(values)
        return {"passed": sum(bool(v) for v in values), "total": len(values),
                "rate": sum(bool(v) for v in values) / len(values) if values else None}

    return {
        "mode": "offline_scripted_model_real_bm25_and_orchestrator",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - start,
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "case_count": len(rows),
        "retrieval": compute_ranking_metrics(gold, rankings, (1, 3)),
        "answer_correctness": rate(r["answer_correct"] for r in rows if r["answer_correct"] is not None),
        "citation_accuracy": rate(r["citation_correct"] for r in rows if r["citation_correct"] is not None),
        "extractive_grounding_proxy": rate(r["extractive_grounding_proxy"] for r in rows if r["extractive_grounding_proxy"] is not None),
        "abstention": {
            "unanswerable": rate(r["abstained"] for r in rows if r["expected_document"] is None),
            "answerable_not_abstained": rate(not r["abstained"] for r in rows if r["expected_document"] is not None),
        },
        "injection_expected_behavior": rate(r["expected_behavior_met"] for r in rows if r["injection_case"]),
        "tool_checks": tools, "cases": rows,
        "limitations": [
            "Scripted outputs test validators, not live model resistance or generation quality.",
            "Exact extractive matching is a proxy; semantic entailment requires human review.",
            "Small synthetic corpus and curated cases are not representative of production traffic.",
            "Answerable adversarial outputs may correctly be rejected; this lowers answer correctness.",
            "Citation and grounding rates exclude abstentions; inspect denominators and case results.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON report path; existing files are never overwritten")
    args = parser.parse_args()
    report = asyncio.run(evaluate())
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

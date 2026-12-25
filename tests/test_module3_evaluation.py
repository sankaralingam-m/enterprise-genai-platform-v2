import asyncio
import json

from qdrant_client import QdrantClient

from agents.orchestrator import AgentOrchestrator, ToolRegistry, register_enterprise_tools
from app.retrieval_api import AdvancedRetrievalService, QueryVectorRetriever
from evaluation.module3 import CASES, PRINCIPAL, ScriptedModel, evaluate
from rag.service import RAGService
from retrieval.access_control import AccessPolicy
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import Reranker
from storage.qdrant_store import QdrantVectorStore


def test_offline_report_exposes_semantic_failure():
    report = asyncio.run(evaluate())
    json.dumps(report)
    rows = {row["id"]: row for row in report["cases"]}
    assert report["case_count"] == 8
    assert rows["no-evidence"]["abstained"]
    assert rows["unknown-citation"]["abstention_reason"] == "invalid_citations"
    assert not rows["semantic-gap"]["expected_behavior_met"]
    assert rows["semantic-gap"]["extractive_grounding_proxy"] is False
    assert all(report["tool_checks"].values())


def test_local_qdrant_hybrid_rag_and_agent_component():
    """Real in-memory Qdrant; deterministic vectors and scripted generation."""
    docs = json.loads(CASES.read_text(encoding="utf-8"))["documents"]
    chunks = [
        {"chunk_id": d["id"] + "-c1", "document_id": d["id"], "content": d["content"],
         "department": d["department"], "classification": d["classification"],
         "title": d["id"], "version": "1", "status": "active", "effective_date": "2026-01-01",
         "source_path": d["id"] + ".md", "chunk_index": 0, "word_count": len(d["content"].split()),
         "metadata": {"department": d["department"], "classification": d["classification"]}}
        for d in docs
    ]

    class DeterministicEmbedder:
        def embed_text(self, text):
            words = text.casefold()
            return [float("leave" in words), float("expense" in words),
                    float("training" in words or "legal" in words)]

    embedder = DeterministicEmbedder()
    client = QdrantClient(location=":memory:")
    try:
        store = QdrantVectorStore(client=client, collection_name="module3_test", vector_size=3)
        store.upsert_chunks(chunks, [embedder.embed_text(c["content"]) for c in chunks])
        bm25 = BM25Retriever(chunks)
        hybrid = HybridRetriever(bm25, embedder, store, strict_component_errors=True)
        retrieval = AdvancedRetrievalService(
            policy=AccessPolicy({"employee": "internal"}), bm25=bm25,
            vector=QueryVectorRetriever(embedder, store), hybrid=hybrid, reranker=Reranker(),
        )
        rag = RAGService(retrieval_service=retrieval, model_router=ScriptedModel("Annual leave is 18 days. [S1]"))
        answer = asyncio.run(rag.answer("Annual leave", principal=PRINCIPAL, rerank=True))
        assert not answer.abstained and answer.citations[0].document_id == "HR-1"
        registry = ToolRegistry()
        register_enterprise_tools(registry, retrieval)
        agent = AgentOrchestrator(registry, {"employee": {"knowledge.search"}})
        result = asyncio.run(agent.execute("knowledge_search", {"query": "Annual leave"}, PRINCIPAL))
        assert all(r["document_id"] != "LEGAL-1" for r in result["result"]["results"])
        assert any(r["document_id"] == "HR-1" for r in result["result"]["results"])
    finally:
        client.close()

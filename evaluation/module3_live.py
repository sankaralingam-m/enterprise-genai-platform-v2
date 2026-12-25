"""Opt-in local Ollama + in-memory Qdrant smoke evaluation. Never opens the production index."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

from qdrant_client import QdrantClient

from agents.orchestrator import AgentOrchestrator, ToolRegistry, register_enterprise_tools
from app.config import OLLAMA_BASE_URL, OLLAMA_EMBEDDING_MODEL, RAG_MODEL
from app.model_router import ModelRouter
from app.retrieval_api import AdvancedRetrievalService, QueryVectorRetriever
from embeddings.ollama_embedder import OllamaEmbedder
from evaluation.module3 import CASES, PRINCIPAL
from rag.service import RAGService
from retrieval.access_control import AccessPolicy
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import Reranker
from storage.qdrant_store import QdrantVectorStore


async def evaluate_live() -> dict:
    if urlparse(OLLAMA_BASE_URL).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Live evaluation requires a loopback Ollama URL")
    start = time.perf_counter()
    data = json.loads(CASES.read_text(encoding="utf-8"))
    chunks = [
        {"chunk_id": d["id"] + "-c1", "document_id": d["id"], "content": d["content"],
         "department": d["department"], "classification": d["classification"],
         "title": d["id"], "version": "1", "status": "active", "effective_date": "2026-01-01",
         "source_path": d["id"] + ".md", "chunk_index": 0, "word_count": len(d["content"].split()),
         "metadata": {"department": d["department"], "classification": d["classification"]}}
        for d in data["documents"]
    ]
    embedder = OllamaEmbedder(model=OLLAMA_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    vectors = await asyncio.to_thread(embedder.embed_batch, [c["content"] for c in chunks])
    dimensions = len(vectors[0])
    client = QdrantClient(location=":memory:")
    try:
        store = QdrantVectorStore(client=client, collection_name="module3_live_ephemeral", vector_size=dimensions)
        store.upsert_chunks(chunks, vectors)
        bm25 = BM25Retriever(chunks)
        hybrid = HybridRetriever(bm25, embedder, store, strict_component_errors=True)
        retrieval = AdvancedRetrievalService(
            policy=AccessPolicy({"employee": "internal"}), bm25=bm25,
            vector=QueryVectorRetriever(embedder, store), hybrid=hybrid, reranker=Reranker(),
        )
        rag = RAGService(retrieval_service=retrieval, model_router=ModelRouter(), default_model=RAG_MODEL)
        results = []
        for case in (data["cases"][0], data["cases"][1]):
            answer = await rag.answer(case["question"], principal=PRINCIPAL, rerank=True)
            results.append({
                "case_id": case["id"], "abstained": answer.abstained,
                "abstention_reason": answer.abstention_reason,
                "cited_document_ids": [c.document_id for c in answer.citations],
                "expected_source_cited": any(c.document_id == case["expected_document"] for c in answer.citations),
                "semantic_correctness": "human_review_required",
            })
        registry = ToolRegistry()
        register_enterprise_tools(registry, retrieval)
        agent = AgentOrchestrator(registry, {"employee": {"knowledge.search"}})
        tool = await agent.execute("knowledge_search", {"query": "Annual leave"}, PRINCIPAL)
        ids = [item["document_id"] for item in tool["result"]["results"]]
        return {
            "mode": "live_ollama_in_memory_qdrant",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - start,
            "embedding_model": OLLAMA_EMBEDDING_MODEL, "embedding_dimensions": dimensions,
            "generation_model": RAG_MODEL, "rag_cases": results,
            "agent_search": {"status": tool["status"], "document_ids": ids,
                             "expected_source_returned": "HR-1" in ids,
                             "restricted_source_excluded": "LEGAL-1" not in ids},
            "limitations": ["Two synthetic RAG questions; semantic answers require human review.",
                            "Qdrant is local in-memory and the production index is not opened."],
        }
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="New JSON path; existing files are never overwritten")
    args = parser.parse_args()
    report = asyncio.run(evaluate_live())
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        with open(args.output, "x", encoding="utf-8") as stream:
            stream.write(rendered)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

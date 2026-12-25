
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

DEFAULT_MODEL = os.getenv(
    "DEFAULT_MODEL",
    "llama3.2:latest"
)

REQUEST_TIMEOUT = 180.0

# Advanced RAG configuration (defaults match existing Module 2 artifacts).
RAG_MODEL = os.getenv("RAG_MODEL", "qwen2.5:3b")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
QDRANT_STORAGE_PATH = Path(
    os.getenv(
        "QDRANT_STORAGE_PATH",
        str(PROJECT_ROOT / "data" / "indexes" / "qdrant"),
    )
)
QDRANT_COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME",
    "enterprise_knowledge",
)
EXPECTED_VECTOR_SIZE = int(os.getenv("EXPECTED_VECTOR_SIZE", "768"))
PROCESSED_CHUNKS_PATH = Path(
    os.getenv(
        "PROCESSED_CHUNKS_PATH",
        str(PROJECT_ROOT / "data" / "processed" / "processed_chunks.json"),
    )
)
RAG_MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "8000"))
RAG_MAX_SOURCE_CHARS = int(os.getenv("RAG_MAX_SOURCE_CHARS", "2000"))
RAG_HYBRID_CANDIDATE_K = int(os.getenv("RAG_HYBRID_CANDIDATE_K", "20"))


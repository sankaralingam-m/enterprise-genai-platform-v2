# Hybrid Enterprise GenAI & Local Model Intelligence Platform

A locally hosted enterprise GenAI platform built with Python, FastAPI, Ollama, and Qdrant. The project focuses on local model inference, enterprise knowledge ingestion, retrieval, and evaluation.

**GitHub:** https://github.com/sankaralingam-m/enterprise-genai-platform-v2

## Project Modules

### Module 1 — Local Model Intelligence
- Local inference using Ollama.
- FastAPI model-serving endpoints.
- Provider abstraction and Ollama adapter.
- Basic model routing.
- Model benchmarking and quantization comparisons.

### Module 2 — Enterprise Knowledge Engineering & Advanced RAG
- Markdown document parsing, normalization, and chunking.
- Metadata validation, content hashing, and incremental ingestion.
- Local embeddings using Ollama and `nomic-embed-text`.
- Vector indexing and search using Qdrant.
- BM25 keyword retrieval and vector retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Heuristic reranking and document relevance analysis.
- Department-aware access-control filtering.
- FastAPI retrieval endpoint.
- Evaluation of BM25, vector, hybrid, and reranked retrieval.

## Technology Stack

- Python
- FastAPI
- Ollama
- Qdrant
- HTTPX
- Pytest

## Setup

Use Python 3.14 or a compatible Python version and install the project dependencies listed in `requirements.txt`.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start Ollama and ensure the required models are available:

```powershell
ollama pull nomic-embed-text
```

Refer to [SETUP.md](SETUP.md) for project-specific setup and execution instructions.

## Testing

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The latest recorded full-suite result was **160 passed, 1 warning**.

## Evaluation

Run the canonical retrieval evaluation:

```powershell
.\.venv\Scripts\python.exe -m evaluation.runner
```

Evaluation reports are saved under `data/reports/`.

The current evaluation corpus has limitations: 25 manifest documents are unavailable, and the available-source questions contain document-title leakage. The reported retrieval scores should therefore be treated as preliminary, not as evidence of general enterprise retrieval accuracy. Unanswerable retrieval results are reported separately; a production abstention mechanism has not yet been established.

## Security and Limitations

- Access-control logic is implemented with fail-closed filtering.
- Production authentication and trusted-principal resolution must be configured by the deployment.
- The reranker is a deterministic heuristic, not a trained cross-encoder.
- Review [THREAT_MODEL.md](THREAT_MODEL.md) for security assumptions and limitations.

## Documentation

- [Setup Guide](SETUP.md)
- [Architecture](ARCHITECTURE.md)
- [Threat Model](THREAT_MODEL.md)
- [Module 2 Documentation](docs/module2/)

## Project Status

Modules 1 and 2 have been implemented. The project includes automated tests, ingestion and retrieval components, evaluation scripts, and documentation.

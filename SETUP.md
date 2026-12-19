# Hybrid Enterprise GenAI Platform — Setup

## Project status

Module 1 and Module 2 Days 1–4 are implemented in this project copy. The platform includes a local Ollama inference API, Markdown ingestion and incremental corpus management, Ollama embeddings, local Qdrant indexing and search, BM25 and vector retrieval, Reciprocal Rank Fusion (RRF) hybrid retrieval, reranking, document intelligence, application-level retrieval authorization, and an offline-testable evaluation runner. See [ARCHITECTURE.md](ARCHITECTURE.md), [THREAT_MODEL.md](THREAT_MODEL.md), and [docs/retrieval_api.md](docs/retrieval_api.md) for implementation details and boundaries.

This is a local development and internship project, not a production-ready enterprise service. Production authentication and operational controls are not configured by default.

## Project directory and environment

Open PowerShell in the project root (the directory containing `README.md`):

```powershell
Get-Location
```

The verified development environment is `.venv`. Activate it with:

```powershell
.\.venv\Scripts\Activate.ps1
```

For a fresh Python environment, create and activate it, then install the direct runtime and test dependencies from the root requirements file:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Local Ollama and embedding model

Install and start Ollama separately. The configured local API is `http://localhost:11434`. Check the service and available models with:

```powershell
ollama --version
ollama list
```

The retrieval evaluation runner uses Ollama's `nomic-embed-text` model. Pull it before a live evaluation:

```powershell
ollama pull nomic-embed-text
```

Module 1 model inference also uses the configured generation model. The project has evaluated Llama 3.2 and Qwen 2.5 variants; pull the desired model separately if it is not already present. Live generation, embedding, and evaluation require a running Ollama service and the corresponding local model. Unit tests do not require Ollama.

## Start the API

From the copied project root, run:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

The Module 1 endpoints are `GET /`, `GET /health`, `GET /models`, and `POST /generate`. The advanced retrieval route is `POST /retrieval/search`; its service and trusted principal resolver must be configured by the hosting application. The default app does not configure either dependency, so the retrieval endpoint will not serve searches until they are injected. The route accepts a query, strategy (`bm25`, `vector`, or `hybrid`), `top_k`, and optional reranking. See [docs/retrieval_api.md](docs/retrieval_api.md) for its request/response and authorization limitations.

Interactive API documentation is available at `http://127.0.0.1:8000/docs` while the server is running.

## Ingestion and indexing

The ingestion pipeline reads Markdown documents with required frontmatter, reconciles the manifest with available source files, validates document metadata, hashes content, chunks documents, and updates ingestion state and the processed chunk index. From the project root:

```powershell
.\.venv\Scripts\python.exe -m ingestion.pipeline
```

To index processed chunks with Ollama embeddings and the configured Qdrant store, call the existing convenience function:

```powershell
.\.venv\Scripts\python.exe -c "from embeddings.indexing_pipeline import run_indexing; print(run_indexing(raise_on_error=True).to_dict())"
```

These commands perform writes to their configured project data/state and vector-store locations. Review the script configuration and backups before using them on a corpus that must remain unchanged. The evaluation runner uses its own temporary Qdrant directory and does not use the persistent collection.

## Evaluation

Run the full retrieval evaluation only when Ollama is running and `nomic-embed-text` is available:

```powershell
.\.venv\Scripts\python.exe -m evaluation.runner
```

It evaluates BM25, vector retrieval, RRF hybrid, and hybrid plus the existing reranker using actual retrieval outputs. Vector indexing is performed in temporary Qdrant storage. The runner writes uniquely timestamped JSON and Markdown reports under `data/reports/`; it does not overwrite an existing timestamped report. The runner records answerable retrieval metrics separately from unanswerable retrieval behavior and does not claim validated answer abstention.

`python -m evaluation.runner` is the canonical Module 2 retrieval evaluation command. `scripts/compare_retrieval_strategies.py` is a legacy chunking-strategy comparison experiment, not the canonical evaluation. Its historical metrics are not directly comparable: it treats repeated questions as independent rows, includes unanswerable questions in its expected-source scoring, and ranks chunks without deduplicating documents. Use the canonical runner when reporting Module 2 retrieval metrics.

The checked-in benchmark is limited: 125 of 240 rows reference unavailable documents; the 115 available-source rows contain only 46 unique questions (23 answerable and 23 unanswerable); and all 115 available-source rows contain the expected source title verbatim. High scores therefore do not demonstrate generalization. The report documents these limits.

## Tests

Run the full suite from the copied project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The latest verified result for this copy is **160 passed, 1 warning**. The warning is a Starlette deprecation warning: using `httpx` with `starlette.testclient` is deprecated, and the installed FastAPI test client emits guidance about `httpx2`. It did not fail the suite. The tests include unit tests, temporary-filesystem ingestion/indexing tests, Qdrant tests using temporary local storage, and API/evaluation tests using controlled fakes. The offline evaluation tests do not establish that a live Ollama/Qdrant run succeeds.

## Existing model benchmark artifacts

The model and quantization benchmark scripts are:

```powershell
.\.venv\Scripts\python.exe benchmarks/benchmark_models.py
.\.venv\Scripts\python.exe benchmarks/benchmark_quantization.py
```

They write benchmark results under `benchmarks/`. Measurements depend on the hardware, local models, and runtime; they are not universal performance guarantees.

## Security and operational limits

- The documented Uvicorn command binds to localhost (`127.0.0.1`).
- The retrieval policy performs application-level authorization using a principal supplied by a trusted server-side resolver. This project does not implement token validation, identity federation, or production authentication, and no trusted resolver is configured in the default app.
- Prompt-injection detection, sensitive-data redaction, audit logging, rate limiting, production policy administration, cloud routing controls, agent approval, and answer-generation abstention are not implemented.
- Local inference reduces external transmission but does not remove local access, host, or data-handling risks.

Keep the service local until a deployment supplies and validates appropriate authentication and operational controls.

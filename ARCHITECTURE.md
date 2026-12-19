# Enterprise GenAI Platform — Architecture

## 1. Current status

Module 1 provides a local-first FastAPI inference API with a provider interface, model router, and Ollama client. Module 2 Days 1–4 add Markdown ingestion, incremental corpus tracking, embeddings and Qdrant indexing, BM25 and vector retrieval, RRF hybrid retrieval, reranking, document intelligence, application-level access filtering, a retrieval API integration point, and a reproducible retrieval evaluation runner.

This describes the code in the project. A trusted production authentication service, cloud routing, agent tools, audit logging, and production operations are not supplied by this implementation.

## 2. Implemented components

### FastAPI application and Module 1 inference

`app/main.py` retains the Module 1 routes:

- `GET /` — service status.
- `GET /health` — checks the configured Ollama provider.
- `GET /models` — lists provider models.
- `POST /generate` — validates a prompt, selects a model through `ModelRouter`, and calls the provider.

The provider interface decouples routing from the Ollama client. The configured application binds to `127.0.0.1` when started using the command in [SETUP.md](SETUP.md).

### Ingestion and indexing

The ingestion path is:

```mermaid
flowchart LR
    A[Markdown corpus and CSV manifest] --> B[Manifest reconciliation]
    B --> C[Frontmatter validation and text normalization]
    C --> D[Content hashing and deterministic chunking]
    D --> E[Incremental state and processed chunk files]
    E --> F[Ollama embedding pipeline]
    F --> G[Qdrant local vector collection]
```

`ingestion.markdown_parser` extracts required metadata and normalizes document text. `ingestion.manifest_manager` identifies found, missing, and ambiguous filename matches. `ingestion.pipeline` checks manifest metadata, tracks document hashes and versions, preserves prior chunks for unavailable sources, and only confirms removals when reconciliation and processing are complete. `ingestion.chunker` creates overlapping word chunks with deterministic IDs. `embeddings.indexing_pipeline` embeds validated chunks and inserts or updates them in `storage.qdrant_store`; unchanged vectors can be skipped. Qdrant payload metadata supports department, status, and classification filtering.

### Retrieval and document processing

```mermaid
flowchart LR
    Q[Query] --> A[FastAPI POST /retrieval/search]
    A --> R[Injected retrieval service]
    R --> B[BM25 keyword retrieval]
    R --> V[Query embedding and Qdrant vector search]
    R --> H[Hybrid RRF over BM25 and vector]
    B --> P[Application access policy]
    V --> P
    H --> P
    P --> RR[Optional reranking]
    RR --> PI[Document intelligence scoring]
    P --> PI
    PI --> P2[Stable-ID subset check and policy recheck]
    P2 --> O[Validated retrieval response]
```

`retrieval.bm25_retriever` implements keyword ranking. `app.retrieval_api.QueryVectorRetriever` converts a query to an embedding using the injected embedder and passes that vector to the injected Qdrant store. `retrieval.hybrid_retriever` merges BM25 and vector ranks with Reciprocal Rank Fusion. The same module has an opt-in strict component-error mode used by evaluation so a failed channel is not reported as a successful complete hybrid result. `retrieval.reranker` deterministically reorders candidates using lexical and retrieval signals. `retrieval.document_intelligence` adds lifecycle, version, recency, and conflict information.

### Retrieval endpoint and authorization boundary

`POST /retrieval/search` accepts a validated query, a strategy (`bm25`, `vector`, or `hybrid`), a `top_k` value, and an optional reranking flag. The retrieval service and `retrieval_principal_resolver` are injected through `app.state`; see [docs/retrieval_api.md](docs/retrieval_api.md).

`retrieval.access_control.AccessPolicy` applies the caller-supplied role classification ceiling and permitted department set to every candidate. Missing or invalid principal data and invalid document classification fail closed. The policy does not treat document metadata as proof of a user's identity or grants. The API filters before returning content, preserves only candidates with stable document and chunk identifiers through transformations, restricts transformed outputs to the authorized candidate subset, and applies the policy again after transformations.

This is application-level authorization, not production authentication. The default `app.main` sets both the retrieval service and principal resolver to `None`. A host application must install a trusted resolver that authenticates the caller and supplies trustworthy permissions. The repository does not implement credential validation, token verification, federation, or a production identity provider.

### Evaluation

`evaluation.runner` loads and validates the ground-truth dataset, groups normalized duplicate questions, separates answerable and unanswerable questions, and reports missing-source exclusions. For each unique question it runs direct BM25, query-embedded vector search, actual RRF hybrid retrieval, and hybrid retrieval followed by the existing reranker. Vector indexing uses a temporary Qdrant directory and a uniquely named collection, not the persistent production collection. The runner writes timestamped JSON and Markdown reports with corpus/dataset counts, the dataset SHA256, model/dimension details, per-question rankings, metrics, and benchmark limitations.

Document-level Recall@K, Precision@K, and MRR@K use de-duplicated document ranks. Unanswerable questions are summarized separately as retrieval behavior; there is no answer-generation abstention policy or validated abstention threshold. The current benchmark has 23 unique available answerable questions, and each available-source question contains its expected source title verbatim, so its scores do not prove generalization.

## 3. Verification boundaries

Automated tests cover module behavior, temporary-filesystem ingestion flows, local temporary Qdrant storage, and FastAPI behavior with injected test dependencies. The evaluation runner has offline wiring tests using controlled fakes. Those tests do not require Ollama or a live Qdrant server. A live evaluation requires a running Ollama service and the `nomic-embed-text` model; it is a separate operation that writes timestamped reports.

## 4. Planned capabilities and security limits

The following are not implemented as production services: cloud model providers and routing policy, trusted authentication and identity integration, audit logging, rate limiting, prompt-injection detection, sensitive-data redaction, production authorization administration, agent tool execution and approval, answer citations/validation, and answer abstention. The local architecture is a development and internship project, not a production security boundary.

Any future cloud provider must be explicitly approved and allowlisted, and data classification, redaction, credential handling, failure behavior, and audit requirements must be implemented before sending enterprise data externally. These are design constraints, not currently operating controls.

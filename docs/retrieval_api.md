# Advanced retrieval API

`POST /retrieval/search` accepts a `query`, a `strategy` (`bm25`, `vector`, or
`hybrid`), a `top_k` from 1 to 100, and an optional `rerank` boolean. It returns
authorized result content and metadata, available score fields, and document
intelligence warnings.

The retrieval service and principal resolver are injected on `app.state` as
`advanced_retrieval_service` and `retrieval_principal_resolver`. The resolver
must obtain identity and permissions from a trusted authentication layer; the
request body has no principal fields. Authorization filters candidates before
reranking, document intelligence, and response serialization. Missing services
return 503, missing trusted identity returns 401, denied/invalid principal
permissions return structured authorization errors, invalid requests return
422, and retrieval backend failures return generic client-facing errors without
internal exception text.

For vector strategy, inject `QueryVectorRetriever(embedder, vector_store)` as
the service's `vector` component. It calls `embedder.embed_text(query)` and
passes the resulting vector to `vector_store.search(vector, top_k=...)`. Both
objects are supplied by the application; constructing this adapter does not
open or mutate Qdrant storage. Adapter failures raise a controlled
`VectorAdapterError` and are not silently converted into empty results.

After reranking and document-intelligence evaluation, results are restricted to
the previously authorized `(document_id, chunk_id)` set. The original content
and permission-bearing metadata are retained, transformed score fields are
copied through, and access policy is reapplied. Results lacking either stable
identifier are excluded.

This endpoint provides application-level authorization only. It does not
implement authentication, token validation, identity federation, audit logging,
or a production policy administration system. Deployments must supply a trusted
resolver and configure retriever components and role classification limits.
The endpoint's synchronous embedder and vector-store calls execute in the
request handler; a deployment with blocking or high-latency dependencies may
need an execution strategy appropriate to its serving environment.

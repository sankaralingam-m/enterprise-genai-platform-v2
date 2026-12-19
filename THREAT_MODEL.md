# AI Security Threat Model

## 1. Scope and status

This project implements local Ollama inference, document ingestion and indexing, BM25/vector/hybrid retrieval, reranking, document intelligence, and an application-level access policy for retrieved documents. This document distinguishes those implemented controls from production security functions that still require deployment work.

The API is configured for localhost development. **A production trusted authentication resolver is not configured by default.** The retrieval policy can enforce permissions supplied to it; it cannot authenticate a user or independently establish that those permissions are genuine. Do not expose this application as a production service without a trusted authentication and authorization integration.

## 2. Assets to protect

1. Enterprise documents, document metadata, and derived embeddings.
2. User prompts, retrieved passages, and model responses.
3. Model, embedding, and vector-store services.
4. API endpoints and local persistent data.
5. Model configuration, manifests, and ingestion state.
6. Authentication credentials supplied by a future deployment.
7. Operational records and future audit data.

## 3. Threats and mitigations

### Threat 1: Prompt injection

**Threat:** A user prompt or retrieved document contains instructions intended to manipulate model behavior.

**Potential impact:** Unsupported answers, disclosure attempts, or unsafe future tool execution.

**Mitigations and status:** Treat prompts and retrieved documents as untrusted; separate system instructions from retrieved text; validate inputs and outputs; require approval for sensitive tool actions. Request validation exists, but prompt-injection detection, output validation, and tool controls are not implemented.

### Threat 2: Unauthorized API access

**Threat:** An unauthorized caller accesses inference or retrieval endpoints.

**Potential impact:** Model misuse, resource consumption, or exposure of documents.

**Implemented controls:** The documented development command binds to `127.0.0.1`. The retrieval API requires a principal from an injected server-side resolver and does not accept request-body principal fields as identity. `AccessPolicy` fails closed for missing or malformed principals, unknown roles, invalid/missing department grants, and missing or invalid document classification.

**Important boundary:** This is application-level access filtering. The resolver is an integration point, not an authentication implementation. The default application configures no trusted resolver and no retrieval service. Token validation, identity federation, credential management, rate limits, and production policy administration are not implemented.

### Threat 3: Retrieval data leakage

**Threat:** A candidate from another department or above the caller's classification clearance reaches a response, including through a retrieval transformer.

**Implemented controls:** Candidate authorization uses caller permissions and document department/classification claims. Document metadata cannot grant permissions to a user. The API filters candidates before returning content, retains transformed items only when their stable document/chunk identity belongs to the originally authorized set, and reapplies the policy after reranking and document-intelligence processing. Internal retrieval exceptions are mapped to generic client errors.

**Limitations:** These controls rely on the host supplying a trustworthy principal and on the indexed document metadata being correctly governed. They do not authenticate users, validate the provenance of source documents, provide audit trails, or prevent access to the local database by a compromised host account.

### Threat 4: Ingestion or index poisoning

**Threat:** Malformed, conflicting, or unavailable source data leads to incorrect metadata or stale/unsafe indexed content.

**Implemented controls:** Markdown ingestion validates required frontmatter and status values, checks metadata against the manifest, hashes normalized content, generates deterministic chunk IDs, reports filename ambiguity, validates chunk payloads before indexing, and preserves existing chunks for unavailable sources. Confirmed removals require complete reconciliation and successful processing. Qdrant validates vectors and metadata payloads.

**Limitations:** These measures do not establish the authenticity of source files or manifest approvals, detect malicious instructions in documents, or constitute an enterprise document approval workflow. Source/corpus governance remains an operational responsibility.

### Threat 5: Data leakage to external providers

**Threat:** Enterprise data is transmitted to an unapproved external model service.

**Mitigations and status:** Local Ollama is the implemented inference and embedding path. No cloud provider adapter or automatic cloud routing is implemented. Any future cloud path must be allowlisted and require explicit policy checks for classification, redaction, approval, credential protection, and audit. Local inference reduces external transmission but does not eliminate local host risks.

### Threat 6: Hallucinated or unsupported answers

**Threat:** A model response is incorrect or not supported by retrieved sources.

**Mitigations and status:** Retrieval, reranking, document-intelligence signals, and retrieval metrics are implemented. The evaluation report separates unanswerable retrieval behavior and explicitly reports abstention metrics as unavailable. The project has no answer-generation abstention policy, validated confidence threshold, or implemented citation/claim verification. Retrieval scores do not prove answer correctness.

### Threat 7: Denial of service

**Threat:** Excessive or expensive requests exhaust local inference or retrieval resources.

**Mitigations and status:** Request schemas and retrieval `top_k` limits constrain some inputs, and the Ollama client uses request timeouts. Rate limiting, admission control, concurrency limits, and operational monitoring are not implemented.

### Threat 8: Unsafe agent tool execution

**Threat:** A future agent invokes a tool to modify files, delete data, or transmit information without authorization.

**Mitigations and status:** No agent tool execution path is implemented. Any future tools should be least-privileged and allowlisted, validate arguments, require human approval for sensitive state changes, and record execution in audit logs.

## 4. Implemented control summary

| Control | Status and boundary |
|---|---|
| Local Ollama inference and embedding | Implemented; local service must be configured and running for live use. |
| Request validation and client error sanitization | Implemented for the current API schemas and retrieval failures. |
| Ingestion metadata validation and manifest reconciliation | Implemented; does not prove source authenticity. |
| Vector payload validation and metadata filtering | Implemented in Qdrant storage and retrieval components. |
| Application-level department and classification access filtering | Implemented; requires a trustworthy caller-supplied principal. |
| Authorization after reranking/document intelligence | Implemented with authorized-subset preservation and policy rechecks. |
| Production authentication resolver | **Not configured by default; not implemented as an identity provider.** |
| Audit logging, rate limiting, redaction, prompt-injection defenses | Not implemented. |
| Cloud routing and agent approval | Not implemented. |
| Answer-level abstention and citation validation | Not implemented. |

## 5. Deployment guidance

Keep the development application bound to localhost. Before serving real enterprise users or exposing a network endpoint, configure and test a trusted authentication resolver, define and govern role/department/classification grants, secure the host and persistent data, and add operational logging and abuse controls. Application-level access filtering alone is not production identity authentication.

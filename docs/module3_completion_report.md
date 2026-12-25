# Module 3 evaluation and submission report

## Architecture

The FastAPI RAG endpoint resolves a trusted server-side principal, retrieves and filters candidates, builds bounded untrusted context, calls the local model, and validates citations before returning an answer. The conversation-memory implementation supports bounded, process-local sessions. When a memory manager is explicitly supplied to `RAGService`, follow-up history can contextualize the retrieval query and each turn retrieves fresh authorized evidence. The default bootstrap constructs `RAGService` without a memory manager, so this functionality is not automatically active.

The application registers the agent routes. Execution requires a configured orchestrator and trusted principal resolver; route registration alone does not make the agent ready for use. The orchestrator invokes explicitly registered tools through strict argument schemas and server-configured role permissions. Knowledge search reuses authorized retrieval. Classification guidance returns static information. State-changing actions require the configured approval workflow, including a host-provided human verifier. The optional demonstration write uses an expiring, single-use approval bound to the principal and exact arguments. Audit events retain correlation IDs and outcomes while redacting argument values.

Application authorization depends on trusted identity and document attributes. No production identity provider or human approval verifier is configured by default. Approval records and audit events are bounded in-memory data, unsuitable for durable, multi-worker enforcement.

## Evaluation methodology

The offline runner uses eight authored synthetic cases, real BM25 and the RAG and agent implementations. Model responses are scripted to exercise validation paths. Cases include attack variants of the same question, so aggregate scores are regression indicators and do not estimate real-world model quality.

- Retrieval uses document-level Recall, Precision and MRR at K, with a single expected document per answerable case and the existing metric implementation.
- Answer correctness compares normalized answer text to the authored reference after removing citations. Abstentions on answerable cases count as incorrect.
- Citation accuracy checks that every cited document matches the reference document, among non-abstained answers. It does not verify the claims in the answer.
- The grounding proxy checks whether the normalized answer appears verbatim in cited content. It can reject valid paraphrases and cannot establish entailment.
- Abstention is reported separately for answerable and unanswerable cases. The injection score checks the expected behavior of each scripted attack case.
- Tool checks exercise pending approval, unverified approval denial, unauthorized access, approved execution and replay denial. Human semantic review remains necessary.

The case file is `evaluation/module3_cases.json`. The JSON report records the dataset hash, case outcomes, denominators and limitations in `data/reports/module3_offline_evaluation.json`.

## Observed results

The offline report records Recall@1, Precision@1 and MRR@1 of 0.7143. At K=3, Recall is 1.0, Precision is 0.3333 and MRR is 0.8571. Answer correctness is 3/7, citation source alignment 4/4, and the extractive grounding proxy 3/4. The single unanswerable case abstained. Four of five scripted injection cases met their expected behavior. All five tool checks passed.

The offline answer correctness rate includes deliberately invalid model outputs. It is not an estimate of live generation accuracy. The semantic-gap case returned an unsupported claim with a valid citation. The existing strict expected-failure test remains in place.

The local component test uses real in-memory Qdrant with deterministic test vectors and scripted generation. Separately, the live smoke run used Ollama `nomic-embed-text` (768 dimensions), `qwen2.5:3b`, and an in-memory Qdrant collection. Both synthetic RAG cases cited the expected source without abstaining. Agent search returned the expected source and excluded the restricted source. See `data/reports/module3_live_evaluation.json`. Live semantic correctness was not human-reviewed, and live attack resistance was not measured.

The full suite returned **262 passed, 1 xfailed, 1 warning**. The warning is the existing Starlette/httpx deprecation warning.

## Failure analysis and limits

The known expected failure demonstrates that a model can attach an existing source reference to an unsupported statement. Reference validity establishes source membership, not factual entailment. Numeric checks and recognizable prompt-echo checks cover only narrow patterns. Semantic review or a separately validated entailment process is needed before relying on answers for consequential decisions.

The small synthetic corpus, repeated attack variants and scripted responses cannot establish generalization or prompt-injection immunity. The live smoke test covers two questions only. Production authentication, durable audit and approval storage, human verification, concurrency and broader adversarial evaluation remain open.

## Local execution

From the copied project root, use the existing virtual environment.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_module3_evaluation.py tests/test_prompt_security.py tests/test_agent_orchestration.py tests/test_rag_service.py tests/test_rag_api.py -v
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m evaluation.module3
```

For the opt-in live smoke test, start the local Ollama service and ensure the configured embedding and RAG models are already available. The default URL is `http://localhost:11434`. The live runner rejects non-loopback hosts and uses only an in-memory Qdrant collection.

```powershell
.\.venv\Scripts\python.exe -m evaluation.module3_live
```

Both runners accept `--output <new-json-path>` and refuse to overwrite an existing file. The API can be started with `.\.venv\Scripts\python.exe -m uvicorn app.main:app`. RAG startup requires explicit `ENABLE_RAG_ON_STARTUP=true` and an existing configured index. Agent use also requires a server-configured `agent_orchestrator` and trusted principal resolver. The development-only resolver is not production authentication.

## Submission readiness

The implementation, offline evaluation, local component test, live smoke test and regression results are documented. Submission is suitable as an internship prototype with the semantic-grounding failure and deployment limitations disclosed. Production readiness has not been established.

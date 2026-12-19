# Retrieval evaluation report

- Run timestamp (UTC): `2026-12-19T13:43:51.547576+00:00`
- Elapsed seconds: `216.460`
- Dataset SHA256: `a57db52faacb8b5f9218476e5a827d065fb7152364c67bed2f05248d3af845af`

## Dataset audit

- Source rows: 240
- Unique questions across source: 96
- Unique answerable / unanswerable across source: 48 / 48
- Available documents: 23
- Available source rows with source title verbatim: 115/115
- Available unique questions: 46 (answerable 23, unanswerable 23)
- Excluded source rows: 125
- Unavailable source document IDs (25): HR-006, IT-001, IT-002, IT-003, IT-004, IT-005, IT-006, PROC-001, PROC-002, PROC-003, PROC-004, PROC-005, PROC-006, SALES-001, SALES-002, SALES-003, SALES-004, SALES-005, SALES-006, SEC-001, SEC-002, SEC-003, SEC-004, SEC-005, SEC-006

## Answerable retrieval metrics

Scores use unique questions and unique document ranks. Repeated source rows do not receive extra weight.

| Strategy | K | Recall@K | Precision@K | MRR@K |
|---|---:|---:|---:|---:|
| bm25 | 1 | 1.0000 | 1.0000 | 1.0000 |
| bm25 | 3 | 1.0000 | 0.3333 | 1.0000 |
| bm25 | 5 | 1.0000 | 0.2000 | 1.0000 |
| vector | 1 | 1.0000 | 1.0000 | 1.0000 |
| vector | 3 | 1.0000 | 0.3333 | 1.0000 |
| vector | 5 | 1.0000 | 0.2000 | 1.0000 |
| hybrid | 1 | 1.0000 | 1.0000 | 1.0000 |
| hybrid | 3 | 1.0000 | 0.3333 | 1.0000 |
| hybrid | 5 | 1.0000 | 0.2000 | 1.0000 |
| hybrid_reranked | 1 | 1.0000 | 1.0000 | 1.0000 |
| hybrid_reranked | 3 | 1.0000 | 0.3333 | 1.0000 |
| hybrid_reranked | 5 | 1.0000 | 0.2000 | 1.0000 |

## Unanswerable retrieval behavior

- **bm25:** 23/23 queries returned at least one document (1.0000). This is retrieval behavior, not answer success or validated abstention.
- **vector:** 23/23 queries returned at least one document (1.0000). This is retrieval behavior, not answer success or validated abstention.
- **hybrid:** 23/23 queries returned at least one document (1.0000). This is retrieval behavior, not answer success or validated abstention.
- **hybrid_reranked:** 23/23 queries returned at least one document (1.0000). This is retrieval behavior, not answer success or validated abstention.

Abstention metrics: **unavailable**. This project evaluates retrieval and has no established answer-abstention policy or threshold.

## Configuration and limitations

- Embedding model: `nomic-embed-text`
- Embedding dimensions: `768`
- K values: `1, 3, 5`
- Candidate K: `50`
- Vector index: temporary Qdrant directory; the persistent production collection is not used.
- Only 46 unique available-source questions are in this benchmark (23 answerable and 23 unanswerable).
- All 115 available-source ground-truth rows contain their expected source title verbatim in the question; title matching can inflate retrieval scores and does not demonstrate generalization.
- The source has 240 rows; 125 rows across 25 unavailable document IDs are excluded from retrieval scoring.
- Answerable retrieval metrics use one expected source document per question; chunk-level relevance labels are unavailable.
- Unanswerable questions are reported separately; retrieval of a document is not treated as successful answering.
- This retrieval pipeline does not implement answer generation or an established abstention policy, so answer-abstention metrics are unavailable.

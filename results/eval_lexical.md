# Evaluation Report (lexical backend)

- **Dataset scope:** sample-eval (64 indexed 2024 reports, 26 labeled queries)
- **Embedder:** `lexical-tfidf`
- **Re-ranker:** `lexical-bm25-cosine`
- **Retrieval parameters:** `top_k=20`, `top_n=5`, `tau=0.2292`

> Note: These are sample-eval numbers measured on the repository's sample dataset, not the full FAA 2024-2025 notebook study.

## Retrieval Ablation

| Stage | Hit@5 | Precision@5 | MRR@5 | NDCG@5 | Latency (ms) |
|---|---|---|---|---|---|
| FAISS-only | 1.000 | 0.508 | 1.000 | 0.951 | 1.01 |
| FAISS + Re-ranking | 1.000 | 0.531 | 1.000 | 0.938 | 4.19 |

## Off-Topic Guardrail Refusal

- **Refusal rate:** 4/5 (80.0%) on held-out non-aviation queries at `tau=0.2292`

| Off-topic query | Refused | Best dense score | Threshold (tau) | Latency (ms) |
|---|---|---|---|---|
| recommend a good sushi restaurant near downtown | Yes | 0.1329 | 0.2292 | 4.13 |
| what is the exchange rate between euro and dollar | Yes | 0.0000 | 0.2292 | 4.10 |
| how do i train for a half marathon in twelve weeks | Yes | 0.0000 | 0.2292 | 4.28 |
| explain how photosynthesis works in green plants | No | 0.2311 | 0.2292 | 4.26 |
| best beaches to visit in portugal during july | Yes | 0.0000 | 0.2292 | 5.37 |

## Failure-Mode Breakdown (FAISS + Re-ranking)

| Failure mode | Count | Scope | Rate |
|---|---|---|---|
| Neighbouring-system chunk mismatch | 61 | 130 retrieved slots | 46.9% |
| False refusal (in-domain) | 0 | 26 queries | 0.0% |
| Missed refusal (off-topic) | 1 | 5 queries | 20.0% |
| Zero-hit queries (Hit@5 = 0) | 0 | 26 queries | 0.0% |

Top ATA confusion pairs:

| Query ATA | Retrieved ATA | Chunk count |
|---|---|---|
| ATA 57 (Wings) | ATA 53 (Fuselage structure) | 4 |
| ATA 25 (Equipment & furnishings) | ATA 27 (Flight controls) | 3 |
| ATA 32 (Landing gear) | ATA 27 (Flight controls) | 3 |
| ATA 33 (Lights) | ATA 27 (Flight controls) | 3 |
| ATA 53 (Fuselage structure) | ATA 57 (Wings) | 3 |

## Unit Economics

| Metric | Value |
|---|---|
| Target LLM | `gpt-4o-mini` |
| Cost basis | `deterministic_estimate` |
| Mean prompt tokens | 218.0 |
| Mean completion tokens | 40.5 |
| Mean cost per query (USD) | $0.000057 |
| Projected cost per 1,000 queries (USD) | $0.0570 |
| Mean end-to-end latency (ms) | 4.31 |
| Mean grounding (answered queries) | 0.692 |

> Deterministic prompt-length estimate (~4 chars/token) priced at published gpt-4o-mini rates ($0.15/1M input, $0.60/1M output); not live API billing.

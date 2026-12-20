# Airline Maintenance Copilot

Retrieval-augmented assistant for airline maintenance and reliability teams. It routes FAA Service Difficulty Reports (SDR) to the right aircraft system, finds similar past faults, and drafts a grounded fix with citations.

**Live demo:** [maintenance-copilot-ai-ml.streamlit.app](https://maintenance-copilot-ai-ml.streamlit.app/)

This repository packages the IE University *Introduction to AI & ML* final project (Group 8, December 2026) as a modular Python codebase. The original study used FAA SDR 2024–2025. This repo adds a production-style **two-stage retrieval** stack: FAISS candidate recall, then Cross-Encoder re-ranking, plus a runnable evaluation harness.

## Problem

When an aircraft is grounded (AOG), every hour is expensive. Mechanics often troubleshoot from scratch even though the same fault is already written up in a past SDR. The copilot answers three questions:

1. **Which problems are growing?** LDA topic modeling over 2024–2025.
2. **Which team owns this report?** Sentence-BERT / Word2Vec routing against a 13-system ATA taxonomy.
3. **How was this fault fixed before?** Two-stage RAG over past reports, with sources and an off-topic refusal.

The FAA requires US operators to file SDRs for malfunctions, failures, and defects. Each report has free text plus an airline-filed ATA / JASC code, which is the independent label used for evaluation.

## Architecture

```mermaid
flowchart LR
    Q[Mechanic question] --> C[Clean and normalize]
    C --> R[ATA system router]
    R --> E[Sentence-BERT embeddings]
    E --> F["Stage 1: FAISS recall<br/>top_k = 20"]
    F --> X["Stage 2: Cross-Encoder re-rank<br/>ms-marco-MiniLM-L-6-v2"]
    X --> T["top_n = 5 chunks<br/>dense + rerank scores"]
    T --> G{Best dense score ≥ τ?}
    G -->|no| I["I don't know"]
    G -->|yes| L[Grounded LLM<br/>gpt-4o-mini]
    L --> A[Cited answer + source reports]
```

**Stage 1 — FAISS.** Reports are encoded with `all-MiniLM-L6-v2` (the original study encoder) and stored in a FAISS `IndexFlatIP` over L2-normalised vectors. The query retrieves `top_k=20` candidates for recall.

**Stage 2 — Cross-Encoder re-ranking.** Each `(question, candidate)` pair is scored by `cross-encoder/ms-marco-MiniLM-L-6-v2`. The top `top_n=5` chunks keep both the dense FAISS score and the re-rank score. The re-ranker interface is pluggable. A BM25 + TF-IDF cosine fallback runs the same API offline and in CI without downloading transformer weights.

**Generation.** If `OPENAI_API_KEY` is set, `gpt-4o-mini` answers only from the numbered reports and cites them as `[1]`. Otherwise the package returns an extractive cited fix. Weak matches are refused with *I don't know*.

## Verified full-dataset FAA 2024–2025 results

These numbers come from the original notebook study on the full public FAA files. They are **not** re-measured on the sample dataset in this repo.

| Item | Result |
|---|---|
| Reports downloaded | 133,737 |
| Reports in the 13 operational systems | 118,219 |
| Cleaned reports after de-duplication | **97,531** |
| Aircraft systems | **13** |
| LDA topic coherence | **c_v 0.64**, 8 topics |
| Routing (Sentence-BERT + taxonomy + logistic regression) | **macro F1 0.87** on 6,448 held-out 2025 reports |
| Gain vs keyword baseline | **+0.20** (keyword macro F1 0.67) |
| Airbus vs Boeing routing accuracy gap | **0.05** |
| RAG Hit@5 (same ATA system) | **0.86** |
| RAG Precision@5 | **0.72** |
| FAISS search latency | **~1 ms** per question |
| LLM grounding (4 demo answers) | **0.68** |
| Held-out off-topic questions refused | **4/5** |

The original FAISS-only RAG missed two pre-registered targets: Hit@5 0.86 vs 0.90, and 4/5 off-topic refusals vs 5/5. Many misses were neighbouring systems (a brake hydraulic leak filed as landing gear by one airline and hydraulics by another). The Cross-Encoder stage is the follow-up for that ranking problem.

## Two-stage retrieval upgrade

The original copilot returned FAISS top-5 directly. This repo splits retrieval:

1. FAISS recalls 20 candidates.
2. The Cross-Encoder re-scores those 20 pairs and returns 5.
3. `eval.py` reports Hit@5, Precision@5, MRR@5, NDCG@5, and latency for **FAISS-only vs FAISS + re-ranking**.

Relevance follows the original protocol: a retrieved report is a hit when its airline-filed ATA chapter matches the query label.

## Sample-eval results

Measured on `data/sample_sdr.csv` (92 synthetic SDR-style rows, 64 reports in the 2024 index) and `data/eval_queries.json` (26 labeled queries). These are **sample-eval / smoke-test** numbers, not full FAA study metrics.

**Sentence-BERT + Cross-Encoder** (`--backend sbert`):

| Stage | Hit@5 | Precision@5 | MRR@5 | NDCG@5 | Latency |
|---|---|---|---|---|---|
| FAISS-only | 1.000 | 0.569 | 1.000 | 0.947 | 5.07 ms |
| FAISS + Cross-Encoder | 1.000 | 0.585 | 1.000 | 0.937 | 44.35 ms |

**Lexical fallback** (`--backend lexical`, CI / offline):

| Stage | Hit@5 | Precision@5 | MRR@5 | NDCG@5 | Latency |
|---|---|---|---|---|---|
| FAISS-only | 1.000 | 0.508 | 1.000 | 0.951 | 0.67 ms |
| FAISS + BM25/cosine re-rank | 1.000 | 0.531 | 1.000 | 0.938 | 3.16 ms |

On this small, vocabulary-overlapping sample, Hit@5 is already saturated, so the re-ranker mainly moves Precision@5. The full 14k-report 2024 index is the right place to re-measure Hit@5 against the original 0.86 FAISS-only baseline. Re-run that study with the FAA CSVs; do not treat the sample table as a full-dataset result.

## Project structure

```
airline-maintenance-copilot/
├── data/
│   ├── ata_taxonomy.json      # 13-system ATA taxonomy
│   ├── sample_sdr.csv         # ~90 synthetic SDR rows
│   └── eval_queries.json      # labeled sample-eval queries
├── notebooks/
│   └── Airline_Copilot.ipynb  # cleaned study notebook + re-ranking section
├── src/airline_copilot/
│   ├── preprocessing.py       # cleaning, taxonomy, de-duplication
│   ├── routing.py             # keyword / Word2Vec / Sentence-BERT router
│   ├── rag.py                 # FAISS + Cross-Encoder RAG
│   └── eval.py                # Hit@k, Precision@k, MRR, NDCG, ablation CLI
├── tests/
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Unit / integration tests (lexical backend, no model download required)
pytest

# Sample retrieval evaluation
python -m airline_copilot.eval --backend lexical
python -m airline_copilot.eval --backend sbert    # downloads MiniLM + Cross-Encoder
```

Optional grounded generation:

```bash
cp .env.example .env
# set OPENAI_API_KEY in .env — never commit the real key
```

To reproduce the full FAA study, download `SDR-2024.csv` and `SDR-2025.csv` from the [FAA SDR page](https://www.faa.gov/av-info/download_SDR) into `data/` and open `notebooks/Airline_Copilot.ipynb`. The sample files are enough to run routing, two-stage retrieval, evaluation, and `pytest`.

## Data and limits

- Source: public FAA SDR yearly CSVs. No passenger personal data is used.
- Cleaning lowercases text, expands mechanic abbreviations, and strips manual references such as `AMM 32-42-21` so models cannot read the ATA chapter out of the citation.
- ATA labels are filed by operators and are sometimes inconsistent across neighbouring systems.
- The copilot is decision support. It does not sign off aircraft or replace the maintenance manual.

## License

MIT. FAA SDR files remain public US government data.

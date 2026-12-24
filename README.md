# Airline Maintenance Copilot

[![CI](https://github.com/elenaescribano-pixel/airline-maintenance-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/elenaescribano-pixel/airline-maintenance-copilot/actions/workflows/ci.yml)

Production-style retrieval-augmented assistant for airline maintenance and reliability teams. It routes FAA Service Difficulty Reports (SDR) to the owning aircraft-system team, retrieves similar historical faults using a two-stage FAISS + Cross-Encoder pipeline, enforces an off-topic refusal guardrail, and drafts cited corrective actions.

**Live demo:** [maintenance-copilot-ai-ml.streamlit.app](https://maintenance-copilot-ai-ml.streamlit.app/) (public Streamlit Cloud app; click "Yes, get this app back up" if asleep from inactivity)

## Product Demo

[![Watch 61s Product Demo: Airline Maintenance Copilot](docs/demo_preview.png)](https://github.com/elenaescribano-pixel/airline-maintenance-copilot/releases/download/demo-v1/airline_maintenance_copilot_demo.mp4)

[Watch full 61s HD demo (MP4)](https://github.com/elenaescribano-pixel/airline-maintenance-copilot/releases/download/demo-v1/airline_maintenance_copilot_demo.mp4) | [Live Streamlit Demo](https://maintenance-copilot-ai-ml.streamlit.app/)

## Business Problem

When an aircraft is Aircraft on Ground (AOG), every hour of unscheduled downtime compounds into crew rescheduling, passenger compensation, and lost flight revenue. Line mechanics and reliability engineers often troubleshoot recurring faults from scratch even when the same failure mode and corrective action are already documented in historical FAA Service Difficulty Reports.

This copilot targets three operational bottlenecks:

1. **Emerging fleet defects:** LDA topic modeling across 2024-2025 FAA SDR narratives to surface growing fault clusters.
2. **Triage and ownership routing:** Automated classification into a 13-system ATA taxonomy so discrepancies reach the right engineering team immediately.
3. **Cited fault resolution with guardrails:** Two-stage RAG over past SDR reports with explicit source citations and an automatic *"I don't know"* refusal when retrieval confidence falls below threshold.

Each FAA SDR combines free-text mechanic narratives with an airline-filed ATA / JASC chapter code, providing an independent operational label for evaluation.

## My Role & Key Decisions

The original FAA 2024-2025 study was my *Introduction to AI & ML* Final Term Project at IE University, completed with Group 8. I then upgraded that team notebook into this repository: a modular Python package, a two-stage FAISS + Cross-Encoder pipeline, a reproducible evaluation harness, a Streamlit app, 20 automated tests and GitHub Actions CI, plus the public demo.

Key decisions:

1. **Target the measured ranking bottleneck.** The original FAISS-only baseline missed its pre-registered Hit@5 target (0.86 vs 0.90), largely because of neighbouring-system overlap, so a second-stage re-ranker was added after FAISS recall.
2. **Keep CI and cold starts free and fast.** A lexical TF-IDF + FAISS backend with a BM25/TF-IDF cosine re-ranker runs offline without model downloads or API keys, while Sentence-BERT and the Cross-Encoder remain available as the `sbert` backend.
3. **Refuse instead of guessing.** An off-topic guardrail calibrated at `tau = 0.2292` returns an explicit *"I don't know"* when retrieval confidence is too low, and the refusal rate is evaluated on held-out non-aviation queries.
4. **Separate study results from repository smoke tests.** Full-dataset FAA 2024-2025 metrics and the 64-report sample evaluation are reported in distinct sections so neither is mistaken for the other.
5. **Track cost per query from the start.** Token usage and `gpt-4o-mini` cost are logged per query, using live API usage when a key is set and a deterministic estimate otherwise.

## Architecture

```mermaid
flowchart LR
    Q[Mechanic question] --> C[Clean and normalize]
    C --> R[ATA system router]
    R --> E[Dense / lexical embeddings]
    E --> F["Stage 1: FAISS recall<br/>top_k = 20"]
    F --> X["Stage 2: Cross-Encoder re-rank<br/>ms-marco-MiniLM-L-6-v2"]
    X --> T["top_n = 5 chunks<br/>dense + rerank scores"]
    T --> G{Best dense score >= tau?}
    G -->|no| I["I don't know (refusal)"]
    G -->|yes| L[Grounded LLM<br/>gpt-4o-mini or extractive]
    L --> A[Cited answer + source reports]
```

- **Stage 1 (FAISS recall):** Reports are encoded with `all-MiniLM-L6-v2` (or TF-IDF in offline/CI lexical mode) and indexed in FAISS `IndexFlatIP` over L2-normalized vectors. The query recalls `top_k=20` candidates.
- **Stage 2 (Cross-Encoder re-ranking):** Each `(question, candidate)` pair is re-scored by `cross-encoder/ms-marco-MiniLM-L-6-v2` (or a pluggable BM25 + TF-IDF cosine fallback for instant cold start and CI). Top `top_n=5` chunks retain both dense and re-rank scores.
- **Guardrail and generation:** If the best dense score is below the calibrated threshold `tau`, the system refuses with *"I don't know: no similar past report was found."* When `OPENAI_API_KEY` is set, `gpt-4o-mini` answers strictly from the numbered reports with `[1]` citations and logs real API `usage` tokens. Without a key, it returns an extractive cited fix with deterministic token and cost estimates.

## Verified Full-Dataset FAA 2024-2025 Study Results

These numbers come from the original IE University *Introduction to AI & ML* study (Group 8, December 2026) run on the full public FAA SDR files in `notebooks/Airline_Copilot.ipynb`. They are **not** re-measured on the small sample dataset in this repository.

| Metric | Full FAA 2024-2025 Result |
|---|---|
| Reports downloaded | 133,737 |
| Reports in the 13 operational systems | 118,219 |
| Cleaned reports after de-duplication | **97,531** |
| Operational ATA aircraft systems | **13** |
| LDA topic coherence | **c_v 0.64**, 8 topics |
| Routing (Sentence-BERT + taxonomy + logistic regression) | **macro F1 0.87** on 6,448 held-out 2025 reports |
| Routing gain vs keyword baseline | **+0.20** (keyword macro F1 0.67) |
| Airbus vs Boeing routing accuracy gap | **0.05** |
| FAISS-only RAG Hit@5 (same ATA system) | **0.86** (target 0.90) |
| FAISS-only RAG Precision@5 | **0.72** |
| FAISS search latency | **~1 ms** per question |
| LLM grounding (4 demo answers) | **0.68** |
| Held-out off-topic questions refused | **4/5** (target 5/5) |

The original FAISS-only baseline missed two pre-registered targets (Hit@5 0.86 vs 0.90 and 4/5 off-topic refusals vs 5/5), largely due to neighbouring-system overlap (for example, a brake hydraulic leak filed under Landing Gear by one airline and Hydraulics by another). The two-stage Cross-Encoder pipeline and evaluation harness in this repository were built specifically to measure and address that ranking bottleneck.

## Reproducible Repository Evaluation (Sample-Eval)

Measured via `python -m airline_copilot.eval --backend lexical --output results/eval_lexical.json --markdown-output results/eval_lexical.md` on `data/sample_sdr.csv` (64 indexed 2024 reports) and `data/eval_queries.json` (26 labeled queries). Full machine-readable outputs live in [`results/eval_lexical.md`](results/eval_lexical.md) and [`results/eval_lexical.json`](results/eval_lexical.json).

These are **sample-eval / CI smoke-test** metrics, separate from the 97k-report FAA study above.

### 1. Retrieval Ablation (`lexical` backend, CI / offline)

| Stage | Hit@5 | Precision@5 | MRR@5 | NDCG@5 | Latency (ms) |
|---|---|---|---|---|---|
| FAISS-only | 1.000 | 0.508 | 1.000 | 0.951 | 1.01 |
| FAISS + BM25/cosine re-rank | 1.000 | 0.531 | 1.000 | 0.938 | 4.19 |

*(Previously measured with `--backend sbert` on the same 26-query sample: FAISS-only Precision@5 = 0.569 at 5.07 ms; FAISS + Cross-Encoder Precision@5 = 0.585 at 44.35 ms, both Hit@5 = 1.000.)*

### 2. Off-Topic Refusal Guardrail and Failure Modes (`lexical` backend)

Evaluated on 5 held-out non-aviation queries (distinct from the calibration probes used to set `tau = 0.2292`):

| Check / Failure Mode | Measured Result | Concrete Finding |
|---|---|---|
| Off-topic refusal rate | **4/5 (80.0%)** | 4 non-aviation queries cleanly refused below `tau = 0.2292` |
| Missed refusal (off-topic) | **1/5 (20.0%)** | *"explain how photosynthesis works in green plants"* scored `0.2311` due to lexical overlap on *"green"* (Airbus green hydraulic system) |
| False refusal (in-domain) | **0/26 (0.0%)** | Zero valid maintenance queries wrongly refused |
| Zero-hit queries (Hit@5 = 0) | **0/26 (0.0%)** | Every in-domain query retrieved at least one same-ATA report |
| Neighbouring-system mismatch | **61/130 slots (46.9%)** | Top confusions: ATA 57 Wings vs ATA 53 Fuselage (4 chunks), ATA 32 Landing Gear vs ATA 27 Flight Controls (3 chunks) |

### 3. Unit Economics (`gpt-4o-mini` cost profile)

| Metric | Value |
|---|---|
| Target LLM | `gpt-4o-mini` ($0.15 / 1M input, $0.60 / 1M output) |
| Cost basis | `deterministic_estimate` (~4 chars/token on actual prompt + response; switches to `live_openai_usage` when `OPENAI_API_KEY` is set) |
| Mean prompt tokens | 218.0 |
| Mean completion tokens | 40.5 |
| Estimated cost per query | **$0.000057** |
| Projected cost per 1,000 queries | **$0.0570** |
| Mean end-to-end latency (offline extractive) | **4.31 ms** |
| Mean grounding (answered queries) | **0.692** |

## Interactive Streamlit App

Run the production-style UI locally with:

```bash
streamlit run app.py
```

The app includes preset maintenance queries (plus an off-topic guardrail test), a backend selector (`lexical` default for instant cold start or `sbert` when weights are installed), routed ATA system and owning team display, top-5 retrieved SDRs with dense and re-rank scores, cited answer or explicit refusal banner, measured latency, and per-query token/cost readout.

## Directory Structure

```
airline-maintenance-copilot/
├── app.py                     # Streamlit production-style UI
├── data/
│   ├── ata_taxonomy.json      # 13-system ATA taxonomy
│   ├── sample_sdr.csv         # 92 synthetic SDR rows (64 in 2024 index)
│   └── eval_queries.json      # 26 labeled sample-eval queries
├── docs/
│   ├── DEMO_SCRIPT.md         # 75-second Loom demo script
│   └── LINKEDIN_FEATURED.md   # Copy for LinkedIn Featured section
├── notebooks/
│   └── Airline_Copilot.ipynb  # Full FAA 2024-2025 study notebook
├── results/
│   ├── eval_lexical.json      # Reproducible JSON evaluation output
│   └── eval_lexical.md        # Reproducible Markdown evaluation report
├── src/airline_copilot/
│   ├── preprocessing.py       # Cleaning, taxonomy, de-duplication
│   ├── routing.py             # Keyword / Word2Vec / Sentence-BERT router
│   ├── rag.py                 # FAISS + Cross-Encoder RAG + token/cost tracking
│   └── eval.py                # Retrieval, refusal, failure-mode, and cost CLI
├── tests/                     # 20 unit and integration tests (incl. app smoke test)
├── .github/workflows/ci.yml   # GitHub Actions CI (pytest + lexical eval)
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Run unit and integration tests (lexical backend, no model download required)
pytest

# Run evaluation CLI and export Markdown + JSON reports
python -m airline_copilot.eval --backend lexical --output results/eval_lexical.json --markdown-output results/eval_lexical.md

# Optional: run with Sentence-BERT + Cross-Encoder (downloads MiniLM weights)
python -m airline_copilot.eval --backend sbert

# Launch Streamlit UI
streamlit run app.py
```

Optional live LLM generation:

```bash
cp .env.example .env
# Set OPENAI_API_KEY in .env (never commit the real key)
```

To reproduce the full FAA study, download `SDR-2024.csv` and `SDR-2025.csv` from the [FAA SDR page](https://www.faa.gov/av-info/download_SDR) into `data/` and open `notebooks/Airline_Copilot.ipynb`.

## Learnings & Tradeoffs

- **Re-ranking helps precision, not recall.** On the sample evaluation, adding re-ranking raised Precision@5 from 0.508 to 0.531 while Hit@5 stayed at 1.000, and NDCG@5 moved from 0.951 to 0.938: better top-slot precision came with a small ranking-order tradeoff.
- **Lexical modes of failure are real.** The one missed off-topic refusal, *"explain how photosynthesis works in green plants"*, scored 0.2311 against `tau = 0.2292` because of lexical overlap on *"green"* (Airbus green hydraulic system), which is a concrete argument for semantic re-ranking in safety-adjacent workflows.
- **Neighbouring systems are the main source of noise.** 61/130 retrieved slots (46.9%) came from neighbouring ATA systems, for example ATA 57 Wings vs ATA 53 Fuselage.
- **Offline fallbacks trade quality for reproducibility.** The lexical backend makes tests and CI instant and key-free, while the Sentence-BERT + Cross-Encoder backend is slower (previously measured 44.35 ms vs 5.07 ms FAISS-only on the same sample) but uses richer semantic representations.
- **Human-in-the-loop boundary.** The copilot is decision support only: it does not sign off aircraft or replace approved Aircraft Maintenance Manuals.

## Data and Operational Limits

- **Source:** Public FAA SDR yearly CSVs. No passenger personal data is used.
- **Leakage prevention:** Cleaning lowercases text, expands mechanic abbreviations, and strips manual references such as `AMM 32-42-21` so models cannot read the ATA chapter directly from a citation.
- **Label noise:** ATA chapters are filed by operators and can vary across neighbouring systems.
- **Human-in-the-loop boundary:** This copilot is decision support only. It does not sign off aircraft or replace approved Aircraft Maintenance Manuals (AMM).

## License

MIT. FAA SDR files remain public US government data.

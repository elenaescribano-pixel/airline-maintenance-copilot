# LinkedIn Featured Copy

## Option A: Featured Link Card (Concise, High-Signal)

**Title:**
Airline Maintenance Copilot: Two-Stage RAG & Evaluation Harness over FAA Safety Reports

**Description:**
Built an end-to-end AI copilot for airline maintenance and reliability teams to reduce AOG troubleshooting time over FAA Service Difficulty Reports (SDR).

What is live in the repo:
- Two-stage retrieval: FAISS candidate recall (top_k=20) + Cross-Encoder re-ranking (ms-marco-MiniLM-L-6-v2) with an offline BM25/TF-IDF fallback for CI.
- Verified full-study results (97,531 cleaned FAA 2024-2025 reports across 13 ATA systems): 0.87 routing macro F1 (+0.20 vs keyword baseline), 0.86 FAISS Hit@5, 0.72 Precision@5.
- Production evaluation harness & CI: automated ablation, held-out off-topic refusal guardrail (4/5 refused, surfacing a real lexical polysemy edge case), neighbouring-system failure-mode breakdown, and gpt-4o-mini unit economics ($0.057 per 1,000 queries, deterministic prompt-length estimate).
- Interactive Streamlit app + 20 passing pytest checks.

GitHub: https://github.com/elenaescribano-pixel/airline-maintenance-copilot
Live Demo: https://maintenance-copilot-ai-ml.streamlit.app/

---

## Option B: Short Companion Post (If Sharing the 75-Second Video)

Most AI projects stop at a notebook. In industrial operations like aviation maintenance, that is where the real engineering starts.

I upgraded our FAA Service Difficulty Reports project into a modular, evaluated Airline Maintenance Copilot built for reliability teams troubleshooting Aircraft on Ground (AOG) faults.

Key engineering takeaways from taking it beyond a prototype:
1. Two-stage retrieval matters: FAISS gives ~1 ms recall, while Stage 2 re-ranking improves Precision@5 when neighbouring ATA systems overlap (such as Wings vs Fuselage or Landing Gear vs Flight Controls).
2. Measure failure modes, not just happy paths: running a held-out off-topic refusal check caught a concrete lexical polysemy failure ("green plants" colliding with Airbus "green hydraulic system"), reinforcing why semantic re-ranking and strict confidence thresholds belong in safety-adjacent workflows.
3. Track unit economics early: at ~218 prompt tokens and ~40.5 completion tokens per query (deterministic estimate), gpt-4o-mini costs ~$0.057 per 1,000 troubleshooting queries, making human-in-the-loop deployment economically viable.

On the full 97,531-report FAA 2024-2025 study, the Sentence-BERT router reached 0.87 macro F1 (+0.20 over keyword rules) and FAISS-only RAG reached 0.86 Hit@5. The repo now ships with a live Streamlit UI, reproducible JSON/Markdown eval reports, and GitHub Actions CI.

Code & evals: https://github.com/elenaescribano-pixel/airline-maintenance-copilot
Live app: https://maintenance-copilot-ai-ml.streamlit.app/

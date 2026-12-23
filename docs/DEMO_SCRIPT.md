# 75-Second Demo Video Script (Loom / Screen Recording)

Target audience: Hiring managers and engineers for Deployment Strategist, Forward Deployed Engineer, AI Transformation, and Product roles (Palantir, Mistral, Resonance, HappyRobot).

Preparation before recording:
1. Open the live Streamlit app (`https://maintenance-copilot-ai-ml.streamlit.app/` or local `streamlit run app.py`) at 1280x720 or 1440x900.
2. Have a terminal tab ready with `results/eval_lexical.md` or the CLI output open.
3. Keep the browser bar clean (no distracting bookmarks or notifications).

---

## Second-by-Second Script

### 0:00 to 0:12 (Business Problem & Hook)
- **Screen:** Show the Airline Maintenance Copilot Streamlit landing page.
- **Voiceover:** "When an aircraft is grounded on AOG, every hour of troubleshooting costs an airline thousands of dollars. Mechanics often diagnose recurring defects from scratch even though the fix already exists in historical FAA Service Difficulty Reports. I built this Airline Maintenance Copilot to route faults to the right team and surface cited fixes in milliseconds."

### 0:12 to 0:30 (Live Query: Routing + Two-Stage Retrieval)
- **Click:** Click the **"Hydraulic leak (ATA 29)"** preset button, then click **"Run Copilot"**.
- **Screen:** Point the mouse pointer at the four KPI cards (Routed ATA System, End-to-End Latency, Grounding Score, Tokens / Est. Cost), then scroll briefly to the Top 5 Retrieved FAA SDR Reports table showing both Dense Score and Re-rank Score.
- **Voiceover:** "Here a mechanic enters a hydraulic pump low-pressure fault. The pipeline routes it to ATA 29 Hydraulics, recalls 20 candidates from FAISS, re-ranks them in Stage 2, and returns a cited answer in single-digit milliseconds with full source traceability and per-query token cost."

### 0:30 to 0:46 (Guardrail Demo: Off-Topic Refusal)
- **Click:** Click the **"Off-topic guardrail test"** preset button (*"what is the best sushi restaurant near downtown madrid"*), then click **"Run Copilot"**.
- **Screen:** Highlight the yellow refusal banner (*"I don't know: no similar past report was found."*), showing the dense score below threshold `tau`.
- **Voiceover:** "In safety-critical operations, knowing when to abstain matters as much as recall. When we ask an off-topic question, the dense similarity score falls below our calibrated threshold tau, and the copilot refuses cleanly instead of hallucinating."

### 0:46 to 1:05 (Evaluation Harness, Failure Modes, and Unit Economics)
- **Click:** Switch to the terminal / GitHub `results/eval_lexical.md` view.
- **Screen:** Scroll cleanly through the Retrieval Ablation table, Failure-Mode Breakdown, and Unit Economics table.
- **Voiceover:** "Rather than stopping at a demo, I built a reproducible evaluation harness and CI pipeline. On the full 97,531-report FAA 2024-2025 study, our Sentence-BERT router reached 0.87 macro F1 (+0.20 over keywords) and FAISS retrieval hit 0.86 Hit@5. In this repo's CI evaluation, we track Precision@5 gains from re-ranking, neighbouring-system confusions like Wings vs Fuselage, an 80% held-out refusal rate (including a real lexical polysemy edge case on the word 'green'), and deterministic unit economics at under 6 cents per 1,000 queries on gpt-4o-mini."

### 1:05 to 1:15 (Close & Call to Action)
- **Screen:** Return to the GitHub repo root showing the Architecture Mermaid diagram and passing CI badge.
- **Voiceover:** "The full modular codebase, 20 automated tests, evaluation reports, and live Streamlit app are linked below. Thanks for watching."

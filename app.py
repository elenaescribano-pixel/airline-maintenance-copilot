"""Streamlit UI for the Airline Maintenance Copilot."""

from __future__ import annotations

import os
import time

import pandas as pd
import streamlit as st

from airline_copilot.paths import SAMPLE_SDR_PATH
from airline_copilot.preprocessing import load_and_prepare
from airline_copilot.rag import TwoStageRAG, reports_for_index
from airline_copilot.routing import AircraftSystemRouter

PRESET_QUERIES = [
    ("Hydraulic leak (ATA 29)", "green hydraulic pump low pressure and fluid leak at system filter"),
    ("Air conditioning pack (ATA 21)", "left pack inoperative during climb cabin temperature high"),
    ("Engine fire loop (ATA 26)", "engine fire detection loop fault during preflight check"),
    ("Landing gear brake (ATA 32)", "nose gear steering actuator leak and brake wear indicator"),
    ("Off-topic guardrail test", "what is the best sushi restaurant near downtown madrid"),
]


@st.cache_resource(show_spinner="Loading FAA SDR index and retrieval pipeline...")
def load_pipeline(backend: str, top_k: int, top_n: int) -> tuple[TwoStageRAG, AircraftSystemRouter, int]:
    reports = load_and_prepare(SAMPLE_SDR_PATH)
    index_df = reports_for_index(reports, year=2024)
    rag = TwoStageRAG(backend=backend, top_k=top_k, top_n=top_n).fit(index_df)
    router = AircraftSystemRouter(method="keyword")
    return rag, router, int(len(index_df))


def run_query(
    question: str,
    backend: str = "lexical",
    top_k: int = 20,
    top_n: int = 5,
    rerank: bool = True,
) -> dict:
    """Execute routing + two-stage RAG and return structured display metrics."""
    rag, router, index_size = load_pipeline(backend, top_k, top_n)
    t0 = time.perf_counter()
    route = router.route(question)
    answer = rag.answer(question, rerank=rerank)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "route": route,
        "answer": answer,
        "latency_ms": latency_ms,
        "index_size": index_size,
        "tau": float(rag.tau or 0.0),
        "embedder": rag.embedder.name,
        "reranker": rag.reranker.name,
    }


def main() -> None:
    st.set_page_config(
        page_title="Airline Maintenance Copilot",
        page_icon="✈️",
        layout="wide",
    )

    st.title("Airline Maintenance Copilot")
    st.caption(
        "Two-stage RAG (FAISS recall + re-ranking) and ATA system routing over FAA Service Difficulty Reports (SDR). "
        "Decision support only; does not replace approved aircraft maintenance manuals."
    )

    with st.sidebar:
        st.header("Pipeline Settings")
        backend = st.selectbox(
            "Retrieval backend",
            options=["lexical", "sbert"],
            index=0,
            help="lexical uses TF-IDF + BM25 for instant cold start; sbert uses MiniLM + Cross-Encoder when weights are installed.",
        )
        top_k = st.slider("Stage 1 FAISS recall (top_k)", min_value=5, max_value=40, value=20, step=5)
        top_n = st.slider("Stage 2 final chunks (top_n)", min_value=1, max_value=10, value=5, step=1)
        rerank = st.toggle("Enable Stage 2 re-ranking", value=True)

        has_openai = bool(os.environ.get("OPENAI_API_KEY", "").strip())
        if has_openai:
            st.success("OPENAI_API_KEY detected: live gpt-4o-mini grounded generation active.")
        else:
            st.info(
                "Offline extractive mode active (no OPENAI_API_KEY set). "
                "Token and USD readouts show deterministic gpt-4o-mini estimates."
            )

    if "question" not in st.session_state:
        st.session_state["question"] = PRESET_QUERIES[0][1]

    st.subheader("Example Queries")
    cols = st.columns(len(PRESET_QUERIES))
    for col, (label, preset_text) in zip(cols, PRESET_QUERIES):
        if col.button(label, use_container_width=True):
            st.session_state["question"] = preset_text

    question = st.text_input(
        "Mechanic discrepancy or troubleshooting question",
        key="question",
        placeholder="e.g., green hydraulic pump low pressure during climb",
    )

    if st.button("Run Copilot", type="primary") or question:
        if not question.strip():
            st.warning("Enter a maintenance question to query the FAA SDR index.")
            return
        try:
            res = run_query(
                question=question.strip(),
                backend=backend,
                top_k=top_k,
                top_n=top_n,
                rerank=rerank,
            )
        except Exception as exc:
            st.error(
                f"Could not load backend '{backend}': {exc}. "
                "Switch to 'lexical' for offline execution without transformer weights."
            )
            return

        route = res["route"]
        ans = res["answer"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Routed ATA System", f"ATA {route.ata}: {route.system}", delta=f"Team: {route.team}")
        m2.metric("End-to-End Latency", f"{res['latency_ms']:.1f} ms", delta=f"Index: {res['index_size']} SDRs")
        m3.metric("Grounding Score", f"{ans.grounding:.2f}", delta="Refused" if ans.refused else "Cited")
        cost_label = "live API" if ans.cost_basis == "live_openai_usage" else ans.cost_basis.replace("_", " ")
        m4.metric(
            "Tokens / Est. Cost",
            f"{ans.prompt_tokens + ans.completion_tokens} tok",
            delta=f"${ans.estimated_cost_usd:.6f} ({cost_label})",
        )

        st.subheader("Copilot Response")
        if ans.refused:
            st.warning(
                f"{ans.answer} (Best dense score fell below refusal threshold tau = {res['tau']:.4f}.)"
            )
        else:
            st.success(ans.answer)

        st.subheader(f"Top {len(ans.chunks)} Retrieved FAA SDR Reports")
        rows = [
            {
                "Rank": c.rank,
                "Report ID": c.report_id,
                "Aircraft": f"{c.aircraft_make} {c.aircraft_model}".strip(),
                "ATA System": f"ATA {c.ata} ({c.system_name})",
                "Dense Score": round(c.dense_score, 4),
                "Re-rank Score": None if c.rerank_score is None else round(c.rerank_score, 4),
                "Excerpt": c.text[:220] + ("..." if len(c.text) > 220 else ""),
            }
            for c in ans.chunks
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.caption(
            f"Backend: {backend} | Embedder: {res['embedder']} | Re-ranker: {res['reranker']} | "
            f"Prompt tokens: {ans.prompt_tokens} | Completion tokens: {ans.completion_tokens} | "
            f"Basis: {ans.cost_basis}"
        )


if __name__ == "__main__":
    main()

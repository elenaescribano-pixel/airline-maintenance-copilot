"""Retrieval and RAG evaluation: Hit@k, Precision@k, MRR@k, NDCG@k, latency, ablation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from airline_copilot.paths import EVAL_QUERIES_PATH, RESULTS_DIR, SAMPLE_SDR_PATH
from airline_copilot.preprocessing import load_and_prepare
from airline_copilot.rag import TwoStageRAG, reports_for_index

# Verified metrics from the full FAA SDR 2024–2025 study in the original notebook.
# These are NOT sample-eval numbers and must not be overwritten by this CLI.
FULL_STUDY_METRICS = {
    "dataset": "FAA SDR 2024–2025 (full study)",
    "reports_downloaded": 133737,
    "reports_in_13_systems": 118219,
    "cleaned_reports": 97531,
    "systems": 13,
    "lda_cv": 0.64,
    "lda_topics": 8,
    "routing_macro_f1": 0.87,
    "keyword_baseline_macro_f1": 0.67,
    "routing_gain_vs_keyword": 0.20,
    "airbus_boeing_accuracy_gap": 0.05,
    "rag_hit_at_5": 0.86,
    "rag_precision_at_5": 0.72,
    "rag_strict_hit_at_5": 0.737,
    "faiss_search_ms": 1.0,
    "grounding": 0.68,
    "off_topic_refused": "4/5",
}


def _as_bool_array(relevances: Sequence[bool] | np.ndarray) -> np.ndarray:
    return np.asarray(relevances, dtype=bool)


def hit_at_k(relevances: Sequence[bool], k: int = 5) -> float:
    rel = _as_bool_array(relevances)[:k]
    return float(rel.any()) if rel.size else 0.0


def precision_at_k(relevances: Sequence[bool], k: int = 5) -> float:
    rel = _as_bool_array(relevances)[:k]
    if rel.size == 0:
        return 0.0
    return float(rel.mean()) if rel.size == k else float(rel.sum() / k)


def mrr_at_k(relevances: Sequence[bool], k: int = 5) -> float:
    rel = _as_bool_array(relevances)[:k]
    hits = np.flatnonzero(rel)
    if hits.size == 0:
        return 0.0
    return float(1.0 / (hits[0] + 1))


def ndcg_at_k(relevances: Sequence[bool], k: int = 5) -> float:
    rel = _as_bool_array(relevances)[:k].astype(float)
    if rel.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, rel.size + 2))
    dcg = float(np.sum(rel * discounts))
    ideal = np.sort(rel)[::-1]
    idcg = float(np.sum(ideal * discounts))
    return 0.0 if idcg == 0.0 else dcg / idcg


def mean_metrics(per_query: list[dict], k: int = 5) -> dict:
    if not per_query:
        return {f"hit@{k}": 0.0, f"precision@{k}": 0.0, f"mrr@{k}": 0.0, f"ndcg@{k}": 0.0, "latency_ms": 0.0}
    return {
        f"hit@{k}": float(np.mean([row[f"hit@{k}"] for row in per_query])),
        f"precision@{k}": float(np.mean([row[f"precision@{k}"] for row in per_query])),
        f"mrr@{k}": float(np.mean([row[f"mrr@{k}"] for row in per_query])),
        f"ndcg@{k}": float(np.mean([row[f"ndcg@{k}"] for row in per_query])),
        "latency_ms": float(np.mean([row["latency_ms"] for row in per_query])),
        "n_queries": len(per_query),
    }


def load_eval_queries(path: str | Path | None = None) -> list[dict]:
    query_path = Path(path) if path else EVAL_QUERIES_PATH
    payload = json.loads(query_path.read_text())
    if isinstance(payload, dict):
        return list(payload["queries"])
    return list(payload)


def relevance_flags(chunks, query: dict) -> list[bool]:
    """A retrieved report is relevant when it shares the query ATA system.

    This matches the original FAA study protocol: the airline-filed ATA chapter
    is the independent label. Optional ``relevant_ids`` tighten the label when
    a query is annotated with specific report numbers.
    """
    relevant_ids = set(query.get("relevant_ids") or [])
    flags = []
    for chunk in chunks:
        same_system = str(chunk.ata) == str(query["ata"])
        if relevant_ids:
            flags.append(same_system and chunk.report_id in relevant_ids)
        else:
            flags.append(same_system)
    return flags


def evaluate_pipeline(
    rag: TwoStageRAG,
    queries: list[dict],
    k: int = 5,
    rerank: bool = True,
) -> dict:
    per_query = []
    for query in queries:
        t0 = time.perf_counter()
        if rerank:
            chunks = rag.retrieve(query["query"], top_n=k, rerank=True)
        else:
            chunks = rag.retrieve_faiss_only(query["query"], top_n=k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        flags = relevance_flags(chunks, query)
        per_query.append(
            {
                "id": query.get("id"),
                "query": query["query"],
                "ata": query["ata"],
                f"hit@{k}": hit_at_k(flags, k),
                f"precision@{k}": precision_at_k(flags, k),
                f"mrr@{k}": mrr_at_k(flags, k),
                f"ndcg@{k}": ndcg_at_k(flags, k),
                "latency_ms": latency_ms,
                "retrieved_ids": [c.report_id for c in chunks],
                "dense_scores": [c.dense_score for c in chunks],
                "rerank_scores": [c.rerank_score for c in chunks],
            }
        )
    summary = mean_metrics(per_query, k=k)
    summary["stage"] = "faiss+rerank" if rerank else "faiss-only"
    summary["per_query"] = per_query
    return summary


def run_ablation(
    data_path: str | Path | None = None,
    queries_path: str | Path | None = None,
    backend: str = "lexical",
    top_k: int = 20,
    top_n: int = 5,
) -> dict:
    """Compare FAISS-only retrieval with FAISS + re-ranking on a labeled query set."""
    data_path = Path(data_path) if data_path else SAMPLE_SDR_PATH
    queries = load_eval_queries(queries_path)
    reports = load_and_prepare(data_path)
    index_df = reports_for_index(reports, year=2024)
    rag = TwoStageRAG(backend=backend, top_k=top_k, top_n=top_n)
    rag.fit(index_df)

    faiss_only = evaluate_pipeline(rag, queries, k=top_n, rerank=False)
    reranked = evaluate_pipeline(rag, queries, k=top_n, rerank=True)

    table = pd.DataFrame(
        [
            {
                "stage": "FAISS-only",
                f"Hit@{top_n}": round(faiss_only[f"hit@{top_n}"], 3),
                f"Precision@{top_n}": round(faiss_only[f"precision@{top_n}"], 3),
                f"MRR@{top_n}": round(faiss_only[f"mrr@{top_n}"], 3),
                f"NDCG@{top_n}": round(faiss_only[f"ndcg@{top_n}"], 3),
                "latency_ms": round(faiss_only["latency_ms"], 2),
            },
            {
                "stage": "FAISS + Re-ranking",
                f"Hit@{top_n}": round(reranked[f"hit@{top_n}"], 3),
                f"Precision@{top_n}": round(reranked[f"precision@{top_n}"], 3),
                f"MRR@{top_n}": round(reranked[f"mrr@{top_n}"], 3),
                f"NDCG@{top_n}": round(reranked[f"ndcg@{top_n}"], 3),
                "latency_ms": round(reranked["latency_ms"], 2),
            },
        ]
    )
    return {
        "label": "sample-eval",
        "note": (
            "Metrics below are measured on the included sample SDR dataset and labeled query set. "
            "They are smoke-test / portfolio evaluation numbers, not the full FAA 2024–2025 study."
        ),
        "backend": backend,
        "embedder": rag.embedder.name,
        "reranker": rag.reranker.name,
        "index_size": int(len(index_df)),
        "n_queries": len(queries),
        "top_k": top_k,
        "top_n": top_n,
        "faiss_only": {k: v for k, v in faiss_only.items() if k != "per_query"},
        "faiss_rerank": {k: v for k, v in reranked.items() if k != "per_query"},
        "ablation_table": table.to_dict(orient="records"),
        "full_study_metrics": FULL_STUDY_METRICS,
        "faiss_only_detail": faiss_only,
        "faiss_rerank_detail": reranked,
    }


def format_report(result: dict) -> str:
    lines = [
        "Airline Maintenance Copilot — retrieval evaluation",
        f"Label: {result['label']}  |  backend={result['backend']}  "
        f"embedder={result['embedder']}  reranker={result['reranker']}",
        result["note"],
        f"Index size: {result['index_size']}  queries: {result['n_queries']}  "
        f"top_k={result['top_k']}  top_n={result['top_n']}",
        "",
        "Sample-eval ablation (FAISS-only vs FAISS + Re-ranking)",
        pd.DataFrame(result["ablation_table"]).to_string(index=False),
        "",
        "Full FAA 2024–2025 study metrics (from the original notebook; not re-measured here)",
        (
            f"  cleaned reports={FULL_STUDY_METRICS['cleaned_reports']:,}  "
            f"systems={FULL_STUDY_METRICS['systems']}  "
            f"LDA c_v={FULL_STUDY_METRICS['lda_cv']} / {FULL_STUDY_METRICS['lda_topics']} topics"
        ),
        (
            f"  routing macro F1={FULL_STUDY_METRICS['routing_macro_f1']}  "
            f"(+{FULL_STUDY_METRICS['routing_gain_vs_keyword']:.2f} vs keyword)  "
            f"Airbus/Boeing gap={FULL_STUDY_METRICS['airbus_boeing_accuracy_gap']}"
        ),
        (
            f"  RAG Hit@5={FULL_STUDY_METRICS['rag_hit_at_5']}  "
            f"Precision@5={FULL_STUDY_METRICS['rag_precision_at_5']}  "
            f"FAISS ~{FULL_STUDY_METRICS['faiss_search_ms']} ms  "
            f"grounding={FULL_STUDY_METRICS['grounding']}  "
            f"off-topic refused={FULL_STUDY_METRICS['off_topic_refused']}"
        ),
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate FAISS vs FAISS + re-ranking on labeled SDR queries.")
    parser.add_argument("--data", default=str(SAMPLE_SDR_PATH), help="SDR CSV (sample or full)")
    parser.add_argument("--queries", default=str(EVAL_QUERIES_PATH), help="Labeled evaluation queries JSON")
    parser.add_argument(
        "--backend",
        default="lexical",
        choices=["lexical", "sbert", "auto"],
        help="lexical = TF-IDF/BM25 fallback (CI); sbert = Sentence-BERT + Cross-Encoder",
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--output", default="", help="Optional JSON path for the full result object")
    args = parser.parse_args(argv)

    result = run_ablation(
        data_path=args.data,
        queries_path=args.queries,
        backend=args.backend,
        top_k=args.top_k,
        top_n=args.top_n,
    )
    print(format_report(result))
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        serializable = {k: v for k, v in result.items() if not k.endswith("_detail")}
        out.write_text(json.dumps(serializable, indent=2))
        print(f"\nWrote {out}")
    else:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

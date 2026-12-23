"""Retrieval and RAG evaluation: Hit@k, Precision@k, MRR@k, NDCG@k, refusals, failure modes, and unit economics."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from airline_copilot.paths import EVAL_QUERIES_PATH, RESULTS_DIR, SAMPLE_SDR_PATH
from airline_copilot.preprocessing import TAXONOMY, load_and_prepare
from airline_copilot.rag import (
    DEFAULT_OPENAI_MODEL,
    GPT4O_MINI_INPUT_USD_PER_1M,
    GPT4O_MINI_OUTPUT_USD_PER_1M,
    TwoStageRAG,
    reports_for_index,
)

# Verified metrics from the full FAA SDR 2024-2025 study in the original notebook.
# These are NOT sample-eval numbers and must not be overwritten by this CLI.
FULL_STUDY_METRICS = {
    "dataset": "FAA SDR 2024-2025 (full study)",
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

# Held-out off-topic evaluation queries (distinct from OFF_TOPIC_PROBES used to calibrate tau).
OFF_TOPIC_EVAL_QUERIES = [
    "recommend a good sushi restaurant near downtown",
    "what is the exchange rate between euro and dollar",
    "how do i train for a half marathon in twelve weeks",
    "explain how photosynthesis works in green plants",
    "best beaches to visit in portugal during july",
]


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
        return {
            f"hit@{k}": 0.0,
            f"precision@{k}": 0.0,
            f"mrr@{k}": 0.0,
            f"ndcg@{k}": 0.0,
            "latency_ms": 0.0,
            "n_queries": 0,
        }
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
                "ata": str(query["ata"]),
                f"hit@{k}": hit_at_k(flags, k),
                f"precision@{k}": precision_at_k(flags, k),
                f"mrr@{k}": mrr_at_k(flags, k),
                f"ndcg@{k}": ndcg_at_k(flags, k),
                "latency_ms": latency_ms,
                "retrieved_ids": [c.report_id for c in chunks],
                "retrieved_atas": [str(c.ata) for c in chunks],
                "dense_scores": [round(float(c.dense_score), 4) for c in chunks],
                "rerank_scores": [
                    None if c.rerank_score is None else round(float(c.rerank_score), 4)
                    for c in chunks
                ],
            }
        )
    summary = mean_metrics(per_query, k=k)
    summary["stage"] = "faiss+rerank" if rerank else "faiss-only"
    summary["per_query"] = per_query
    return summary


def evaluate_refusals(
    rag: TwoStageRAG,
    off_topic_queries: Sequence[str] | None = None,
) -> dict:
    """Measure off-topic refusal accuracy on held-out non-aviation queries."""
    probes = list(off_topic_queries) if off_topic_queries is not None else list(OFF_TOPIC_EVAL_QUERIES)
    rows = []
    for query in probes:
        t0 = time.perf_counter()
        ans = rag.answer(query, use_llm=False)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        best_dense = max((c.dense_score for c in ans.chunks), default=0.0)
        rows.append(
            {
                "query": query,
                "refused": bool(ans.refused),
                "best_dense_score": round(float(best_dense), 4),
                "tau": round(float(rag.tau or 0.0), 4),
                "latency_ms": round(latency_ms, 2),
            }
        )
    total = len(rows)
    refused_count = sum(1 for r in rows if r["refused"])
    return {
        "total": total,
        "refused_count": refused_count,
        "refusal_rate": round(refused_count / total, 3) if total else 0.0,
        "tau": round(float(rag.tau or 0.0), 4),
        "details": rows,
    }


def _ata_label(ata: str) -> str:
    name = TAXONOMY.get(str(ata), {}).get("name", f"ATA {ata}")
    return f"ATA {ata} ({name})"


def analyze_failure_modes(
    rag: TwoStageRAG,
    in_domain_detail: dict,
    refusal_result: dict,
    k: int = 5,
) -> dict:
    """Categorize concrete failure modes observed in the evaluation run."""
    per_query = in_domain_detail["per_query"]
    total_slots = sum(len(row["retrieved_atas"]) for row in per_query)

    mismatch_pairs: Counter[tuple[str, str]] = Counter()
    mismatch_examples = []
    zero_hit_examples = []
    false_refusal_examples = []

    for row in per_query:
        expected_ata = str(row["ata"])
        wrong_atas = [a for a in row["retrieved_atas"] if str(a) != expected_ata]
        for wrong in wrong_atas:
            mismatch_pairs[(expected_ata, wrong)] += 1
        if wrong_atas and len(mismatch_examples) < 5:
            mismatch_examples.append(
                {
                    "id": row["id"],
                    "query": row["query"],
                    "expected_ata": _ata_label(expected_ata),
                    "mismatched_atas": [_ata_label(a) for a in sorted(set(wrong_atas))],
                    f"precision@{k}": round(row[f"precision@{k}"], 3),
                }
            )
        if row[f"hit@{k}"] == 0.0:
            zero_hit_examples.append(
                {
                    "id": row["id"],
                    "query": row["query"],
                    "expected_ata": _ata_label(expected_ata),
                    "retrieved_atas": [_ata_label(a) for a in row["retrieved_atas"]],
                }
            )
        best_dense = max(row["dense_scores"], default=0.0)
        if best_dense < float(rag.tau or 0.0):
            false_refusal_examples.append(
                {
                    "id": row["id"],
                    "query": row["query"],
                    "best_dense_score": round(best_dense, 4),
                    "tau": round(float(rag.tau or 0.0), 4),
                }
            )

    missed_refusal_examples = [
        {
            "query": r["query"],
            "best_dense_score": r["best_dense_score"],
            "tau": r["tau"],
        }
        for r in refusal_result["details"]
        if not r["refused"]
    ]

    mismatched_chunks = sum(mismatch_pairs.values())
    top_confusions = [
        {
            "expected": _ata_label(exp),
            "retrieved": _ata_label(ret),
            "count": int(cnt),
        }
        for (exp, ret), cnt in mismatch_pairs.most_common(5)
    ]

    return {
        "neighbouring_system_mismatch": {
            "mismatched_chunks": int(mismatched_chunks),
            "total_retrieved_slots": int(total_slots),
            "mismatch_rate": round(mismatched_chunks / total_slots, 3) if total_slots else 0.0,
            "top_confusions": top_confusions,
            "examples": mismatch_examples,
        },
        "false_refusal": {
            "count": len(false_refusal_examples),
            "total_in_domain": len(per_query),
            "rate": round(len(false_refusal_examples) / len(per_query), 3) if per_query else 0.0,
            "examples": false_refusal_examples,
        },
        "missed_refusal": {
            "count": len(missed_refusal_examples),
            "total_off_topic": refusal_result["total"],
            "rate": (
                round(len(missed_refusal_examples) / refusal_result["total"], 3)
                if refusal_result["total"]
                else 0.0
            ),
            "examples": missed_refusal_examples,
        },
        "zero_hit_queries": {
            "count": len(zero_hit_examples),
            "total_in_domain": len(per_query),
            "examples": zero_hit_examples,
        },
    }


def evaluate_unit_economics(
    rag: TwoStageRAG,
    queries: list[dict],
    use_llm: bool = False,
) -> dict:
    """Measure end-to-end latency, grounding, token usage, and USD cost per 1,000 queries."""
    prompt_tokens = []
    completion_tokens = []
    costs = []
    latencies = []
    groundings = []
    bases = Counter()

    for query in queries:
        t0 = time.perf_counter()
        ans = rag.answer(query["query"], use_llm=use_llm)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        prompt_tokens.append(int(ans.prompt_tokens))
        completion_tokens.append(int(ans.completion_tokens))
        costs.append(float(ans.estimated_cost_usd))
        bases[ans.cost_basis] += 1
        if not ans.refused:
            groundings.append(float(ans.grounding))

    mean_cost = float(np.mean(costs)) if costs else 0.0
    primary_basis = "live_openai_usage" if bases["live_openai_usage"] > 0 else "deterministic_estimate"
    disclaimer = (
        f"Measured from live OpenAI API response.usage tokens for {DEFAULT_OPENAI_MODEL}."
        if primary_basis == "live_openai_usage"
        else (
            f"Deterministic prompt-length estimate (~4 chars/token) priced at published "
            f"{DEFAULT_OPENAI_MODEL} rates (${GPT4O_MINI_INPUT_USD_PER_1M:.2f}/1M input, "
            f"${GPT4O_MINI_OUTPUT_USD_PER_1M:.2f}/1M output); not live API billing."
        )
    )
    return {
        "model": DEFAULT_OPENAI_MODEL,
        "cost_basis": primary_basis,
        "pricing_usd_per_1m": {
            "input": GPT4O_MINI_INPUT_USD_PER_1M,
            "output": GPT4O_MINI_OUTPUT_USD_PER_1M,
        },
        "n_queries": len(queries),
        "mean_prompt_tokens": round(float(np.mean(prompt_tokens)), 1) if prompt_tokens else 0.0,
        "mean_completion_tokens": round(float(np.mean(completion_tokens)), 1) if completion_tokens else 0.0,
        "mean_cost_per_query_usd": round(mean_cost, 6),
        "cost_per_1000_queries_usd": round(mean_cost * 1000.0, 4),
        "mean_e2e_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "mean_grounding_answered": round(float(np.mean(groundings)), 3) if groundings else 0.0,
        "disclaimer": disclaimer,
    }


def run_ablation(
    data_path: str | Path | None = None,
    queries_path: str | Path | None = None,
    backend: str = "lexical",
    top_k: int = 20,
    top_n: int = 5,
    use_llm: bool = False,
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
    refusal_eval = evaluate_refusals(rag)
    failure_modes = analyze_failure_modes(rag, reranked, refusal_eval, k=top_n)
    unit_economics = evaluate_unit_economics(rag, queries, use_llm=use_llm)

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
            "They are smoke-test / portfolio evaluation numbers, not the full FAA 2024-2025 study."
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
        "refusal_eval": refusal_eval,
        "failure_modes": failure_modes,
        "unit_economics": unit_economics,
        "full_study_metrics": FULL_STUDY_METRICS,
        "faiss_only_detail": faiss_only,
        "faiss_rerank_detail": reranked,
    }


def format_report(result: dict) -> str:
    ref = result["refusal_eval"]
    fm = result["failure_modes"]
    ue = result["unit_economics"]
    lines = [
        "Airline Maintenance Copilot: retrieval and production evaluation",
        f"Label: {result['label']}  |  backend={result['backend']}  "
        f"embedder={result['embedder']}  reranker={result['reranker']}",
        result["note"],
        f"Index size: {result['index_size']}  queries: {result['n_queries']}  "
        f"top_k={result['top_k']}  top_n={result['top_n']}",
        "",
        "Sample-eval ablation (FAISS-only vs FAISS + Re-ranking)",
        pd.DataFrame(result["ablation_table"]).to_string(index=False),
        "",
        "Off-topic guardrail refusal (held-out non-aviation queries)",
        (
            f"  refused={ref['refused_count']}/{ref['total']} "
            f"({ref['refusal_rate'] * 100:.1f}%)  tau={ref['tau']}"
        ),
        "",
        "Failure-mode breakdown (FAISS + Re-ranking)",
        (
            f"  neighbouring_system_mismatch: "
            f"{fm['neighbouring_system_mismatch']['mismatched_chunks']}/"
            f"{fm['neighbouring_system_mismatch']['total_retrieved_slots']} chunks "
            f"({fm['neighbouring_system_mismatch']['mismatch_rate'] * 100:.1f}%)"
        ),
        (
            f"  false_refusal: {fm['false_refusal']['count']}/"
            f"{fm['false_refusal']['total_in_domain']} in-domain queries"
        ),
        (
            f"  missed_refusal: {fm['missed_refusal']['count']}/"
            f"{fm['missed_refusal']['total_off_topic']} off-topic queries"
        ),
        (
            f"  zero_hit_queries: {fm['zero_hit_queries']['count']}/"
            f"{fm['zero_hit_queries']['total_in_domain']} in-domain queries"
        ),
        "",
        "Unit economics (per-query token and cost profile)",
        (
            f"  model={ue['model']}  basis={ue['cost_basis']}  "
            f"prompt={ue['mean_prompt_tokens']} tok  completion={ue['mean_completion_tokens']} tok"
        ),
        (
            f"  cost/query=${ue['mean_cost_per_query_usd']:.6f}  "
            f"cost/1k queries=${ue['cost_per_1000_queries_usd']:.4f}  "
            f"e2e latency={ue['mean_e2e_latency_ms']:.2f} ms  "
            f"grounding={ue['mean_grounding_answered']:.3f}"
        ),
        f"  note: {ue['disclaimer']}",
        "",
        "Full FAA 2024-2025 study metrics (from the original notebook; not re-measured here)",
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


def format_markdown_report(result: dict) -> str:
    """Format reproducible Markdown evaluation report for results/."""
    top_n = result["top_n"]
    ref = result["refusal_eval"]
    fm = result["failure_modes"]
    ue = result["unit_economics"]
    lines = [
        f"# Evaluation Report ({result['backend']} backend)",
        "",
        f"- **Dataset scope:** {result['label']} ({result['index_size']} indexed 2024 reports, {result['n_queries']} labeled queries)",
        f"- **Embedder:** `{result['embedder']}`",
        f"- **Re-ranker:** `{result['reranker']}`",
        f"- **Retrieval parameters:** `top_k={result['top_k']}`, `top_n={top_n}`, `tau={ref['tau']}`",
        "",
        "> Note: These are sample-eval numbers measured on the repository's sample dataset, not the full FAA 2024-2025 notebook study.",
        "",
        "## Retrieval Ablation",
        "",
        f"| Stage | Hit@{top_n} | Precision@{top_n} | MRR@{top_n} | NDCG@{top_n} | Latency (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for row in result["ablation_table"]:
        lines.append(
            f"| {row['stage']} | {row[f'Hit@{top_n}']:.3f} | {row[f'Precision@{top_n}']:.3f} | "
            f"{row[f'MRR@{top_n}']:.3f} | {row[f'NDCG@{top_n}']:.3f} | {row['latency_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Off-Topic Guardrail Refusal",
            "",
            f"- **Refusal rate:** {ref['refused_count']}/{ref['total']} ({ref['refusal_rate'] * 100:.1f}%) on held-out non-aviation queries at `tau={ref['tau']}`",
            "",
            "| Off-topic query | Refused | Best dense score | Threshold (tau) | Latency (ms) |",
            "|---|---|---|---|---|",
        ]
    )
    for row in ref["details"]:
        lines.append(
            f"| {row['query']} | {'Yes' if row['refused'] else 'No'} | "
            f"{row['best_dense_score']:.4f} | {row['tau']:.4f} | {row['latency_ms']:.2f} |"
        )

    nsm = fm["neighbouring_system_mismatch"]
    lines.extend(
        [
            "",
            "## Failure-Mode Breakdown (FAISS + Re-ranking)",
            "",
            "| Failure mode | Count | Scope | Rate |",
            "|---|---|---|---|",
            f"| Neighbouring-system chunk mismatch | {nsm['mismatched_chunks']} | {nsm['total_retrieved_slots']} retrieved slots | {nsm['mismatch_rate'] * 100:.1f}% |",
            f"| False refusal (in-domain) | {fm['false_refusal']['count']} | {fm['false_refusal']['total_in_domain']} queries | {fm['false_refusal']['rate'] * 100:.1f}% |",
            f"| Missed refusal (off-topic) | {fm['missed_refusal']['count']} | {fm['missed_refusal']['total_off_topic']} queries | {fm['missed_refusal']['rate'] * 100:.1f}% |",
            f"| Zero-hit queries (Hit@{top_n} = 0) | {fm['zero_hit_queries']['count']} | {fm['zero_hit_queries']['total_in_domain']} queries | {(fm['zero_hit_queries']['count'] / max(1, fm['zero_hit_queries']['total_in_domain'])) * 100:.1f}% |",
        ]
    )

    if nsm["top_confusions"]:
        lines.extend(
            [
                "",
                "Top ATA confusion pairs:",
                "",
                "| Query ATA | Retrieved ATA | Chunk count |",
                "|---|---|---|",
            ]
        )
        for pair in nsm["top_confusions"]:
            lines.append(f"| {pair['expected']} | {pair['retrieved']} | {pair['count']} |")

    lines.extend(
        [
            "",
            "## Unit Economics",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Target LLM | `{ue['model']}` |",
            f"| Cost basis | `{ue['cost_basis']}` |",
            f"| Mean prompt tokens | {ue['mean_prompt_tokens']} |",
            f"| Mean completion tokens | {ue['mean_completion_tokens']} |",
            f"| Mean cost per query (USD) | ${ue['mean_cost_per_query_usd']:.6f} |",
            f"| Projected cost per 1,000 queries (USD) | ${ue['cost_per_1000_queries_usd']:.4f} |",
            f"| Mean end-to-end latency (ms) | {ue['mean_e2e_latency_ms']:.2f} |",
            f"| Mean grounding (answered queries) | {ue['mean_grounding_answered']:.3f} |",
            "",
            f"> {ue['disclaimer']}",
            "",
        ]
    )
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
    parser.add_argument("--output", default="", help="Optional JSON path for the result object")
    parser.add_argument("--markdown-output", default="", help="Optional Markdown path for the evaluation report")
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
    if args.markdown_output:
        md_out = Path(args.markdown_output)
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(format_markdown_report(result))
        print(f"Wrote {md_out}")
    if not args.output and not args.markdown_output:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

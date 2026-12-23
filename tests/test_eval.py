from airline_copilot.eval import (
    FULL_STUDY_METRICS,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    run_ablation,
)
from airline_copilot.paths import EVAL_QUERIES_PATH, SAMPLE_SDR_PATH


def test_metric_helpers_on_known_ranking():
    # ranks: miss, hit, hit, miss, hit
    flags = [False, True, True, False, True]
    assert hit_at_k(flags, 5) == 1.0
    assert precision_at_k(flags, 5) == 0.6
    assert mrr_at_k(flags, 5) == 0.5
    # DCG = 1/log2(3) + 1/log2(4) + 1/log2(6); IDCG uses 3 hits at ranks 1-3
    assert 0.0 < ndcg_at_k(flags, 5) < 1.0
    assert hit_at_k([False, False, False], 5) == 0.0
    assert mrr_at_k([False, False, True], 5) == 1.0 / 3.0
    assert ndcg_at_k([True, True, True, True, True], 5) == 1.0


def test_full_study_metrics_are_the_verified_notebook_values():
    assert FULL_STUDY_METRICS["cleaned_reports"] == 97531
    assert FULL_STUDY_METRICS["systems"] == 13
    assert FULL_STUDY_METRICS["lda_cv"] == 0.64
    assert FULL_STUDY_METRICS["routing_macro_f1"] == 0.87
    assert FULL_STUDY_METRICS["rag_hit_at_5"] == 0.86
    assert FULL_STUDY_METRICS["rag_precision_at_5"] == 0.72


def test_sample_ablation_runs_and_is_labeled_sample_eval():
    result = run_ablation(
        data_path=SAMPLE_SDR_PATH,
        queries_path=EVAL_QUERIES_PATH,
        backend="lexical",
        top_k=20,
        top_n=5,
    )
    assert result["label"] == "sample-eval"
    assert result["n_queries"] >= 20
    assert len(result["ablation_table"]) == 2
    stages = {row["stage"] for row in result["ablation_table"]}
    assert stages == {"FAISS-only", "FAISS + Re-ranking"}
    for row in result["ablation_table"]:
        assert 0.0 <= row["Hit@5"] <= 1.0
        assert 0.0 <= row["Precision@5"] <= 1.0
        assert 0.0 <= row["MRR@5"] <= 1.0
        assert 0.0 <= row["NDCG@5"] <= 1.0
        assert row["latency_ms"] >= 0.0
    # Sample-eval must not be confused with the full FAA study.
    assert result["full_study_metrics"]["cleaned_reports"] == 97531
    assert result["faiss_only"]["n_queries"] == result["n_queries"]


def test_refusal_failure_modes_and_unit_economics():
    from airline_copilot.eval import format_markdown_report
    from airline_copilot.rag import estimate_query_cost_usd, estimate_tokens

    result = run_ablation(
        data_path=SAMPLE_SDR_PATH,
        queries_path=EVAL_QUERIES_PATH,
        backend="lexical",
        top_k=20,
        top_n=5,
    )
    ref = result["refusal_eval"]
    assert ref["total"] == 5
    assert 0.0 <= ref["refusal_rate"] <= 1.0
    assert len(ref["details"]) == 5

    fm = result["failure_modes"]
    assert "neighbouring_system_mismatch" in fm
    assert "false_refusal" in fm
    assert "missed_refusal" in fm
    assert "zero_hit_queries" in fm
    assert fm["neighbouring_system_mismatch"]["total_retrieved_slots"] == result["n_queries"] * 5

    ue = result["unit_economics"]
    assert ue["cost_basis"] in {"deterministic_estimate", "live_openai_usage"}
    assert ue["mean_prompt_tokens"] > 0
    assert ue["cost_per_1000_queries_usd"] > 0
    assert estimate_tokens("hydraulic pump pressure") > 0
    assert abs(estimate_query_cost_usd(1_000_000, 1_000_000) - 0.75) < 1e-9

    md = format_markdown_report(result)
    assert "\u2014" not in md
    assert "## Retrieval Ablation" in md
    assert "## Off-Topic Guardrail Refusal" in md
    assert "## Failure-Mode Breakdown" in md
    assert "## Unit Economics" in md


def test_streamlit_app_module_smoke():
    import importlib.util
    from pathlib import Path

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    spec = importlib.util.spec_from_file_location("airline_copilot_app", app_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert len(module.PRESET_QUERIES) >= 4
    out = module.run_query("green hydraulic pump low pressure", backend="lexical")
    assert out["route"].ata == "29"
    assert not out["answer"].refused
    assert out["latency_ms"] >= 0.0
    assert out["answer"].prompt_tokens > 0

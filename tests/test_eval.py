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

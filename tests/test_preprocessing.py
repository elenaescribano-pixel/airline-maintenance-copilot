from airline_copilot.preprocessing import (
    CHAPTERS,
    TAXONOMY,
    clean,
    load_and_prepare,
    problem_part,
    tokens,
)
from airline_copilot.paths import SAMPLE_SDR_PATH


def test_taxonomy_has_thirteen_systems():
    assert len(TAXONOMY) == 13
    assert CHAPTERS == list(TAXONOMY)
    assert TAXONOMY["32"]["name"] == "Landing gear"
    assert TAXONOMY["72"]["team"] == "Powerplant"


def test_clean_strips_manual_references_and_digits():
    raw = "R/R #8 FAN BLADE PER AMM 72-31-02. L ENG INOP."
    cleaned = clean(raw)
    assert "amm" not in cleaned
    assert "72-31-02" not in cleaned
    assert "removed and replaced" in cleaned
    assert "inoperative" in cleaned
    assert not any(ch.isdigit() for ch in cleaned)


def test_problem_part_keeps_first_sentence():
    text = "left pack inoperative during climb. replaced air cycle machine. ops chk good"
    problem = problem_part(text)
    assert problem.startswith("left pack inoperative")
    assert "replaced" not in problem


def test_tokens_drop_stopwords_and_lemmatize():
    lemmas = tokens("brakes leaking hydraulic fluid", norm="lemma")
    assert "brake" in lemmas or "brakes" in lemmas
    assert "the" not in lemmas


def test_sample_dataset_prepares_all_thirteen_systems():
    df = load_and_prepare(SAMPLE_SDR_PATH)
    assert 50 <= len(df) <= 120
    assert set(df["ata"].unique()) == set(CHAPTERS)
    assert df["text"].str.len().min() > 0
    assert "problem" in df.columns

from airline_copilot.preprocessing import load_and_prepare, tokens
from airline_copilot.paths import SAMPLE_SDR_PATH
from airline_copilot.routing import AircraftSystemRouter, keyword_predict


def test_keyword_router_hits_obvious_systems():
    preds = keyword_predict(
        [
            "apu failed to start auto shutdown",
            "passenger door would not close",
            "engine fan blade nick",
        ]
    )
    assert list(preds) == ["49", "52", "72"]


def test_word2vec_router_fits_sample_corpus():
    df = load_and_prepare(SAMPLE_SDR_PATH)
    router = AircraftSystemRouter(method="word2vec")
    router.fit_word2vec([tokens(t, "lemma") for t in df["text"]])
    result = router.route("hydraulic fluid leak at the pump", method="word2vec")
    assert result.ata in {"29", "32"}
    assert result.team
    assert  -1.0 <= result.confidence <= 1.0

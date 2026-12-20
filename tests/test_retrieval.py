from airline_copilot.rag import TwoStageRAG


def test_faiss_index_covers_2024_sample(lexical_rag, index_reports):
    assert lexical_rag.index is not None
    assert lexical_rag.index.ntotal == len(index_reports)
    assert lexical_rag.index.ntotal >= 40


def test_faiss_retrieve_returns_top_k_candidates(lexical_rag):
    chunks = lexical_rag.retrieve(
        "hydraulic fluid leak at the main landing gear brake",
        top_k=20,
        top_n=20,
        rerank=False,
    )
    assert 1 <= len(chunks) <= 20
    scores = [c.dense_score for c in chunks]
    assert scores == sorted(scores, reverse=True)
    assert all(c.rerank_score is None for c in chunks)


def test_faiss_only_top_n_is_five(lexical_rag):
    chunks = lexical_rag.retrieve_faiss_only("emergency exit sign inoperative in the cabin")
    assert len(chunks) == 5
    assert chunks[0].rank == 1
    assert chunks[0].dense_score >= chunks[-1].dense_score


def test_landing_gear_query_recalls_related_reports(lexical_rag):
    chunks = lexical_rag.retrieve(
        "main tire worn to the cords during walkaround",
        top_k=20,
        top_n=5,
        rerank=False,
    )
    atas = {c.ata for c in chunks}
    assert "32" in atas

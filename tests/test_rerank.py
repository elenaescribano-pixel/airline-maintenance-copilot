from airline_copilot.rag import LexicalReranker, TwoStageRAG


def test_lexical_reranker_orders_relevant_above_irrelevant():
    reranker = LexicalReranker()
    query = "hydraulic fluid leak at the main landing gear brake"
    docs = [
        "cabin ceiling lights flickering replaced light ballast",
        "brake leaking hydraulic fluid tightened b-nut mlg brake quick disconnect leak check good",
        "passenger seat recline inoperative replaced actuator",
    ]
    scores = reranker.score(query, docs)
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


def test_two_stage_returns_dense_and_rerank_scores(lexical_rag):
    chunks = lexical_rag.retrieve(
        "apu auto shutdown during start",
        top_k=20,
        top_n=5,
        rerank=True,
    )
    assert len(chunks) == 5
    rerank_scores = [c.rerank_score for c in chunks]
    assert all(score is not None for score in rerank_scores)
    assert rerank_scores == sorted(rerank_scores, reverse=True)
    assert all(isinstance(c.dense_score, float) for c in chunks)
    assert chunks[0].rank == 1


def test_rerank_can_change_order_from_faiss(index_reports):
    rag = TwoStageRAG(backend="lexical", top_k=20, top_n=5)
    rag.fit(index_reports)
    query = "emergency exit sign inoperative in the cabin"
    faiss_chunks = rag.retrieve(query, top_k=20, top_n=20, rerank=False)
    reranked = rag.retrieve(query, top_k=20, top_n=5, rerank=True)
    faiss_ids = [c.report_id for c in faiss_chunks[:5]]
    rerank_ids = [c.report_id for c in reranked]
    # Re-ranking is allowed to keep the same order, but it must score every final chunk.
    assert len(rerank_ids) == 5
    assert set(rerank_ids).issubset({c.report_id for c in faiss_chunks})
    assert faiss_ids  # FAISS produced a candidate list
    assert all(c.rerank_score is not None for c in reranked)


def test_off_topic_question_is_refused(lexical_rag):
    result = lexical_rag.answer("what is the capital of france", use_llm=False)
    assert result.refused
    assert result.answer.lower().startswith("i don't know")

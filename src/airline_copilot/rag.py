"""Two-stage RAG: FAISS candidate recall, Cross-Encoder re-ranking, grounded generation.

Stage 1 retrieves ``top_k`` (default 20) reports from a FAISS inner-product index
over L2-normalised embeddings. Stage 2 re-ranks those candidates with a
Cross-Encoder (``cross-encoder/ms-marco-MiniLM-L-6-v2``) and returns ``top_n``
(default 5) chunks that carry both the dense FAISS score and the re-rank score.

A lexical TF-IDF / BM25 + cosine backend is provided so unit tests and the
sample evaluation can run without downloading transformer weights.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import faiss
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from airline_copilot.preprocessing import TAXONOMY, clean, problem_part

DEFAULT_SBERT = "all-MiniLM-L6-v2"
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
REFUSAL = "I don't know: no similar past report was found."

SYSTEM_PROMPT = (
    "You are an aircraft maintenance assistant. Answer ONLY from the numbered past reports. "
    "Say which corrective actions fixed the problem before and cite the reports like [1]. "
    "If the reports do not answer the question, say: I don't know."
)

OFF_TOPIC_PROBES = [
    "what is the capital of france",
    "how do i cook pasta",
    "who won the football world cup",
    "best hotel in madrid",
    "how to open a bank account",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


class Embedder(Protocol):
    name: str

    def fit(self, texts: Sequence[str]) -> "Embedder":
        ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        ...


class Reranker(Protocol):
    name: str

    def fit(self, texts: Sequence[str]) -> "Reranker":
        ...

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype="float32")
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
    return matrix / norms


class LexicalEmbedder:
    """TF-IDF embeddings used as the dense stage when transformers are unavailable."""

    name = "lexical-tfidf"

    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        self._fitted = False

    def fit(self, texts: Sequence[str]) -> "LexicalEmbedder":
        self.vectorizer.fit(list(texts))
        self._fitted = True
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(texts)
        dense = self.vectorizer.transform(list(texts)).astype("float32").toarray()
        return _l2_normalize(dense)


class SentenceBertEmbedder:
    """Sentence-BERT encoder matching the original notebook (`all-MiniLM-L6-v2`)."""

    name = "sbert"

    def __init__(self, model_name: str = DEFAULT_SBERT):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: Sequence[str]) -> "SentenceBertEmbedder":
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")


class BM25:
    """Okapi BM25 over a tokenized corpus."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = [list(doc) for doc in corpus]
        self.n_docs = len(self.corpus)
        self.doc_len = np.array([len(doc) for doc in self.corpus], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        self.doc_freq: Counter = Counter()
        self.term_freqs: list[Counter] = []
        for doc in self.corpus:
            tf = Counter(doc)
            self.term_freqs.append(tf)
            self.doc_freq.update(tf.keys())

    def idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=float)
        if not self.n_docs:
            return scores
        for i, tf in enumerate(self.term_freqs):
            score = 0.0
            denom_len = self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / (self.avgdl + 1e-9))
            for term in query_tokens:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                score += self.idf(term) * (freq * (self.k1 + 1.0)) / (freq + denom_len)
            scores[i] = score
        return scores


class LexicalReranker:
    """BM25 + TF-IDF cosine fallback for offline / CI re-ranking."""

    name = "lexical-bm25-cosine"

    def __init__(self, bm25_weight: float = 0.6):
        self.bm25_weight = bm25_weight
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        self.bm25: BM25 | None = None
        self.doc_matrix = None
        self.texts: list[str] = []

    def fit(self, texts: Sequence[str]) -> "LexicalReranker":
        self.texts = list(texts)
        tokenized = [tokenize(t) for t in self.texts]
        self.bm25 = BM25(tokenized)
        self.doc_matrix = self.vectorizer.fit_transform(self.texts)
        return self

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        documents = list(documents)
        if not documents:
            return np.zeros(0, dtype=float)
        # Score against the candidate set so the fallback stays self-contained.
        local = LexicalReranker(bm25_weight=self.bm25_weight).fit(documents)
        bm25_scores = local.bm25.scores(tokenize(query))
        if bm25_scores.max() > 0:
            bm25_scores = bm25_scores / (bm25_scores.max() + 1e-9)
        query_vec = local.vectorizer.transform([query])
        cosine = (local.doc_matrix @ query_vec.T).toarray().ravel()
        cosine = np.clip(cosine, 0.0, 1.0)
        combined = self.bm25_weight * bm25_scores + (1.0 - self.bm25_weight) * cosine
        return combined.astype(float)


class CrossEncoderReranker:
    """Cross-Encoder re-ranker (`cross-encoder/ms-marco-MiniLM-L-6-v2` by default)."""

    name = "cross-encoder"

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def fit(self, texts: Sequence[str]) -> "CrossEncoderReranker":
        return self

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        if not documents:
            return np.zeros(0, dtype=float)
        pairs = [(query, doc) for doc in documents]
        scores = self.model.predict(pairs, show_progress_bar=False)
        return np.asarray(scores, dtype=float)


def build_embedder(backend: str = "auto") -> Embedder:
    backend = backend.lower()
    if backend in {"lexical", "tfidf"}:
        return LexicalEmbedder()
    if backend in {"sbert", "dense", "cross-encoder"}:
        return SentenceBertEmbedder()
    if backend == "auto":
        try:
            return SentenceBertEmbedder()
        except Exception:
            return LexicalEmbedder()
    raise ValueError(f"Unknown embedder backend: {backend}")


def build_reranker(backend: str = "auto") -> Reranker:
    backend = backend.lower()
    if backend in {"lexical", "bm25", "tfidf"}:
        return LexicalReranker()
    if backend in {"sbert", "dense", "cross-encoder", "crossencoder"}:
        return CrossEncoderReranker()
    if backend == "auto":
        try:
            return CrossEncoderReranker()
        except Exception:
            return LexicalReranker()
    raise ValueError(f"Unknown reranker backend: {backend}")


@dataclass
class RetrievedChunk:
    report_id: str
    text: str
    ata: str
    dense_score: float
    rerank_score: float | None
    rank: int
    aircraft_make: str = ""
    aircraft_model: str = ""
    year: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def system_name(self) -> str:
        return TAXONOMY.get(self.ata, {}).get("name", self.ata)


@dataclass
class CopilotAnswer:
    question: str
    answer: str
    refused: bool
    chunks: list[RetrievedChunk]
    grounding: float
    used_llm: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cost_basis: str = "deterministic_estimate"


# Published OpenAI pricing for gpt-4o-mini (USD per 1M tokens).
GPT4O_MINI_INPUT_USD_PER_1M = 0.15
GPT4O_MINI_OUTPUT_USD_PER_1M = 0.60


def estimate_tokens(text: str) -> int:
    """Deterministic character-based token estimate (~4 chars/token) for offline mode."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def estimate_messages_tokens(messages: Sequence[dict]) -> int:
    """Estimate prompt token count across chat messages."""
    total = 0
    for msg in messages:
        total += 4 + estimate_tokens(msg.get("content", ""))
    return total + 2 if messages else 0


def estimate_query_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_usd_per_1m: float = GPT4O_MINI_INPUT_USD_PER_1M,
    output_usd_per_1m: float = GPT4O_MINI_OUTPUT_USD_PER_1M,
) -> float:
    """Compute query cost in USD from prompt and completion token counts."""
    return (
        (max(0, int(prompt_tokens)) / 1_000_000.0) * input_usd_per_1m
        + (max(0, int(completion_tokens)) / 1_000_000.0) * output_usd_per_1m
    )


def grounding_score(answer: str, chunks: Sequence[RetrievedChunk]) -> float:
    """Share of answer content words that also appear in the retrieved reports."""
    words = [w for w in tokenize(answer) if len(w) > 3]
    context = " ".join(chunk.text for chunk in chunks)
    if not words:
        return 1.0
    return float(np.mean([w in context for w in words]))


def build_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> list[dict]:
    context = "\n".join(
        f"[{rank}] ({chunk.aircraft_make} {chunk.aircraft_model}) {chunk.text[:400]}"
        for rank, chunk in enumerate(chunks, 1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Past reports:\n{context}\n\nQuestion: {question}\nAnswer in 2-3 sentences.",
        },
    ]


class TwoStageRAG:
    """FAISS recall of ``top_k`` candidates, then re-rank to ``top_n`` chunks."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        top_k: int = 20,
        top_n: int = 5,
        tau: float | None = None,
        backend: str = "lexical",
    ):
        self.backend = backend
        self.embedder = embedder or build_embedder(backend)
        self.reranker = reranker or build_reranker(backend)
        self.top_k = top_k
        self.top_n = top_n
        self.tau = tau
        self.index = None
        self.corpus: pd.DataFrame | None = None
        self.embeddings: np.ndarray | None = None

    def fit(self, reports: pd.DataFrame, text_col: str = "text") -> "TwoStageRAG":
        if reports.empty:
            raise ValueError("Cannot index an empty report table.")
        self.corpus = reports.reset_index(drop=True).copy()
        texts = self.corpus[text_col].astype(str).tolist()
        self.embedder.fit(texts)
        self.reranker.fit(texts)
        self.embeddings = np.asarray(self.embedder.encode(texts), dtype="float32")
        self.embeddings = _l2_normalize(self.embeddings)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)
        if self.tau is None:
            self.tau = self._default_tau()
        return self

    def _default_tau(self) -> float:
        """Refuse when the best dense score is weaker than off-topic probes."""
        if self.index is None or self.corpus is None:
            return 0.15
        probes = np.asarray(self.embedder.encode(OFF_TOPIC_PROBES), dtype="float32")
        probes = _l2_normalize(probes)
        off_best = self.index.search(probes, 1)[0][:, 0]
        # Keep a floor so near-duplicate in-domain queries are not refused.
        return float(min(0.45, max(0.12, off_best.max() + 0.02)))

    def _row_chunk(self, idx: int, dense_score: float, rerank_score: float | None, rank: int) -> RetrievedChunk:
        row = self.corpus.iloc[idx]
        report_id = str(row.get("OperatorControlNumber", idx))
        return RetrievedChunk(
            report_id=report_id,
            text=str(row.get("text", row.get("Discrepancy", ""))),
            ata=str(row.get("ata", "")),
            dense_score=float(dense_score),
            rerank_score=None if rerank_score is None else float(rerank_score),
            rank=rank,
            aircraft_make=str(row.get("AircraftMake", "")),
            aircraft_model=str(row.get("AircraftModel", "")),
            year=str(row.get("year", "")),
            metadata={"corpus_index": int(idx)},
        )

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        top_n: int | None = None,
        rerank: bool = True,
    ) -> list[RetrievedChunk]:
        if self.index is None or self.corpus is None:
            raise RuntimeError("Call fit() before retrieve().")
        top_k = min(top_k or self.top_k, len(self.corpus))
        top_n = min(top_n or self.top_n, top_k)
        query_text = question.strip()
        query_vec = _l2_normalize(self.embedder.encode([query_text]))
        scores, ids = self.index.search(query_vec.astype("float32"), top_k)
        candidates = []
        for dense_score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            candidates.append(self._row_chunk(int(idx), float(dense_score), None, rank=0))

        if rerank and candidates:
            rerank_scores = self.reranker.score(query_text, [c.text for c in candidates])
            for chunk, score in zip(candidates, rerank_scores):
                chunk.rerank_score = float(score)
            candidates.sort(key=lambda c: (c.rerank_score, c.dense_score), reverse=True)
        else:
            candidates.sort(key=lambda c: c.dense_score, reverse=True)

        selected = candidates[:top_n]
        for rank, chunk in enumerate(selected, 1):
            chunk.rank = rank
        return selected

    def retrieve_faiss_only(self, question: str, top_n: int | None = None) -> list[RetrievedChunk]:
        """Stage-1 only: FAISS top-n, no re-ranking. Used by the ablation study."""
        return self.retrieve(question, top_k=top_n or self.top_n, top_n=top_n or self.top_n, rerank=False)

    def answer(self, question: str, use_llm: bool | None = None, rerank: bool = True) -> CopilotAnswer:
        chunks = self.retrieve(question, rerank=rerank)
        best_dense = max((c.dense_score for c in chunks), default=0.0)
        if not chunks or best_dense < (self.tau or 0.0):
            return CopilotAnswer(
                question=question,
                answer=REFUSAL,
                refused=True,
                chunks=chunks,
                grounding=1.0,
                used_llm=False,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                cost_basis="refused_no_llm",
            )

        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        should_call_llm = bool(api_key) if use_llm is None else use_llm and bool(api_key)
        if should_call_llm:
            text, prompt_tokens, completion_tokens, cost_basis = self._generate_openai_with_usage(
                question, chunks
            )
            used_llm = True
        else:
            text = self._extractive_answer(chunks)
            prompt_tokens = estimate_messages_tokens(build_prompt(question, chunks))
            completion_tokens = estimate_tokens(text)
            cost_basis = "deterministic_estimate"
            used_llm = False

        refused = text.lower().startswith("i don't know")
        grounding = 1.0 if refused else grounding_score(text, chunks)
        estimated_cost_usd = estimate_query_cost_usd(prompt_tokens, completion_tokens)
        return CopilotAnswer(
            question=question,
            answer=text,
            refused=refused,
            chunks=chunks,
            grounding=grounding,
            used_llm=used_llm,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimated_cost_usd,
            cost_basis=cost_basis,
        )

    def _extractive_answer(self, chunks: Sequence[RetrievedChunk]) -> str:
        top = chunks[0]
        cited = ", ".join(f"[{c.rank}]" for c in chunks[:3])
        return (
            f"Closest past fix {cited}: {top.text[:280]} "
            f"(report {top.report_id}, {top.system_name})."
        )

    def _generate_openai_with_usage(
        self, question: str, chunks: Sequence[RetrievedChunk]
    ) -> tuple[str, int, int, str]:
        from openai import OpenAI

        messages = build_prompt(question, chunks)
        client = OpenAI()
        response = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
            messages=messages,
            temperature=0,
            max_tokens=150,
        )
        text = (response.choices[0].message.content or "").strip()
        usage = getattr(response, "usage", None)
        if usage is not None and getattr(usage, "prompt_tokens", None) is not None:
            prompt_tokens = int(usage.prompt_tokens)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            return text, prompt_tokens, completion_tokens, "live_openai_usage"
        return (
            text,
            estimate_messages_tokens(messages),
            estimate_tokens(text),
            "deterministic_estimate",
        )

    def _generate_openai(self, question: str, chunks: Sequence[RetrievedChunk]) -> str:
        text, _, _, _ = self._generate_openai_with_usage(question, chunks)
        return text


def reports_for_index(df: pd.DataFrame, year: int | None = 2024) -> pd.DataFrame:
    """Prefer the 2024 slice used as the original FAISS index; fall back to all rows."""
    work = df.copy()
    if "text" not in work.columns:
        work["text"] = work["Discrepancy"].map(clean)
        work["problem"] = work["text"].map(problem_part)
    if year is not None and "year" in work.columns:
        subset = work[work["year"].astype(str) == str(year)]
        if len(subset) >= 10:
            return subset.reset_index(drop=True)
    return work.reset_index(drop=True)

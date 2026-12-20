"""Aircraft-system router: keyword baseline, Word2Vec, and Sentence-BERT + taxonomy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from airline_copilot.preprocessing import CHAPTERS, TAXONOMY, tokens


@dataclass
class RouteResult:
    ata: str
    system: str
    team: str
    confidence: float
    method: str


def keyword_predict(texts: Sequence[str], taxonomy: dict | None = None) -> np.ndarray:
    """Count taxonomy seed words. Unmatched reports fall back to fuselage (53)."""
    taxonomy = taxonomy or TAXONOMY
    chapters = list(taxonomy)
    out = []
    for text in texts:
        lowered = str(text).lower()
        counts = {c: sum(lowered.count(seed) for seed in taxonomy[c]["seeds"]) for c in chapters}
        best = max(counts, key=counts.get)
        out.append(best if counts[best] > 0 else "53")
    return np.array(out)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
    return matrix / norms


class AircraftSystemRouter:
    """Route a discrepancy to one of the 13 ATA systems and the owning team.

    Methods
    -------
    keyword
        Seed-word counts from the JSON taxonomy (no training).
    word2vec
        Average Word2Vec vector vs. taxonomy seed / description vectors.
    sbert
        Sentence-BERT cosine similarity to taxonomy descriptions (zero-shot).
    sbert_logreg
        Sentence-BERT embedding + taxonomy similarities, logistic regression.
        This is the winning classifier from the full FAA 2024–2025 study
        (macro F1 0.87 on 6,448 held-out 2025 reports).
    """

    def __init__(
        self,
        taxonomy: dict | None = None,
        method: str = "keyword",
        sbert_name: str = "all-MiniLM-L6-v2",
    ):
        self.taxonomy = taxonomy or TAXONOMY
        self.chapters = list(self.taxonomy)
        self.method = method
        self.sbert_name = sbert_name
        self.w2v = None
        self.sbert = None
        self.tax_embeddings = None
        self.classifier = None
        self.seed_vectors = None

    def _label(self, ata: str, confidence: float, method: str) -> RouteResult:
        meta = self.taxonomy[ata]
        return RouteResult(
            ata=ata,
            system=meta["name"],
            team=meta["team"],
            confidence=float(confidence),
            method=method,
        )

    def fit_word2vec(self, lemma_lists: Iterable[Sequence[str]], **kwargs):
        from gensim.models import Word2Vec

        params = dict(vector_size=100, window=5, min_count=1, workers=1, seed=42, epochs=10)
        params.update(kwargs)
        self.w2v = Word2Vec(sentences=[list(x) for x in lemma_lists], **params)
        self.seed_vectors = self._taxonomy_w2v_vectors()
        self.method = "word2vec"
        return self

    def _avg_w2v(self, words: Sequence[str]) -> np.ndarray:
        vectors = [self.w2v.wv[w] for w in words if w in self.w2v.wv]
        if not vectors:
            return np.zeros(self.w2v.vector_size)
        return np.mean(vectors, axis=0)

    def _taxonomy_w2v_vectors(self) -> np.ndarray:
        rows = []
        for chapter in self.chapters:
            seeds = self.taxonomy[chapter]["seeds"] + self.taxonomy[chapter]["desc"].split()
            words = []
            for seed in seeds:
                words.extend(tokens(seed, norm="lemma"))
            rows.append(self._avg_w2v(words))
        return _l2_normalize(np.vstack(rows))

    def _ensure_sbert(self):
        if self.sbert is None:
            from sentence_transformers import SentenceTransformer

            self.sbert = SentenceTransformer(self.sbert_name)
            descriptions = [f"{self.taxonomy[c]['name']}: {self.taxonomy[c]['desc']}" for c in self.chapters]
            self.tax_embeddings = np.asarray(
                self.sbert.encode(descriptions, normalize_embeddings=True, show_progress_bar=False)
            )
        return self.sbert

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._ensure_sbert()
        return np.asarray(model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False))

    def fit_sbert_logreg(self, texts: Sequence[str], labels: Sequence[str], C: float = 5.0):
        from sklearn.linear_model import LogisticRegression

        embeddings = self.encode(texts)
        features = np.hstack([embeddings, embeddings @ self.tax_embeddings.T])
        self.classifier = LogisticRegression(max_iter=2000, C=C).fit(features, np.asarray(labels).astype(str))
        self.method = "sbert_logreg"
        return self

    def predict(self, texts: Sequence[str], method: str | None = None) -> list[RouteResult]:
        method = method or self.method
        texts = list(texts)
        if method == "keyword":
            preds = keyword_predict(texts, self.taxonomy)
            return [self._label(ata, 1.0, method) for ata in preds]

        if method == "word2vec":
            if self.w2v is None:
                raise RuntimeError("Call fit_word2vec() before word2vec routing.")
            lemma_lists = [tokens(t, "lemma") for t in texts]
            vectors = _l2_normalize(np.vstack([self._avg_w2v(lemmas) for lemmas in lemma_lists]))
            scores = vectors @ self.seed_vectors.T
            idx = scores.argmax(axis=1)
            return [
                self._label(self.chapters[i], float(scores[row, i]), method)
                for row, i in enumerate(idx)
            ]

        if method in {"sbert", "sbert_logreg"}:
            embeddings = self.encode(texts)
            tax_scores = embeddings @ self.tax_embeddings.T
            if method == "sbert" or self.classifier is None:
                idx = tax_scores.argmax(axis=1)
                return [
                    self._label(self.chapters[i], float(tax_scores[row, i]), "sbert")
                    for row, i in enumerate(idx)
                ]
            features = np.hstack([embeddings, tax_scores])
            pred = self.classifier.predict(features)
            proba = self.classifier.predict_proba(features).max(axis=1)
            return [self._label(str(ata), float(p), "sbert_logreg") for ata, p in zip(pred, proba)]

        raise ValueError(f"Unknown routing method: {method}")

    def route(self, text: str, method: str | None = None) -> RouteResult:
        return self.predict([text], method=method)[0]


def attach_routes(df: pd.DataFrame, router: AircraftSystemRouter, method: str | None = None) -> pd.DataFrame:
    results = router.predict(df["text"].tolist(), method=method)
    out = df.copy()
    out["pred_ata"] = [r.ata for r in results]
    out["pred_system"] = [r.system for r in results]
    out["pred_team"] = [r.team for r in results]
    out["route_confidence"] = [r.confidence for r in results]
    return out

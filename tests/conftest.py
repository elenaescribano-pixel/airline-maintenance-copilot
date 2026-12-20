"""Shared fixtures. Tests use the lexical backend so CI never downloads models."""

from pathlib import Path

import pytest

from airline_copilot.paths import EVAL_QUERIES_PATH, SAMPLE_SDR_PATH
from airline_copilot.preprocessing import load_and_prepare
from airline_copilot.rag import TwoStageRAG, reports_for_index


@pytest.fixture(scope="session")
def sample_reports():
    return load_and_prepare(SAMPLE_SDR_PATH)


@pytest.fixture(scope="session")
def index_reports(sample_reports):
    return reports_for_index(sample_reports, year=2024)


@pytest.fixture(scope="session")
def lexical_rag(index_reports):
    rag = TwoStageRAG(backend="lexical", top_k=20, top_n=5)
    rag.fit(index_reports)
    return rag


@pytest.fixture(scope="session")
def eval_queries():
    import json

    payload = json.loads(Path(EVAL_QUERIES_PATH).read_text())
    return payload["queries"]

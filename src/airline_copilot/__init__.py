"""Airline Maintenance Copilot: FAA SDR routing, two-stage RAG, and evaluation."""

from airline_copilot.preprocessing import TAXONOMY, CHAPTERS, clean, problem_part, load_taxonomy
from airline_copilot.rag import TwoStageRAG, RetrievedChunk
from airline_copilot.routing import AircraftSystemRouter

__all__ = [
    "TAXONOMY",
    "CHAPTERS",
    "clean",
    "problem_part",
    "load_taxonomy",
    "TwoStageRAG",
    "RetrievedChunk",
    "AircraftSystemRouter",
]

__version__ = "1.0.0"

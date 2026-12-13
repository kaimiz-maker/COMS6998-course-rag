"""Pluggable retrievers for the course RAG system.

    from src.retriever import create_retriever, load_chunks

    retriever = create_retriever("hybrid")          # preset name, or a spec dict
    retriever.build(load_chunks(db, corpus_id))     # index once
    result = retriever.retrieve("What is BM25?", k=5)
    result.hits        # same keys as rag.search() results, plus score and rank
    result.usage       # search hops, LLM calls, tokens, cost
    result.timings_ms  # total, cpu, and per step
    retriever.spec()   # config to log with every run

See base.py for the interface and how to add a retriever.
"""

from typing import Any

from . import components, composite, dense, sparse  # noqa: F401  (registers the plug-ins)
from .base import BuildReport, Chunk, Retrieval, Retriever, Usage
from .corpus import load_chunks
from .presets import NEEDS_OPENAI, PRESETS, get_preset
from .registry import EMBEDDERS, LLMS, RERANKERS, RETRIEVERS


def create_retriever(spec: str | dict[str, Any]) -> Retriever:
    """Build an (unindexed) retriever from a preset name or a spec dict."""
    return RETRIEVERS.create(get_preset(spec) if isinstance(spec, str) else spec)


__all__ = [
    "BuildReport",
    "Chunk",
    "Retrieval",
    "Retriever",
    "Usage",
    "create_retriever",
    "load_chunks",
    "PRESETS",
    "NEEDS_OPENAI",
    "get_preset",
    "RETRIEVERS",
    "EMBEDDERS",
    "RERANKERS",
    "LLMS",
]

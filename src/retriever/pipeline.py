"""Adapter between src/retriever and the rag.py pipeline.

rag.py's ask() and evaluate() take `retrieve(query, limit) -> hits`. This wraps
any retriever in that shape and keeps the last call's result, so evaluate()
can log real search hops, cost and the retriever's config.

    python rag.py eval data.jsonl --corpus <id> --retriever hybrid-rerank
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any

from . import create_retriever, load_chunks
from .base import BuildReport, Retrieval, Retriever


class PipelineRetriever:
    """A built retriever as rag.py's retrieve(query, limit) -> hits. `last` holds the most
    recent Retrieval, so callers can read its usage and timings."""

    def __init__(self, retriever: Retriever, name: str, build: BuildReport):
        self.retriever = retriever
        self.name = name
        self.build = build
        self.last: Retrieval | None = None

    def __call__(self, query: str, limit: int) -> list[dict[str, Any]]:
        self.last = self.retriever.retrieve(query, limit)
        return self.last.hits

    def config(self) -> dict[str, Any]:
        """Run config for evaluate(): the full spec plus the one-time index cost."""
        usage = self.build.usage
        return {
            "architecture": "src.retriever",
            "retriever_name": self.name,
            "retriever": self.retriever.spec(),
            "index_wall_ms": self.build.wall_ms,
            "index_embedding_tokens": usage.embedding_tokens,
            "index_cost_usd": usage.cost_usd,
        }


def load_spec(value: str) -> tuple[str, str | dict[str, Any]]:
    """A preset name, or a path to a JSON spec file."""
    if value.endswith(".json"):
        path = Path(value)
        return path.stem, json.loads(path.read_text(encoding="utf-8"))
    return value, value


def build_pipeline_retriever(
    db: sqlite3.Connection, corpus_id: str, value: str
) -> PipelineRetriever:
    """Create and index the retriever that `value` names (a preset or a JSON spec file)."""
    name, spec = load_spec(value)
    retriever = create_retriever(spec)
    report = retriever.build(load_chunks(db, corpus_id))
    return PipelineRetriever(retriever, name, report)

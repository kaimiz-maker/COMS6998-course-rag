"""BM25 keyword retrieval (R0)."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from .base import Chunk, Retrieval, Retriever, Usage, make_hit
from .registry import RETRIEVERS


@RETRIEVERS.register("bm25")
class BM25Retriever(Retriever):
    """SQLite FTS5 BM25 with the same query building and ranking as
    src/rag/rag.py search(), but over its own in-memory index so it can be
    combined with other retrievers. Free and fast; matches exact words only."""

    def __init__(self, max_terms: int = 64):
        super().__init__()
        self.max_terms = max_terms
        self._db: sqlite3.Connection | None = None

    def _build(self, chunks: list[Chunk]) -> None:
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute("CREATE VIRTUAL TABLE fts USING fts5(body)")
        # rowid = position + 1; chunks arrive sorted by (source_key, ordinal), so
        # ordering by rowid breaks ties the same way rag.search() does.
        self._db.executemany("INSERT INTO fts(rowid, body) VALUES (?, ?)",
                             ((i + 1, chunk.body) for i, chunk in enumerate(chunks)))

    def _retrieve(self, question: str, k: int) -> Retrieval:
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", question.lower())))[:self.max_terms]
        if not terms:
            return Retrieval([])
        query = " OR ".join(f'"{term}"' for term in terms)
        rows = self._db.execute(
            "SELECT rowid, bm25(fts) FROM fts WHERE fts MATCH ? ORDER BY bm25(fts), rowid LIMIT ?",
            (query, k),
        ).fetchall()
        # FTS5's bm25() is lower-is-better; negate so higher is better like every other retriever.
        hits = [make_hit(self.chunks[rowid - 1], -score) for rowid, score in rows]
        return Retrieval(hits, Usage(search_hops=1))

    def spec(self) -> dict[str, Any]:
        return {"type": "bm25", "max_terms": self.max_terms}

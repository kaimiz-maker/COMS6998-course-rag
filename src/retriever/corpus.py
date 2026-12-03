"""Load the chunks of one corpus snapshot from the course database."""

from __future__ import annotations

import sqlite3

from .base import Chunk


def load_chunks(db: sqlite3.Connection, corpus_id: str) -> list[Chunk]:
    """All chunks of a corpus, ordered like src/rag/rag.py search() breaks ties."""
    rows = db.execute(
        """SELECT c.id, c.source_key, s.kind, s.title, s.uri, c.locator, c.ordinal, c.body
           FROM chunks c
           JOIN sources s ON s.corpus_id = c.corpus_id AND s.source_key = c.source_key
           WHERE c.corpus_id = ?
           ORDER BY c.source_key, c.ordinal""",
        (corpus_id,),
    ).fetchall()
    if not rows:
        raise ValueError(f"No chunks for corpus {corpus_id!r}. Check the corpus ID and database.")
    return [Chunk(*row) for row in rows]

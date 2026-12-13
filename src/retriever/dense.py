"""Dense (embedding) retrieval with a local or OpenAI embedding model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .base import Chunk, Retrieval, Retriever, Usage, make_hit, timed
from .registry import EMBEDDERS, RETRIEVERS

DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "index_cache"


@RETRIEVERS.register("dense")
class DenseRetriever(Retriever):
    """Embeds every chunk once, then ranks by cosine similarity to the embedded
    question. Exact search with one matrix multiply: fast enough for a course
    corpus of a few thousand chunks, so no vector database is needed.

    Chunk embeddings are cached on disk, keyed by embedder config and chunk text,
    so rebuilding the same corpus is free. Delete data/index_cache/ (or pass
    cache_dir=None) to measure the real indexing time and cost.
    """

    def __init__(
        self, embedder: dict[str, Any] | Any = None, cache_dir: str | Path | None = DEFAULT_CACHE
    ):
        super().__init__()
        self.embedder = EMBEDDERS.create(embedder or {"type": "local"})
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._matrix: np.ndarray | None = None

    def _build(self, chunks: list[Chunk]) -> Usage:
        if hasattr(self.embedder, "load"):
            # Queries need the model even when the chunk vectors come from the cache.
            self.embedder.load()
        texts = [chunk.body for chunk in chunks]
        cache = None
        if self.cache_dir:
            key = hashlib.sha256(
                json.dumps([self.embedder.spec(), texts], sort_keys=True).encode()
            ).hexdigest()
            cache = self.cache_dir / f"{self.embedder.spec()['type']}-{key[:32]}.npy"
            if cache.exists():
                matrix = np.load(cache)
                if matrix.shape[0] == len(chunks):
                    self._matrix = matrix
                    return Usage()
        self._matrix, usage = self.embedder.embed_documents(texts)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self._matrix)
        return usage

    def _retrieve(self, question: str, k: int) -> Retrieval:
        timings: dict[str, float] = {}
        with timed(timings, "embed_query"):
            query, usage = self.embedder.embed_query(question)
        scores = self._matrix @ query
        top = np.argsort(-scores, kind="stable")[:k]
        usage += Usage(search_hops=1)
        hits = [make_hit(self.chunks[i], scores[i]) for i in top]
        return Retrieval(hits, usage, timings)

    def spec(self) -> dict[str, Any]:
        return {"type": "dense", "embedder": self.embedder.spec()}

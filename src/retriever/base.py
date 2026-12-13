"""The interface every retriever follows.

A retriever is built once over the chunks of one corpus snapshot (`build`) and
then answers questions (`retrieve`). Every retriever returns the same result
types, so swapping methods is a config change, and composite retrievers
(hybrid, rerank, query expansion) can wrap any other retriever.

To add a retriever: subclass `Retriever`, implement `_build`, `_retrieve` and
`spec`, and decorate the class with `@RETRIEVERS.register("<type name>")`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, fields
import time
from typing import Any, ClassVar, Sequence


@dataclass(frozen=True)
class Chunk:
    """One indexed passage. `source_key` + `locator` identify the evidence for citations."""

    chunk_id: int
    source_key: str
    kind: str  # slides | transcript | edstem
    title: str
    uri: str
    locator: str  # page, timestamp range, or post ID
    ordinal: int
    body: str


@dataclass
class Usage:
    """Resources one build or one retrieval used. Composite retrievers add up
    their children's usage, so top-level numbers cover the whole call."""

    search_hops: int = 0  # retrieval calls against an index (the README's definition)
    llm_calls: int = 0
    embedding_tokens: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    cost_usd: float = 0.0

    def __iadd__(self, other: Usage) -> Usage:
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))
        return self


@dataclass
class Retrieval:
    """Result of one `retrieve` call.

    hits: best first. Each hit has every `Chunk` field plus `score` (higher is
        better; scales differ between methods) and `rank` (1-based). Methods may
        add fields, e.g. `ranks` (hybrid) or `base_rank` (rerank).
    timings_ms: always `total` (wall clock) and `cpu`; composites add one entry
        per step or child, e.g. `bm25`, `dense`, `llm`, `rerank`.
    details: method-specific data worth logging, e.g. generated queries.
    """

    hits: list[dict[str, Any]]
    usage: Usage = field(default_factory=Usage)
    timings_ms: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class BuildReport:
    """Result of one `build` call: chunks indexed, resources used and wall time."""

    chunks: int
    usage: Usage  # e.g. embedding tokens and cost for indexing; zero when loaded from cache
    wall_ms: float


class Retriever(ABC):
    """Base class. Subclasses implement the three abstract methods."""

    type_name: ClassVar[str] = ""  # set by @RETRIEVERS.register

    def __init__(self) -> None:
        self._chunks: list[Chunk] | None = None

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> Retriever:
        """Create the retriever from a spec without its "type" key."""
        return cls(**spec)

    # Public API: the same for every retriever.

    def build(self, chunks: Sequence[Chunk]) -> BuildReport:
        """Index the chunks of one corpus. Call once before retrieve()."""
        chunks = list(chunks)
        if not chunks:
            raise ValueError("Cannot build a retriever over zero chunks")
        start = time.perf_counter()
        usage = self._build(chunks) or Usage()
        self._chunks = chunks
        return BuildReport(len(chunks), usage, (time.perf_counter() - start) * 1000)

    def retrieve(self, question: str, k: int) -> Retrieval:
        """The top k hits for a question, ranked from 1, with usage and timings."""
        if k < 1:
            raise ValueError("k must be positive")
        if self._chunks is None:
            raise RuntimeError(f"{self.type_name}: call build() before retrieve()")
        wall, cpu = time.perf_counter(), time.process_time()
        result = self._retrieve(question, k)
        result.hits = result.hits[:k]
        for rank, hit in enumerate(result.hits, 1):
            hit["rank"] = rank
        result.timings_ms["total"] = (time.perf_counter() - wall) * 1000
        result.timings_ms["cpu"] = (time.process_time() - cpu) * 1000
        return result

    @property
    def chunks(self) -> list[Chunk]:
        """The chunks given to build()."""
        if self._chunks is None:
            raise RuntimeError(f"{self.type_name}: call build() first")
        return self._chunks

    # Implemented by each retriever.

    @abstractmethod
    def _build(self, chunks: list[Chunk]) -> Usage | None:
        """Index the chunks. Return the resources used, if any."""

    @abstractmethod
    def _retrieve(self, question: str, k: int) -> Retrieval:
        """Return at least the top k hits, best first. The base class trims to k,
        numbers the ranks and adds total and cpu timings."""

    @abstractmethod
    def spec(self) -> dict[str, Any]:
        """The config that recreates this retriever via create_retriever().
        Log it with every run so results can be traced to a configuration."""


def make_hit(chunk: Chunk, score: float, **extra: Any) -> dict[str, Any]:
    """A hit dict: the chunk's fields, its score and any method-specific extras."""
    return {**asdict(chunk), "score": float(score), **extra}


def chunk_fields(hit: dict[str, Any]) -> dict[str, Any]:
    """Copy of a hit without the fields a retriever added, for re-scoring."""
    names = {f.name for f in fields(Chunk)}
    return {key: value for key, value in hit.items() if key in names}


def timed(timings: dict[str, float], key: str):
    """Context manager that adds the elapsed milliseconds to timings[key]."""
    return _Timer(timings, key)


class _Timer:
    """The context manager behind timed()."""

    def __init__(self, timings: dict[str, float], key: str):
        self.timings, self.key = timings, key

    def __enter__(self):
        self.start = time.perf_counter()

    def __exit__(self, *exc):
        elapsed = (time.perf_counter() - self.start) * 1000
        self.timings[self.key] = self.timings.get(self.key, 0.0) + elapsed

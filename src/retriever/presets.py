"""Named configurations for the retrievers in the plan (R0-R6).

Any preset can be copied and edited as a JSON spec, e.g. to swap the embedding
model or reranker, without touching code.
"""

from __future__ import annotations

import copy
from typing import Any

BM25 = {"type": "bm25"}
DENSE_LOCAL = {"type": "dense", "embedder": {"type": "local", "model": "BAAI/bge-small-en-v1.5"}}
# OpenAI models come from [openai] in config.toml, or OPENAI_EMBEDDING_MODEL / OPENAI_MODEL (defaults
# text-embedding-3-small / gpt-4.1-mini). spec() records the model actually used.
DENSE_OPENAI = {"type": "dense", "embedder": {"type": "openai"}}
HYBRID = {"type": "hybrid", "retrievers": [BM25, DENSE_LOCAL]}
CROSS_ENCODER = {"type": "cross_encoder", "model": "cross-encoder/ms-marco-MiniLM-L-6-v2"}
CHAT = {"type": "openai"}

PRESETS: dict[str, dict[str, Any]] = {
    "bm25": BM25,                                                                    # R0
    "dense-local": DENSE_LOCAL,                                                      # R1
    "dense-openai": DENSE_OPENAI,                                                    # R2
    "hybrid": HYBRID,                                                                # R3
    "hybrid-rerank": {"type": "rerank", "base": HYBRID, "reranker": CROSS_ENCODER},  # R4
    "multi-query": {"type": "multi_query", "base": HYBRID, "llm": CHAT, "n": 3},     # R5
    "hyde": {"type": "hyde", "base": DENSE_LOCAL, "llm": CHAT},                      # R6
}

# Presets that send data to OpenAI and need OPENAI_API_KEY.
NEEDS_OPENAI = {"dense-openai", "multi-query", "hyde"}


def get_preset(name: str) -> dict[str, Any]:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(PRESETS)}")
    return copy.deepcopy(PRESETS[name])

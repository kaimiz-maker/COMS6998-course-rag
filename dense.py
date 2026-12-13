"""Local MiniLM embeddings and reciprocal rank fusion."""

from pathlib import Path
import re
from tempfile import NamedTemporaryFile


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
MODEL_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
]
MAX_TOKENS = 256
BATCH_SIZE = 32
RRF_CONSTANT = 60
RRF_DEPTH = 50


def reciprocal_rank_fusion(rankings, limit):
    """Merge ranked hit lists: each hit scores the sum of 1 / (RRF_CONSTANT + rank) over the
    lists that contain it. Returns the best `limit` hits."""
    scores = {}
    hits = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            key = (hit["source_key"], hit["ordinal"])
            hits[key] = hit
            scores[key] = scores.get(key, 0) + 1 / (RRF_CONSTANT + rank)
    return [hits[key] for key in sorted(scores, key=lambda key: (-scores[key], key))[:limit]]


def download_model(model_cache, snapshot_download, not_cached_error):
    """The local path of the pinned MiniLM model, downloaded on first use."""
    try:
        return snapshot_download(
            MODEL_ID, revision=REVISION, cache_dir=model_cache, local_files_only=True
        )
    except not_cached_error:
        return snapshot_download(
            MODEL_ID, revision=REVISION, cache_dir=model_cache, allow_patterns=MODEL_FILES
        )


class DenseIndex:
    """MiniLM embeddings of every chunk of one corpus, searched by cosine similarity.
    The vectors are cached in `cache`, so a corpus is embedded only once."""

    def __init__(self, db, corpus, cache):
        try:
            import numpy as np
            import torch
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ValueError(
                "Dense retrieval requires dependencies in requirements-dense.txt"
            ) from exc
        cache = Path(cache).resolve()
        model_path = download_model(cache / "models", snapshot_download, LocalEntryNotFoundError)
        from settings import torch_device

        self.np = np
        self.torch = torch
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        # [hardware] device in config.toml.
        self.device = torch_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(
                model_path,
                local_files_only=True,
                use_safetensors=True,
            )
            .to(self.device)
            .eval()
        )
        self.hits = [
            dict(row)
            for row in db.execute(
                """
            SELECT c.source_key, c.locator, c.ordinal, s.title, s.uri, c.body
            FROM chunks c
            JOIN sources s ON s.corpus_id = c.corpus_id AND s.source_key = c.source_key
            WHERE c.corpus_id = ? ORDER BY c.source_key, c.ordinal
        """,
                (corpus,),
            )
        ]
        if not self.hits:
            raise ValueError("Cannot index a corpus with no chunks")
        self.vectors = self.load_vectors(cache / f"{corpus}-{REVISION}-v1.npy")

    def load_vectors(self, path):
        """The chunk vectors from the cache file, or freshly embedded and saved to it when
        the file is missing or doesn't match the corpus."""
        np = self.np
        try:
            vectors = np.load(path, allow_pickle=False)
            if vectors.shape != (len(self.hits), self.model.config.hidden_size):
                raise ValueError("Unexpected embedding cache shape")
            return vectors
        except (OSError, ValueError, EOFError):
            pass
        texts = [hit["body"] for hit in self.hits]
        vectors = np.concatenate(
            [
                self.encode(texts[start : start + BATCH_SIZE])
                for start in range(0, len(texts), BATCH_SIZE)
            ]
        )
        # Write to a temporary file and rename it, so a crash never leaves a partial cache.
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.save(stream, vectors, allow_pickle=False)
                stream.close()
                temporary.replace(path)
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)
        return vectors

    def encode(self, texts):
        """Mean-pooled, unit-length MiniLM embeddings of the texts, as a numpy matrix."""
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
        ).to(self.device)
        with self.torch.inference_mode():
            states = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return self.torch.nn.functional.normalize(pooled, dim=1).float().cpu().numpy()

    def search(self, question, limit):
        """The `limit` chunks most similar to the question, best first."""
        if limit < 1:
            raise ValueError("top-k must be positive")
        if not re.search(r"[^\W_]", question):
            return []
        scores = (self.vectors * self.encode([question])[0]).sum(axis=1)
        ranking = self.np.argsort(-scores, kind="stable")[:limit]
        return [self.hits[index] for index in ranking]

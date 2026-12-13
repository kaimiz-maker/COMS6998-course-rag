"""Swappable building blocks used by retrievers: embedders, rerankers, LLMs.

Each family has one small interface, so a new model or provider is one class:

    embedder.embed_documents(texts) -> (matrix of unit vectors, Usage)
    embedder.embed_query(text)      -> (unit vector, Usage)
    reranker.score(query, texts)    -> (list of relevance scores, Usage)
    llm.complete(system, user, json_mode=False) -> (text, Usage)

Components may also define load(); retrievers call it during build() so that
retrieval timings never include model loading. Local models are imported only
when loaded, so BM25-only use doesn't import torch.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import threading
from typing import Any

import numpy as np

from . import openai_api
from .base import Usage
from .registry import EMBEDDERS, LLMS, RERANKERS

# Some embedding models expect an instruction or prefix; without it, retrieval
# quality drops noticeably. (query prefix, document prefix)
EMBEDDING_PREFIXES = {
    "BAAI/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "BAAI/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "BAAI/bge-large-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "intfloat/e5-small-v2": ("query: ", "passage: "),
    "intfloat/e5-base-v2": ("query: ", "passage: "),
}


_LOADED_MODELS: dict[tuple, Any] = {}


def _device(device: str | None) -> str:
    """A component's device: its spec's `device`, else [hardware] device in config.toml
    (exported as COURSE_RAG_DEVICE), else auto (CUDA when available)."""
    # The project root's settings.py.
    from settings import torch_device

    return torch_device(device)


def _shared_model(kind: str, name: str, device: str | None, factory):
    """Load each local model once per process, even when several retrievers use it."""
    key = (kind, name, device)
    if key not in _LOADED_MODELS:
        _LOADED_MODELS[key] = factory()
    return _LOADED_MODELS[key]


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, so dot products are cosine similarities."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


@EMBEDDERS.register("local")
class LocalEmbedder:
    """Any sentence-transformers model from Hugging Face, run on this machine. Free; no data leaves it."""

    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str | None = None,
        doc_prefix: str | None = None,
        batch_size: int = 32,
        device: str | None = None,
    ):
        default_query, default_doc = EMBEDDING_PREFIXES.get(model, ("", ""))
        self.model = model
        self.query_prefix = default_query if query_prefix is None else query_prefix
        self.doc_prefix = default_doc if doc_prefix is None else doc_prefix
        self.batch_size = batch_size
        self.device = device
        self._model = None

    def load(self):
        """Load the model now, so the first query's latency doesn't include loading."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            device = _device(self.device)
            self._model = _shared_model(
                "embedder",
                self.model,
                device,
                lambda: SentenceTransformer(self.model, device=device),
            )
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.load().encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 500,
        )
        return _unit_rows(vectors)

    def embed_documents(self, texts: list[str]) -> tuple[np.ndarray, Usage]:
        return self._encode([self.doc_prefix + text for text in texts]), Usage()

    def embed_query(self, text: str) -> tuple[np.ndarray, Usage]:
        return self._encode([self.query_prefix + text])[0], Usage()

    def spec(self) -> dict[str, Any]:
        return {
            "type": "local",
            "model": self.model,
            "query_prefix": self.query_prefix,
            "doc_prefix": self.doc_prefix,
        }


@EMBEDDERS.register("openai")
class OpenAIEmbedder:
    """OpenAI embeddings API. Paid, and sends chunk text to OpenAI."""

    def __init__(
        self,
        model: str | None = None,
        price_per_1m_tokens: float | None = None,
        dimensions: int | None = None,
        batch_size: int = 256,
    ):
        model = (
            model
            or os.environ.get("OPENAI_EMBEDDING_MODEL", "").strip()
            or "text-embedding-3-small"
        )
        if price_per_1m_tokens is None:
            if model not in openai_api.EMBEDDING_PRICES:
                raise ValueError(
                    f"No known price for {model}; pass price_per_1m_tokens in the spec"
                )
            price_per_1m_tokens = openai_api.EMBEDDING_PRICES[model]
        self.model = model
        self.price = price_per_1m_tokens
        self.dimensions = dimensions
        self.batch_size = batch_size

    def _embed(self, texts: list[str]) -> tuple[np.ndarray, Usage]:
        vectors, usage = [], Usage()
        for start in range(0, len(texts), self.batch_size):
            payload: dict[str, Any] = {
                "model": self.model,
                "input": texts[start : start + self.batch_size],
            }
            if self.dimensions:
                payload["dimensions"] = self.dimensions
            response = openai_api.post("embeddings", payload)
            vectors += [
                item["embedding"] for item in sorted(response["data"], key=lambda d: d["index"])
            ]
            tokens = response["usage"]["total_tokens"]
            usage += Usage(embedding_tokens=tokens, cost_usd=tokens * self.price / 1e6)
        return _unit_rows(np.array(vectors)), usage

    def embed_documents(self, texts: list[str]) -> tuple[np.ndarray, Usage]:
        # The API rejects empty strings.
        return self._embed([text if text.strip() else " " for text in texts])

    def embed_query(self, text: str) -> tuple[np.ndarray, Usage]:
        matrix, usage = self._embed([text if text.strip() else " "])
        return matrix[0], usage

    def spec(self) -> dict[str, Any]:
        spec = {"type": "openai", "model": self.model, "price_per_1m_tokens": self.price}
        if self.dimensions:
            spec["dimensions"] = self.dimensions
        return spec


@RERANKERS.register("cross_encoder")
class CrossEncoderReranker:
    """A sentence-transformers cross-encoder: reads (question, passage) together, so it
    is more accurate than embeddings but too slow to run over the whole corpus."""

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
        max_length: int = 512,
        device: str | None = None,
    ):
        self.model = model
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self._model = None

    def load(self):
        """Load the model now, so the first query's latency doesn't include loading."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            device = _device(self.device)
            self._model = _shared_model(
                "cross_encoder",
                f"{self.model}@{self.max_length}",
                device,
                lambda: CrossEncoder(self.model, max_length=self.max_length, device=device),
            )
        return self._model

    def score(self, query: str, texts: list[str]) -> tuple[list[float], Usage]:
        if not texts:
            return [], Usage()
        scores = self.load().predict(
            [(query, text) for text in texts], batch_size=self.batch_size, show_progress_bar=False
        )
        return [float(score) for score in np.asarray(scores).reshape(-1)], Usage()

    def spec(self) -> dict[str, Any]:
        return {"type": "cross_encoder", "model": self.model, "max_length": self.max_length}


# The default local chat model, pinned like local_tutor.py's base model and cached in
# the same folder, so the website's QLoRA mode and this component share one download.
QWEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_CACHE = Path(__file__).resolve().parents[2] / ".rag-cache" / "models"


@LLMS.register("local")
class LocalChat:
    """A Hugging Face chat model (default Qwen2.5-0.5B-Instruct) run on this machine with
    transformers. Free, and no data leaves the machine. Greedy decoding, so answers repeat
    exactly. json_mode is ignored: small local models don't support constrained JSON."""

    def __init__(
        self,
        model: str = QWEN_MODEL,
        revision: str | None = None,
        max_new_tokens: int = 192,
        device: str | None = None,
    ):
        self.model = model
        self.revision = revision or (QWEN_REVISION if model == QWEN_MODEL else None)
        self.max_new_tokens = max_new_tokens
        self.device = device
        self._model = None

    def load(self):
        """Download the model on first use, then load it once per process."""
        if self._model is None:
            device = _device(self.device)
            self._model = _shared_model(
                "llm", f"{self.model}@{self.revision}", device, lambda: self._load(device)
            )
        return self._model

    def _load(self, device: str):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # The project root's settings.py.
        from settings import torch_dtype

        options = {
            "repo_id": self.model,
            "revision": self.revision,
            "cache_dir": MODEL_CACHE,
            "allow_patterns": ["*.json", "*.safetensors", "*.txt", "*.model"],
        }
        try:
            path = snapshot_download(**options, local_files_only=True)
        except Exception:
            # Not cached yet; the exception type varies between hub versions.
            path = snapshot_download(**options)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(
            path, use_safetensors=True, dtype=torch_dtype(device)
        ).to(device)
        model.generation_config.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        # One lock per loaded model: the website may call it from several sessions at once.
        return tokenizer, model.eval(), threading.Lock()

    def complete(self, system: str, user: str, json_mode: bool = False) -> tuple[str, Usage]:
        import torch

        tokenizer, model, lock = self.load()
        # enable_thinking=False: Qwen3 and newer otherwise write a <think> block first, which
        # would use up max_new_tokens; chat templates without the switch ignore it.
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with lock, torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        # Drop an empty think block.
        text = re.sub(r"^\s*<think>.*?</think>", "", text, flags=re.S).strip()
        return text, Usage(
            llm_calls=1,
            llm_input_tokens=int(inputs["input_ids"].shape[1]),
            llm_output_tokens=int(new_tokens.shape[0]),
        )

    def spec(self) -> dict[str, Any]:
        spec = {"type": "local", "model": self.model, "max_new_tokens": self.max_new_tokens}
        if self.revision:
            spec["revision"] = self.revision
        return spec


@LLMS.register("openai")
class OpenAIChat:
    """An OpenAI chat model. Paid, and sends the prompt to OpenAI. The model defaults to
    OPENAI_MODEL ([openai] chat_model in config.toml)."""

    def __init__(
        self,
        model: str | None = None,
        input_price_per_1m: float | None = None,
        output_price_per_1m: float | None = None,
        temperature: float | None = 0,
    ):
        model = model or os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4.1-mini"
        if input_price_per_1m is None or output_price_per_1m is None:
            if model not in openai_api.CHAT_PRICES:
                raise ValueError(
                    f"No known price for {model}; pass input_price_per_1m and "
                    "output_price_per_1m in the spec"
                )
            input_price_per_1m, output_price_per_1m = openai_api.CHAT_PRICES[model]
        self.model = model
        self.input_price = input_price_per_1m
        self.output_price = output_price_per_1m
        self.temperature = temperature

    def complete(self, system: str, user: str, json_mode: bool = False) -> tuple[str, Usage]:
        payload: dict[str, Any] = {
            "model": self.model,
            "store": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        response = openai_api.post("chat/completions", payload)
        try:
            text = response["choices"][0]["message"]["content"] or ""
            tokens_in = response["usage"]["prompt_tokens"]
            tokens_out = response["usage"]["completion_tokens"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Unexpected OpenAI chat response") from exc
        cost = (tokens_in * self.input_price + tokens_out * self.output_price) / 1e6
        return text, Usage(
            llm_calls=1, llm_input_tokens=tokens_in, llm_output_tokens=tokens_out, cost_usd=cost
        )

    def spec(self) -> dict[str, Any]:
        return {
            "type": "openai",
            "model": self.model,
            "input_price_per_1m": self.input_price,
            "output_price_per_1m": self.output_price,
            "temperature": self.temperature,
        }

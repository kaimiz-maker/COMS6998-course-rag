"""Tests for src/retriever. Fast and offline: model-based components are
replaced by small stand-ins registered as plug-ins, the same way a new model
would be added. Run from the project root:  python -m unittest tests.test_retrievers
"""

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import rag
from src.retriever import (
    EMBEDDERS,
    LLMS,
    PRESETS,
    RERANKERS,
    Usage,
    create_retriever,
    get_preset,
    load_chunks,
)
from src.retriever.base import Chunk
from src.retriever.composite import reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parents[1]  # project root (this file is in tests/)


@EMBEDDERS.register("test-hash")
class HashEmbedder:
    """Bag-of-words hashed into 64 dimensions: deterministic, no model download."""

    def __init__(self):
        self.document_calls = 0

    def _vector(self, text):
        vector = np.zeros(64, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vector[sum(map(ord, word)) % 64] += 1
        return vector / max(np.linalg.norm(vector), 1e-12)

    def embed_documents(self, texts):
        self.document_calls += 1
        return np.stack([self._vector(t) for t in texts]), Usage(embedding_tokens=len(texts))

    def embed_query(self, text):
        return self._vector(text), Usage(embedding_tokens=1)

    def spec(self):
        return {"type": "test-hash"}


@RERANKERS.register("test-length")
class LengthReranker:
    """Prefers shorter passages, so its order visibly differs from the base order."""

    def score(self, query, texts):
        return [-float(len(text)) for text in texts], Usage()

    def spec(self):
        return {"type": "test-length"}


@LLMS.register("test-llm")
class ScriptedLLM:
    def __init__(self, reply='{"queries": ["ranking function keyword", "term frequency"]}'):
        self.reply = reply

    def complete(self, system, user, json_mode=False):
        return self.reply, Usage(
            llm_calls=1, llm_input_tokens=10, llm_output_tokens=5, cost_usd=0.001
        )

    def spec(self):
        return {"type": "test-llm", "reply": self.reply}


def chunk(i, body, source="lecture-01"):
    return Chunk(i, source, "slides", "Lecture", "", f"p. {i}", i, body)


CHUNKS = [
    chunk(1, "BM25 is a keyword ranking function using term frequency and document length."),
    chunk(2, "Dense retrieval embeds questions and passages as vectors."),
    chunk(3, "Hybrid retrieval combines dense semantic search with sparse keyword search."),
    chunk(4, "Beam search keeps the k most likely partial sequences while decoding."),
    chunk(5, "Prompting can steer a language model without updating its weights."),
]
DENSE = {"type": "dense", "embedder": {"type": "test-hash"}, "cache_dir": None}
SPECS = {
    "bm25": {"type": "bm25"},
    "dense": DENSE,
    "hybrid": {"type": "hybrid", "retrievers": [{"type": "bm25"}, DENSE]},
    "rerank": {"type": "rerank", "base": {"type": "bm25"}, "reranker": {"type": "test-length"}},
    "multi_query": {"type": "multi_query", "base": {"type": "bm25"}, "llm": {"type": "test-llm"}},
    "hyde": {
        "type": "hyde",
        "base": DENSE,
        "include_question": False,
        "llm": {"type": "test-llm", "reply": CHUNKS[3].body},
    },
}


class ContractTest(unittest.TestCase):
    """Every retriever must return the same shape, so they are interchangeable."""

    def test_every_retriever_follows_the_interface(self):
        for name, spec in SPECS.items():
            with self.subTest(name):
                retriever = create_retriever(spec)
                report = retriever.build(CHUNKS)
                self.assertEqual(report.chunks, len(CHUNKS))
                result = retriever.retrieve("What is BM25 keyword ranking?", 3)
                self.assertTrue(1 <= len(result.hits) <= 3)
                self.assertEqual(
                    [hit["rank"] for hit in result.hits], list(range(1, len(result.hits) + 1))
                )
                for hit in result.hits:
                    for key in (
                        "chunk_id",
                        "source_key",
                        "locator",
                        "title",
                        "uri",
                        "ordinal",
                        "body",
                        "score",
                    ):
                        self.assertIn(key, hit)
                self.assertGreaterEqual(result.usage.search_hops, 1)
                self.assertIn("total", result.timings_ms)
                self.assertIn("cpu", result.timings_ms)
                json.dumps(result.hits)  # loggable as-is

    def test_spec_round_trips(self):
        for name, spec in SPECS.items():
            with self.subTest(name):
                built = create_retriever(spec).spec()
                self.assertEqual(create_retriever(built).spec(), built)

    def test_all_presets_construct(self):
        for name in PRESETS:
            with self.subTest(name):
                self.assertEqual(create_retriever(name).spec()["type"], get_preset(name)["type"])

    def test_errors(self):
        retriever = create_retriever("bm25")
        with self.assertRaisesRegex(RuntimeError, "build"):
            retriever.retrieve("x", 3)
        retriever.build(CHUNKS)
        with self.assertRaisesRegex(ValueError, "positive"):
            retriever.retrieve("x", 0)
        with self.assertRaisesRegex(ValueError, "Unknown retriever type"):
            create_retriever({"type": "nope"})
        with self.assertRaisesRegex(ValueError, "zero chunks"):
            create_retriever("bm25").build([])


class MethodTest(unittest.TestCase):
    def test_bm25_matches_rag_search(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            closing(sqlite3.connect(Path(directory) / "t.db")) as db,
        ):
            db.row_factory = sqlite3.Row
            db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
            records = [
                json.loads(line)
                for line in (ROOT / "examples/sources.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            corpus = rag.ingest(db, records, 12, 2)
            rag.prepare_search(db, corpus)
            retriever = create_retriever("bm25")
            retriever.build(load_chunks(db, corpus))
            for question in [
                "What is BM25?",
                "hybrid dense sparse search",
                "retrieval recall",
                "???",
            ]:
                expected = [
                    (h["source_key"], h["locator"], h["ordinal"])
                    for h in rag.search(db, question, 5)
                ]
                got = [
                    (h["source_key"], h["locator"], h["ordinal"])
                    for h in retriever.retrieve(question, 5).hits
                ]
                self.assertEqual(got, expected, question)

    def test_reciprocal_rank_fusion(self):
        a, b, c = ({"chunk_id": i, "body": str(i)} for i in (1, 2, 3))
        fused = reciprocal_rank_fusion([("x", [a, b]), ("y", [b, c])], rrf_k=60)
        self.assertEqual([hit["chunk_id"] for hit in fused], [2, 1, 3])  # 2 is in both lists
        self.assertAlmostEqual(fused[0]["score"], 1 / 62 + 1 / 61)
        self.assertEqual(fused[0]["ranks"], {"x": 2, "y": 1})

    def test_hybrid_adds_up_children(self):
        retriever = create_retriever(SPECS["hybrid"])
        retriever.build(CHUNKS)
        result = retriever.retrieve("keyword ranking", 3)
        self.assertEqual(result.usage.search_hops, 2)
        self.assertIn("bm25", result.timings_ms)
        self.assertIn("dense", result.timings_ms)
        self.assertIn("ranks", result.hits[0])

    def test_rerank_reorders_candidates(self):
        retriever = create_retriever(SPECS["rerank"])
        retriever.build(CHUNKS)
        hits = retriever.retrieve("retrieval search keyword", 3).hits
        lengths = [len(hit["body"]) for hit in hits]
        self.assertEqual(lengths, sorted(lengths))
        self.assertIn("base_rank", hits[0])

    def test_multi_query_counts_every_search_and_falls_back(self):
        retriever = create_retriever(SPECS["multi_query"])
        retriever.build(CHUNKS)
        result = retriever.retrieve("What is BM25?", 3)
        self.assertEqual(result.details["queries"][0], "What is BM25?")
        self.assertEqual(result.usage.search_hops, 3)  # original + 2 generated
        self.assertEqual(result.usage.llm_calls, 1)
        broken = create_retriever(
            {**SPECS["multi_query"], "llm": {"type": "test-llm", "reply": "not json"}}
        )
        broken.build(CHUNKS)
        result = broken.retrieve("What is BM25?", 3)
        self.assertEqual(result.details["queries"], ["What is BM25?"])
        self.assertIn("warning", result.details)

    def test_hyde_searches_with_generated_passage(self):
        retriever = create_retriever(SPECS["hyde"])
        retriever.build(CHUNKS)
        result = retriever.retrieve("How do we decode?", 1)
        self.assertEqual(result.details["hypothetical_document"], CHUNKS[3].body)
        self.assertEqual(result.hits[0]["chunk_id"], 4)
        self.assertAlmostEqual(result.usage.cost_usd, 0.001)

    def test_dense_cache_skips_reembedding(self):
        with tempfile.TemporaryDirectory() as directory:
            spec = {**DENSE, "cache_dir": directory}
            first = create_retriever(spec)
            self.assertEqual(first.build(CHUNKS).usage.embedding_tokens, len(CHUNKS))
            second = create_retriever(spec)
            self.assertEqual(second.build(CHUNKS).usage.embedding_tokens, 0)
            self.assertEqual(second.embedder.document_calls, 0)
            question = "dense vectors"
            self.assertEqual(
                [h["chunk_id"] for h in first.retrieve(question, 3).hits],
                [h["chunk_id"] for h in second.retrieve(question, 3).hits],
            )

    def test_openai_components_need_known_price(self):
        with self.assertRaisesRegex(ValueError, "price"):
            create_retriever(
                {"type": "dense", "embedder": {"type": "openai", "model": "some-new-model"}}
            )
        spec = {"type": "openai", "model": "some-new-model", "price_per_1m_tokens": 0.05}
        self.assertEqual(create_retriever({"type": "dense", "embedder": spec}).embedder.price, 0.05)


class PipelineTest(unittest.TestCase):
    """src/retriever plugged into rag.py's ask/evaluate and CLI."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.database = Path(self.directory.name) / "course.db"
        with closing(sqlite3.connect(self.database)) as db:
            db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
            records = rag.read_jsonl(ROOT / "examples/sources.jsonl")
            self.corpus = rag.ingest(db, records, 180, 30)

    def tearDown(self):
        self.directory.cleanup()

    def test_evaluate_logs_real_usage_and_spec(self):
        from src.retriever.pipeline import build_pipeline_retriever

        spec_file = Path(self.directory.name) / "hash-hybrid.json"
        spec_file.write_text(json.dumps(SPECS["hybrid"]), encoding="utf-8")
        with closing(sqlite3.connect(self.database)) as db:
            db.row_factory = sqlite3.Row
            retrieve = build_pipeline_retriever(db, self.corpus, str(spec_file))
            cases = rag.read_jsonl(ROOT / "examples/eval.jsonl")
            result = rag.evaluate(
                db, self.corpus, cases, "dev", 5, retrieve, retrieve.name, 0, retrieve.config()
            )
            self.assertEqual(result["retrieval"], "hash-hybrid")
            config = json.loads(
                db.execute(
                    "SELECT config_json FROM runs WHERE id=?", (result["run_id"],)
                ).fetchone()[0]
            )
            self.assertEqual(config["architecture"], "src.retriever")
            self.assertEqual(config["retriever"]["type"], "hybrid")
            self.assertNotIn("embedding_model", config)  # MiniLM details belong to --retrieval only
            hops = [
                row[0]
                for row in db.execute(
                    "SELECT search_hops FROM results WHERE run_id=?", (result["run_id"],)
                )
            ]
            self.assertEqual(hops, [2] * len(hops))  # bm25 + dense per question

    def test_cli_retriever_flag(self):
        def run(*args, check=True):
            done = subprocess.run(
                [sys.executable, "rag.py", "--db", str(self.database), *args],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=check,
            )
            return json.loads(done.stdout) if check else done

        default = run("search", "What is BM25?", "--corpus", self.corpus)
        plugged = run("search", "What is BM25?", "--corpus", self.corpus, "--retriever", "bm25")
        self.assertEqual(
            [(h["source_key"], h["locator"]) for h in plugged],
            [(h["source_key"], h["locator"]) for h in default],
        )
        answer = run("ask", "What is BM25?", "--corpus", self.corpus, "--retriever", "bm25")
        self.assertEqual(answer["route"], "answer")
        result = run(
            "eval",
            str(ROOT / "examples/eval.jsonl"),
            "--corpus",
            self.corpus,
            "--retriever",
            "bm25",
        )
        self.assertEqual(result["evidence_hit_at_k"], 1.0)
        both = run(
            "search",
            "x",
            "--corpus",
            self.corpus,
            "--retriever",
            "bm25",
            "--retrieval",
            "dense",
            check=False,
        )
        self.assertNotEqual(both.returncode, 0)
        self.assertIn("not both", both.stderr)


if __name__ == "__main__":
    unittest.main()

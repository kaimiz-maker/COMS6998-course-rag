"""Tests for generation.py and experiments.py: prompts, reply parsing, chunk sizes and the
evaluation grid. Offline: the models are scripted stand-ins and the data is fictional.
Run from the project root:  python -m unittest tests.test_experiments
"""

from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import experiments
from generation import PROMPTS, Generator, model_spec, parse_reply, render
import rag
from src.retriever import LLMS, Usage
from tests import test_retrievers  # noqa: F401  (registers the test-hash embedder)

ROOT = Path(__file__).resolve().parents[1]  # project root (this file is in tests/)


@LLMS.register("test-tutor")
class ScriptedTutor:
    """Answers questions about BM25 with its scripted reply; replies INSUFFICIENT to the rest."""

    calls = 0

    def __init__(self, reply="BM25 ranks passages by keyword matches [1]."):
        self.reply = reply

    def complete(self, system, user, json_mode=False):
        ScriptedTutor.calls += 1
        question = user.splitlines()[0]
        reply = self.reply if "bm25" in question.lower() else "INSUFFICIENT"
        return reply, Usage(
            llm_calls=1, llm_input_tokens=len(user.split()), llm_output_tokens=8, cost_usd=0.0001
        )

    def spec(self):
        return {"type": "test-tutor", "reply": self.reply}


class GenerationTest(unittest.TestCase):
    def test_every_prompt_states_the_reply_contract(self):
        for name, prompt in PROMPTS.items():
            with self.subTest(name):
                self.assertIn("INSUFFICIENT", prompt)
                self.assertIn("[1]", prompt)

    def test_parse_reply(self):
        self.assertEqual(parse_reply("INSUFFICIENT"), {"route": "abstain"})
        self.assertEqual(parse_reply(" insufficient."), {"route": "abstain"})
        self.assertEqual(parse_reply(""), {"route": "abstain"})
        self.assertEqual(
            parse_reply("The excerpts don't cover this [1]. INSUFFICIENT"), {"route": "abstain"}
        )
        self.assertEqual(parse_reply("Not insufficient: it works [1].")["route"], "answer")
        self.assertEqual(
            parse_reply("A [2] and B [1][2]."),
            {"route": "answer", "answer": "A [2] and B [1][2].", "citation_ids": [2, 1]},
        )
        self.assertEqual(parse_reply("No markers.")["citation_ids"], [])

    def test_model_names(self):
        self.assertEqual(
            model_spec("qwen"), {"type": "local", "model": "Qwen/Qwen2.5-0.5B-Instruct"}
        )
        self.assertEqual(
            model_spec("qwen:Qwen/Qwen2.5-1.5B-Instruct")["model"], "Qwen/Qwen2.5-1.5B-Instruct"
        )
        self.assertEqual(model_spec("openai"), {"type": "openai"})
        self.assertEqual(
            model_spec("openai:gpt-4o-mini"), {"type": "openai", "model": "gpt-4o-mini"}
        )
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            model_spec("llama")
        with self.assertRaisesRegex(ValueError, "Unknown prompt"):
            Generator({"type": "test-tutor"}, "nope")

    def test_local_model_spec_pins_the_default_revision(self):
        self.assertIn("revision", LLMS.create(model_spec("qwen")).spec())
        self.assertNotIn(
            "revision", LLMS.create(model_spec("qwen:Qwen/Qwen2.5-1.5B-Instruct")).spec()
        )

    def test_generator_answers_through_ask(self):
        sources = [
            {
                "source_key": "lecture-03",
                "locator": "p. 7",
                "title": "",
                "uri": "",
                "body": "BM25 ranks passages.",
            }
        ]
        self.assertIn(
            "[1] BM25 ranks passages.", render("What is BM25?", [{"id": 1, **sources[0]}])
        )
        generator = Generator({"type": "test-tutor"}, "grounded")
        result = rag.ask(
            None, "What is BM25?", 5, retrieve=lambda q, k: sources, generator=generator
        )
        self.assertEqual((result["route"], result["citations"][0]["locator"]), ("answer", "p. 7"))
        self.assertEqual(generator.last["usage"].llm_calls, 1)
        self.assertGreaterEqual(generator.last["wall_ms"], 0)
        self.assertEqual(generator.spec()["prompt"], "grounded")


class ChunkingTest(unittest.TestCase):
    def test_presets(self):
        self.assertEqual(rag.chunking("default"), rag.Chunking("default", 180, 30, 140, 90))
        self.assertEqual(rag.chunking("512"), rag.Chunking("512", 512, 64, 512, 329))
        for bad in ("big", "0", "-1"):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "Chunk size"):
                rag.chunking(bad)

    def test_caption_windows_follow_the_word_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            cues = [
                {
                    "start": f"00:00:{i:02d},000",
                    "end": f"00:00:{i + 1:02d},000",
                    "start_seconds": i,
                    "end_seconds": i + 1,
                    "text": "one two three four five",
                }
                for i in range(10)
            ]
            (Path(directory) / "v.json").write_text(
                json.dumps({"source_key": "v", "date": "2099-01-01", "uri": "", "captions": cues}),
                encoding="utf-8",
            )
            segments = lambda words: next(rag.caption_sources(Path(directory), words))["segments"]
            self.assertEqual(len(segments(140)), 1)  # 50 words fit the default window
            self.assertEqual(len(segments(10)), 5)
            self.assertEqual(segments(10)[0]["locator"], "00:00:00,000–00:00:02,000")
            with self.assertRaisesRegex(ValueError, "positive"):
                segments(0)


class GridTest(unittest.TestCase):
    """The whole grid on the fictional example course."""

    def run_grid(self, out=None, **overrides):
        options = dict(
            split="dev",
            top_k=3,
            chunk_names=["default", "12"],
            retrievers=[
                ("bm25", {"type": "bm25"}),
                ("rag:bm25", None),
                (
                    "multi-query",
                    {"type": "multi_query", "base": {"type": "bm25"}, "llm": {"type": "test-llm"}},
                ),
            ],
            models=[("extractive", None), ("tutor", {"type": "test-tutor"})],
            prompts=["concise", "few-shot"],
            materials=[ROOT / "examples/sources.jsonl"],
            out=out,
            log=lambda line: None,
        )
        options.update(overrides)
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
            cases = rag.read_jsonl(ROOT / "examples/eval.jsonl")
            return experiments.run_grid(db, cases, **options)

    def test_grid_measures_every_configuration(self):
        ScriptedTutor.calls = 0
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "config.json").write_text('{"configurations": {}}', encoding="utf-8")
            summaries = self.run_grid(out)
            # 2 chunk sizes x 3 retrievers x (extractive + 2 prompts)
            self.assertEqual(len(summaries), 18)
            self.assertEqual(len({s["config"] for s in summaries}), 18)
            records = [
                json.loads(line)
                for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(records), 18 * 3)  # 3 dev questions
            with open(out / "summary.csv", encoding="utf-8") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 18)
            self.assertEqual(
                len(json.loads((out / "config.json").read_text())["configurations"]), 18
            )

        by_config = {s["config"]: s for s in summaries}
        default = by_config["default|bm25|tutor|concise"]
        self.assertEqual((default["context_hit_at_k"], default["route_accuracy"]), (1.0, 1.0))
        self.assertEqual(default["citation_precision"], 1.0)
        self.assertGreater(default["reference_f1"], 0)
        self.assertEqual(default["search_hops_mean"], 1)
        self.assertEqual(default["llm_calls_mean"], 1)
        self.assertGreater(default["input_tokens_mean"], 0)
        self.assertGreater(by_config["12|bm25|tutor|concise"]["chunks"], default["chunks"])
        self.assertEqual(by_config["default|rag:bm25|extractive|-"]["context_hit_at_k"], 1.0)
        extractive = by_config["default|bm25|extractive|-"]
        self.assertIsNone(extractive["generation_ms_p50"])
        self.assertEqual(extractive["cost_usd_total"], 0)
        multi = by_config["default|multi-query|tutor|concise"]
        self.assertEqual(multi["search_hops_mean"], 3)  # original question + 2 generated queries
        self.assertEqual(multi["llm_calls_mean"], 2)  # query rewriting + answer

        bm25 = [r for r in records if r["config"] == "default|bm25|tutor|concise"]
        hint = next(r for r in bm25 if r["expected_route"] == "hint")
        self.assertEqual(
            (hint["route"], hint["retrieved"], hint["search_hops"]), ("hint", False, 0)
        )
        answer = next(r for r in bm25 if r["case_id"] == "dev-01")
        self.assertEqual(answer["citations"], ["lecture-03 | p. 7"])
        self.assertGreaterEqual(answer["e2e_ms"], answer["retrieval_ms"])
        self.assertGreaterEqual(answer["e2e_cpu_ms"], 0)  # Windows counts CPU time in 15.6 ms steps
        # Answer + abstain questions reach the model: 2 per configuration with the tutor.
        self.assertEqual(ScriptedTutor.calls, 2 * 2 * 3 * 2)

    def test_models_read_the_same_cached_retrieval(self):
        test_retrievers.ScriptedLLM.calls = 0
        original = test_retrievers.ScriptedLLM.complete

        def counted(self, system, user, json_mode=False):
            test_retrievers.ScriptedLLM.calls += 1
            return original(self, system, user, json_mode)

        test_retrievers.ScriptedLLM.complete = counted
        try:
            self.run_grid(
                chunk_names=["default"],
                retrievers=[
                    (
                        "multi-query",
                        {
                            "type": "multi_query",
                            "base": {"type": "bm25"},
                            "llm": {"type": "test-llm"},
                        },
                    )
                ],
            )
        finally:
            test_retrievers.ScriptedLLM.complete = original
        # warm-up + one retrieval per question that reaches it (hint doesn't), shared by 3 generators
        self.assertEqual(test_retrievers.ScriptedLLM.calls, 1 + 2)

    def test_invalid_citations_are_recorded(self):
        summaries = self.run_grid(
            chunk_names=["default"],
            retrievers=[("bm25", {"type": "bm25"})],
            models=[("bad", {"type": "test-tutor", "reply": "BM25 [9]."})],
            prompts=["concise"],
        )
        self.assertEqual(summaries[0]["invalid_outputs"], 1)
        self.assertEqual(summaries[0]["answer_rate"], 0)

    def test_openai_detection(self):
        self.assertTrue(experiments.uses_openai(experiments.retriever_spec("multi-query")))
        self.assertTrue(experiments.uses_openai(experiments.retriever_spec("dense-openai")))
        self.assertTrue(experiments.uses_openai(model_spec("openai")))
        self.assertFalse(experiments.uses_openai(experiments.retriever_spec("hybrid-rerank")))
        self.assertFalse(experiments.uses_openai(model_spec("qwen")))
        self.assertIsNone(experiments.retriever_spec("rag:hybrid"))


if __name__ == "__main__":
    unittest.main()

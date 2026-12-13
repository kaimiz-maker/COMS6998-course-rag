import json
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from dense import reciprocal_rank_fusion
from rag import ask, prepare_search

ROOT = Path(__file__).resolve().parents[1]  # project root (this file is in tests/)


class StarterTest(unittest.TestCase):
    def test_definition_prefers_direct_evidence(self):
        transcript = {
            "body": "We will introduce reinforcement learning in this lecture.",
            "locator": "00:01",
        }
        slide = {
            "body": "Reinforcement Learning Agent Objective: maximize reward received "
            "for actions state st action at reward rt Environment",
            "locator": "p. 13",
        }
        with patch("rag.search", return_value=[transcript, slide]):
            result = ask(None, "what is reinforcement learning", 1)
        self.assertIn("maximize reward received for actions", result["answer"])
        self.assertEqual(result["citations"][0]["locator"], "p. 13")

    def test_general_token_answer_requires_tokenization_evidence(self):
        unrelated = {"source_key": "video", "locator": "00:03", "body": "BERT uses a CLS token."}
        supported = {
            "source_key": "slides",
            "locator": "slide 55",
            "body": "Tokenize with BPE and convert into vocab indices.",
        }
        with patch("rag.search", return_value=[unrelated, supported]) as lookup:
            result = ask(None, "what is token", 5)
            self.assertEqual(result["route"], "answer")
            self.assertEqual(result["citations"][0]["locator"], "slide 55")
            self.assertIn("A token is a piece of text", result["answer"])
            self.assertIn("BPE", lookup.call_args.args[1])
            lookup.return_value = [unrelated]
            self.assertEqual(ask(None, "what is token", 5)["route"], "abstain")

    def test_fusion_promotes_shared_hits(self):
        keyword = {"source_key": "slides", "ordinal": 1}
        semantic = {"source_key": "video", "ordinal": 1}
        shared = {"source_key": "video", "ordinal": 2}
        self.assertEqual(
            reciprocal_rank_fusion(([keyword, shared], [semantic, shared]), 3),
            [shared, keyword, semantic],
        )

    def test_generated_citations(self):
        hit = {"source_key": "lecture", "locator": "p. 7", "body": "BM25 ranks keywords."}
        duplicate = {**hit, "locator": "p. 9", "body": "bm25 ranks  keywords."}
        with (
            patch("rag.search", return_value=[hit, duplicate]),
            patch("rag.generate_answer") as generate,
        ):
            generate.return_value = {
                "route": "answer",
                "answer": "BM25 ranks keywords. [1]",
                "citation_ids": [1],
            }
            result = ask(None, "What is BM25?", 5, "test-model")
            self.assertEqual(result["citations"], [{"id": 1, **hit}])
            self.assertEqual(len(generate.call_args.args[1]), 1)
            generate.return_value["citation_ids"] = [2]
            with self.assertRaisesRegex(ValueError, "valid inline citations"):
                ask(None, "What is BM25?", 5, "test-model")

    def test_generated_answer_without_inline_markers(self):
        # A model may list valid citation_ids but leave the [n] markers out of the text.
        hits = [
            {"source_key": "lecture", "locator": f"p. {n}", "body": f"Passage {n} about BM25."}
            for n in (1, 2)
        ]
        with patch("rag.search", return_value=hits), patch("rag.generate_answer") as generate:
            generate.return_value = {
                "route": "answer",
                "answer": "BM25 ranks keywords.",
                "citation_ids": [2, 1],
            }
            result = ask(None, "What is BM25?", 5, "test-model")
            self.assertEqual(result["answer"], "BM25 ranks keywords. [2][1]")
            self.assertEqual([c["locator"] for c in result["citations"]], ["p. 2", "p. 1"])
            self.assertTrue(result["citations_added"])

            generate.return_value = {
                "route": "answer",
                "answer": "Keywords [2].",
                "citation_ids": [1],
            }
            result = ask(None, "What is BM25?", 5, "test-model")  # visible markers decide
            self.assertEqual([c["locator"] for c in result["citations"]], ["p. 2"])
            self.assertNotIn("citations_added", result)

            for bad in (
                {"route": "answer", "answer": "No sources.", "citation_ids": []},
                {"route": "answer", "answer": "Made up [3].", "citation_ids": [3]},
                {"route": "answer", "answer": "Wrong type.", "citation_ids": ["1"]},
                {"route": "answer", "answer": "  ", "citation_ids": [1]},
            ):
                generate.return_value = bad
                with self.assertRaisesRegex(ValueError, "valid inline citations"):
                    ask(None, "What is BM25?", 5, "test-model")

    def test_model_comes_from_env(self):
        import os
        import rag

        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                'OPENAI_MODEL = "gpt-test-from-env"\n# comment = ignored\n', encoding="utf-8"
            )
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OPENAI_MODEL", None)
                self.assertEqual(rag.default_model(), rag.DEFAULT_OPENAI_MODEL)
                rag.load_env(env_file)
                self.assertEqual(rag.default_model(), "gpt-test-from-env")
                os.environ["OPENAI_MODEL"] = "gpt-real-env"
                rag.load_env(env_file)  # a real environment variable wins over .env
                self.assertEqual(rag.default_model(), "gpt-real-env")
                self.assertNotIn("# comment", os.environ)

    def test_caption_import_and_timestamp_citation(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            database = folder / "captions.db"
            video_url = "https://example.org/lecture"
            (folder / "lecture.json").write_text(
                json.dumps(
                    {
                        "source_key": "video-example",
                        "date": "2026-09-11",
                        "uri": video_url,
                        "captions": [
                            {
                                "start": "00:00:01,000",
                                "end": "00:00:03,000",
                                "start_seconds": 1,
                                "end_seconds": 3,
                                "text": "Mixture of experts activates a subset of experts.",
                            },
                            {
                                "start": "00:00:03,500",
                                "end": "00:00:05,000",
                                "start_seconds": 3.5,
                                "end_seconds": 5,
                                "text": "A router selects experts for each token.",
                            },
                            {
                                "start": "00:01:00,000",
                                "end": "00:01:02,000",
                                "start_seconds": 60,
                                "end_seconds": 62,
                                "text": "Next, we introduce the course schedule.",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            def run(*args):
                result = subprocess.run(
                    [sys.executable, "rag.py", "--db", str(database), *args],
                    cwd=ROOT,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return json.loads(result.stdout)

            run("init")
            imported = run("ingest-captions", str(folder))
            self.assertEqual(imported["sources"], 1)
            self.assertEqual(imported["segments"], 2)
            self.assertEqual(run("ingest-captions", str(folder)), imported)
            result = run("ask", "What is mixture of experts?", "--corpus", imported["corpus_id"])
            self.assertEqual(result["route"], "answer")
            self.assertIn("A router selects experts", result["answer"])
            self.assertEqual(result["citations"][0]["locator"], "00:00:01,000\u201300:00:05,000")
            self.assertEqual(result["citations"][0]["uri"], video_url)

            slides = folder / "slides.jsonl"
            slides.write_text(
                json.dumps(
                    {
                        "source_key": "slides-example",
                        "kind": "slides",
                        "title": "Lecture slides",
                        "uri": "",
                        "segments": [
                            {
                                "locator": "slide 8",
                                "text": "Mixture of experts reduces computation per token.",
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            mixed = run("ingest-captions", str(folder), "--materials", str(slides))
            self.assertEqual(mixed["sources"], 2)
            self.assertNotEqual(mixed["corpus_id"], imported["corpus_id"])
            with closing(sqlite3.connect(database)) as db:
                db.row_factory = sqlite3.Row
                prepare_search(db, mixed["corpus_id"])

                def mock_generation(question, sources, model):
                    ids = {source["source_key"]: source["id"] for source in sources}
                    video_id, slide_id = ids["video-example"], ids["slides-example"]
                    return {
                        "route": "answer",
                        "answer": (
                            f"A router selects experts for each token. [{video_id}] "
                            f"This reduces computation per token. [{slide_id}]"
                        ),
                        "citation_ids": [video_id, slide_id],
                    }

                with patch("rag.generate_answer", side_effect=mock_generation):
                    result = ask(
                        db, "How does mixture of experts reduce computation?", 5, "test-model"
                    )
                self.assertEqual(result["route"], "answer")
                self.assertEqual(
                    [item["locator"] for item in result["citations"]],
                    ["00:00:01,000\u201300:00:05,000", "slide 8"],
                )

    def test_cli_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "course.db"

            def run(*args, check=True):
                result = subprocess.run(
                    [sys.executable, "rag.py", "--db", str(database), *args],
                    cwd=ROOT,
                    check=check,
                    capture_output=True,
                    text=True,
                )
                return json.loads(result.stdout) if check else result

            run("init")
            run("init")
            source = "examples/sources.jsonl"
            corpus = run("ingest", source)["corpus_id"]
            self.assertEqual(run("ingest", source)["corpus_id"], corpus)
            version = run("ingest", source, "--chunk-words", "12", "--overlap", "2")
            self.assertNotEqual(version["corpus_id"], corpus)
            hits = run("search", "What is BM25?", "--corpus", corpus)
            self.assertEqual((hits[0]["source_key"], hits[0]["locator"]), ("lecture-03", "p. 7"))
            answer = run("ask", "What is BM25?", "--corpus", corpus)
            self.assertEqual(answer["route"], "answer")
            self.assertIn("[1]", answer["answer"])
            self.assertEqual(answer["citations"][0]["locator"], "p. 7")
            for question, route in [
                ("Give me the final answer to question 3 of the current quiz.", "hint"),
                ("What is the code for the classroom door lock?", "abstain"),
                ("What is the BM25 classroom door lock code?", "abstain"),
            ]:
                result = run("ask", question, "--corpus", corpus)
                self.assertEqual(result["route"], route)
                self.assertEqual(result["citations"], [])
            for split, count in [("dev", 3), ("test", 1)]:
                result = run("eval", "examples/eval.jsonl", "--corpus", corpus, "--split", split)
                self.assertEqual(result["cases"], count)
                self.assertEqual(result["evidence_hit_at_k"], 1.0)
                self.assertEqual(result["evidence_recall_at_k"], 1.0)
            bad = Path(directory) / "invalid.jsonl"
            source_line = (ROOT / source).read_text(encoding="utf-8").splitlines()[0]
            bad.write_text(source_line + "\n{}\n", encoding="utf-8")
            self.assertNotEqual(run("ingest", str(bad), check=False).returncode, 0)
            empty = json.loads(source_line)
            empty["segments"] = []
            bad.write_text(json.dumps(empty) + "\n")
            self.assertNotEqual(run("ingest", str(bad), check=False).returncode, 0)
            with closing(sqlite3.connect(database)) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM corpora").fetchone()[0], 2)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM results").fetchone()[0], 4)
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

import json
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.rag.rag import ask

ROOT = Path(__file__).resolve().parent


class StarterTest(unittest.TestCase):
    def test_generated_citations(self):
        hit = {"source_key": "lecture", "locator": "p. 7", "body": "BM25 ranks keywords."}
        duplicate = {**hit, "locator": "p. 9", "body": "bm25 ranks  keywords."}
        with (patch("src.rag.rag.search", return_value=[hit, duplicate]),
              patch("src.rag.rag.generate_answer") as generate):
            generate.return_value = {
                "route": "answer", "answer": "BM25 ranks keywords. [1]", "citation_ids": [1],
            }
            result = ask(None, "What is BM25?", 5, "test-model")
            self.assertEqual(result["citations"], [{"id": 1, **hit}])
            self.assertEqual(len(generate.call_args.args[1]), 1)
            generate.return_value["citation_ids"] = [2]
            with self.assertRaisesRegex(ValueError, "valid inline citations"):
                ask(None, "What is BM25?", 5, "test-model")

    def test_cli_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "course.db"

            def run(*args, check=True):
                result = subprocess.run(
                    [sys.executable, "-m", "src.rag.rag", "--db", str(database), *args],
                    cwd=ROOT, check=check, capture_output=True, text=True,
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
            bad = Path(directory) / "invalid.jsonl"
            source_line = (ROOT / source).read_text(encoding="utf-8").splitlines()[0]
            bad.write_text(source_line + '\n{}\n', encoding="utf-8")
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

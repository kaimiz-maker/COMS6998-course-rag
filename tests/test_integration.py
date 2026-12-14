"""Integration tests: the README's command-line workflow, the experiment grid with its
analysis, and the website, end to end.

Offline, on the fictional example course in examples/, with real BM25 search and no models.
The website test needs requirements-chat.txt (Streamlit) and is skipped without it.
Run from the project root:  python -m unittest tests.test_integration
"""

from contextlib import closing
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import rag

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
ROUTE_QUESTIONS = {
    "answer": "What is BM25?",
    "hint": "Give me the final answer to question 3 of the current quiz.",
    "abstain": "What is the classroom door code?",
}


class CommandLineWorkflowTest(unittest.TestCase):
    """The demo commands from README "Open the website", run as a user would, in order."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.db = Path(cls.directory.name) / "demo.db"
        cls.run_rag("init")
        cls.corpus = cls.run_rag("ingest", str(EXAMPLES / "sources.jsonl"))["corpus_id"]

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def call_rag(cls, *args):
        """Run rag.py with this test's database; return the finished process."""
        return subprocess.run(
            [sys.executable, str(ROOT / "rag.py"), "--db", str(cls.db), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=ROOT,
            timeout=120,
        )

    @classmethod
    def run_rag(cls, *args):
        """Run rag.py and return its JSON output, failing on a non-zero exit."""
        done = cls.call_rag(*args)
        if done.returncode:
            raise AssertionError(f"rag.py {' '.join(args)} failed: {done.stderr}")
        return json.loads(done.stdout)

    def test_ingesting_again_reuses_the_snapshot(self):
        again = self.run_rag("ingest", str(EXAMPLES / "sources.jsonl"))
        self.assertEqual(again["corpus_id"], self.corpus)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM corpora").fetchone()[0], 1)

    def test_search_ranks_the_matching_slide_first(self):
        hits = self.run_rag("search", "What is BM25?", "--corpus", self.corpus)
        self.assertEqual((hits[0]["source_key"], hits[0]["locator"]), ("lecture-03", "p. 7"))

    def test_ask_takes_each_route(self):
        for route, question in ROUTE_QUESTIONS.items():
            with self.subTest(route=route):
                result = self.run_rag("ask", question, "--corpus", self.corpus)
                self.assertEqual(result["route"], route)
                self.assertEqual(bool(result["citations"]), route == "answer")
        answer = self.run_rag("ask", ROUTE_QUESTIONS["answer"], "--corpus", self.corpus)
        self.assertRegex(answer["answer"], r"\[1\]$")
        self.assertEqual(answer["citations"][0]["source_key"], "lecture-03")

    def test_eval_scores_and_stores_both_splits(self):
        for split in ("dev", "test"):
            with self.subTest(split=split):
                report = self.run_rag(
                    "eval", str(EXAMPLES / "eval.jsonl"), "--corpus", self.corpus, "--split", split
                )
                self.assertEqual(report["evidence_hit_at_k"], 1.0)
                self.assertEqual(report["route_accuracy"], 1.0)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertGreaterEqual(db.execute("SELECT count(*) FROM runs").fetchone()[0], 2)

    def test_mistakes_end_with_a_message_not_a_traceback(self):
        missing = str(Path(self.directory.name) / "missing.jsonl")
        cases = {
            "unknown corpus": (("search", "BM25", "--corpus", "nope"), "Unknown corpus ID"),
            "blank question": (("ask", "   ", "--corpus", self.corpus), "must not be blank"),
            "missing file": (("ingest", missing), "missing.jsonl"),
            "bad top-k": (("search", "BM25", "--corpus", self.corpus, "--top-k", "0"), "top-k"),
        }
        for name, (args, message) in cases.items():
            with self.subTest(name):
                done = self.call_rag(*args)
                self.assertEqual(done.returncode, 1)
                self.assertIn(message, done.stderr)
                self.assertNotIn("Traceback", done.stderr)


class ExperimentAnalysisTest(unittest.TestCase):
    """experiments.py, then analysis/analyze_grid.py on its output, as separate processes."""

    def test_grid_results_become_a_report(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            grid = [
                sys.executable,
                str(ROOT / "experiments.py"),
                "--db",
                str(Path(directory) / "grid.db"),
                "--eval",
                str(EXAMPLES / "eval.jsonl"),
                "--captions",
                "none",
                "--materials",
                str(EXAMPLES / "sources.jsonl"),
                "--chunks",
                "default",
                "12",
                "--retrievers",
                "bm25",
                "rag:bm25",
                "--models",
                "extractive",
                "--out",
                str(run),
            ]
            done = subprocess.run(grid, capture_output=True, text=True, cwd=ROOT, timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(done.stdout)["configurations"], 4)
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(config["environment"]["packages"]["numpy"])
            analysis = [sys.executable, str(ROOT / "analysis" / "analyze_grid.py"), str(run)]
            done = subprocess.run(
                [*analysis, "--no-charts"], capture_output=True, text=True, cwd=ROOT, timeout=120
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            report = (run / "report.md").read_text(encoding="utf-8")
            self.assertIn("4 configurations, 3 questions each", report)
            self.assertIn("| default | 100% (", report)
            self.assertIn("| extractive | `-` | 100% | 100% |", report)
            self.assertIn("## Routing errors", report)


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "needs requirements-chat.txt")
class WebsiteTest(unittest.TestCase):
    """app.py through Streamlit's test runner: the three demo questions with local evidence
    and BM25, on a database built from the fictional examples."""

    SCRIPT = """
import sys
from pathlib import Path
sys.path.insert(0, {root!r})
import app
app.available_corpora = lambda: {{"Demo · fictional course": (Path({db!r}), {corpus!r})}}
app.main()
"""

    def setUp(self):
        from streamlit.testing.v1 import AppTest

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        db_path = Path(directory.name) / "website.db"
        with closing(sqlite3.connect(db_path)) as db:
            db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
            corpus = rag.ingest(db, rag.read_jsonl(EXAMPLES / "sources.jsonl"), 180, 30)
        # No OpenAI key, so the app offers local answer modes only and sends nothing out.
        environment = patch.dict("os.environ", {"OPENAI_API_KEY": ""})
        environment.start()
        self.addCleanup(environment.stop)
        script = self.SCRIPT.format(root=str(ROOT), db=str(db_path), corpus=corpus)
        self.app = AppTest.from_string(script, default_timeout=120).run()
        self.assertFalse(self.app.exception)

    def widget(self, widgets, label):
        """The widget whose label starts with `label`."""
        return next(widget for widget in widgets if widget.label.startswith(label))

    def test_demo_questions_take_each_route(self):
        self.assertIn("Local evidence", self.widget(self.app.selectbox, "Answer mode").options)
        self.assertNotIn("OpenAI", self.widget(self.app.selectbox, "Answer mode").options)
        self.widget(self.app.selectbox, "Retrieval").set_value("BM25")
        self.widget(self.app.selectbox, "Answer mode").set_value("Local evidence")
        labels = {
            "answer": "Course question",
            "hint": "Quiz-answer request",
            "abstain": "Off-topic question",
        }
        for route, label in labels.items():
            with self.subTest(route=route):
                self.app = self.widget(self.app.button, label).click().run()
                self.assertFalse(self.app.exception)
                self.assertFalse([error.value for error in self.app.error])
                turn = self.app.session_state.turns[-1]
                self.assertEqual(turn["result"]["route"], route)
                if route == "hint":
                    self.assertEqual(turn["trace"], {"hint_rule": True})
                else:
                    self.assertEqual(turn["trace"]["retriever"], "BM25")
                    self.assertTrue(turn["trace"]["passages"])
        cited = self.app.session_state.turns[0]["result"]["citations"]
        self.assertEqual(cited[0]["source_key"], "lecture-03")
        badges = [
            block.value for block in self.app.markdown if '<span class="route-badge' in block.value
        ]
        self.assertEqual(len(badges), 3)


if __name__ == "__main__":
    unittest.main()

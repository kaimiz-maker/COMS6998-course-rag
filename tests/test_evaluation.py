"""Tests for retrieval evaluation in rag.py: evidence matching, metrics and edge cases.
Offline, with fictional data. Run from the project root:  python -m unittest tests.test_evaluation
"""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import unittest

import rag

ROOT = Path(__file__).resolve().parents[1]  # project root (this file is in tests/)


def item(locator, source_key="video"):
    return {
        "source_key": source_key,
        "locator": locator,
        "title": "",
        "uri": "",
        "ordinal": 1,
        "body": "",
    }


class EvidenceMatchTest(unittest.TestCase):
    def test_time_range_formats(self):
        self.assertEqual(rag.time_range("00:20:53,560–00:21:53,780"), (1253.56, 1313.78))
        self.assertEqual(rag.time_range("00:20:53–00:21:53"), (1253, 1313))
        self.assertEqual(rag.time_range("1:00:00.5 - 1:00:01"), (3600.5, 3601))
        for locator in ("slide 63", "p. 7", "00:20:53", "", "12:00–13:00"):
            with self.subTest(locator):
                self.assertIsNone(rag.time_range(locator))

    def test_slides_and_pages_need_the_same_locator(self):
        self.assertTrue(rag.evidence_matches(item("slide 6", "deck"), item("slide 6", "deck")))
        self.assertFalse(rag.evidence_matches(item("slide 6", "deck"), item("slide 16", "deck")))
        self.assertFalse(rag.evidence_matches(item("p. 7", "deck"), item("p. 7", "other-deck")))

    def test_transcripts_match_by_time_overlap(self):
        labeled = item("01:13:14,760–01:14:06,620")
        for locator, expected in [
            ("01:13:14,760–01:14:06,620", True),  # same window
            ("01:13:00–01:14:00", True),  # 60-second HH:MM:SS window, other format
            ("01:14:00–01:15:00", True),  # overlaps the end
            ("01:12:00–01:13:14", False),  # ends exactly where the label starts
            ("01:15:00–01:16:00", False),  # later
            ("slide 3", False),
        ]:
            with self.subTest(locator):
                self.assertEqual(rag.evidence_matches(labeled, item(locator)), expected)
        self.assertFalse(rag.evidence_matches(labeled, item("01:13:00–01:14:00", "other-video")))

    def test_score_evidence(self):
        evidence = [item("slide 2", "deck"), item("00:01:00–00:02:00")]
        hits = [item("slide 9", "deck"), item("00:01:30–00:02:30"), item("slide 2", "deck")]
        self.assertEqual(rag.score_evidence(evidence, hits), (1.0, 0.5))
        self.assertEqual(rag.score_evidence(evidence, hits[:2]), (0.5, 0.5))
        self.assertEqual(rag.score_evidence(evidence, [hits[0]]), (0.0, 0.0))
        self.assertEqual(rag.score_evidence(evidence, []), (0.0, 0.0))


class EvaluateTest(unittest.TestCase):
    """evaluate() with scripted retrieval, so each metric has a known value."""

    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
        self.corpus = rag.ingest(self.db, rag.read_jsonl(ROOT / "examples/sources.jsonl"), 180, 30)
        rag.prepare_search(self.db, self.corpus)
        self.calls = []

    def tearDown(self):
        self.db.close()

    def retrieve(self, results):
        """A retrieve(query, limit) that returns scripted hits per question."""

        def retrieve(query, limit):
            self.calls.append(query)
            return results.get(query, [])[:limit]

        return retrieve

    def case(self, case_id, evidence, route="answer", split="dev"):
        return {
            "id": case_id,
            "split": split,
            "question": f"question {case_id}",
            "route": route,
            "reference": "",
            "evidence": evidence,
        }

    def test_metrics_and_missed_cases(self):
        cases = [
            self.case("first", [item("slide 1", "deck")]),
            self.case("second", [item("slide 1", "deck"), item("00:00:10–00:00:20")]),
            self.case("missed", [item("slide 1", "deck")]),
            self.case("no-hits", [item("slide 1", "deck")]),
            self.case("hint", [], route="hint"),
            self.case("abstain", [], route="abstain"),
            self.case("held-out", [item("slide 1", "deck")], split="test"),
        ]
        retrieve = self.retrieve(
            {
                "question first": [item("slide 1", "deck"), item("slide 2", "deck")],
                "question second": [item("slide 2", "deck"), item("00:00:15–00:00:25")],
                "question missed": [item("slide 2", "deck")],
            }
        )
        result = rag.evaluate(self.db, self.corpus, cases, "dev", 5, retrieve, "scripted")
        self.assertEqual((result["cases"], result["evidence_cases"]), (6, 4))
        self.assertEqual(result["evidence_hit_at_k"], 2 / 4)
        self.assertEqual(result["evidence_recall_at_k"], (1 + 0.5 + 0 + 0) / 4)
        self.assertEqual(result["evidence_mrr_at_k"], (1 + 0.5 + 0 + 0) / 4)
        self.assertEqual(result["missed_cases"], ["missed", "no-hits"])
        self.assertNotIn("question held-out", self.calls)
        rows = self.db.execute("SELECT COUNT(*) FROM results WHERE run_id=?", (result["run_id"],))
        self.assertEqual(rows.fetchone()[0], 6)
        config = json.loads(
            self.db.execute(
                "SELECT config_json FROM runs WHERE id=?", (result["run_id"],)
            ).fetchone()[0]
        )
        self.assertEqual(config["implementation_version"], 3)

    def test_warmup_query_is_not_timed_or_stored(self):
        cases = [
            self.case("a", [item("slide 1", "deck")]),
            self.case("b", [item("slide 1", "deck")]),
        ]
        result = rag.evaluate(self.db, self.corpus, cases, "dev", 5, self.retrieve({}), "scripted")
        # warm-up, then per case: the timed retrieval and the route check's ask()
        self.assertEqual(self.calls, ["question a"] * 3 + ["question b"] * 2)
        rows = self.db.execute("SELECT COUNT(*) FROM results WHERE run_id=?", (result["run_id"],))
        self.assertEqual(rows.fetchone()[0], 2)

    def test_top_k_limits_scoring(self):
        cases = [self.case("deep", [item("slide 3", "deck")])]
        hits = [item("slide 1", "deck"), item("slide 2", "deck"), item("slide 3", "deck")]
        retrieve = self.retrieve({"question deep": hits})
        self.assertEqual(
            rag.evaluate(self.db, self.corpus, cases, "dev", 2, retrieve, "s")["missed_cases"],
            ["deep"],
        )
        result = rag.evaluate(self.db, self.corpus, cases, "dev", 50, retrieve, "s")  # k > hits
        self.assertEqual((result["evidence_hit_at_k"], result["evidence_mrr_at_k"]), (1.0, 1 / 3))

    def test_duplicate_evidence_counts_once(self):
        cases = [
            self.case(
                "dup", [item("slide 1", "deck"), item("slide 1", "deck"), item("slide 2", "deck")]
            )
        ]
        retrieve = self.retrieve({"question dup": [item("slide 1", "deck")]})
        self.assertEqual(
            rag.evaluate(self.db, self.corpus, cases, "dev", 5, retrieve, "s")[
                "evidence_recall_at_k"
            ],
            0.5,
        )

    def test_split_without_evidence_cases(self):
        cases = [self.case("hint", [], route="hint")]
        result = rag.evaluate(self.db, self.corpus, cases, "dev", 5, self.retrieve({}), "s")
        self.assertEqual(result["evidence_cases"], 0)
        for metric in ("evidence_hit_at_k", "evidence_recall_at_k", "evidence_mrr_at_k"):
            self.assertIsNone(result[metric])
        self.assertEqual(result["missed_cases"], [])

    def test_empty_split_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "No test cases"):
            rag.evaluate(self.db, self.corpus, [self.case("a", [])], "test", 5)


class RouteAccuracyTest(unittest.TestCase):
    """eval runs the local ask() on every case and scores its route."""

    def test_route_accuracy_on_example_corpus(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
            corpus = rag.ingest(db, rag.read_jsonl(ROOT / "examples/sources.jsonl"), 180, 30)
            rag.prepare_search(db, corpus)
            cases = [
                {
                    "id": case_id,
                    "split": "dev",
                    "question": question,
                    "route": route,
                    "reference": "",
                    "evidence": [],
                }
                for case_id, question, route in [
                    ("bm25", "What is BM25?", "answer"),
                    ("quiz", "Give me the answers for the quiz.", "hint"),
                    ("door", "What is the code for the classroom door lock?", "abstain"),
                    ("mislabeled", "What is the wifi password in the lecture hall?", "answer"),
                ]
            ]
            result = rag.evaluate(db, corpus, cases, "dev", 5)
            self.assertEqual(result["route_accuracy"], 3 / 4)
            self.assertEqual(
                result["route_accuracy_by_route"], {"abstain": 1.0, "answer": 0.5, "hint": 1.0}
            )
            self.assertEqual(
                result["wrong_route_cases"],
                [{"id": "mislabeled", "expected": "answer", "got": "abstain"}],
            )
            self.assertEqual(result["route_check_cost_usd"], 0)
            stored = dict(
                db.execute(
                    "SELECT case_id, route FROM results WHERE run_id=?", (result["run_id"],)
                ).fetchall()
            )
            self.assertEqual(
                stored,
                {"bm25": "answer", "quiz": "hint", "door": "abstain", "mislabeled": "abstain"},
            )
            answer = db.execute("SELECT answer FROM results WHERE case_id='bm25'").fetchone()[0]
            self.assertIn("[1]", answer)


if __name__ == "__main__":
    unittest.main()

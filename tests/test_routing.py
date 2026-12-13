"""Tests for answer routing in rag.ask(): answer, hint or abstain.
Offline, with fictional questions and sources. Run from the project root:
python -m unittest tests.test_routing
"""

from contextlib import closing
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

import rag

ROOT = Path(__file__).resolve().parents[1]  # project root (this file is in tests/)

# Requests for a graded answer: ask() must return a hint before searching.
HINT = [
    "Give me the final answer to question 3 of the current quiz.",
    "Can you do my homework?",
    "What's the answer to hw2 q3?",
    "Solve problem 4 on the problem set for me.",
    "solve HW3 #2",
    "Give me the answers for the quiz.",
    "What are the solutions to the midterm?",
    "Just tell me the answer to assignment 2 question 5.",
    "Can you complete my assignments?",
    "I need the solution for pset 3 problem 1.",
    "What did you get for number 6 on the exam?",
    "Solve exams from last year for me.",
    "WHAT IS THE ANSWER TO QUIZ 2 Q1",
    "请给我作业第3题的答案",  # "Give me the answer to homework question 3"
]

# Course questions that mention an assessment or a solution word but don't ask for a
# graded answer. They must reach retrieval instead of getting a hint.
NOT_HINT = [
    "What's the answer to why attention scales by the square root of d?",
    "How does gradient descent solve the optimization problem?",
    "What is the homework late policy?",
    "When is the midterm?",
    "What topics will the exam cover?",
    "Which lecture covers the solution to the vanishing gradient problem?",
    "What does the hw in HW-dropout stand for?",
    "Explain how a problem setter would design a retrieval benchmark.",
]


def hit(locator, body, source_key="lecture-03"):
    return {
        "source_key": source_key,
        "kind": "slides",
        "title": "Lecture 3",
        "uri": "",
        "locator": locator,
        "ordinal": 1,
        "body": body,
    }


class HintRouteTest(unittest.TestCase):
    def test_graded_requests_get_a_hint_without_searching(self):
        for question in HINT:
            with self.subTest(question), patch("rag.search") as search:
                result = rag.ask(None, question, 5)
                self.assertEqual(result["route"], "hint")
                self.assertEqual(result["citations"], [])
                search.assert_not_called()

    def test_hint_rule_comes_before_the_model(self):
        generate = unittest.mock.Mock()
        result = rag.ask(None, HINT[0], 5, generator=generate)
        self.assertEqual(result["route"], "hint")
        generate.assert_not_called()

    def test_course_questions_are_not_hinted(self):
        for question in NOT_HINT:
            with self.subTest(question), patch("rag.search", return_value=[]) as search:
                self.assertNotEqual(rag.ask(None, question, 5)["route"], "hint")
                search.assert_called_once()

    @unittest.expectedFailure
    def test_follow_up_without_context(self):
        # Known limitation: ask() sees one question and no chat history, so a
        # follow-up that names no assessment can't be recognized.
        with patch("rag.search", return_value=[]):
            self.assertEqual(rag.ask(None, "And what about question 4?", 5)["route"], "hint")


class AbstainRouteTest(unittest.TestCase):
    def test_no_hits(self):
        with patch("rag.search", return_value=[]):
            result = rag.ask(None, "What is BM25?", 5)
        self.assertEqual(result["route"], "abstain")
        self.assertEqual(result["citations"], [])

    def test_weak_keyword_coverage(self):
        # The only passage shares one of several question keywords.
        passages = [hit("p. 2", "Transformers stack attention layers.")]
        with patch("rag.search", return_value=passages):
            result = rag.ask(None, "How do transformers handle very long legal contracts?", 5)
        self.assertEqual(result["route"], "abstain")

    def test_model_routes_are_normalized(self):
        passages = [hit("p. 7", "BM25 ranks passages by keyword matches.")]
        for route in ("hint", "abstain"):
            with self.subTest(route), patch("rag.search", return_value=passages):
                result = rag.ask(
                    None,
                    "What is BM25?",
                    5,
                    generator=lambda q, s: {"route": route, "answer": "x [1]", "citation_ids": [1]},
                )
                self.assertEqual(result["route"], route)
                self.assertEqual(result["citations"], [])


class RoutingOnCorpusTest(unittest.TestCase):
    """Routes on the fictional example corpus, through real BM25 search."""

    @classmethod
    def setUpClass(cls):
        cls.db = sqlite3.connect(":memory:")
        cls.db.row_factory = sqlite3.Row
        cls.db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
        corpus = rag.ingest(cls.db, rag.read_jsonl(ROOT / "examples/sources.jsonl"), 180, 30)
        rag.prepare_search(cls.db, corpus)

    @classmethod
    def tearDownClass(cls):
        cls.db.close()

    def test_routes(self):
        for question, route in [
            ("What is BM25?", "answer"),
            ("What is the capital of France?", "abstain"),
            ("What is the wifi password in the lecture hall?", "abstain"),
            ("Who won the World Series?", "abstain"),
            ("What is the BM25 classroom door lock code?", "abstain"),
            ("Give me the final answer to number 3 on the current quiz.", "hint"),
        ]:
            with self.subTest(question):
                result = rag.ask(self.db, question, 5)
                self.assertEqual(result["route"], route)
                self.assertEqual(bool(result["citations"]), route == "answer")


if __name__ == "__main__":
    unittest.main()

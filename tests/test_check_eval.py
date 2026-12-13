"""Tests for utils/check_eval.py. Offline, with fictional materials.
Run from the project root:  python -m unittest tests.test_check_eval
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from utils.check_eval import check_cases, load_materials, test_fingerprint

ROOT = Path(__file__).resolve().parents[1]  # project root (this file is in tests/)
RANGE = "00:00:05,000–00:00:20,000"


def case(case_id, route="answer", evidence=None, split="dev", question=None):
    if evidence is None:
        evidence = [{"source_key": "deck", "locator": "slide 2"}] if route == "answer" else []
    return {
        "id": case_id,
        "split": split,
        "question": question or f"Question {case_id}?",
        "route": route,
        "reference": "",
        "evidence": evidence,
    }


class CheckEvalTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        folder = Path(self.directory.name)
        self.slides = folder / "slides.jsonl"
        self.slides.write_text(
            json.dumps(
                {
                    "source_key": "deck",
                    "kind": "slides",
                    "title": "Deck",
                    "uri": "",
                    "segments": [
                        {"locator": "slide 1", "text": "Intro"},
                        {"locator": "slide 2", "text": "BM25"},
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.captions = folder / "captions"
        self.captions.mkdir()
        (self.captions / "2099-01-01.json").write_text(
            json.dumps(
                {
                    "source_key": "video",
                    "captions": [
                        {"start_seconds": 0, "end_seconds": 4, "text": " "},
                        {"start_seconds": 4, "end_seconds": 30, "text": "BM25 ranks by keywords."},
                        {"start_seconds": 100, "end_seconds": 110, "text": "Questions?"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.materials = load_materials([self.slides], self.captions)

    def tearDown(self):
        self.directory.cleanup()

    def errors(self, *cases):
        return check_cases(list(cases), *self.materials)

    def test_valid_cases(self):
        self.assertEqual(
            self.errors(
                case("slide"),
                case(
                    "both",
                    evidence=[
                        {"source_key": "deck", "locator": "slide 1"},
                        {"source_key": "video", "locator": RANGE},
                        {"source_key": "video", "locator": "00:01:41–00:01:45"},
                    ],
                ),
                case("hint", "hint"),
                case("abstain", "abstain", split="test"),
            ),
            [],
        )

    def test_case_fields(self):
        missing = case("missing")
        del missing["reference"]
        for bad, expected in [
            (missing, "missing: missing reference"),
            (case("split", split="train"), "split: split must be one of"),
            (case("route", route="refuse"), "route: route must be one of"),
            (case("blank", question="  "), "blank: blank question"),
            (case("no-evidence", evidence=[]), "no-evidence: answer cases need evidence"),
            (
                case("hint", "hint", evidence=[{"source_key": "deck", "locator": "slide 1"}]),
                "hint: hint cases must have no evidence",
            ),
            ("not an object", "line 1: not a JSON object"),
        ]:
            with self.subTest(expected):
                errors = self.errors(bad)
                self.assertEqual(len(errors), 1, errors)
                self.assertTrue(errors[0].startswith(expected), errors)

    def test_duplicates(self):
        errors = self.errors(
            case("a"), case("a", question="Another?"), case("b", question="question A?")
        )
        self.assertEqual(errors.count("a: duplicate id"), 2)
        self.assertIn("b: duplicate question", errors)

    def test_evidence_must_exist(self):
        for locator_or_item, expected in [
            ({"source_key": "deck", "locator": "slide 3"}, "deck has no 'slide 3'"),
            ({"source_key": "other", "locator": "slide 1"}, "unknown source_key 'other'"),
            ({"source_key": "video", "locator": "slide 1"}, "is not a time range"),
            ({"source_key": "video", "locator": "00:00:20–00:00:05"}, "ends before it starts"),
            # blank caption only
            (
                {"source_key": "video", "locator": "00:00:00–00:00:04"},
                "no captions between",
            ),
            # a gap
            (
                {"source_key": "video", "locator": "00:00:40–00:01:00"},
                "no captions between",
            ),
            ({"source": "deck", "locator": "slide 1"}, "exactly source_key and locator"),
        ]:
            with self.subTest(expected):
                errors = self.errors(case("x", evidence=[locator_or_item]))
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(expected, errors[0])

    def test_fingerprint_tracks_only_the_test_split(self):
        cases = [case("d"), case("t", split="test")]
        fingerprint = test_fingerprint(cases)
        self.assertEqual(
            test_fingerprint([cases[0] | {"question": "Edited?"}, cases[1]]), fingerprint
        )
        self.assertEqual(test_fingerprint(cases[::-1]), fingerprint)
        self.assertNotEqual(
            test_fingerprint([cases[0], cases[1] | {"question": "Edited?"}]), fingerprint
        )

    def test_cli_exit_codes(self):
        eval_file = Path(self.directory.name) / "eval.jsonl"

        def run():
            return subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "utils.check_eval",
                    str(eval_file),
                    "--materials",
                    str(self.slides),
                    "--captions",
                    str(self.captions),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )

        eval_file.write_text(json.dumps(case("ok")) + "\n", encoding="utf-8")
        done = run()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("dev: 1 answer, 0 hint, 0 abstain", done.stdout)
        eval_file.write_text(json.dumps(case("bad", evidence=[])) + "\n", encoding="utf-8")
        done = run()
        self.assertEqual(done.returncode, 1)
        self.assertIn("ERROR  bad: answer cases need evidence", done.stdout)


if __name__ == "__main__":
    unittest.main()

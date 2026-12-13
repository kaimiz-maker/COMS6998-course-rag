"""Tests for the caption tools in utils/. Offline, with small fictional caption files.
Run from the project root:  python -m unittest tests.test_captions
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from utils.captions_to_json import VIDEO_ID_BY_FILE, check, convert, parse_srt, read_srt, to_seconds
from utils.captions_to_sources import clock, windows
from utils.captions_to_text import caption_lines

ROOT = Path(__file__).resolve().parents[1]  # project root (this file is in tests/)

SRT = """1
00:00:00,000 --> 00:00:04,000
[Auto-generated transcript. Edits may have been applied for clarity.]

2
00:00:04,000 --> 00:00:10,500
Today we cover attention.
Queries, keys and values.

3
00:00:31,000 --> 00:00:40,000
Each head learns its own projection.

4
00:01:05,250 --> 00:01:12,000
Next, positional encodings."""


def cue(index, start, end, text):
    return {"index": index, "start_seconds": start, "end_seconds": end, "text": text}


class CaptionsToJsonTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.folder = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def write(self, name, data):
        path = self.folder / name
        path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
        return path

    def test_to_seconds(self):
        self.assertEqual(to_seconds("00:02:05,680"), 125.68)
        self.assertEqual(to_seconds("1:00:00,001"), 3600.001)
        self.assertEqual(to_seconds("00:00:00,000"), 0)

    def test_read_srt_normalizes_line_endings_and_bom(self):
        expected = "1\n00:00:00,000 --> 00:00:01,000\nHello"
        for ending in ("\n", "\r\n", "\r\r\n"):
            with self.subTest(repr(ending)):
                raw = "﻿" + expected.replace("\n", ending) + ending
                self.assertEqual(read_srt(self.write("c.txt", raw)), expected)

    def test_parse_srt(self):
        cues = parse_srt(SRT, "lecture.txt")
        self.assertEqual([c["index"] for c in cues], [1, 2, 3, 4])
        self.assertEqual(cues[1]["start"], "00:00:04,000")
        self.assertEqual(cues[1]["end_seconds"], 10.5)
        self.assertEqual(cues[1]["text"], "Today we cover attention.\nQueries, keys and values.")
        self.assertEqual(cues[3]["start_seconds"], 65.25)

    def test_parse_srt_rejects_malformed_blocks(self):
        for name, text in [
            ("missing text", "1\n00:00:00,000 --> 00:00:01,000"),
            ("no caption number", "one\n00:00:00,000 --> 00:00:01,000\nHi"),
            ("bad timing", "1\n00:00:00 --> 00:00:01\nHi"),
        ]:
            with self.subTest(name), self.assertRaises(ValueError):
                parse_srt(text, "bad.txt")

    def test_check_warns_without_changing_captions(self):
        self.assertEqual(check(parse_srt(SRT, "lecture.txt")), [])
        cues = [cue(1, 5, 6, "a"), cue(3, 7, 6, "b"), cue(2, 1, 2, "c")]
        warnings = check(cues)
        self.assertIn("caption numbers are not 1..n in order", warnings)
        self.assertIn("caption 3 ends before it starts", warnings)
        self.assertIn("caption 2 starts before caption 3", warnings)
        self.assertEqual([c["index"] for c in cues], [1, 3, 2])

    def test_convert_unknown_date(self):
        doc, warnings = convert(self.write("2099-01-01.txt", SRT.replace("\n", "\r\n")))
        self.assertEqual(warnings, [])
        self.assertEqual(doc["source_key"], "lecture-video-2099-01-01")
        self.assertEqual(
            (doc["kind"], doc["date"], doc["caption_count"]), ("transcript", "2099-01-01", 4)
        )
        self.assertIsNone(doc["video_id"])
        self.assertEqual(doc["uri"], "")

    def test_convert_known_date_links_to_recording(self):
        date, video_id = next(iter(VIDEO_ID_BY_FILE.items()))
        doc, _ = convert(self.write(f"{date}.txt", SRT))
        self.assertEqual(doc["video_id"], video_id)
        self.assertTrue(doc["uri"].endswith(f"Viewer.aspx?id={video_id}"))

    def test_convert_tolerates_padding_but_rejects_edits(self):
        padded = SRT.replace("\n\n2\n", "\n   \n 2 \n")
        self.assertEqual(convert(self.write("2099-01-02.txt", padded))[0]["caption_count"], 4)
        with self.assertRaises(ValueError):
            convert(self.write("2099-01-03.txt", SRT.replace("\n\n2\n", "\n\n2\n\n")))


class CaptionsToTextTest(unittest.TestCase):
    def test_caption_lines_drop_notice_and_join_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "2099-01-01.txt"
            path.write_text(SRT, encoding="utf-8")
            self.assertEqual(
                caption_lines(path),
                [
                    "Today we cover attention. Queries, keys and values.",
                    "Each head learns its own projection.",
                    "Next, positional encodings.",
                ],
            )


class CaptionsToSourcesTest(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(clock(0), "00:00:00")
        self.assertEqual(clock(3725.9), "01:02:05")

    def test_windows_group_by_length(self):
        cues = parse_srt(SRT, "lecture.txt")
        self.assertEqual(
            list(windows(cues, 60)),
            [
                (
                    4,
                    40,
                    "Today we cover attention. Queries, keys and values. Each head learns its own projection.",
                ),
                (65.25, 72, "Next, positional encodings."),
            ],
        )
        self.assertEqual([w[:2] for w in windows(cues, 20)], [(4, 10.5), (31, 40), (65.25, 72)])
        self.assertEqual(len(list(windows(cues, 600))), 1)

    def test_windows_clamp_overlong_captions(self):
        cues = [
            cue(1, 0, 900, "A caption Panopto stretched over 15 minutes."),
            cue(2, 5, 8, "The next caption."),
        ]
        self.assertEqual(
            list(windows(cues, 60)),
            [(0, 8, "A caption Panopto stretched over 15 minutes. The next caption.")],
        )

    def test_windows_skip_empty_captions(self):
        self.assertEqual(list(windows([cue(1, 0, 2, "  "), cue(2, 2, 3, "")], 60)), [])

    def test_pipeline_output_ingests_into_rag(self):
        """captions_to_json -> captions_to_sources --window -> rag.py ingest, end to end."""
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            srt = folder / "2099-01-01.txt"
            srt.write_text(SRT, encoding="utf-8")
            doc, _ = convert(srt)
            (folder / "2099-01-01.json").write_text(json.dumps(doc), encoding="utf-8")
            jsonl = folder / "transcripts.jsonl"

            def run(*args):
                done = subprocess.run(
                    [sys.executable, *args],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                self.assertEqual(done.returncode, 0, done.stderr)
                return done.stdout

            run(
                "-m",
                "utils.captions_to_sources",
                "--src",
                str(folder),
                "--out",
                str(jsonl),
                "--window",
                "20",
            )
            record = json.loads(jsonl.read_text(encoding="utf-8"))
            self.assertEqual(record["source_key"], "lecture-video-2099-01-01")
            self.assertEqual(
                [s["locator"] for s in record["segments"]],
                ["00:00:04–00:00:10", "00:00:31–00:00:40", "00:01:05–00:01:12"],
            )

            database = str(folder / "t.db")
            run("rag.py", "--db", database, "init")
            corpus = json.loads(run("rag.py", "--db", database, "ingest", str(jsonl)))["corpus_id"]
            hits = json.loads(
                run(
                    "rag.py", "--db", database, "search", "positional encodings", "--corpus", corpus
                )
            )
            self.assertEqual(hits[0]["locator"], "00:01:05–00:01:12")


if __name__ == "__main__":
    unittest.main()

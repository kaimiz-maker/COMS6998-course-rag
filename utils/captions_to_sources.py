"""Group caption JSON into time windows in the source JSONL format that
`python rag.py ingest` reads (one record per lecture, one segment per window).

Each segment's locator is its time range, and the record's uri links to the
recording, so citations can jump to the moment in the video.

Run from the project root after captions_to_json:  python -m utils.captions_to_sources
"""

import argparse
import json
from pathlib import Path
import re
import sys

from utils.captions_to_json import DEFAULT_OUT as CAPTIONS_JSON_DIR

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "src" / "rag" / "sources" / "transcripts.jsonl"
PANOPTO_NOTICE = re.compile(r"\[Auto-generated transcript\..*?\]\s*")


def clock(seconds):
    """Seconds -> 'HH:MM:SS', rounded down."""
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def windows(captions, window_seconds):
    """Yield (start, end, text) windows of consecutive captions.

    A caption's end is clamped to the next caption's start, because Panopto
    occasionally reports one caption spanning many minutes.
    """
    current, start, end = [], None, None
    for i, cue in enumerate(captions):
        text = " ".join(PANOPTO_NOTICE.sub("", cue["text"]).split())
        if not text:
            continue
        cue_end = cue["end_seconds"]
        if i + 1 < len(captions):
            cue_end = min(cue_end, captions[i + 1]["start_seconds"])
        if current and cue["start_seconds"] - start >= window_seconds:
            yield start, end, " ".join(current)
            current = []
        if not current:
            start = cue["start_seconds"]
        current.append(text)
        end = max(cue_end, cue["start_seconds"])
    if current:
        yield start, end, " ".join(current)


def main():
    parser = argparse.ArgumentParser(description="Caption JSON to source JSONL with time windows.")
    parser.add_argument("--src", type=Path, default=CAPTIONS_JSON_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--window", type=float, default=60, help="window length in seconds")
    args = parser.parse_args()

    files = sorted(args.src.glob("*.json"))
    if not files:
        sys.exit(f"No caption JSON in {args.src}. Run python -m utils.captions_to_json first.")
    records = []
    for path in files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        segments = [
            {"locator": f"{clock(start)}–{clock(end)}", "text": text}
            for start, end, text in windows(doc["captions"], args.window)
        ]
        records.append(
            {
                "source_key": doc["source_key"],
                "kind": "transcript",
                "title": f"Lecture recording {doc['date']}",
                "uri": doc["uri"],
                "segments": segments,
            }
        )
        words = sum(len(s["text"].split()) for s in segments)
        per_window = words / max(len(segments), 1)
        print(f"{path.name}: {len(segments)} windows, {per_window:.0f} words per window")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    shown = args.out.relative_to(ROOT) if args.out.resolve().is_relative_to(ROOT) else args.out
    print(f"\n{len(records)} lectures -> {shown}")


if __name__ == "__main__":
    main()

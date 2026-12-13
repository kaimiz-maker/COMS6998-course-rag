"""Convert downloaded Panopto SRT captions into one JSON file per lecture.

Caption order, numbering, timestamps and text are copied exactly. Before writing,
each file is rebuilt as SRT from its JSON and compared with the input, so
nothing is changed or dropped. Grouping captions into retrieval chunks is a
later step.

Run from the project root after the crawler:  python -m utils.captions_to_json
"""

import argparse
import json
from pathlib import Path
import re
import sys

from utils.captions_crawler import DEFAULT_OUT as CAPTIONS_DIR, HOST, VIDEOID_WITH_DATE

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "src" / "rag" / "sources" / "captions_json"

TIMING = re.compile(
    r"(?P<start>\d+:\d{2}:\d{2},\d{3})[ \t]+-->[ \t]+(?P<end>\d+:\d{2}:\d{2},\d{3})"
)
VIDEO_ID_BY_FILE = {date.replace("/", "-"): vid for date, vid in VIDEOID_WITH_DATE.items()}


def to_seconds(stamp):
    """'00:02:05,680' -> 125.68"""
    hms, ms = stamp.split(",")
    h, m, s = (int(x) for x in hms.split(":"))
    return round(h * 3600 + m * 60 + s + int(ms) / 1000, 3)


def read_srt(path):
    """Read a caption file as LF text. Accepts LF, CRLF, and the doubled \\r\\r\\n
    an older crawler version wrote. Reads bytes because read_text() would turn
    \\r\\r\\n into two newlines before it could be repaired."""
    text = path.read_bytes().decode("utf-8-sig")
    return re.sub(r"\r+\n", "\n", text).strip()


def parse_srt(text, name):
    """Return the captions in file order. Raise ValueError on malformed input."""
    cues = []
    line_no = 1
    for block in re.split(r"\n[ \t]*\n", text):
        lines = block.split("\n")
        where = f"{name}, caption block starting at line {line_no}"
        line_no += len(lines) + 1
        if len(lines) < 3:
            raise ValueError(f"{where}: expected number, timing and text lines, got {lines!r}")
        if not lines[0].strip().isdigit():
            raise ValueError(f"{where}: expected a caption number, got {lines[0]!r}")
        timing = TIMING.fullmatch(lines[1].strip())
        if not timing:
            raise ValueError(f"{where}: expected 'HH:MM:SS,mmm --> HH:MM:SS,mmm', got {lines[1]!r}")
        cues.append(
            {
                "index": int(lines[0]),
                "start": timing["start"],
                "end": timing["end"],
                "start_seconds": to_seconds(timing["start"]),
                "end_seconds": to_seconds(timing["end"]),
                "text": "\n".join(lines[2:]),
            }
        )
    return cues


def to_srt(cues):
    """Rebuild SRT text from parsed captions (used to verify the conversion)."""
    return "\n\n".join(f"{c['index']}\n{c['start']} --> {c['end']}\n{c['text']}" for c in cues)


def check(cues):
    """Return warnings about suspicious data. Captions are never altered."""
    warnings = []
    if [c["index"] for c in cues] != list(range(1, len(cues) + 1)):
        warnings.append("caption numbers are not 1..n in order")
    for prev, cue in zip([None] + cues, cues):
        if cue["end_seconds"] < cue["start_seconds"]:
            warnings.append(f"caption {cue['index']} ends before it starts")
        if prev and cue["start_seconds"] < prev["start_seconds"]:
            warnings.append(f"caption {cue['index']} starts before caption {prev['index']}")
    return warnings


def convert(path):
    """Parse one SRT file into a lecture's caption JSON and return it with any warnings.
    Raises ValueError when the JSON wouldn't rebuild the original captions."""
    text = read_srt(path)
    cues = parse_srt(text, path.name)
    # Round-trip check: the JSON must rebuild the original file. Only blank-line
    # whitespace and padding around numbers and timing lines may differ.
    expected = "\n".join(
        line.strip() if line.strip().isdigit() or TIMING.fullmatch(line.strip()) else line
        for line in re.sub(r"\n[ \t]*\n", "\n\n", text).split("\n")
    )
    if to_srt(cues) != expected:
        raise ValueError(f"{path.name}: JSON does not reproduce the original captions")

    date = path.stem
    video_id = VIDEO_ID_BY_FILE.get(date)
    doc = {
        "source_key": f"lecture-video-{date}",
        "kind": "transcript",
        "date": date,
        "video_id": video_id,
        "uri": f"{HOST}/Panopto/Pages/Viewer.aspx?id={video_id}" if video_id else "",
        "source_file": path.name,
        "caption_count": len(cues),
        "captions": cues,
    }
    return doc, check(cues)


def main():
    parser = argparse.ArgumentParser(description="Convert Panopto SRT captions to JSON.")
    parser.add_argument(
        "--src", type=Path, default=CAPTIONS_DIR, help="folder of caption .txt files"
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="output folder for .json files"
    )
    args = parser.parse_args()

    files = sorted(args.src.glob("*.txt"))
    if not files:
        sys.exit(
            f"No caption .txt files in {args.src}. Run python -m utils.captions_crawler first."
        )
    args.out.mkdir(parents=True, exist_ok=True)

    failed = 0
    for path in files:
        try:
            doc, warnings = convert(path)
        except ValueError as exc:
            print(f"FAIL   {exc}")
            failed += 1
            continue
        out = args.out / f"{path.stem}.json"
        out.write_text(
            json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        note = "" if doc["video_id"] else "  (no video ID in captions_crawler.py, uri left empty)"
        shown = out.relative_to(ROOT) if out.resolve().is_relative_to(ROOT) else out
        print(f"saved  {path.name}  {doc['caption_count']} captions -> {shown}{note}")
        for warning in warnings:
            print(f"       warning: {warning}")

    print(f"\n{len(files) - failed} converted, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

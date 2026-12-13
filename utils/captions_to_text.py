"""Strip Panopto SRT captions down to the spoken text only.

Removes caption numbers, timestamp lines, blank lines, and Panopto's
"[Auto-generated transcript...]" notice. Each caption becomes one line of text,
in the original order. Speaker labels such as "Chen Wang:" are kept.

Run from the project root after the crawler:  python -m utils.captions_to_text
"""

import argparse
from pathlib import Path
import re
import sys

from utils.captions_crawler import DEFAULT_OUT as CAPTIONS_DIR
from utils.captions_to_json import parse_srt, read_srt

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "src" / "rag" / "sources" / "captions_text"

PANOPTO_NOTICE = re.compile(r"\[Auto-generated transcript\..*\]")


def caption_lines(path):
    """Return the text of each caption in order, one string per caption."""
    lines = []
    for cue in parse_srt(read_srt(path), path.name):
        text_lines = [line.strip() for line in cue["text"].split("\n")]
        text = " ".join(line for line in text_lines if line and not PANOPTO_NOTICE.fullmatch(line))
        if text:
            lines.append(text)
    return lines


def main():
    parser = argparse.ArgumentParser(description="Strip SRT captions down to plain text.")
    parser.add_argument(
        "--src", type=Path, default=CAPTIONS_DIR, help="folder of caption .txt files"
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="output folder for text files"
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
            lines = caption_lines(path)
        except ValueError as exc:
            print(f"FAIL   {exc}")
            failed += 1
            continue
        out = args.out / path.name
        out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        shown = out.relative_to(ROOT) if out.resolve().is_relative_to(ROOT) else out
        print(f"saved  {path.name}  {len(lines)} lines -> {shown}")

    print(f"\n{len(files) - failed} converted, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

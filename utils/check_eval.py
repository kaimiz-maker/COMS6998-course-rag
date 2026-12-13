"""Check an evaluation file against the course materials, without building a database.

Every case needs a unique id, a dev or test split, a question and a route. An
`answer` case needs labeled evidence and `hint`/`abstain` cases need none. Each
evidence item must name a real source: a slide or page that exists in the slide
JSONL, or a time range inside a recording from the caption JSON. Prints a
summary and the test split's fingerprint, and exits 1 on any error.

Run from the project root:  python -m utils.check_eval
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from rag import stable_json, time_range

ROOT = Path(__file__).resolve().parent.parent
PRIVATE = ROOT / "private-course"
SPLITS = ("dev", "test")
ROUTES = ("answer", "hint", "abstain")
FIELDS = ("id", "split", "question", "route", "reference", "evidence")


def load_materials(slide_files, captions_dir):
    """Return {source_key: set of locators} for slides and {source_key: captions} for recordings."""
    slides, recordings = {}, {}
    for path in slide_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                slides[record["source_key"]] = {
                    segment["locator"] for segment in record["segments"]
                }
    for path in sorted(Path(captions_dir).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        recordings[data["source_key"]] = [cue for cue in data["captions"] if cue["text"].strip()]
    return slides, recordings


def evidence_errors(item, slides, recordings):
    """Problems with one evidence item: an unknown source, a missing slide or page, or a
    time range that is malformed or holds no captions."""
    if not isinstance(item, dict) or set(item) != {"source_key", "locator"}:
        return ["evidence items need exactly source_key and locator"]
    key, locator = item["source_key"], item["locator"]
    if key in slides:
        return [] if locator in slides[key] else [f"{key} has no {locator!r}"]
    if key in recordings:
        span = time_range(locator)
        if span is None:
            return [f"{key}: {locator!r} is not a time range like 00:01:02,000–00:01:30,000"]
        start, end = span
        if start >= end:
            return [f"{key}: {locator!r} ends before it starts"]
        if not any(
            cue["start_seconds"] < end and start < cue["end_seconds"] for cue in recordings[key]
        ):
            return [f"{key}: no captions between {locator!r}"]
        return []
    return [f"unknown source_key {key!r}"]


def check_cases(cases, slides, recordings):
    """Return a list of 'case id: problem' strings."""
    errors = []
    ids = Counter(case.get("id") for case in cases if isinstance(case, dict))
    questions = Counter(
        " ".join(str(case.get("question", "")).casefold().split())
        for case in cases
        if isinstance(case, dict)
    )
    for number, case in enumerate(cases, 1):
        if not isinstance(case, dict):
            errors.append(f"line {number}: not a JSON object")
            continue
        name = case.get("id") or f"line {number}"
        problems = []
        missing = [field for field in FIELDS if field not in case]
        if missing:
            problems.append(f"missing {', '.join(missing)}")
        if ids[case.get("id")] > 1:
            problems.append("duplicate id")
        if case.get("split") not in SPLITS:
            problems.append(f"split must be one of {SPLITS}")
        if case.get("route") not in ROUTES:
            problems.append(f"route must be one of {ROUTES}")
        question = case.get("question")
        if not isinstance(question, str) or not question.strip():
            problems.append("blank question")
        elif questions[" ".join(question.casefold().split())] > 1:
            problems.append("duplicate question")
        evidence = case.get("evidence", [])
        if not isinstance(evidence, list):
            problems.append("evidence must be a list")
            evidence = []
        if case.get("route") == "answer" and not evidence:
            problems.append("answer cases need evidence")
        if case.get("route") in ("hint", "abstain") and evidence:
            problems.append(f"{case['route']} cases must have no evidence")
        for item in evidence:
            problems.extend(evidence_errors(item, slides, recordings))
        errors.extend(f"{name}: {problem}" for problem in problems)
    return errors


def test_fingerprint(cases):
    """A short hash of the test split, to notice edits to a frozen test set."""
    test = sorted(
        (case for case in cases if isinstance(case, dict) and case.get("split") == "test"),
        key=lambda case: str(case.get("id")),
    )
    return hashlib.sha256(stable_json(test).encode()).hexdigest()[:16]


def summary(cases, slides, recordings):
    """A printable overview: routes per split, evidence by kind, sources without evidence
    and the test split's fingerprint."""
    valid = [case for case in cases if isinstance(case, dict)]
    lines = [f"{len(valid)} cases"]
    for split in SPLITS:
        routes = Counter(case.get("route") for case in valid if case.get("split") == split)
        lines.append(f"  {split}: " + ", ".join(f"{routes[route]} {route}" for route in ROUTES))
    kinds = Counter()
    covered = Counter()
    for case in valid:
        for item in case.get("evidence") or []:
            if isinstance(item, dict):
                kinds["slide" if item.get("source_key") in slides else "recording"] += 1
                covered[item.get("source_key")] += 1
    lines.append(f"  evidence: {kinds['slide']} slide/page, {kinds['recording']} recording")
    unused = sorted((set(slides) | set(recordings)) - set(covered))
    lines.append(
        f"  sources without evidence ({len(unused)}): {', '.join(unused) if unused else 'none'}"
    )
    lines.append(f"  test fingerprint: {test_fingerprint(valid)}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Check an eval JSONL file against the course materials."
    )
    parser.add_argument("input", type=Path, nargs="?", default=PRIVATE / "eval.jsonl")
    parser.add_argument(
        "--materials",
        type=Path,
        action="append",
        help="slide source JSONL (repeatable; default private-course/slides.jsonl)",
    )
    parser.add_argument("--captions", type=Path, default=PRIVATE / "captions_json")
    args = parser.parse_args()

    slides, recordings = load_materials(args.materials or [PRIVATE / "slides.jsonl"], args.captions)
    cases = []
    for number, line in enumerate(args.input.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError as exc:
                sys.exit(f"{args.input}, line {number}: invalid JSON ({exc})")
    errors = check_cases(cases, slides, recordings)
    print(summary(cases, slides, recordings))
    for error in errors:
        print(f"ERROR  {error}")
    print(f"\n{len(errors)} errors" if errors else "\nOK")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()

"""Try retrievers from the command line.

    python -m src.retriever presets
    python -m src.retriever search "What is beam search?" --corpus <id>
    python -m src.retriever search "What is beam search?" --corpus <id> --retriever bm25,hybrid-rerank -k 3
    python -m src.retriever search "..." --corpus <id> --retriever my_spec.json --json

--retriever takes preset names (comma-separated, to compare) or a path to a JSON spec.
"""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys

from . import NEEDS_OPENAI, PRESETS, create_retriever, load_chunks

ROOT = Path(__file__).resolve().parents[2]


def load_env(path: Path = ROOT / ".env") -> None:
    """Read KEY = value lines from .env without overriding real environment variables,
    then take the [openai] models from config.toml for any variable still unset."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
    # The project root's settings.py; this module runs from the root.
    import settings

    settings.export(settings.load())


def parse_retrievers(value: str) -> list[tuple[str, dict | str]]:
    """--retriever -> [(name, spec)]: one JSON spec file, comma-separated presets, or all."""
    if value.endswith(".json"):
        return [(Path(value).stem, json.loads(Path(value).read_text(encoding="utf-8")))]
    names = [name.strip() for name in value.split(",") if name.strip()]
    if names == ["all"]:
        names = list(PRESETS)
    return [(name, name) for name in names]


def show(name: str, build, result, full: bool) -> None:
    """Print one retriever's hits, details, usage and timings for reading in a console."""
    usage = result.usage
    index_cost = f", ${build.usage.cost_usd:.4f}" if build.usage.cost_usd else ""
    print(f"\n=== {name}   (index: {build.chunks} chunks, {build.wall_ms:.0f} ms{index_cost})")
    for key in ("queries", "hypothetical_document", "warning"):
        if key in result.details:
            print(f"  {key}: {result.details[key]}")
    for hit in result.hits:
        text = " ".join(hit["body"].split())
        if not full and len(text) > 150:
            text = text[:150] + "..."
        # The en dash garbles in some Windows consoles.
        locator = hit["locator"].replace("–", "-")
        print(f"  {hit['rank']:>2}. [{hit['score']:.3f}] {hit['source_key']}  {locator}")
        print(f"      {text}")
    timings = ", ".join(f"{key} {value:.0f}" for key, value in result.timings_ms.items())
    totals = f"hops {usage.search_hops}, LLM calls {usage.llm_calls}, cost ${usage.cost_usd:.5f}"
    print(f"  {totals}  |  ms: {timings}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m src.retriever", description="Try retrievers.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("presets", help="list preset retriever configs")
    search = commands.add_parser("search", help="run retrievers on one question")
    search.add_argument("question")
    search.add_argument("--corpus", required=True, help="corpus ID from ingest")
    search.add_argument("--db", type=Path, default=ROOT / "course.db")
    search.add_argument(
        "--retriever",
        default="bm25,dense-local,hybrid,hybrid-rerank",
        help="preset names (comma-separated), 'all', or a JSON spec file",
    )
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--full", action="store_true", help="print whole chunks")
    search.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    if args.command == "presets":
        for name, spec in PRESETS.items():
            note = "  (needs OPENAI_API_KEY)" if name in NEEDS_OPENAI else ""
            print(f"{name}{note}\n  {json.dumps(spec)}")
        return

    load_env()
    # Hugging Face warns about symlinks on every Windows model load; caching still works.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        with closing(sqlite3.connect(args.db)) as db:
            chunks = load_chunks(db, args.corpus)
        output = []
        for name, spec in parse_retrievers(args.retriever):
            retriever = create_retriever(spec)
            build = retriever.build(chunks)
            result = retriever.retrieve(args.question, args.k)
            if args.json:
                output.append(
                    {
                        "name": name,
                        "spec": retriever.spec(),
                        "build": build.__dict__ | {"usage": build.usage.__dict__},
                        "hits": result.hits,
                        "usage": result.usage.__dict__,
                        "timings_ms": result.timings_ms,
                        "details": result.details,
                    }
                )
            else:
                show(name, build, result, args.full)
        if args.json:
            # json.dumps escapes non-ASCII, so this prints in any console encoding.
            print(json.dumps(output, indent=2))
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()

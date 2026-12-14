"""Grid evaluation of the whole RAG pipeline: chunk size x retriever x model x prompt.

    python experiments.py --split dev --chunks default 256 512 \
        --retrievers bm25 hybrid hybrid-rerank --models extractive qwen --prompts concise grounded

Every configuration answers each question of the split with rag.ask(), the same function
as the CLI and the website, and records per question: route, answer, the passages given to
the model, its citations, and what each step cost. That cost covers retrieval wall time and
CPU time, search hops, generation wall time and CPU time, tokens, LLM calls and USD.

Retrieval runs once per (chunk size, retriever, question); every model and prompt then
reads the same evidence, so generator comparisons aren't confounded by retrieval, and an
LLM-based retriever isn't paid for again. Latencies are reported over the questions that
reached retrieval; hint requests return before retrieval and would only lower them.

Writes to --out: config.json, results.jsonl (one line per configuration and question) and
summary.csv (one row per configuration).
"""

import argparse
from contextlib import closing
import csv
import gc
import hashlib
from dataclasses import asdict
from datetime import datetime
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import sqlite3
from statistics import mean, quantiles
import subprocess
import sys
import time

import rag
from generation import PROMPTS, Generator, model_spec
from src.retriever import Usage, create_retriever, get_preset, load_chunks
from src.retriever.pipeline import load_spec

ROOT = Path(__file__).resolve().parent
# Libraries whose versions can change results; config.json records the installed ones.
PACKAGES = (
    "numpy",
    "torch",
    "transformers",
    "sentence-transformers",
    "huggingface-hub",
    "tokenizers",
    "langchain-core",
)
# The answer "model" that runs rag.ask() without a model: a cited keyword-matching excerpt.
EXTRACTIVE = "extractive"
# Grid retriever names that run rag.py's built-in --retrieval modes.
LEGACY = {"rag:bm25": "bm25", "rag:dense": "dense", "rag:hybrid": "hybrid"}


def build_corpus(db, chunks, captions, materials):
    """Ingest the sources with this chunking (reused if it already exists) and describe it."""
    start = time.perf_counter()
    records = rag.corpus_records(captions, materials, chunks)
    corpus = rag.ingest(db, records, chunks.chunk_words, chunks.overlap)
    words = sorted(
        len(row[0].split())
        for row in db.execute("SELECT body FROM chunks WHERE corpus_id=?", (corpus,))
    )
    return corpus, {
        "corpus_id": corpus,
        "chunks": len(words),
        "chunk_words_mean": mean(words),
        "chunk_words_p95": percentile(words, 95),
        "chunk_words_max": words[-1],
        "corpus_ms": (time.perf_counter() - start) * 1000,
    }


def make_search(db, corpus, name, spec):
    """Index the corpus for one retriever. Returns search(query, limit) -> (hits, Usage),
    and the retriever's config with its one-time index time and cost."""
    start = time.perf_counter()
    if name in LEGACY:
        mode = LEGACY[name]
        # A connection holds one BM25 snapshot; replace the previous corpus's.
        db.execute("DROP TABLE IF EXISTS temp.search_snapshot")
        retrieve = rag.prepare_retrieval(db, corpus, mode, ROOT / ".rag-cache")
        hops = 2 if mode == "hybrid" else 1

        def search(query, limit):
            hits = rag.search(db, query, limit) if retrieve is None else retrieve(query, limit)
            return hits, Usage(search_hops=hops if re.search(r"[^\W_]", query) else 0)

        config, usage = {"implementation": "rag.py --retrieval", "retrieval": mode}, Usage()
    else:
        retriever = create_retriever(spec)
        usage = retriever.build(load_chunks(db, corpus)).usage

        def search(query, limit):
            result = retriever.retrieve(query, limit)
            return result.hits, result.usage

        config = {"implementation": "src.retriever", "retriever": retriever.spec()}
    config.update(
        index_ms=(time.perf_counter() - start) * 1000,
        index_cost_usd=usage.cost_usd,
        index_embedding_tokens=usage.embedding_tokens,
    )
    return search, config


class MeasuredRetrieval:
    """retrieve(query, limit) for ask(), shared by every model and prompt of one corpus and
    retriever. The first call per (query, limit) runs and measures the real retrieval; later
    calls return the same hits and measurements. `calls` lists ask()'s calls since it was cleared."""

    def __init__(self, search):
        self.search = search
        self.cache = {}
        self.calls = []

    def measure(self, query, limit):
        """Run the retrieval once and return its hits with time, hops, tokens and cost."""
        wall, cpu = time.perf_counter(), time.process_time()
        hits, usage = self.search(query, limit)
        return hits, {
            "retrieval_ms": (time.perf_counter() - wall) * 1000,
            "retrieval_cpu_ms": (time.process_time() - cpu) * 1000,
            "search_hops": usage.search_hops,
            "retrieval_llm_calls": usage.llm_calls,
            "retrieval_tokens": usage.llm_input_tokens + usage.llm_output_tokens,
            "retrieval_cost_usd": usage.cost_usd,
        }

    def __call__(self, query, limit):
        fresh = (query, limit) not in self.cache
        if fresh:
            self.cache[query, limit] = self.measure(query, limit)
        hits, stats = self.cache[query, limit]
        self.calls.append({**stats, "fresh": fresh, "hits": hits})
        return hits


RETRIEVAL_KEYS = (
    "retrieval_ms",
    "retrieval_cpu_ms",
    "search_hops",
    "retrieval_llm_calls",
    "retrieval_tokens",
    "retrieval_cost_usd",
)


def run_case(db, case, top_k, retrieval, generator):
    """Answer one question with ask() and measure every step."""
    retrieval.calls = []
    if generator:
        generator.last = None
    error = None
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        result = rag.ask(db, case["question"], top_k, retrieve=retrieval, generator=generator)
    except (ValueError, RuntimeError) as exc:  # RuntimeError: e.g. CUDA out of memory
        # After a reply: its citations failed validation. Before one: the model call failed.
        free_gpu_cache()
        failed = generator.last if generator else None
        result = {
            "route": "invalid" if failed else "error",
            "answer": failed["reply"] if failed else "",
            "citations": [],
        }
        error = str(exc)
    ask_ms = (time.perf_counter() - wall) * 1000
    ask_cpu_ms = (time.process_time() - cpu) * 1000
    calls = retrieval.calls
    stats = {key: sum(call[key] for call in calls) for key in RETRIEVAL_KEYS}
    fresh = [call for call in calls if call["fresh"]]
    # ask() time without any retrieval it ran just now, plus the retrieval as first measured,
    # so the end-to-end time doesn't depend on which configuration happened to retrieve first.
    e2e_ms = ask_ms - sum(c["retrieval_ms"] for c in fresh) + stats["retrieval_ms"]
    e2e_cpu_ms = ask_cpu_ms - sum(c["retrieval_cpu_ms"] for c in fresh) + stats["retrieval_cpu_ms"]
    generated = generator.last if generator else None
    usage = generated["usage"] if generated else Usage()
    context = rag.select_sources(case["question"], calls[-1]["hits"], top_k) if calls else []
    record = {
        "case_id": case["id"],
        "expected_route": case["route"],
        "route": result["route"],
        "answer": result["answer"],
        "error": error,
        "retrieved": bool(calls),
        "context": [locate(source) for source in context],
        "citations": [locate(source) for source in result["citations"]],
        **stats,
        "generation_ms": generated["wall_ms"] if generated else 0.0,
        "generation_cpu_ms": generated["cpu_ms"] if generated else 0.0,
        "generation_llm_calls": usage.llm_calls,
        "generation_input_tokens": usage.llm_input_tokens,
        "generation_output_tokens": usage.llm_output_tokens,
        "generation_cost_usd": usage.cost_usd,
        "e2e_ms": e2e_ms,
        "e2e_cpu_ms": e2e_cpu_ms,
        "llm_calls": stats["retrieval_llm_calls"] + usage.llm_calls,
        "cost_usd": stats["retrieval_cost_usd"] + usage.cost_usd,
    }
    evidence = rag.unique_evidence(case)
    if case["route"] == "answer" and evidence:
        recall, reciprocal_rank = rag.score_evidence(evidence, context)
        record.update(context_hit=recall > 0, context_recall=recall, context_rr=reciprocal_rank)
        if result["route"] == "answer" and result["citations"]:
            record["citation_precision"] = mean(
                any(rag.evidence_matches(item, cited) for item in evidence)
                for cited in result["citations"]
            )
    if case["route"] == "answer" and result["route"] == "answer" and case.get("reference"):
        record["reference_f1"] = token_f1(result["answer"], case["reference"])
    return record


def locate(source):
    """A passage's 'source_key | locator' label for the results file."""
    return f"{source['source_key']} | {source['locator']}"


def token_f1(answer, reference):
    """Overlap of content words (rag.evidence_terms) between answer and reference: a rough
    lexical score, not a judgment of correctness."""
    got = rag.evidence_terms(re.sub(r"\[\d+\]", " ", answer))
    want = rag.evidence_terms(reference)
    common = len(got & want)
    if not common:
        return 0.0
    precision, recall = common / len(got), common / len(want)
    return 2 * precision * recall / (precision + recall)


def percentile(values, pct):
    """The pct-th percentile (1-99) of values, or None when there are none."""
    values = list(values)
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=100, method="inclusive")[pct - 1]


def summarize(records):
    """One configuration's metrics: means over its per-question records, latency
    percentiles over the questions that reached retrieval, and the total cost."""

    def average(key, rows=records):
        values = [row[key] for row in rows if row.get(key) is not None]
        return mean(values) if values else None

    evidence = [row for row in records if "context_recall" in row]
    answer_cases = [row for row in records if row["expected_route"] == "answer"]
    reached = [row for row in records if row["retrieved"]]
    generated = [row for row in reached if row["generation_llm_calls"]]
    answer_rate = mean(row["route"] == "answer" for row in answer_cases) if answer_cases else None
    return {
        "cases": len(records),
        "evidence_cases": len(evidence),
        "context_hit_at_k": average("context_hit", evidence),
        "context_recall_at_k": average("context_recall", evidence),
        "context_mrr_at_k": average("context_rr", evidence),
        "route_accuracy": mean(row["route"] == row["expected_route"] for row in records),
        "answer_rate": answer_rate,
        "invalid_outputs": sum(row["route"] == "invalid" for row in records),
        "errors": sum(row["route"] == "error" for row in records),
        "citation_precision": average("citation_precision"),
        "reference_f1": average("reference_f1"),
        "retrieval_ms_p50": percentile([row["retrieval_ms"] for row in reached], 50),
        "retrieval_ms_p95": percentile([row["retrieval_ms"] for row in reached], 95),
        "generation_ms_p50": percentile([row["generation_ms"] for row in generated], 50),
        "generation_ms_p95": percentile([row["generation_ms"] for row in generated], 95),
        "e2e_ms_p50": percentile([row["e2e_ms"] for row in reached], 50),
        "e2e_ms_p95": percentile([row["e2e_ms"] for row in reached], 95),
        "e2e_ms_mean": average("e2e_ms", reached),
        "retrieval_cpu_ms_mean": average("retrieval_cpu_ms", reached),
        "generation_cpu_ms_mean": average("generation_cpu_ms", generated),
        "e2e_cpu_ms_mean": average("e2e_cpu_ms", reached),
        "search_hops_mean": average("search_hops", reached),
        "llm_calls_mean": average("llm_calls", reached),
        "input_tokens_mean": average("generation_input_tokens", generated),
        "output_tokens_mean": average("generation_output_tokens", generated),
        "cost_usd_total": sum(row["cost_usd"] for row in records),
    }


def retriever_spec(name):
    """A preset name or JSON spec file -> spec dict; None for the rag:* retrievers."""
    if name in LEGACY:
        return None
    _, spec = load_spec(name)
    return get_preset(spec) if isinstance(spec, str) else spec


def uses_openai(spec):
    """True if a spec, or any spec nested in it, is an OpenAI component."""
    if isinstance(spec, dict):
        return spec.get("type") == "openai" or any(uses_openai(value) for value in spec.values())
    if isinstance(spec, list):
        return any(uses_openai(value) for value in spec)
    return False


def load_models(models, prompts, log):
    """[(model, prompt, Generator or None, setup)] with each model loaded once and warmed up."""
    generators = []
    for name, spec in models:
        if spec is None:
            generators.append((name, "-", None, {"model_load_ms": 0.0}))
            continue
        first = Generator(spec, prompts[0])
        start = time.perf_counter()
        first.load()
        load_ms = (time.perf_counter() - start) * 1000
        if hasattr(first.llm, "load"):
            # A local model: one untimed call, so lazily compiled kernels are ready.
            first.llm.complete("Reply OK.", "OK?")
        log(f"loaded {name} in {load_ms / 1000:.1f} s")
        for prompt in prompts:
            generator = first if prompt == first.prompt else Generator(first.llm, prompt)
            generators.append(
                (name, prompt, generator, {"model_load_ms": load_ms, "generator": generator.spec()})
            )
    return generators


def pin_threads(threads):
    """dense.py and local_tutor.py change torch's thread count for the whole process. Reset it
    after every model load, so all configurations are timed with the same number of threads."""
    torch = sys.modules.get("torch")
    if torch is not None and threads:
        torch.set_num_threads(threads)


def free_gpu_cache():
    """Return GPU memory that torch cached but no longer uses; loaded models stay."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()


def reset_gpu_peak():
    """Start measuring peak GPU memory anew for the next configuration."""
    free_gpu_cache()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def gpu_peak_mb():
    """Most GPU memory torch held since the last reset_gpu_peak(), or None without a GPU."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 2**20
    return None


def run_grid(
    db,
    cases,
    *,
    split,
    top_k,
    chunk_names,
    retrievers,
    models,
    prompts,
    captions=None,
    materials=(),
    limit=None,
    out=None,
    threads=None,
    log=print,
):
    """retrievers: [(name, spec)], spec None for rag:bm25|dense|hybrid.
    models: [(name, LLM spec)], spec None for the extractive ask().
    threads: torch CPU threads for every configuration (None leaves torch's setting alone).
    Returns one summary dict per configuration; with `out`, also writes the result files."""
    selected = [case for case in cases if case["split"] == split][:limit]
    if not selected:
        raise ValueError(f"No {split} cases")
    if top_k < 1:
        raise ValueError("top-k must be positive")
    generators = load_models(models, prompts, log)
    pin_threads(threads)
    results = open(out / "results.jsonl", "w", encoding="utf-8") if out else None
    summaries = []
    try:
        for chunk_name in chunk_names:
            chunks = rag.chunking(chunk_name)
            corpus, corpus_stats = build_corpus(db, chunks, captions, materials)
            log(
                f"chunks {chunk_name}: corpus {corpus[:12]}, {corpus_stats['chunks']} chunks, "
                f"mean {corpus_stats['chunk_words_mean']:.0f} words"
            )
            for retriever_name, spec in retrievers:
                search, retriever_config = make_search(db, corpus, retriever_name, spec)
                pin_threads(threads)
                # Untimed warm-up, with the candidate depth ask() uses.
                search(selected[0]["question"], max(50, 3 * top_k))
                retrieval = MeasuredRetrieval(search)
                for model_name, prompt, generator, model_setup in generators:
                    config_id = f"{chunk_name}|{retriever_name}|{model_name}|{prompt}"
                    records = []
                    reset_gpu_peak()
                    for case in selected:
                        record = {
                            "config": config_id,
                            **run_case(db, case, top_k, retrieval, generator),
                        }
                        records.append(record)
                        if results:
                            results.write(json.dumps(record, ensure_ascii=False) + "\n")
                            results.flush()
                    summary = {
                        "config": config_id,
                        "chunk_size": chunk_name,
                        "retriever": retriever_name,
                        "model": model_name,
                        "prompt": prompt,
                        "top_k": top_k,
                        **{key: value for key, value in corpus_stats.items() if key != "corpus_id"},
                        "corpus_id": corpus,
                        "index_ms": retriever_config["index_ms"],
                        "index_cost_usd": retriever_config["index_cost_usd"],
                        "model_load_ms": model_setup["model_load_ms"],
                        "gpu_peak_mb": gpu_peak_mb(),
                        **summarize(records),
                    }
                    summaries.append(summary)
                    if out:
                        write_summary(out / "summary.csv", summaries)
                        append_config(
                            out / "config.json",
                            config_id,
                            {
                                "chunking": asdict(chunks),
                                "corpus": corpus_stats,
                                "retrieval": retriever_config,
                                **model_setup,
                            },
                        )
                    log(progress(summary))
    finally:
        if results:
            results.close()
    return summaries


def progress(summary):
    """One log line with a configuration's main metrics."""

    def show(key, scale=1, digits=3):
        value = summary[key]
        return "-" if value is None else f"{value * scale:.{digits}f}"

    return (
        f"{summary['config']}: hit {show('context_hit_at_k')}, route {show('route_accuracy')}, "
        f"cite {show('citation_precision')}, e2e p50 {show('e2e_ms_p50', digits=0)} ms, "
        f"cpu {show('e2e_cpu_ms_mean', digits=0)} ms, hops {show('search_hops_mean', digits=2)}, "
        f"${summary['cost_usd_total']:.4f}"
    )


def write_summary(path, summaries):
    """Rewrite summary.csv with every configuration finished so far."""
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


def append_config(path, config_id, value):
    """Record one configuration's setup under "configurations" in config.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    data["configurations"][config_id] = value
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def package_versions():
    """The installed version of each library in PACKAGES, or None when it is missing."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def environment():
    """Python, platform, git commit, library versions and, when torch is loaded, the device
    it ran on."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "sqlite": sqlite3.sqlite_version,
        "git_commit": commit,
        "packages": package_versions(),
    }
    if "torch" in sys.modules:
        import settings

        torch = sys.modules["torch"]
        device = settings.torch_device()
        info.update(
            torch=torch.__version__,
            torch_threads=torch.get_num_threads(),
            cuda_available=torch.cuda.is_available(),
            **settings.device_info(device),
            dtype=str(settings.torch_dtype(device)).removeprefix("torch."),
        )
    return info


def build_parser(config):
    """Options with defaults from the settings file: [experiments], plus [corpus] and top_k."""
    grid, corpus = config["experiments"], config["corpus"]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", help="settings file (default config.toml)")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(corpus["db"]),
        help="database for the corpora; new chunk sizes are added to it",
    )
    parser.add_argument("--eval", type=Path, default=Path(grid["eval"]))
    parser.add_argument("--split", choices=("dev", "test"), default=grid["split"])
    parser.add_argument(
        "--limit",
        type=int,
        default=grid["limit"] or None,
        help="only the first N questions of the split (smoke runs)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=config["retrieval"]["top_k"],
        help="passages given to the model",
    )
    parser.add_argument(
        "--captions", default=corpus["captions"] or "none", help="caption JSON directory, or 'none'"
    )
    parser.add_argument(
        "--materials", nargs="*", default=corpus["materials"], help="prepared source JSONL files"
    )
    parser.add_argument(
        "--chunks",
        nargs="+",
        default=grid["chunks"],
        metavar="SIZE",
        help="'default' (180 words) and/or chunk sizes in words, e.g. default 256 512",
    )
    parser.add_argument(
        "--retrievers",
        nargs="+",
        default=grid["retrievers"],
        metavar="RETRIEVER",
        help="src/retriever presets, JSON spec files, or rag:bm25 rag:dense rag:hybrid",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=grid["models"],
        metavar="MODEL",
        help="extractive, qwen, qwen:<Hugging Face ID>, openai, openai:<model ID>",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=grid["prompts"],
        metavar="PROMPT",
        help=f"{', '.join(PROMPTS)}",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=config["hardware"]["threads"],
        help="torch CPU threads for every configuration (dense.py uses 4)",
    )
    parser.add_argument(
        "--device",
        help="local models' device: auto, cpu, cuda, cuda:<n> or mps "
        f"(default {config['hardware']['device']})",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        help=f"local answer model's weights (default {config['hardware']['dtype']})",
    )
    parser.add_argument(
        "--out", type=Path, help="output folder (default .rag-cache/experiments/<time>)"
    )
    parser.add_argument(
        "--allow-openai",
        action="store_true",
        help="confirm the instructor approved sending course text to OpenAI "
        "(command line only, never in the settings file)",
    )
    return parser


def parse_args(argv=None):
    """Read --config first, since the settings file supplies the other options' defaults."""
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--config")
    known, _ = early.parse_known_args(argv)
    if known.config:
        os.environ["COURSE_RAG_CONFIG"] = known.config
    rag.load_env()
    try:
        config = rag.load_settings()
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from exc
    parser = build_parser(config)
    args = parser.parse_args(argv)
    # Flags beat the settings file: set them before any model loads.
    if args.device:
        os.environ["COURSE_RAG_DEVICE"] = args.device
    if args.dtype:
        os.environ["COURSE_RAG_DTYPE"] = args.dtype
    return parser, args, config


def main():
    parser, args, config = parse_args()
    try:
        unknown = [name for name in args.prompts if name not in PROMPTS]
        if unknown:
            raise ValueError(
                f"Unknown prompt {', '.join(unknown)}. Available: {', '.join(PROMPTS)}"
            )
        retrievers = [(name, retriever_spec(name)) for name in args.retrievers]
        models = [(name, None if name == EXTRACTIVE else model_spec(name)) for name in args.models]
        openai = [name for name, spec in retrievers + models if uses_openai(spec)]
        if openai and not args.allow_openai:
            raise ValueError(
                f"Uses the paid OpenAI API: {', '.join(openai)}. OpenAI answer models and "
                "dense-openai send course text, which needs the instructor's approval; "
                "multi-query and hyde send only the questions. Pass --allow-openai to run."
            )
        captions = None if args.captions.lower() == "none" else Path(args.captions)
        if captions and not captions.is_dir():
            raise ValueError(f"Caption directory does not exist: {captions}")
        cases = rag.read_jsonl(args.eval)
        started = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = args.out or ROOT / ".rag-cache" / "experiments" / started
        out.mkdir(parents=True, exist_ok=True)
        settings_text = Path(config["file"]).read_text(encoding="utf-8") if config["file"] else None
        (out / "config.json").write_text(
            json.dumps(
                {
                    "command": sys.argv[1:],
                    "settings_file": config["file"],
                    "settings_text": settings_text,
                    "eval": str(args.eval),
                    "split": args.split,
                    "limit": args.limit,
                    "eval_version": hashlib.sha256(rag.stable_json(cases).encode()).hexdigest(),
                    "top_k": args.top_k,
                    "chunks": args.chunks,
                    "retrievers": dict(retrievers),
                    "models": dict(models),
                    "prompts": {name: PROMPTS[name] for name in args.prompts},
                    "configurations": {},
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        with closing(sqlite3.connect(args.db)) as db:
            db.row_factory = sqlite3.Row
            db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
            summaries = run_grid(
                db,
                cases,
                split=args.split,
                top_k=args.top_k,
                chunk_names=args.chunks,
                retrievers=retrievers,
                models=models,
                prompts=args.prompts,
                captions=captions,
                materials=args.materials,
                limit=args.limit,
                out=out,
                threads=args.threads,
                log=lambda line: print(line, file=sys.stderr, flush=True),
            )
        data = json.loads((out / "config.json").read_text(encoding="utf-8"))
        data["environment"] = environment()
        (out / "config.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps({"out": str(out), "configurations": len(summaries)}, indent=2))
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()

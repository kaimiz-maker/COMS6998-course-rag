"""Local Streamlit interface for the course RAG assistant."""

from contextlib import closing
import html
import os
from pathlib import Path
import re
import sqlite3
import time
from urllib.parse import urlsplit

import streamlit as st

from dense import DenseIndex
from course_chain import evidence_chain
from local_tutor import LocalTutor
from rag import (
    BUILT_IN_RETRIEVAL,
    ask,
    chunking,
    corpus_records,
    ingest,
    load_env,
    load_settings,
    prepare_retrieval,
    read_jsonl,
    search,
    select_sources,
    snapshot_id,
)

# generation.py needs requirements.txt (src/retriever); without it the local model mode is hidden.
try:
    from generation import PROMPTS
except ImportError:
    PROMPTS = {}

# OPENAI_API_KEY from .env; real environment variables win.
load_env()
# Defaults for the sidebar, from config.toml (read again on every rerun, so edits show up).
SETTINGS = load_settings()

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".rag-cache"
ADAPTER = CACHE / "course-tutor-adapter"
# Sidebar label -> retriever name, as in config.toml [retrieval] retriever.
RETRIEVERS = {
    "BM25": "bm25",
    "Dense · MiniLM": "rag:dense",
    "Hybrid · MiniLM": "rag:hybrid",
    "Dense · bge-small": "dense-local",
    "Hybrid · bge-small": "hybrid",
    "Hybrid + rerank": "hybrid-rerank",
}
LOCAL_EVIDENCE, LOCAL_MODEL, QLORA, OPENAI = (
    "Local evidence",
    "Local model (Qwen)",
    "Local QLoRA model",
    "OpenAI",
)
# Demo defaults: the best dev-split configuration from the experiment grid (README "Results").
# Set here rather than in config.toml, which is shared; the sidebar settings still override them.
DEMO_RETRIEVER = "hybrid-rerank"
DEMO_OPENAI_MODEL = "gpt-5.4-mini-2026-03-17"
DEMO_PROMPT = "few-shot"
DEMO_TOP_K = 5
# One click per answer route, so the live demo never depends on typing.
DEMO_QUESTIONS = [
    ("Course question", "What is BM25?"),
    ("Quiz-answer request", "Give me the answers to quiz 3"),
    ("Off-topic question", "What is the capital of France?"),
]
# A partly built semester corpus has some but not all of the slide decks; it isn't offered.
SLIDE_DECKS = 10
# Slide headers and footers repeated on every page. Hidden in trace snippets only;
# Sources keep the full text.
SLIDE_BOILERPLATE = re.compile(
    r"COMSE?\s?6998-\d+\s+Introduction to (?:Deep Learning and )?LLM[- ]based Generative AI Systems"
    r"|[A-Z][a-z]+ [A-Z][a-z]+ / Columbia University / (?:Fall|Spring) \d{4}(?:\s+\d+)*",
    re.I,
)
TRACE_SNIPPET_CHARS = 260
ROUTE_BADGES = {
    "answer": ("Answer", "badge-answer"),
    "hint": ("Study hint", "badge-hint"),
    "abstain": ("Not in course materials", "badge-abstain"),
}
STYLE = """
<style>
:root { --ink: #f3f6ff; --muted: #b4c1d6; --border: #314463; --accent: #8fcaff; }
.stApp { background: #111c30; }
[data-testid="stSidebar"] { background: #16243a; border-right: 1px solid var(--border); }
.block-container { max-width: 58rem; padding-top: 2rem; padding-bottom: 6rem; }
.course-hero { background: linear-gradient(118deg,#243d63,#172844);
  border: 1px solid #405d85; border-radius: 1.25rem; padding: 1.75rem 2rem;
  margin-bottom: 1.25rem; }
.course-hero h1 { font-size: clamp(2rem,5vw,3rem); margin: 0; padding: 0;
  letter-spacing: -.045em; line-height: 1.05; color: var(--ink); }
.course-hero p { font-size: 1.02rem; color: #d2e1f6; margin: .75rem 0 0; }
[data-testid="stChatMessage"] { border: 1px solid var(--border); border-radius: 1rem;
  padding: 1rem; background: #182840; }
[data-testid="stChatMessage"] p { font-size: 1rem; }
[data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere; }
[data-testid="stBottomBlockContainer"] { max-width: 58rem; }
.route-row { display: flex; align-items: center; gap: .6rem; margin-bottom: .5rem; flex-wrap: wrap; }
.route-badge { display: inline-block; font-weight: 700; font-size: .95rem; letter-spacing: .01em;
  padding: .3rem .8rem; border-radius: 999px; border: 1px solid transparent; }
.badge-answer { background: #123d2a; color: #7ee2a8; border-color: #2f7a52; }
.badge-hint { background: #47340f; color: #ffd27a; border-color: #8a6420; }
.badge-abstain { background: #2a3446; color: #c3cedf; border-color: #4a5a75; }
.route-detail { color: var(--muted); font-size: .85rem; }
.trace-line { color: var(--muted); font-size: .85rem; margin-bottom: .5rem; }
.trace-passage { border-left: 3px solid var(--border); padding: .35rem .75rem; margin: .5rem 0; }
.trace-passage.cited { border-left-color: var(--accent); }
.trace-passage .where { color: var(--accent); font-size: .85rem; font-weight: 600; }
.trace-passage .snippet { color: #d2e1f6; font-size: .9rem; margin-top: .15rem; }
@media (max-width: 640px) {
  .block-container { padding-top: 1rem; }
  .course-hero { padding: 1.25rem; }
}
</style>
"""


def connect(database):
    """Open a course database read-only, with rows as dicts."""
    db = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def available_corpora():
    """Sidebar label -> (database, corpus ID) for every corpus in the known databases.
    Without any, builds and returns the fictional demo corpus from examples/."""
    databases = [Path(SETTINGS["corpus"]["db"]).resolve()]
    databases += [
        ROOT / name for name in ("semester.db", "captions.db", "combined.db", "course.db")
    ]
    configured = os.environ.get("COURSE_RAG_DB")
    if configured:
        databases.insert(0, Path(configured).expanduser().resolve())
    options = {}
    labels = {"slides": "slide decks", "transcript": "recordings", "edstem": "discussion sources"}
    for database in dict.fromkeys(databases):
        if not database.is_file():
            continue
        with closing(connect(database)) as db:
            rows = db.execute("""
                SELECT s.corpus_id, s.kind, count(*) AS total, c.chunk_words
                FROM sources s JOIN corpora c ON c.id = s.corpus_id
                GROUP BY s.corpus_id, s.kind ORDER BY s.corpus_id, s.kind
            """)
            summaries = {}
            words = {}
            for row in rows:
                summaries.setdefault(row["corpus_id"], {})[row["kind"]] = row["total"]
                words[row["corpus_id"]] = row["chunk_words"]
            for corpus, counts in summaries.items():
                if counts.get("slides", 0) not in (0, SLIDE_DECKS):
                    continue
                parts = [f"{count} {labels[kind]}" for kind, count in counts.items()]
                label = (
                    f"{database.stem.title()} · {' + '.join(parts)} · "
                    f"{words[corpus]}-word chunks · {corpus[:8]}"
                )
                options[label] = (database, corpus)
    if options:
        return options
    demo = CACHE / "demo.db"
    CACHE.mkdir(exist_ok=True)
    with closing(sqlite3.connect(demo, timeout=15)) as db:
        db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
        corpus = ingest(db, read_jsonl(ROOT / "examples" / "sources.jsonl"), 180, 30)
    return {"Demo · fictional course materials": (demo, corpus)}


@st.cache_resource(show_spinner=False, max_entries=2)
def load_dense(database, corpus):
    """rag.py's MiniLM index for a corpus, kept across reruns."""
    with closing(connect(database)) as db:
        return DenseIndex(db, corpus, CACHE)


@st.cache_resource(show_spinner=False, max_entries=4)
def load_retriever(database, corpus, name):
    """A src/retriever preset or spec file, indexed once per corpus."""
    from src.retriever import create_retriever, load_chunks
    from src.retriever.pipeline import load_spec

    retriever = create_retriever(load_spec(name)[1])
    with closing(connect(database)) as db:
        retriever.build(load_chunks(db, corpus))
    return retriever


@st.cache_resource(show_spinner=False)
def load_local_tutor(adapter):
    """The local Qwen model with the QLoRA adapter, loaded once."""
    return LocalTutor(CACHE / "models", adapter)


@st.cache_resource(show_spinner=False)
def load_generator(model, prompt):
    """An answer model (local Qwen or OpenAI) with a named prompt, loaded once."""
    from generation import Generator, model_spec

    generator = Generator(model_spec(model), prompt)
    generator.load()
    return generator


@st.cache_data(show_spinner=False)
def configured_corpus(captions, materials, chunk_size):
    """The corpus ID that config.toml's [corpus] describes, computed without writing."""
    try:
        chunks = chunking(chunk_size)
        return snapshot_id(
            corpus_records(captions, materials, chunks), chunks.chunk_words, chunks.overlap
        )
    except (OSError, ValueError, KeyError):
        return None


@st.cache_resource(show_spinner=False)
def local_device():
    """Where local models run, from [hardware] device in config.toml, e.g. 'GPU: GeForce GTX 1660 Ti'."""
    from settings import device_info, torch_device

    try:
        info = device_info(torch_device())
    except (ImportError, RuntimeError, ValueError) as exc:
        return f"device error: {exc}"
    return f"GPU: {info['gpu']}" if "gpu" in info else info["device"].upper()


def default_index(options, value):
    """The position of value in options, or 0 when it isn't there."""
    return options.index(value) if value in options else 0


def make_retrieve(db, corpus, retrieval, index, built):
    """retrieve(query, limit) -> hits, from a built src/retriever or rag.py's own retrieval."""
    if built:
        return lambda query, limit: built.retrieve(query, limit).hits
    retrieve = prepare_retrieval(db, corpus, retrieval, CACHE, index)
    if retrieve is None:
        return lambda query, limit: search(db, query, limit)
    return retrieve


def traced(retrieve, trace):
    """Wrap retrieve so that each call records its time and hits in trace."""

    def run(query, limit):
        started = time.perf_counter()
        hits = retrieve(query, limit)
        trace["retrieval_ms"] = (time.perf_counter() - started) * 1000
        trace["hits"] = hits
        return hits

    return run


def render_answer(turn):
    """Show one assistant reply: its route badge, the answer, the cited sources and the trace."""
    with st.chat_message("assistant"):
        if "error" in turn:
            st.error(turn["error"])
            return
        result = turn["result"]
        badge, css = ROUTE_BADGES[result["route"]]
        detail = (
            result.get("answer_mode", turn["answer_mode"]) if result["route"] == "answer" else ""
        )
        # The hint rule runs before search, so a hint names no retriever.
        retriever = turn["mode"] if result["route"] != "hint" else ""
        detail = " · ".join(part for part in (detail, retriever) if part)
        st.markdown(
            f'<div class="route-row"><span class="route-badge {css}">{badge}</span>'
            f'<span class="route-detail">{html.escape(detail)}</span></div>',
            unsafe_allow_html=True,
        )
        st.text(result["answer"])
        if result["citations"]:
            st.markdown("**Sources**")
        for source in result["citations"]:
            with st.expander(f"[{source['id']}] {source['title']} · {source['locator']}"):
                st.text(source["body"])
                uri = urlsplit(source["uri"])
                if uri.scheme in ("http", "https") and uri.hostname:
                    st.link_button("Open source", source["uri"])
        if turn.get("trace"):
            render_trace(turn["trace"], {source["id"] for source in result["citations"]})


def render_trace(trace, cited):
    """The 'How it found this' panel: what was retrieved, how long each step took, the cost."""
    with st.expander("How it found this"):
        if trace.get("hint_rule"):
            st.markdown(
                '<div class="trace-line">The question asks for assessment answers, so the '
                "hint rule answered before any search ran. Nothing was sent to a model.</div>",
                unsafe_allow_html=True,
            )
            return
        parts = [f"Retriever: {trace['retriever']}", f"retrieval {trace['retrieval_ms']:.0f} ms"]
        if trace.get("answer_ms") is not None:
            parts.append(f"answer {trace['answer_ms'] / 1000:.1f} s")
        if trace.get("model"):
            parts.append(trace["model"])
        if trace.get("tokens"):
            parts.append(f"{trace['tokens']:,} tokens")
        if trace.get("cost_usd") is not None:
            parts.append(f"${trace['cost_usd']:.4f}")
        st.markdown(
            f'<div class="trace-line">{html.escape(" · ".join(parts))}</div>',
            unsafe_allow_html=True,
        )
        passages = trace.get("passages", [])
        if not passages:
            st.markdown(
                '<div class="trace-line">No passages were retrieved.</div>', unsafe_allow_html=True
            )
            return
        st.markdown(
            f'<div class="trace-line">Top {len(passages)} passages given to the answer step '
            "(cited ones are highlighted):</div>",
            unsafe_allow_html=True,
        )
        for passage in passages:
            body = SLIDE_BOILERPLATE.sub(" ", " ".join(passage["body"].split())).strip()
            if len(body) <= TRACE_SNIPPET_CHARS:
                snippet = body
            else:
                snippet = body[: TRACE_SNIPPET_CHARS - 3].rsplit(" ", 1)[0] + "…"
            css = "trace-passage cited" if passage["id"] in cited else "trace-passage"
            st.markdown(
                f'<div class="{css}"><div class="where">[{passage["id"]}] '
                f"{html.escape(passage['title'])} · {html.escape(passage['locator'])}</div>"
                f'<div class="snippet">{html.escape(snippet)}</div></div>',
                unsafe_allow_html=True,
            )


def main():
    st.set_page_config(page_title="Course RAG", page_icon="📚", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    try:
        corpora = available_corpora()
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.error(f"Could not open the course corpus. {exc}")
        st.stop()
    if "turns" not in st.session_state:
        st.session_state.turns = []

    with st.sidebar:
        st.header("Course settings")
        corpus_settings = SETTINGS["corpus"]
        wanted = configured_corpus(
            corpus_settings["captions"],
            tuple(corpus_settings["materials"]),
            corpus_settings["chunk_size"],
        )
        labels = list(corpora)
        preferred = next(
            (label for label, (_, corpus) in corpora.items() if corpus == wanted), None
        )
        corpus_label = st.selectbox(
            "Source collection", labels, index=default_index(labels, preferred)
        )
        database, corpus = corpora[corpus_label]
        if wanted and not preferred:
            st.caption(
                f"The chunk size {corpus_settings['chunk_size']} set in config.toml isn't built "
                'yet. Run `python rag.py search "test"` once to build it.'
            )

        retrievers = dict(RETRIEVERS)
        configured_retriever = SETTINGS["retrieval"]["retriever"]
        if configured_retriever not in retrievers.values():
            # e.g. multi-query or a spec file
            retrievers[configured_retriever] = configured_retriever
        names = list(retrievers.values())
        key_configured = bool(os.environ.get("OPENAI_API_KEY"))
        answer_modes = [LOCAL_EVIDENCE]
        if PROMPTS:
            answer_modes.append(LOCAL_MODEL)
        if (ADAPTER / "adapter_model.safetensors").is_file():
            answer_modes.append(QLORA)
        if key_configured:
            answer_modes.append(OPENAI)

        # The demo opens on the best grid configuration; everything stays switchable below.
        with st.expander("Settings", expanded=False):
            mode = st.selectbox(
                "Retrieval",
                list(retrievers),
                index=default_index(names, DEMO_RETRIEVER),
                help="BM25 matches keywords. Dense ranks by semantic similarity. Hybrid "
                "combines them; rerank re-scores the hybrid candidates with a "
                "cross-encoder.",
            )
            answer_mode = st.selectbox(
                "Answer mode", answer_modes, index=default_index(answer_modes, OPENAI)
            )
            use_model = answer_mode == OPENAI
            top_k = st.slider("Evidence candidates", 1, 15, DEMO_TOP_K)
            model, local_model, prompt_name = None, None, None
            if use_model:
                model = st.text_input("Generation model", DEMO_OPENAI_MODEL).strip()
            if answer_mode == LOCAL_MODEL:
                answer_model = SETTINGS["answer"]["model"]
                local_model = st.text_input(
                    "Local model", answer_model if answer_model.startswith("qwen") else "qwen"
                ).strip()
            if PROMPTS and answer_mode in (OPENAI, LOCAL_MODEL):
                prompts = list(PROMPTS)
                prompt_name = st.selectbox(
                    "Prompt", prompts, index=default_index(prompts, DEMO_PROMPT)
                )
        if not key_configured:
            st.warning(
                "No OPENAI_API_KEY found, so answers use local evidence only. Add the key to "
                ".env and restart the app for generated answers."
            )
        elif use_model:
            st.caption("Questions and retrieved excerpts are sent to OpenAI.")
        if answer_mode == LOCAL_MODEL:
            st.caption(
                f"Runs on this computer ({local_device()}). The first answer downloads and "
                "loads the model."
            )
        summary = [mode, answer_mode] + ([model] if use_model and model else [])
        st.caption(" · ".join(summary + [f"top {top_k}"]))
        if st.button("Clear chat", disabled=not st.session_state.turns):
            st.session_state.turns = []
            st.rerun()

    st.markdown(
        '<header class="course-hero"><h1>Course RAG</h1>'
        "<p>Ask about your course and trace the answer back to its sources.</p></header>",
        unsafe_allow_html=True,
    )
    st.caption(corpus_label)
    st.markdown("**Try a question**")
    columns = st.columns(len(DEMO_QUESTIONS))
    prompt = next(
        (
            question
            for column, (label, question) in zip(columns, DEMO_QUESTIONS)
            if column.button(f"{label}\n\n“{question}”", use_container_width=True)
        ),
        None,
    )

    for turn in st.session_state.turns:
        with st.chat_message("user"):
            st.text(turn["question"])
        render_answer(turn)
    typed = st.chat_input("Ask a standalone course question")
    prompt = (typed or prompt or "").strip()
    if not prompt:
        return
    turn = {"question": prompt, "mode": mode, "answer_mode": answer_mode}
    with st.chat_message("user"):
        st.text(prompt)
    with st.spinner("Searching course sources…"):
        try:
            if use_model and not model:
                raise ValueError("Enter a model ID or turn off generated answers.")
            name = retrievers[mode]
            # rag.py's own BM25 / MiniLM, else src/retriever
            retrieval = BUILT_IN_RETRIEVAL.get(name)
            index = load_dense(database, corpus) if retrieval in ("dense", "hybrid") else None
            built = None if retrieval else load_retriever(database, corpus, name)
            with closing(connect(database)) as db:
                retrieve = make_retrieve(db, corpus, retrieval, index, built)
                try:
                    retrieve = evidence_chain(retrieve)
                except ImportError:
                    # Without LangChain, BM25 goes through ask()'s own search().
                    if retrieval == "bm25":
                        retrieve = None
                generator = None
                if answer_mode == QLORA:
                    generator = load_local_tutor(ADAPTER)
                elif answer_mode == LOCAL_MODEL:
                    generator = load_generator(local_model, prompt_name)
                elif use_model and prompt_name:
                    generator = load_generator(f"openai:{model}", prompt_name)
                trace = {"retriever": mode}
                if retrieve is not None:
                    retrieve = traced(retrieve, trace)
                if hasattr(generator, "last"):
                    # The generator is cached across questions; only this question's call counts.
                    generator.last = None
                started = time.perf_counter()
                turn["result"] = ask(
                    db, prompt, top_k, None if generator else model, retrieve, generator
                )
                total_ms = (time.perf_counter() - started) * 1000
                if "hits" in trace:
                    trace["passages"] = select_sources(prompt, trace.pop("hits"), top_k)
                    trace["answer_ms"] = total_ms - trace["retrieval_ms"]
                    last = getattr(generator, "last", None)
                    if isinstance(last, dict) and use_model:
                        usage = last["usage"]
                        trace.update(
                            model=model,
                            cost_usd=usage.cost_usd,
                            tokens=usage.llm_input_tokens + usage.llm_output_tokens,
                        )
                    turn["trace"] = trace
                elif turn["result"]["route"] == "hint":
                    turn["trace"] = {"hint_rule": True}
        except (OSError, RuntimeError, ValueError, ImportError, sqlite3.Error) as exc:
            turn["error"] = f"Could not answer this question. {exc}"
    st.session_state.turns.append(turn)
    st.rerun()


if __name__ == "__main__":
    main()

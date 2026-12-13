"""Local Streamlit interface for the course RAG assistant."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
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
    default_model,
    ingest,
    load_env,
    load_settings,
    prepare_retrieval,
    read_jsonl,
    search,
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
# A partly built semester corpus has some but not all of the slide decks; it isn't offered.
SLIDE_DECKS = 10
# Example question buttons: label -> question.
SUGGESTIONS = {
    "How does in-context learning work?": "Does in-context learning require weight updates?",
    "Why is MoE called sparse?": "Why is a mixture-of-experts model called sparse?",
    "What is BM25?": "What is BM25?",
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
    """A local answer model with a named prompt, loaded once."""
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


def openai_model_id(answer_model, default):
    """The OpenAI model to preselect for config.toml's [answer] model: its ID after
    openai:, a bare model ID as is, else the default ([openai] chat_model)."""
    kind, _, model_id = answer_model.partition(":")
    if kind == "openai" and model_id:
        return model_id
    if kind not in ("extractive", "qwen", "openai"):
        return answer_model
    return default


def suggested_questions(database):
    """The example questions that the materials in this database can answer."""
    examples = list(SUGGESTIONS.items())
    if database.name in {"semester.db", "combined.db"}:
        return examples[:2]
    if database.name == "captions.db":
        return examples[1:2]
    return examples[2:]


def make_retrieve(db, corpus, retrieval, index, built):
    """retrieve(query, limit) -> hits, from a built src/retriever or rag.py's own retrieval."""
    if built:
        return lambda query, limit: built.retrieve(query, limit).hits
    retrieve = prepare_retrieval(db, corpus, retrieval, CACHE, index)
    if retrieve is None:
        return lambda query, limit: search(db, query, limit)
    return retrieve


def render_answer(turn):
    """Show one assistant reply: its route, the answer and expandable cited sources."""
    with st.chat_message("assistant"):
        if "error" in turn:
            st.error(turn["error"])
            return
        result = turn["result"]
        label = {
            "answer": result.get("answer_mode", turn["answer_mode"]),
            "hint": "Study hint",
            "abstain": "Insufficient evidence",
        }[result["route"]]
        st.caption(f"{label} · {turn['mode']}")
        st.text(result["answer"])
        if result["citations"]:
            st.markdown("**Sources**")
        for source in result["citations"]:
            with st.expander(f"[{source['id']}] {source['title']} · {source['locator']}"):
                st.text(source["body"])
                uri = urlsplit(source["uri"])
                if uri.scheme in ("http", "https") and uri.hostname:
                    st.link_button("Open source", source["uri"])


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
        mode = st.selectbox(
            "Retrieval",
            list(retrievers),
            index=default_index(names, configured_retriever),
            help="BM25 matches keywords. Dense ranks by semantic similarity. Hybrid "
            "combines them; rerank re-scores the hybrid top 30 with a cross-encoder.",
        )

        answer_model = SETTINGS["answer"]["model"]
        kind = answer_model.partition(":")[0]
        key_configured = bool(os.environ.get("OPENAI_API_KEY"))
        answer_modes = [LOCAL_EVIDENCE]
        if PROMPTS:
            answer_modes.append(LOCAL_MODEL)
        if (ADAPTER / "adapter_model.safetensors").is_file():
            answer_modes.append(QLORA)
        if key_configured:
            answer_modes.append(OPENAI)
        configured_mode = {"extractive": LOCAL_EVIDENCE, "qwen": LOCAL_MODEL}.get(kind, OPENAI)
        answer_mode = st.selectbox(
            "Answer mode", answer_modes, index=default_index(answer_modes, configured_mode)
        )
        use_model = answer_mode == OPENAI
        if not key_configured:
            st.caption(
                "Set OPENAI_API_KEY in .env before starting the app to enable generated answers."
            )
        if use_model:
            st.caption("Questions and retrieved excerpts are sent to OpenAI.")
        if answer_mode == LOCAL_MODEL:
            st.caption(
                f"Runs on this computer ({local_device()}). The first answer downloads and "
                "loads the model."
            )
        with st.expander("Advanced settings"):
            top_k = st.slider(
                "Evidence candidates", 1, 15, min(max(SETTINGS["retrieval"]["top_k"], 1), 15)
            )
            model = None
            if use_model:
                openai_id = openai_model_id(answer_model, default_model())
                model = st.text_input("Generation model", openai_id).strip()
            local_model, prompt_name = None, None
            if answer_mode == LOCAL_MODEL:
                local_model = st.text_input(
                    "Local model", answer_model if kind == "qwen" else "qwen"
                ).strip()
                prompts = list(PROMPTS)
                prompt_name = st.selectbox(
                    "Prompt", prompts, index=default_index(prompts, SETTINGS["answer"]["prompt"])
                )
        if st.button("Clear chat", disabled=not st.session_state.turns):
            st.session_state.turns = []
            st.rerun()

    st.markdown(
        '<header class="course-hero"><h1>Course RAG</h1>'
        "<p>Ask about your course and trace the answer back to its sources.</p></header>",
        unsafe_allow_html=True,
    )
    st.caption("Local mode · cited evidence" if answer_mode == LOCAL_EVIDENCE else answer_mode)
    if not st.session_state.turns:
        st.markdown("**Try a question**")
        examples = suggested_questions(database)
        columns = st.columns(len(examples))
        prompt = next(
            (
                question
                for column, (label, question) in zip(columns, examples)
                if column.button(label, use_container_width=True)
            ),
            None,
        )
    else:
        prompt = None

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
                turn["result"] = ask(db, prompt, top_k, model, retrieve, generator)
        except (OSError, RuntimeError, ValueError, ImportError, sqlite3.Error) as exc:
            turn["error"] = f"Could not answer this question. {exc}"
    st.session_state.turns.append(turn)
    st.rerun()


if __name__ == "__main__":
    main()

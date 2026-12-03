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
from rag import ask, default_model, ingest, load_env, prepare_retrieval, read_jsonl, search

load_env()  # OPENAI_API_KEY and OPENAI_MODEL from .env; real environment variables win

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".rag-cache"
ADAPTER = CACHE / "course-tutor-adapter"
MODES = {"BM25": "bm25", "Dense": "dense", "Hybrid": "hybrid"}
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
    db = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def available_corpora():
    databases = [ROOT / name for name in ("semester.db", "captions.db", "combined.db", "course.db")]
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
                SELECT corpus_id, kind, count(*) AS total
                FROM sources GROUP BY corpus_id, kind ORDER BY corpus_id, kind
            """)
            summaries = {}
            for row in rows:
                summaries.setdefault(row["corpus_id"], {})[row["kind"]] = row["total"]
            for corpus, counts in summaries.items():
                if counts.get("slides", 0) not in (0, 10):
                    continue
                parts = [f"{count} {labels[kind]}" for kind, count in counts.items()]
                label = f'{database.stem.title()} · {" + ".join(parts)} · {corpus[:8]}'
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
    with closing(connect(database)) as db:
        return DenseIndex(db, corpus, CACHE)


@st.cache_resource(show_spinner=False)
def load_local_tutor(adapter):
    return LocalTutor(CACHE / "models", adapter)


def render_answer(turn):
    with st.chat_message("assistant"):
        if "error" in turn:
            st.error(turn["error"])
            return
        result = turn["result"]
        label = {"answer": result.get("answer_mode", turn["answer_mode"]), "hint": "Study hint",
                 "abstain": "Insufficient evidence"}[result["route"]]
        st.caption(f'{label} · {turn["mode"]}')
        st.text(result["answer"])
        if result["citations"]:
            st.markdown("**Sources**")
        for source in result["citations"]:
            with st.expander(f'[{source["id"]}] {source["title"]} · {source["locator"]}'):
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
        corpus_label = st.selectbox("Source collection", list(corpora))
        database, corpus = corpora[corpus_label]
        vector_ready = database.name == "semester.db" and any(CACHE.glob(f"{corpus}-*.npy"))
        mode = st.radio("Retrieval", list(MODES), index=2 if vector_ready else 0, horizontal=True,
                        help="BM25 matches keywords. Dense ranks by semantic similarity. Hybrid combines them.")
        key_configured = bool(os.environ.get("OPENAI_API_KEY"))
        local_ready = (ADAPTER / "adapter_model.safetensors").is_file()
        answer_modes = ["Local evidence"]
        if local_ready:
            answer_modes.append("Local QLoRA model")
        if key_configured:
            answer_modes.append("OpenAI")
        answer_mode = st.selectbox("Answer mode", answer_modes)
        use_model = answer_mode == "OpenAI"
        if not key_configured:
            st.caption("Set OPENAI_API_KEY in .env before starting the app to enable generated answers.")
        if use_model:
            st.caption("Questions and retrieved excerpts are sent to OpenAI.")
        with st.expander("Advanced settings"):
            top_k = st.slider("Evidence candidates", 1, 15, 5)
            model = (st.text_input("Generation model", default_model()).strip()
                     if use_model else None)
        if st.button("Clear chat", disabled=not st.session_state.turns):
            st.session_state.turns = []
            st.rerun()

    st.markdown(
        '<header class="course-hero"><h1>Course RAG</h1>'
        '<p>Ask about your course and trace the answer back to its sources.</p></header>',
        unsafe_allow_html=True,
    )
    st.caption("Local mode · cited evidence" if answer_mode == "Local evidence" else answer_mode)
    if not st.session_state.turns:
        st.markdown("**Try a question**")
        examples = (list(SUGGESTIONS.items())[:2] if database.name in {"semester.db", "combined.db"}
                    else list(SUGGESTIONS.items())[1:2] if database.name == "captions.db"
                    else list(SUGGESTIONS.items())[2:])
        columns = st.columns(len(examples))
        prompt = next((question for column, (label, question) in zip(columns, examples)
                       if column.button(label, use_container_width=True)), None)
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
    turn = {"question": prompt, "mode": mode,
            "answer_mode": answer_mode}
    with st.chat_message("user"):
        st.text(prompt)
    with st.spinner("Searching course sources…"):
        try:
            if use_model and not model:
                raise ValueError("Enter a model ID or turn off generated answers.")
            retrieval = MODES[mode]
            index = load_dense(database, corpus) if retrieval != "bm25" else None
            with closing(connect(database)) as db:
                retrieve = prepare_retrieval(db, corpus, retrieval, CACHE, index)
                if retrieve is None:
                    def retrieve(query, limit):
                        return search(db, query, limit)
                try:
                    retrieve = evidence_chain(retrieve)
                except ImportError:
                    if retrieval == "bm25":
                        retrieve = None
                generator = load_local_tutor(ADAPTER) if answer_mode == "Local QLoRA model" else None
                turn["result"] = ask(db, prompt, top_k, model, retrieve, generator)
        except (OSError, RuntimeError, ValueError, ImportError, sqlite3.Error) as exc:
            turn["error"] = f"Could not answer this question. {exc}"
    st.session_state.turns.append(turn)
    st.rerun()


if __name__ == "__main__":
    main()

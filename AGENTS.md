# Notes for AI coding assistants

Context for AI agents working in this repo. Humans: start with README.md. The "Current status" section was last updated **2026-12-03**. Check it against `git log` and the code before relying on it, and update it when you change something it describes.

## Project in one paragraph

A class project (COMS 6998). It builds a RAG system that answers students' questions about course content from lecture slides (PDF), lecture recording transcripts (Panopto captions) and EdStem discussion posts, with citations to the page, timestamp or post. Goals from the proposal:
- **Compare RAG architectures, chunk sizes and prompts.** Measure answer quality, latency, cost, search hops and compute time.
- **Pick one well-rounded design for the final demo.** It doesn't have to be the best on every metric.
- **Never give students answers to homework or quiz questions.** Give hints instead.

Deadline: report, demo and GitHub due **Dec 15, 2026**. See the schedule in README.md.

## Hard rules

- **Never commit course data or secrets.** That means `.env` (holds `PANOPTO_COOKIE`, possibly `OPENAI_API_KEY`), `*.db`, everything under `src/rag/sources/` except code, and `data/index_cache/`. All of these are gitignored; keep it that way. The files in `examples/` are fictional and safe to commit.
- **Never print or echo secret values** from `.env`.
- **Homework material is restricted.** Homework PDFs and solution-like Ed threads must not go into the answer index. They belong in a separate restricted index used to detect homework requests (not built yet).
- **Sending course text to OpenAI** (the `dense-openai`, `multi-query` and `hyde` retrievers, and `ask --model`) needs instructor permission. Prefer local models when you can.
- **Run everything from the repo root.** Root scripts run by file: `python rag.py ...`, `streamlit run app.py`. Code in packages runs as a module: `python -m utils.captions_to_json`, `python -m src.retriever ...`. Running a package file by path breaks imports like `from utils.x import ...`.
- **`rag.py` stays at the repo root.** Root scripts (`app.py`, `extract_course_slides.py`, `train_qlora.py`) and the tests do `from rag import ...`. The team chose this layout on 2026-12-03, after a brief move to `src/rag/`.
- **Use the project venv:** `.venv\Scripts\python.exe` (Windows). Install packages with `.venv\Scripts\python -m pip install ...` and record them in `requirements.txt`.

## Layout

```
schema.sql                SQLite schema: corpora, sources, chunks, eval_cases, runs, results
rag.py                    Pipeline + CLI (init / ingest / ingest-captions / search / ask / eval)
dense.py                  DenseIndex (all-MiniLM-L6-v2) + reciprocal_rank_fusion, used by rag.py --mode dense/hybrid
app.py                    Streamlit chat website (course_chain.py, local_tutor.py; .streamlit/config.toml)
extract_course_slides.py  Slides -> source JSONL
train_qlora.py            Optional QLoRA generator experiment (requirements-qlora.txt)
src/retriever/            Pluggable retrievers for experiments (see below). requirements.txt
utils/captions_crawler.py     Downloads Panopto captions (SRT)
utils/captions_to_json.py     SRT -> one JSON per lecture (exact, round-trip verified)
utils/captions_to_text.py     SRT -> plain text, one caption per line
utils/captions_to_sources.py  caption JSON -> source JSONL with time windows (for ingest)
tests/                    python -m unittest  (18 tests, all offline; tests/__init__.py makes them discoverable)
examples/                 Fictional sources.jsonl / eval.jsonl / qlora_train.jsonl used by tests
src/rag/sources/          Course data only, no code (gitignored): captions/, captions_json/, captions_text/, transcripts.jsonl
.rag-cache/, private-course/  Teammates' model cache and private course files (gitignored)
data/index_cache/         Cached dense embeddings (gitignored)
course.db                 Local SQLite DB (gitignored); holds the transcript corpus
```

## Data pipeline (transcripts)

```
python -m utils.captions_crawler      # needs PANOPTO_COOKIE in .env; skips files already downloaded
python -m utils.captions_to_json
python -m utils.captions_to_sources   # --window 60 (seconds) by default
python rag.py init
python rag.py ingest src/rag/sources/transcripts.jsonl   # prints corpus_id
```

Things that cost time before:
- **Panopto needs `&language=0` on the caption URL** (`GenerateSRT.ashx?id=<id>&language=0`). Without it, the response is an empty body.
- **An empty 200 response means the login cookie is missing or expired.** Panopto doesn't return an error status. The cookie is the `.ASPXAUTH` value from DevTools → Application → Cookies, stored in `.env` as `PANOPTO_COOKIE = .ASPXAUTH=<value>`.
- **Line endings on Windows:** Panopto sends CRLF. Write files with `newline="\n"`, or Windows turns them into `\r\r\n`. Read caption files as bytes (`read_srt()` handles this).
- **Panopto timestamps can be wrong:** a caption can claim to span many minutes. `captions_to_sources` clamps each caption's end to the next caption's start.
- **Source format:** a source JSONL record has `source_key, kind (slides|transcript|edstem), title, uri, segments[{locator, text}]`. Transcript locators look like `HH:MM:SS–HH:MM:SS` (en dash). `ingest` splits each segment into chunks independently, so for transcripts the window length, not `--chunk-words`, sets the chunk size.
- **Speaker labels** ("Name: ...") are still in the transcript text. Removing them hasn't been decided.

## Retriever interface (src/retriever)

```python
from src.retriever import create_retriever, load_chunks
r = create_retriever("hybrid")        # preset name or spec dict
r.build(load_chunks(db, corpus_id))   # once per corpus; loads models here
res = r.retrieve(question, k=5)       # Retrieval(hits, usage, timings_ms, details)
r.spec()                              # JSON config; log it with every run
```

- **Hits:** a hit has the `rag.search()` fields (`source_key, locator, ordinal, title, uri, body`) plus `chunk_id, kind, score, rank`. Scores are higher-is-better, but their scales differ between methods; compare ranks, not scores.
- **Usage:** `search_hops` (calls to an index), `llm_calls`, tokens and `cost_usd`. Composite retrievers add up their children's usage.
- **Specs:** a spec is `{"type": <registered name>, ...constructor args}`, and nested parts are specs too. Presets live in `src/retriever/presets.py`: `bm25, dense-local, dense-openai, hybrid, hybrid-rerank, multi-query, hyde`.
- **Adding a retriever:** subclass `Retriever` (`src/retriever/base.py`), implement `_build`, `_retrieve` and `spec`, and decorate it with `@RETRIEVERS.register("name")`. Import its module in `src/retriever/__init__.py`. Add it to `SPECS` in `test_retrievers.py` so the contract tests cover it.
- **Adding an embedder, reranker or LLM:** register a class in the matching registry in `src/retriever/components.py`. Give it a `load()` method if it has a model to load, so model loading happens in `build()` and never counts toward query latency.
- **BM25 must keep ranking exactly like `rag.search()`.** `test_bm25_matches_rag_search` checks this.
- **Plugging into the pipeline:** `ask()` and `evaluate()` in `rag.py` accept `retrieve=`, a function `(query, limit) -> hits`. Pass `lambda q, n: r.retrieve(q, n).hits` to use any `src/retriever` retriever there.
- **Dense embeddings are cached by embedder spec plus chunk text.** Delete `data/index_cache/` to measure real indexing cost.
- **Prices** for OpenAI models are in `src/retriever/openai_api.py`. Verify them before reporting costs. Unknown models must be given a price in their spec.
- **Try retrievers from the command line:** `python -m src.retriever search "<q>" --corpus <id> --retriever bm25,hybrid-rerank -k 5`

## Current status (2026-12-03)

Done:
- **Transcripts:** captions for all 11 lectures are downloaded and converted. The transcript corpus (1,222 sixty-second windows) is ingested into `course.db`.
- **Retrievers:** all seven exist and pass contract tests.
  - Run on real data: `bm25`, `dense-local`, `hybrid`, `hybrid-rerank`. Rough query latency on CPU: BM25 about 2 ms, dense and hybrid about 20 ms, rerank about 650 ms.
  - Also run on real data, against the live OpenAI API: `multi-query` and `hyde`. About 1.5–1.7 s and $0.0001–0.0002 per question, almost all of it the LLM call. Both send only the question to OpenAI.
  - Not yet run: `dense-openai`. It would send every transcript chunk to OpenAI, so it waits for permission.
- `course.db` holds two corpora: the real transcripts (1,222 chunks, source keys `lecture-video-*`) and the fictional `examples/` corpus (3 chunks). Pick the corpus ID by source key, not by `kind`.

Not done (ownership per README schedule: A = data, B = retrieval and generation, C = questions, routing and evaluation):
- Slides and EdStem posts aren't collected yet. Ed needs filtering and author anonymization.
- No labeled question set yet; `examples/eval.jsonl` is a fictional placeholder.
- **Two retrieval stacks exist since the 2026-12-03 merge; the team should pick one.**
  - `rag.py --mode bm25|dense|hybrid` uses root `dense.py` (all-MiniLM-L6-v2).
  - `src/retriever/` has all seven presets, plus cost, timing and usage accounting.
  - Likewise, captions can be loaded two ways: `rag.py ingest-captions` or `utils/captions_to_sources.py`.
- **Known evaluation gaps** in `evaluate()`:
  - A hit is an exact `(source_key, locator)` string match, which breaks for transcripts when the window size changes. Match by time overlap instead.
  - hit@k and recall@k are computed; MRR is missing.
  - Check how `search_hops` is counted.
  - There's no warm-up before timing.
- Homework protection is rule-based only (regexes in `rag.py`). There's no restricted index yet.
- The 2026-12-03 merge of `main` into `jl7645_dev` once staged course data by accident. If `git ls-files src/rag/sources data` ever lists files, run `git rm -r --cached` on them. `.gitignore` only affects untracked files.

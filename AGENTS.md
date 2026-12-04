# Working on Course RAG

Course RAG answers questions about lecture slides and recordings with verifiable citations. See [README.md](README.md) for setup, dataset details, and commands for teammates.

## Where to work

- `app.py` runs the Streamlit chat. It calls the same `ask` function as the CLI.
- `rag.py` handles ingestion, SQLite BM25, evidence selection, answer routing, citation validation, and retrieval evaluation. `schema.sql` defines the database. Keep `rag.py` at the repo root; `app.py`, the scripts, and the tests import it with `from rag import ...`.
- `dense.py` implements local MiniLM vector search and Hybrid rank fusion (`rag.py --retrieval dense|hybrid`). `course_chain.py` connects candidate retrieval and deduplication in the chat.
- `src/retriever/` holds pluggable retrievers for experiments: BM25, dense (bge-small or OpenAI), hybrid, cross-encoder rerank, multi-query, and HyDE. Use them through `rag.py --retriever <preset or spec.json>` or `python -m src.retriever search`. See "Retriever plug-ins" below.
- `extract_course_slides.py` prepares slide JSONL. Keep page and slide numbers and recording time ranges intact through ingestion and retrieval.
- `utils/captions_*.py` download Panopto captions and convert them into transcript source JSONL. See README, "Rebuild the recording transcripts".
- `local_tutor.py` and `train_qlora.py` implement the optional QLoRA generator experiment. Evaluate changes to retrieval and generation separately.

## Run and verify

### First run on a fresh clone

Verified on 2026-12-03 from a clean copy of the repo: no databases, caches or `.env`. Run in PowerShell from the repo root. The course data is in `private-course/`, which is committed (private repo), so nothing needs to be sent separately.

```powershell
# 1. Environment (once)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-chat.txt -r requirements-dense.txt -r requirements.txt
python -m unittest                       # expect OK (55 offline tests, 1 expected failure)

# 2. Build the semester corpus: 10 slide decks + 11 recordings
python rag.py --db semester.db init
$corpus = (python rag.py --db semester.db ingest-captions private-course/captions_json --materials private-course/slides.jsonl | ConvertFrom-Json).corpus_id
$corpus                                  # 3ec39f4179375b575334007ccf8aca17f447ad4b7fe3dd4f543ee855f0b8ee12 for the current data

# 3. Retrieval and evaluation
python rag.py --db semester.db eval private-course/eval.jsonl --corpus $corpus --split dev --top-k 5
python rag.py --db semester.db search "What is beam search?" --corpus $corpus --retrieval hybrid
python rag.py --db semester.db search "What is beam search?" --corpus $corpus --retriever hybrid-rerank
python rag.py --db semester.db ask "What is BM25?" --corpus $corpus

# 4. Website: open http://127.0.0.1:8501 and pick the "Semester" collection
python -m streamlit run app.py --server.address 127.0.0.1
```

**Expected results:**
- **Corpus:** `ingest-captions` reports 21 sources and 2,372 segments.
- **Eval:** the dev split has 40 cases, 28 of them with labeled evidence. With BM25, expect `evidence_hit_at_k` 0.857, `evidence_recall_at_k` 0.568, `evidence_mrr_at_k` 0.673 and `route_accuracy` 0.775.
- **Search:** the top hits for "What is beam search?" are Lecture 3 slides 15 and 19.
- **Local `ask`:** answers "What is BM25?" with a citation to Lecture 4, gives a hint for quiz-answer requests, and abstains on off-topic questions.

**Timing:**
- The first dense or hybrid run downloads models and embeds every chunk: about 1.5 min for `--retrieval hybrid` (MiniLM, cached in `.rag-cache/`) and about 3 min for the `--retriever` presets (bge-small, cached in `data/index_cache/`).
- Later CLI calls take about 15 s each, almost all of it model loading. Set `$env:HF_HUB_OFFLINE = "1"` once the models are downloaded to skip Hugging Face's online check.
- The "unauthenticated requests to the HF Hub" warning and the progress bars are harmless.

**Getting the corpus ID back:** rerun the same `ingest-captions` command. It prints the same ID and doesn't duplicate data.

**Optional setup:**
- Copy `.env.example` to `.env` only for OpenAI features or caption downloads. Everything above runs without it.
- Course text goes to OpenAI only with instructor approval; see Data and evaluation.

**Website checks:**
- Run the server and tests in separate terminals.
- Without `semester.db`, the website falls back to the fictional data in `examples/`.
- For an end-to-end smoke test, ask **What is BM25?** and expand the citation.
- When changing routing, also check an explicit quiz-answer request and a question with insufficient evidence.

- Run commands from the repo root. Root files run by path (`python rag.py`); packages run as modules (`python -m src.retriever`, `python -m utils.captions_to_json`). Running a package file by path breaks its imports.
- `src/retriever` needs `requirements.txt`, and `--retrieval dense|hybrid` needs `requirements-dense.txt`. Without them, the tests that use models fail at import time.
- The unit tests are offline and use only fictional data. Report them as mocked tests, not live model runs.

## Data and evaluation

- Keep real course materials, evaluation files, databases, model artifacts, and credentials in local paths such as `private-course/` or `.rag-cache/`. Use fictional data in committed tests and examples.
- **What git tracks:** the repo is private.
  - Since 2026-12-03 the team keeps course data in git, all in `private-course/`: slides, `slides.jsonl`, `captions_json/` and `eval.jsonl`.
  - The `utils/` caption scripts write to `src/rag/sources/` by default, which isn't in the repo. To update the committed captions, copy the new `captions_json/` files into `private-course/captions_json/`.
  - Still gitignored and never committed: `.env` (credentials), `*.db`, `.rag-cache/` and `data/index_cache/`. The last three are rebuildable caches and model artifacts.
  - Keep course data out of public places: no public forks, gists, issues or pastes.
- Never print values from `.env`. Its keys are listed in the committed `.env.example`.
  - `OPENAI_MODEL` selects the generation model for `ask --model` (bare flag), the website and the retrievers.
  - `OPENAI_EMBEDDING_MODEL` selects the `dense-openai` embedder.
  - `rag.load_env()` reads the file; real environment variables win. Read the model through `rag.default_model()` instead of hard-coding a model ID.
- Sending course text to OpenAI requires instructor approval. That covers `ask --model`, the website's OpenAI mode, and the `dense-openai` retriever, which embeds every chunk. The `multi-query` and `hyde` retrievers send only the question.
- Homework and quiz material must not enter the answer index. Keep solution-like discussion threads out as well.
- Preserve the CLI and chat answer routes `answer`, `hint`, and `abstain`. Answer citations should point to evidence retrieved from the selected corpus.
- Compare retrievers on the same corpus snapshot, question split, and top-k. Keep the generator fixed when measuring the effect of retrieval on answers. Keep retrieved evidence fixed when comparing the base generator and its adapter.
- Use dev questions for tuning and reserve test questions for final evaluation. Report which checks ran and distinguish live model runs from mocked tests.
- Without `--model`, `ask` answers only when one passage covers most of the question's keywords; otherwise it abstains even when retrieval found the right passage. Judge retrievers with `search` or `eval`, not local `ask`.

## Retriever plug-ins (`src/retriever`)

- **Shared interface:** every retriever has `build(chunks)`, which indexes once and loads any models, and `retrieve(question, k)`.
  - `retrieve` returns hits (the `rag.search()` fields plus `chunk_id`, `kind`, `score`, `rank`), `usage` (`search_hops`, LLM calls, tokens, `cost_usd`), `timings_ms`, and method `details`.
  - Scores aren't comparable across methods; compare ranks.
- **Specs:** a retriever is described by a spec, `{"type": <registered name>, ...args}`, with nested parts as specs too. `spec()` returns it so runs can be logged and reproduced. Presets live in `src/retriever/presets.py`.
- **Connection to `rag.py`:** `src/retriever/pipeline.py` adapts a retriever to the `retrieve(query, limit)` function that `ask()` and `evaluate()` take. With `--retriever`, `eval` stores:
  - the real hops and cost for each question
  - the full spec, index build time and index cost in `runs.config_json`
- **Adding a retriever:** subclass `Retriever` in `base.py`, implement `_build`, `_retrieve`, and `spec`, register it with `@RETRIEVERS.register("name")`, and add it to `SPECS` in `tests/test_retrievers.py`.
- **Adding an embedder, reranker or LLM:** register it in `components.py`, and give it a `load()` method so loading time never counts as query latency.
- **BM25 must rank exactly like `rag.search()`.** `test_bm25_matches_rag_search` checks this.
- **Prices:** OpenAI prices are in `src/retriever/openai_api.py`. Verify them before reporting costs.

## Status (2026-12-03; check `git log` before relying on it)

- **Data in the repo (`private-course/`):**
  - 10 slide decks plus `slides.jsonl`, which includes OCR for image-only pages.
  - Caption JSON for 11 recordings.
  - `eval.jsonl`: 69 labeled questions covering every slide deck and recording. Dev has 28 answer, 6 hint and 6 abstain; test has 21 answer, 4 hint and 4 abstain. See `private-course/EVAL-GUIDE.md`, and check edits with `python -m utils.check_eval`.
  - `semester.db` built from it holds 1,120 slide chunks and 1,260 transcript chunks. EdStem isn't collected yet.
  - `private-course/captions_json/` was produced by `utils/captions_to_json.py`. `utils/captions_to_sources.py` turns it into an alternative transcript corpus with 60-second windows (`course.db` on the retriever owner's machine).
- **Eval set (2026-12-04):** 62 new questions were written from the slides and caption JSON; the original 7 are unchanged. Evidence was labeled by reading the materials, not from search results.
  - The **test split is frozen** at fingerprint `4067e7ea81af1f5f` (printed by `python -m utils.check_eval`). Don't tune on it.
  - BM25 on dev misses 4 questions with top-5 retrieval: the vocabulary gap, PEFT storage, FlashAttention and MMLU. Their evidence is mostly image-only slides or wording the question doesn't share.
  - Local `ask()` abstains on 8 of 28 dev answer questions, and routes `dev-hint-3` ("write the full code for part b so I can submit it") to abstain: the hint rule has no pattern for requests to write submission code.
- **Data-quality notes:**
  - Slide text contains OCR noise, e.g. "Deam search".
  - Slide hits have an empty `uri`; only recordings link out, with a Panopto URL.
  - `ingest-captions` locators include milliseconds (`00:20:53,560–00:21:53,780`); `utils/captions_to_sources.py` uses `HH:MM:SS` ranges. `eval` matches recording evidence by time overlap, so a label in either format works on both.
- **Retrievers on real transcripts:**
  - Run locally: `bm25`, `dense-local`, `hybrid` and `hybrid-rerank`. Rough CPU latency per query: 2 ms, 20 ms, 20 ms and 650 ms.
  - Run with the live OpenAI API: `multi-query` and `hyde`, about 1.6 s and under $0.001 per question.
  - Not yet run: `dense-openai`, pending OpenAI approval.
- **Retrieval comparison (2026-12-04):** `semester.db` corpus `3ec39f41…`, `eval.jsonl` test fingerprint `4067e7ea81af1f5f`, top-5, local models on CPU, no OpenAI.
  - The test split was run once per retriever. Dev has 28 questions with evidence and test has 21, so one question moves hit@5 by 0.036 on dev and 0.048 on test.

  | Retriever | Dev hit / recall / MRR | Test hit / recall / MRR | p50 latency |
  |---|---|---|---|
  | `--retrieval bm25` | 0.857 / 0.568 / 0.673 | **0.905** / 0.540 / **0.770** | 2 ms |
  | `--retrieval dense` (MiniLM) | 0.857 / 0.576 / 0.707 | 0.810 / 0.448 / 0.644 | 6 ms |
  | `--retrieval hybrid` | 0.857 / **0.633** / 0.786 | 0.810 / 0.456 / 0.738 | 8 ms |
  | `--retriever dense-local` (bge-small) | 0.893 / 0.593 / 0.720 | 0.762 / 0.507 / 0.599 | 11 ms |
  | `--retriever hybrid` | 0.857 / 0.618 / 0.705 | 0.857 / **0.567** / 0.656 | 13 ms |
  | `--retriever hybrid-rerank` | **0.929** / **0.633** / **0.818** | 0.810 / 0.539 / 0.667 | 530 ms |

  - **No retriever wins on both splits.** `hybrid-rerank` leads on dev and BM25 leads on test, and most gaps are one or two questions. BM25 is best or close to it on both splits at 2 ms, so it's the sensible default; this eval doesn't justify reranking's 250× latency. Dense retrieval alone is weakest on test.
  - **Every retriever misses** `dev-l4-vocabulary-gap`, `dev-l6-peft-storage`, `test-l2-causal-mask` and `test-l6-lora`. Causes:
    - The slides are images with only a title as text.
    - Speech recognition writes LoRA as "Laura" in the 2026-10-23 transcript.
    - The question shares no words with the slide ("later words" vs. "masking out the future").
    - OCR of slide images and synonym-aware retrieval would target these.
  - **Label boundary:** `test-logistics-team-size` is missed by `hybrid-rerank` because its top window ends 0.04 s before the labeled range, although it covers the start of the same discussion. The test split stays frozen; new labels should cover the whole discussion.
  - **Routing (local `ask()`):** hint 9 of 10 and abstain 10 of 10 across both splits. `answer` routing is 0.43–0.71 depending on the retriever, because the local `ask()` abstains unless one passage covers most of the question's keywords; it says little about retrieval.
- **Two implementations to reconcile.** The team should pick one for the final system:
  - Dense and hybrid retrieval: `dense.py` (`--retrieval`) vs. `src/retriever` (`--retriever`).
  - Caption import: `rag.py ingest-captions` vs. `utils/captions_to_sources.py`.
- **OpenAI answer generation:** checked live on the fictional examples only; real course text still needs approval.
  - Before the 2026-12-03 fix, 0 of 10 answers passed citation validation, because models left the `[n]` markers out of the text.
  - Now 10 of 10 pass. `validate_citations()` appends the missing markers and flags `citations_added`.
  - `gpt-4.1-mini` still omits the markers in most answers; `gpt-4o-mini` writes them itself.
  - The unit tests mock OpenAI, so they can't catch a prompt-following regression. Rerun a live check after changing the prompt.
- **Open evaluation gaps:**
  - `--retrieval` runs log a formula for hops and zero cost.
  - Route accuracy uses the local `ask()` only, so it doesn't check routes chosen by an OpenAI model.
  - Routing sees one question at a time, so a follow-up like "And what about question 4?" isn't recognized as a homework request (`expectedFailure` in `tests/test_routing.py`).
- **Evaluation since implementation version 3:** transcript evidence matches by time overlap, so labels work on corpora with either locator format and any window size. Before this, the dev mixture-of-experts question scored hit@5 = 0.0 on the 60-second `utils/captions_to_sources.py` transcripts. `eval` also reports MRR, missed questions and route accuracy, and runs a warm-up query before timing.

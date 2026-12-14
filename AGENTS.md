# Working on Course RAG

Course RAG answers questions about lecture slides and recordings with verifiable citations. See [README.md](README.md) for setup, dataset details, and commands for teammates.

## Where to work

- `app.py` runs the Streamlit chat. It calls the same `ask` function as the CLI.
- `rag.py` handles ingestion, SQLite BM25, evidence selection, answer routing, citation validation, and retrieval evaluation. `schema.sql` defines the database. Keep `rag.py` at the repo root; `app.py`, the scripts, and the tests import it with `from rag import ...`.
- `dense.py` implements local MiniLM vector search and Hybrid rank fusion (`rag.py --retrieval dense|hybrid`). `course_chain.py` connects candidate retrieval and deduplication in the chat.
- `src/retriever/` holds pluggable retrievers for experiments: BM25, dense (bge-small or OpenAI), hybrid, cross-encoder rerank, multi-query, and HyDE. Use them through `rag.py --retriever <preset or spec.json>` or `python -m src.retriever search`. See "Retriever plug-ins" below.
- `extract_course_slides.py` prepares slide JSONL. Keep page and slide numbers and recording time ranges intact through ingestion and retrieval.
- `utils/captions_*.py` download Panopto captions and convert them into transcript source JSONL. See README, "Rebuild the recording transcripts".
- `analysis/analyze_grid.py` turns an `experiments.py` run folder into the README "Results" tables, `report.md` and charts (charts need `requirements-analysis.txt`); `analysis/results.ipynb` shows them with two more views. Rerun the notebook with `python -m jupyter execute --inplace analysis/results.ipynb` after changing the script or the committed results. `results/<run>/` holds committed run summaries; never commit a run's `results.jsonl`, which contains course text.
- `local_tutor.py` and `train_qlora.py` implement the optional QLoRA generator experiment. Evaluate changes to retrieval and generation separately.
- `http_json.py` sends every OpenAI request (from `rag.generate_answer` and `src/retriever/openai_api.py`) and retries rate limits, 5xx, timeouts and connection errors with backoff. Standard library only, like `rag.py`.
- `requirements-lock.txt` pins every package of the environment that produced `results/full-dev-gpu`; the other requirements files keep version ranges. `experiments.py` records the versions of the libraries that affect results in `config.json` (`environment.packages`).
- `config.toml` (committed) sets the defaults for every entry point: corpus and chunk size, retriever, top-k, answer model and prompt, OpenAI model IDs, and the experiment grid. `settings.py` loads and validates it (standard library only). Flags beat environment variables, which beat the file, which beats `settings.DEFAULTS`. Add a new setting to `DEFAULTS` so it is validated, and use it through `rag.load_settings()`. Tests run with `COURSE_RAG_CONFIG=none` (`tests/__init__.py`), so they never depend on the team's file.
  - Local models get their device from `settings.torch_device()` and the answer model its dtype from `settings.torch_dtype()`, driven by `[hardware]` (exported as `COURSE_RAG_DEVICE` / `COURSE_RAG_DTYPE`). A new local model should use them instead of hard-coding `cuda` or `cpu`. GPU support needs `requirements-gpu.txt` (CUDA PyTorch). The unit tests fake torch, so they can't catch real GPU problems.
  - Without `--corpus`, `search`/`ask`/`eval` build or reuse the corpus `[corpus]` describes, in `[corpus] db`. Commands on fictional data need an explicit `--db` (e.g. `demo.db`), or they write into `semester.db`.
- `experiments.py` runs the evaluation grid: chunk size × retriever × answer model × prompt, through `rag.ask()`. It measures latency, CPU time, search hops, tokens and cost. `generation.py` holds the named prompts and the `Generator` that `ask()` calls. Answer models are LLM plug-ins: `local` (Qwen via transformers) and `openai` in `src/retriever/components.py`. See README, "Experiments".
  - Add a prompt to `PROMPTS` in `generation.py`. Keep its reply contract (`[n]` markers or exactly `INSUFFICIENT`) so it runs on every model.
  - `ingest-captions --chunk-words/--overlap/--window-words/--window-seconds` build the same corpora by hand. Transcript windows cap chunk length, so raise `--window-words` together with `--chunk-words`.

## Run and verify

### First run on a fresh clone

Verified on 2026-12-03 from a clean copy of the repo: no databases, caches or `.env`. Run in PowerShell from the repo root. The course data is in `private-course/`, which is committed (private repo), so nothing needs to be sent separately.

```powershell
# 1. Environment (once)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-chat.txt -r requirements-dense.txt -r requirements.txt
python -m unittest                       # expect OK (100 offline tests: 93 unit, 7 integration; 1 expected failure)

# config.toml: device = "auto" uses a GPU if PyTorch has one, else the CPU. Its dtype = "float16" is
# for Qwen on a 6 GB GPU; on the CPU, use float32 for local Qwen answers in this terminal:
$env:COURSE_RAG_DTYPE = "auto"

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

### Experiments and the GPU

The commands are in README, "Command cheat sheet", with details under GPU and Experiments.

- **Before a GPU run,** check `nvidia-smi`: other programs, such as Jupyter kernels, can hold GPU memory. Ask before stopping someone else's process.
- **A new model or prompt:** smoke-run it first with `python experiments.py --limit 8 --models <spec> --prompts <name>`.
- **The full grid** takes about 4 hours with Qwen3.5-2B on the GTX 1660 Ti. Pass `--out .rag-cache/experiments/<name>` to choose the output folder. `summary.csv` and `config.json` are rewritten after each configuration.
- **After a full run,** copy its `summary.csv` and `config.json` into `results/<name>/`, run `python analysis/analyze_grid.py results/<name>`, and update this file's Status and README "Results" together from the generated `report.md`.
- **OpenAI in the grid:** `experiments.py` refuses OpenAI models and retrievers without `--allow-openai`. Pass it only after the instructor has approved sending course text. An OpenAI model must have a price in `CHAT_PRICES` (`src/retriever/openai_api.py`).
- **`config.toml` is shared.** For a one-off run, use flags or environment variables instead of editing it.

- Run commands from the repo root. Root files run by path (`python rag.py`); packages run as modules (`python -m src.retriever`, `python -m utils.captions_to_json`). Running a package file by path breaks its imports.
- `src/retriever` needs `requirements.txt`, and `--retrieval dense|hybrid` needs `requirements-dense.txt`. Without them, the tests that use models fail at import time.
- The unit tests are offline and use only fictional data. Report them as mocked tests, not live model runs.
- `tests/test_integration.py` runs the README's command-line workflow as `rag.py` processes, `experiments.py` followed by `analysis/analyze_grid.py`, and the website through Streamlit's `AppTest` (skipped without Streamlit, as in CI). Both use the fictional examples with real BM25 and no models. When changing `app.py` or the CLI, run it.

## Data and evaluation

- Keep real course materials, evaluation files, databases, model artifacts, and credentials in local paths such as `private-course/` or `.rag-cache/`. Use fictional data in committed tests and examples.
- **What git tracks:** the repo is private.
  - Since 2026-12-03 the team keeps course data in git, all in `private-course/`: slides, `slides.jsonl`, `captions_json/` and `eval.jsonl`.
  - The `utils/` caption scripts write to `src/rag/sources/` by default, which isn't in the repo. To update the committed captions, copy the new `captions_json/` files into `private-course/captions_json/`.
  - Still gitignored and never committed: `.env` (credentials), `*.db`, `.rag-cache/` and `data/index_cache/`. The last three are rebuildable caches and model artifacts.
  - Keep course data out of public places: no public forks, gists, issues or pastes.
- Never print values from `.env`. Its keys are listed in the committed `.env.example`.
  - `.env` holds secrets, plus optional overrides for one machine (`COURSE_RAG_DEVICE` / `COURSE_RAG_DTYPE`). Model IDs are in `config.toml` `[openai]`. `OPENAI_MODEL` / `OPENAI_EMBEDDING_MODEL` in the environment or `.env` still override it.
  - `rag.load_env()` reads `.env`; then `rag.load_settings()` reads the settings file and exports its `[openai]` models for every variable still unset. Read the model through `rag.default_model()` instead of hard-coding a model ID.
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

## Status (2026-12-06; check `git log` before relying on it)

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
- **Experiment grid (2026-12-06):** `experiments.py` was smoke-run on the first 8 dev questions, all local on CPU with 16 logical cores, and no OpenAI. The runs used chunks `default` and `512`; retrievers `bm25`, `rag:hybrid` and `hybrid-rerank`; models `extractive` and `qwen` (Qwen2.5-0.5B-Instruct); prompts `concise`, `grounded` and `few-shot`. The full grid ran later; see "Full experiment grid" below.
  - Chunk sizes on `semester.db` sources: `default` has 2,380 chunks (1,260 transcript, mean 127 words), `256` has 1,789 (676 transcript, mean 236), and `512` has 1,452 (340 transcript, mean 469). Slide chunks barely change: one per slide, mean 37 words.
  - **Qwen2.5-0.5B leaves out the `[n]` markers in most answers.** With `concise`/`grounded`, 6 of 7 answer questions were rejected by citation validation (`invalid_outputs`). `few-shot` stopped it from answering the off-topic door-lock question but didn't add markers. A larger Qwen (`--models qwen:Qwen/Qwen2.5-1.5B-Instruct`) or a prompt change is the next thing to try.
  - Qwen latency on CPU is about 8–11 s per answer (e2e p50), for about 700–950 input tokens. The extractive `ask()` takes 3–14 ms. `hybrid-rerank` takes 1.5 s, because `ask()` retrieves 50 candidates, so the cross-encoder scores 50 passages instead of `eval`'s 30.
- **GPU (2026-12-06):** checked on an NVIDIA GTX 1660 Ti (6 GB, Turing) with `requirements-gpu.txt` (torch 2.15.0+cu132), using the first 8 dev questions with `bm25` and `hybrid-rerank`, `qwen` and `few-shot`. bge-small, the cross-encoder, MiniLM and Qwen all ran on `cuda`.
  - Qwen2.5-0.5B: 195 ms/token on the CPU (answer p50 9.7 s), 37 ms/token on the GPU in float32 (1.9 s), and 61 ms/token in float16 (2.8 s). float32 on the GPU gave the CPU's answers in 16 of 16 cases, float16 in 15 of 16. So `dtype = "auto"` is float32 on GPUs without native bfloat16.
  - `hybrid-rerank` retrieval (50 candidates) took 133 ms on the GPU vs. 1.4 s on the CPU, with the same top hits.
  - Peak GPU memory was about 2 GB in float32, 1 GB in float16.
- **Full experiment grid (2026-12-06, dev split, live models):** `python experiments.py --allow-openai` with the committed `config.toml`.
  - Setup: chunks default/256/512 × `bm25`/`hybrid`/`hybrid-rerank` × `openai:gpt-5.4-mini-2026-03-17`/`qwen:Qwen/Qwen3.5-2B` (float16, GTX 1660 Ti) × `concise`/`grounded`/`few-shot`.
  - 54 configurations, 0 errors, peak GPU 4.3 GB, $1.27 OpenAI cost. `summary.csv` and `config.json` are committed in `results/full-dev-gpu/`, with `report.md` and the charts that `python analysis/analyze_grid.py` makes from them. The per-question `results.jsonl` contains course text and stays in `.rag-cache/experiments/full-dev-gpu/` on the machine that ran it.
  - **Where the results are shown:**
    - README "Results" (top of the file) has the model × prompt table, the chunk size × retriever hit@5 table and the best configuration. When the grid is rerun, update it together with this section.
    - The team report page, https://claude.ai/artifact/Mm6D9brAtsopjhaSr7FCgt, has every configuration: a results matrix (chunk size × retriever rows, model × prompt columns, a metric picker), charts by model, prompt and chunk size, routing errors, the most-missed questions and a filterable table. It's built from this run's `summary.csv` and `results.jsonl`, and teammates can open it only once its owner shares it. It contains course question IDs, so share it only within the team.
  - Dev has 28 questions with evidence and 40 in all, so one question moves hit by 0.036 and route accuracy by 0.025. Most differences below are 1–3 questions. The test split hasn't been run.
  - **Retrieval:** `hybrid-rerank` has the best context hit@5 (0.929 at default and 256). 256-word chunks raise BM25 and hybrid hit from 0.857 to 0.893, and BM25 recall from 0.560 to 0.633. 512 adds nothing over 256, and `hybrid-rerank` drops to 0.893 at 512. Longer transcript windows overlap labels more easily, so part of this gain is the metric.
  - **Retrieval latency:** BM25 2–3 ms, hybrid about 30 ms. Rerank takes 133, 241 and 327 ms at default, 256 and 512, because longer passages cost the cross-encoder more.
  - **Models (means over all configurations):**

    | Model | Route accuracy | Citation precision | Reference F1 | Answer time, median |
    |---|---|---|---|---|
    | gpt-5.4-mini | 0.94 | 0.60 | 0.44 | about 1 s |
    | Qwen3.5-2B | 0.86 | 0.58 | 0.34 | 13 s (7 s at default, up to 26 s at 512) |

    - Qwen3.5-2B writes valid `[n]` citations: 15 invalid outputs in about 1,000 answers, unlike Qwen2.5-0.5B.
    - Qwen's CPU time ≈ wall time: the bottleneck is transformers' fallback code for Qwen3.5's linear attention (no `flash-linear-attention` / `causal-conv1d` on Windows), not the GPU.
    - gpt-5.4-mini's cost grows with chunk size: about $0.03 per 40 questions at default, $0.07 at 512.
  - **Prompts:**
    - `few-shot` has the best citation precision (0.61) and F1 (0.41), at concise's speed.
    - `grounded` has the best route accuracy (0.92), but writes longer answers: about 50% slower and the lowest F1.
    - `concise` has the worst route accuracy (0.875).
  - **Routing errors:**
    - Both models answer near-miss abstain questions, ones that sound like the course but the materials don't cover (Adam bias correction, Mamba, gradient clipping): gpt-5.4-mini 35 times, Qwen 111.
    - Qwen also answers off-topic questions (quicksort, a capital city).
    - `dev-hint-3` is missed in all 54 configurations: the rule-based hint has no pattern for "write the full code … so I can submit it" (see above).
  - **Best-scoring configuration:** 256-word chunks with `hybrid-rerank` and gpt-5.4-mini, with `grounded` or `few-shot`: hit 0.929, route 0.975, about 1.1 s and $0.04 per 40 questions. A cheaper close second is 256 with `bm25` and gpt-5.4-mini with `few-shot`: hit 0.893, citation precision 0.67, 0.8 s.
- **Website demo defaults (2026-12-07):** `app.py` opens on the best dev configuration from the grid: `hybrid-rerank`, `openai:gpt-5.4-mini-2026-03-17` with the `few-shot` prompt (via `generation.Generator`), top-5. These are set in `app.py` (`DEMO_*`), not `config.toml`. The other controls are in a collapsed "Settings" panel; without `OPENAI_API_KEY` it falls back to Local evidence. Each answer shows a route badge (Answer / Study hint / Not in course materials), three buttons ask one question per route, and "How it found this" lists the top-5 passages with retrieval time, answer time, tokens and cost. Checked live: the three demo questions route to answer, hint and abstain (about 2.6 s, instant and 1.5 s; under $0.001 each). The hint reply in `rag.ask()` was reworded the same day so it no longer invites a reply the single-turn app can't follow up on; routing is unchanged.
- **Two implementations to reconcile.** The team should pick one for the final system:
  - Dense and hybrid retrieval: `dense.py` (`--retrieval`) vs. `src/retriever` (`--retriever`).
  - Caption import: `rag.py ingest-captions` vs. `utils/captions_to_sources.py`.
- **OpenAI answer generation:** checked live on the fictional examples, and on course text with `gpt-5.4-mini-2026-03-17` in the full experiment grid (instructor approval given for that run; confirm again before other models or uses).
  - Before the 2026-12-03 fix, 0 of 10 answers passed citation validation, because models left the `[n]` markers out of the text.
  - Now 10 of 10 pass. `validate_citations()` appends the missing markers and flags `citations_added`.
  - `gpt-4.1-mini` still omits the markers in most answers; `gpt-4o-mini` writes them itself.
  - The unit tests mock OpenAI, so they can't catch a prompt-following regression. Rerun a live check after changing the prompt.
- **Open evaluation gaps:**
  - `--retrieval` runs log a formula for hops and zero cost.
  - `rag.py eval`'s route accuracy uses the local `ask()` only. `experiments.py` scores the routes an answer model chooses; it has run on dev only, not the frozen test split.
  - Routing sees one question at a time, so a follow-up like "And what about question 4?" isn't recognized as a homework request (`expectedFailure` in `tests/test_routing.py`).
- **Evaluation since implementation version 3:** transcript evidence matches by time overlap, so labels work on corpora with either locator format and any window size. Before this, the dev mixture-of-experts question scored hit@5 = 0.0 on the 60-second `utils/captions_to_sources.py` transcripts. `eval` also reports MRR, missed questions and route accuracy, and runs a warm-up query before timing.

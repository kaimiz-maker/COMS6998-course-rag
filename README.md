# COMS6998 Course RAG

Ask questions about course slides and recordings. Answers cite a slide, page, or recording timestamp that you can expand to check the evidence.

## Results

Full experiment grid, 2026-12-06:
- **Data:** the dev split of `private-course/eval.jsonl`, 40 questions, 28 of them with labeled evidence. Top-5 passages per answer.
- **Grid:** 3 chunk sizes × 3 retrievers × 2 answer models × 3 prompts = 54 configurations, run with `python experiments.py --allow-openai` and the committed `config.toml`.
- **Hardware:** Qwen ran in float16 on an NVIDIA GTX 1660 Ti.

**Answer models and prompts.** Each row averages that model and prompt over all 9 combinations of chunk size and retriever. Both models read the same retrieved passages.

| Model | Prompt | Route accuracy | Citation precision | Reference F1 | Answer time (median) | Cost per 40 questions |
|---|---|---|---|---|---|---|
| gpt-5.4-mini | `concise` | 94% | 59% | 0.45 | 1.0 s | $0.045 |
| gpt-5.4-mini | `grounded` | 94% | 60% | 0.42 | 1.1 s | $0.050 |
| gpt-5.4-mini | `few-shot` | **95%** | **61%** | **0.45** | **0.9 s** | $0.047 |
| Qwen3.5-2B | `concise` | 81% | 57% | 0.37 | 10.9 s | $0 (local GPU) |
| Qwen3.5-2B | `grounded` | 89% | 56% | 0.28 | 17.2 s | $0 (local GPU) |
| Qwen3.5-2B | `few-shot` | 87% | 60% | 0.37 | 11.2 s | $0 (local GPU) |

**Retrieval.** Context hit@5 is the share of questions with labeled evidence whose evidence is among the 5 passages given to the model. The median retrieval time is in brackets. Hit@5 is the same for every model and prompt.

| Chunk size | `bm25` | `hybrid` | `hybrid-rerank` |
|---|---|---|---|
| default (180 words) | 86% (3 ms) | 86% (32 ms) | **93%** (133 ms) |
| 256 words | 89% (2 ms) | 89% (33 ms) | **93%** (241 ms) |
| 512 words | 89% (2 ms) | 89% (25 ms) | 89% (327 ms) |

![Context hit@5 by chunk size and retriever](results/full-dev-gpu/retrieval.png)

![Route accuracy and answer time by model and prompt](results/full-dev-gpu/models.png)

**Highest-scoring configuration:** 256-word chunks, `hybrid-rerank` and gpt-5.4-mini, with `few-shot` or `grounded`; the two prompts tie. It routed 97.5% of questions correctly and had the evidence for 93% of them, at 1.1 s and $0.04 per 40 questions.

- **Metrics:**
  - *Route accuracy*: the model chose answer, hint or abstain as labeled.
  - *Citation precision*: the share of cited passages that match the labeled evidence.
  - *Reference F1*: a rough content-word overlap with the reference answer, not a judgment of correctness.
- **Caveats:**
  - These are dev-split numbers: the frozen test split hasn't been run.
  - One question moves hit@5 by 3.6 points and route accuracy by 2.5, so most gaps here are 1–3 questions.
  - Longer recording chunks overlap the labeled time ranges more easily, which flatters 256 and 512.
- **Where both models fail:** they answer course-like questions the materials don't cover, where they should abstain. Qwen3.5-2B is slow here because transformers falls back to reference code for its linear attention on Windows.
**Retrievers on the frozen test split.** An earlier comparison (2026-12-04) ran `rag.py eval` with each retriever on both splits: top-5, local models on the CPU, no OpenAI. Each was run once on the test split, which was frozen beforehand (fingerprint `4067e7ea81af1f5f`, printed by `python -m utils.check_eval`) and never tuned on. Dev has 28 questions with evidence and test has 21, so one question moves hit@5 by 3.6 points on dev and 4.8 on test.

| Retriever | Dev hit@5 / recall / MRR | Test hit@5 / recall / MRR | Median latency |
|---|---|---|---|
| `--retrieval bm25` | 0.857 / 0.568 / 0.673 | **0.905** / 0.540 / **0.770** | 2 ms |
| `--retrieval dense` (MiniLM) | 0.857 / 0.576 / 0.707 | 0.810 / 0.448 / 0.644 | 6 ms |
| `--retrieval hybrid` | 0.857 / **0.633** / 0.786 | 0.810 / 0.456 / 0.738 | 8 ms |
| `--retriever dense-local` (bge-small) | 0.893 / 0.593 / 0.720 | 0.762 / 0.507 / 0.599 | 11 ms |
| `--retriever hybrid` | 0.857 / 0.618 / 0.705 | 0.857 / **0.567** / 0.656 | 13 ms |
| `--retriever hybrid-rerank` | **0.929** / **0.633** / **0.818** | 0.810 / 0.539 / 0.667 | 530 ms |

No retriever wins on both splits: `hybrid-rerank` leads on dev and BM25 on test, mostly by one or two questions. Every retriever misses the same four questions, whose evidence is an image-only slide, a transcript that spells LoRA as "Laura", or wording the question doesn't share. The answer models haven't been run on the test split yet. The analysis is under Status in AGENTS.md.

- **Data and analysis:** [`results/full-dev-gpu/`](results/full-dev-gpu/) holds the run's `summary.csv` (one row per configuration) and `config.json` (settings, retriever specs, prompts, corpus ID and machine). `python analysis/analyze_grid.py` regenerates the grid tables above, the charts and [`report.md`](results/full-dev-gpu/report.md), which also ranks the best configurations. The notebook [`analysis/results.ipynb`](analysis/results.ipynb) shows the same report with two more views, recall by chunk size and the cost–quality trade-off. The per-question `results.jsonl` contains course text, so it stays in `.rag-cache/` on the machine that ran the grid; give the script that folder to add routing errors and the most-missed questions.
- **More detail:** the full analysis is under Status in [AGENTS.md](AGENTS.md). To rerun the grid, see Experiments below.

## Command cheat sheet

The commands added with `config.toml`, GPU support and `experiments.py`. Each section below has the details. Run from the repo root with the venv active.

```powershell
# Ask and search with the defaults in config.toml: semester.db, its corpus, retriever, answer model and prompt
python rag.py ask "What is BM25?"
python rag.py search "What is beam search?" --retriever hybrid-rerank
python rag.py eval private-course/eval.jsonl --split dev

# Pick the answer model and prompt for one question
python rag.py ask "What is BM25?" --model qwen --prompt few-shot                      # Qwen2.5-0.5B-Instruct
python rag.py ask "What is BM25?" --model qwen:Qwen/Qwen3.5-2B --prompt grounded      # any Hugging Face chat model
python rag.py ask "What is BM25?" --model openai:gpt-5.4-mini-2026-03-17              # sends course text: needs approval

# Device and settings file for one run (global flags go before the subcommand)
python rag.py --device cpu ask "What is BM25?" --model qwen
python rag.py --config my-settings.toml ask "What is BM25?"
$env:COURSE_RAG_DTYPE = "auto"                                     # this terminal: Qwen in float32 (CPU, or a GPU with room)

# Build a corpus with another chunk size by hand (experiments.py does this for you)
python rag.py ingest-captions private-course/captions_json --materials private-course/slides.jsonl `
    --chunk-words 256 --overlap 32 --window-words 256 --window-seconds 165

# GPU: CUDA PyTorch, then check it
python -m pip install -r requirements-gpu.txt --force-reinstall --no-deps
python -c "import torch; print(torch.cuda.is_available())"

# Experiment grid
python experiments.py --limit 8                  # smoke run of the grid in config.toml on 8 questions
python experiments.py --models extractive qwen   # local only, no OpenAI
python experiments.py --allow-openai             # the team's full grid (about 4 h on a GTX 1660 Ti, about $1.30)

# Results tables and charts from a run (default: the committed results/full-dev-gpu)
python analysis/analyze_grid.py
python analysis/analyze_grid.py .rag-cache/experiments/<time>
python -m jupyter execute --inplace analysis/results.ipynb   # rerun the results notebook

# Website at http://127.0.0.1:8501
python -m streamlit run app.py --server.address 127.0.0.1

# Tests
python -m unittest                               # 100 offline tests (93 unit, 7 integration), 1 expected failure
python -m unittest tests.test_integration        # the CLI workflow, grid + analysis and the website, end to end
```

## Setup

Use Python 3.12 or later with SQLite FTS5. From the project root in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-chat.txt -r requirements-dense.txt -r requirements.txt
python -m unittest -v
```

On macOS or Linux, in bash or zsh:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-chat.txt -r requirements-dense.txt -r requirements.txt
python -m unittest -v
```

The rest of this README uses PowerShell. In bash, `$env:NAME = "value"` becomes `export NAME=value`, a trailing backtick that continues a line becomes `\`, and `$corpus = (python rag.py ... | ConvertFrom-Json).corpus_id` becomes `corpus=$(python rag.py ... | python -c "import json, sys; print(json.load(sys.stdin)['corpus_id'])")`. CI runs the tests on Ubuntu as well as Windows. On a Mac, `[hardware] device = "auto"` uses Apple's MPS backend when PyTorch has it.

| File | Needed for |
|---|---|
| (none) | `rag.py` with BM25 and the caption scripts in `utils/` |
| `requirements-chat.txt` | The Streamlit website |
| `requirements-dense.txt` | `rag.py --retrieval dense` or `hybrid` |
| `requirements.txt` | `src/retriever` presets (`--retriever`) |
| `requirements-qlora.txt` | The optional QLoRA experiment (see Answer modes) |
| `requirements-gpu.txt` | Optional: PyTorch with CUDA, to run local models on an NVIDIA GPU (see GPU) |
| `requirements-analysis.txt` | Optional: matplotlib, pandas and a notebook kernel, for the charts from `analysis/analyze_grid.py` and `analysis/results.ipynb` |
| `requirements-lock.txt` | Optional: the exact versions of every package in the environment that produced `results/full-dev-gpu`, to reproduce it (Windows, Python 3.12) |

**No NVIDIA GPU?** Nothing to change for retrieval: the committed `config.toml` sets `[hardware] device = "auto"`, so local models use a GPU when PyTorch has one, and the CPU otherwise. It also sets `dtype = "float16"`, which the experiments needed to fit Qwen3.5-2B on a 6 GB GPU. On the CPU, float16 makes the local Qwen answer model slow, so set `$env:COURSE_RAG_DTYPE = "auto"` (float32) in your terminal before using `--model qwen`, or uncomment it in your `.env` (see `.env.example`). Environment variables beat the file, so the team's file doesn't need to change.

Copy `.env.example` to `.env` and fill it in; `.env` is gitignored, so never commit it. It holds secrets: `OPENAI_API_KEY`, and `PANOPTO_COOKIE` for downloading captions, plus optional overrides for your machine only, such as `COURSE_RAG_DEVICE`. Everything else is in `config.toml` (see Settings). `rag.py`, the website, and `src/retriever` read both automatically; real environment variables take precedence. Once the Hugging Face models are downloaded, `$env:HF_HUB_OFFLINE = "1"` skips an online update check that can slow model loading.

## Project layout

| Path | What it does |
|---|---|
| `rag.py` | The core and the CLI: ingestion, SQLite BM25 search, answer routing (`answer`, `hint`, `abstain`), citation checks and retrieval evaluation |
| `app.py` | The Streamlit website; it calls the same `rag.ask()` as the CLI |
| `config.toml`, `settings.py` | Shared settings for every entry point, and their loading and validation |
| `dense.py`, `course_chain.py` | MiniLM dense search with hybrid rank fusion (`--retrieval`), and the website's LangChain retrieval step |
| `src/retriever/` | Pluggable retrievers for experiments: BM25, dense, hybrid, rerank, multi-query, HyDE (`--retriever`) |
| `generation.py` | The named prompts and the generator that lets `ask()` answer with a local or OpenAI model |
| `experiments.py` | The evaluation grid: chunk size × retriever × answer model × prompt |
| `analysis/` | `analyze_grid.py` (tables, charts and a report from an `experiments.py` run) and the `results.ipynb` notebook |
| `results/` | Committed experiment results: `summary.csv`, `config.json`, `report.md` and charts |
| `local_tutor.py`, `train_qlora.py` | The optional QLoRA answer model |
| `extract_course_slides.py`, `utils/` | Slide extraction, Panopto caption download and conversion, and the eval label checker |
| `http_json.py` | OpenAI requests with retries for rate limits and temporary failures |
| `schema.sql` | The SQLite database schema |
| `tests/` | Unit tests and integration tests (see Testing) |
| `examples/` | Fictional sources and questions for the demo and the tests |
| `private-course/` | The real course slides, captions and evaluation questions |

## Settings

[`config.toml`](config.toml), at the repo root, holds the settings that `rag.py`, `experiments.py`, `python -m src.retriever` and the website start from. It's committed, so the whole team shares one configuration. Edit it to change the defaults:

| Section | Sets |
|---|---|
| `[corpus]` | database, caption folder, slide JSONL, `chunk_size` (`default`, or a word count such as `256` or `512`) |
| `[retrieval]` | `retriever` (`bm25`, `hybrid`, `hybrid-rerank`, `rag:hybrid`, …) and `top_k` |
| `[answer]` | `model` (`extractive`, `qwen`, `qwen:<Hugging Face ID>`, `openai`, `openai:<model ID>`) and `prompt` (`concise`, `grounded`, `few-shot`) |
| `[openai]` | `chat_model` (answers, multi-query and HyDE) and `embedding_model` (`dense-openai`) |
| `[hardware]` | `device` for local models (`auto`, `cpu`, `cuda`, `cuda:<n>`, `mps`), the answer model's `dtype`, and torch CPU `threads` (see GPU) |
| `[experiments]` | the grid that `experiments.py` runs (see Experiments) |

- **Precedence:** command-line flags, then environment variables (including `.env`), then the file, then the built-in defaults in `settings.py`. If your `.env` still has `OPENAI_MODEL` or `OPENAI_EMBEDDING_MODEL`, it overrides `[openai]`; delete those lines to use the file.
- **No corpus ID needed:** `search`, `ask` and `eval` use the corpus that `[corpus]` describes, and build it on first use, so `python rag.py ask "What is BM25?"` is enough. `--corpus <id>` still picks a specific snapshot.
- **Another file:** `--config <path>` (before the subcommand for `rag.py`), or `$env:COURSE_RAG_CONFIG = "<path>"` for every command including the website. `none` ignores the file.
- **The website** takes its default collection from `[corpus]` but opens on its own demo settings for retrieval and answers (see Answer modes).
- A misspelled section or setting is an error, not silently ignored.
- **Unit tests** ignore the file (`tests/__init__.py`) apart from one check that it's valid, so editing it never changes test results.

## Open the website

Start the website from the project directory, then open http://127.0.0.1:8501:

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

The sidebar's **Source collection** picks the corpus: the semester corpus once `semester.db` is built (see Use the real course materials), or the fictional demo course otherwise. The three buttons above the chat ask one question per answer route, and "How it found this" under each reply shows the retrieved passages (see Answer modes). Stop the server with Ctrl+C.

To try the command line on the fictional demo course, run these commands in PowerShell:

```powershell
python rag.py --db demo.db init
$corpus = (python rag.py --db demo.db ingest examples/sources.jsonl | ConvertFrom-Json).corpus_id
python rag.py --db demo.db search "What is BM25?" --corpus $corpus
python rag.py --db demo.db ask "What is BM25?" --corpus $corpus
python rag.py --db demo.db eval examples/eval.jsonl --corpus $corpus --split dev
python rag.py --db demo.db eval examples/eval.jsonl --corpus $corpus --split test
python -m unittest -v
```

The default database is `[corpus] db` in `config.toml` (`semester.db`). The demo uses its own `--db demo.db`, so the fictional sources stay out of the semester database. Place `--db` before the subcommand. If you see `no such module: fts5`, use a Python installation with FTS5 enabled.

You can run `init` repeatedly. Ingestion derives a snapshot ID from source contents and chunking settings, reuses identical snapshots, and rolls back on failure. Each CLI invocation creates a temporary index for the selected snapshot. Evaluation timing starts once that index is ready.

## Data used

- **RAG knowledge base:** 10 lecture decks (Lectures 1–10) and timestamped Panopto captions from 11 recordings (September 11–November 20, 2026). Lecture deck and recording text are indexed for retrieval. EdStem is planned.
- **Retrieval evaluation:** `private-course/eval.jsonl` holds 69 questions (40 dev, 29 test) with expected routes and labeled slide or recording evidence. `private-course/EVAL-GUIDE.md` explains how to add questions, and `python -m utils.check_eval` checks them.
- **QLoRA pilot:** [12 fictional question–evidence–answer examples](examples/qlora_train.jsonl) train the answer adapter. The course slides and captions supply evidence at inference time.
- **Public demo:** [Fictional sources](examples/sources.jsonl) and [sample evaluation questions](examples/eval.jsonl) are included in the repository.

## Use the real course materials

The course slides, captions, and evaluation questions are in `private-course/` (see `private-course/START-HERE.txt`). Build the semester corpus with:

```powershell
python rag.py --db semester.db init
$corpus = (python rag.py --db semester.db ingest-captions private-course/captions_json --materials private-course/slides.jsonl | ConvertFrom-Json).corpus_id
python rag.py --db semester.db eval private-course/eval.jsonl --corpus $corpus --split dev --top-k 5
```

With the committed `config.toml`, `--db semester.db` and `--corpus` are the defaults, so `python rag.py eval private-course/eval.jsonl --split dev` does the same. If you have another local course source file, ingest it and try the three routes:

```powershell
$corpus = (python rag.py ingest .\course_sources.jsonl | ConvertFrom-Json).corpus_id
python rag.py ask "Does in-context learning require weight updates?" --corpus $corpus
python rag.py ask "Give me the final answer to number 3 on the current quiz." --corpus $corpus
python rag.py ask "What is the code for the classroom door lock?" --corpus $corpus
```

`ask` returns JSON with `route`, `answer`, and `citations`. By default, it retrieves candidates locally with BM25, deduplicates passages, and uses keyword coverage to select an excerpt and cite its source. Explicit requests for assignment or quiz solutions receive a `hint`. Questions with insufficient evidence receive `abstain`. Keyword matching is primarily geared toward English. Assessment routing is rule-based and still needs evaluation on paraphrases and follow-up questions.

Set `OPENAI_API_KEY` in `.env` and add `--model` to generate a response. A bare `--model` uses `[openai] chat_model` from `config.toml`; `--model <id>` picks a model that supports JSON mode for one run. `--model qwen` answers with the local model instead, using `--prompt` (default `[answer] prompt`). `[answer] model` in the file sets the default for every `ask`:

```powershell
python rag.py ask "Does in-context learning require weight updates?" --corpus $corpus --model
python rag.py ask "Does in-context learning require weight updates?" --corpus $corpus --model gpt-4o-mini
```

Generated answers must cite retrieved passages with inline `[n]` markers. When a model lists valid `citation_ids` but leaves the markers out of the text, `ask` appends them and adds `"citations_added": true` to the result; any citation of a passage that wasn't retrieved is rejected. In a 2026-12-03 check on the fictional examples, `gpt-4o-mini` wrote the markers itself in 5 of 5 answers and `gpt-4.1-mini` in 1 of 5.

This mode sends the question and deduplicated excerpts to OpenAI. Use material you have permission to send. Rate limits (HTTP 429), server errors (5xx), timeouts and dropped connections are retried up to 4 attempts, waiting 1, 2 and 4 s or as long as the API's `Retry-After` asks (at most 30 s); a wrong key or model (401, 404) fails at once with a message. The `src/retriever` OpenAI components use the same retries. The program checks that citation numbers match retrieved passages. Whether the cited passages support the answer still requires evaluation.

## Rebuild the recording transcripts

The caption tools download the Panopto captions with your own login and turn them into source JSONL. Copy the value of the `.ASPXAUTH` cookie from DevTools → Application → Cookies on `cvn.hosted.panopto.com` into `.env` as `PANOPTO_COOKIE = .ASPXAUTH=<value>`, then run:

```powershell
python -m utils.captions_crawler       # 11 recordings -> src/rag/sources/captions/ (skips existing files)
python -m utils.captions_to_json       # -> src/rag/sources/captions_json/
python -m utils.captions_to_sources    # -> src/rag/sources/transcripts.jsonl, 60-second windows (--window to change)
$corpus = (python rag.py ingest src/rag/sources/transcripts.jsonl | ConvertFrom-Json).corpus_id
python rag.py search "What is beam search?" --corpus $corpus --retriever hybrid-rerank
```

The outputs go to `src/rag/sources/`, which isn't part of the repo. The committed captions are in `private-course/captions_json/`; copy refreshed JSON there to update them. If every download prints `FAIL ... empty response`, the cookie has expired: copy a fresh one. Running `ingest` again on the same file returns the same corpus ID, which is the easiest way to get `$corpus` back in a new terminal.

## Data format

| Tables | Contents |
|---|---|
| `corpora`, `sources`, `chunks` | Snapshots, source metadata, and text chunks. Use stable `source_key` and `locator` values to identify evidence across chunking configurations. |
| `eval_cases` | Versioned questions with dev/test splits, expected routes, reference answers, and evidence. |
| `runs`, `results` | Experiment configuration and per-question results, including retrieval time, total time, CPU time, search calls, cost, and fields for generation and scoring. |

Each source JSONL record contains `source_key`, `kind`, `title`, `uri`, and `segments`. Each segment contains `locator` and `text`. Use page numbers for PDF pages, start and end timestamps for transcript segments, and post IDs or course links for permitted EdStem posts. Ingestion accepts prepared JSONL and splits each segment independently by whitespace-delimited words. Short slides often yield a single chunk. Report the actual chunk length distribution when comparing chunk sizes. Keep course materials and original assignment questions in private storage. Publish only approved materials and fictional examples.

The evaluation command scores the `answer` questions with labeled evidence:

- `evidence_hit_at_k`: the fraction whose top k results include at least one labeled source location.
- `evidence_recall_at_k`: the average fraction of each question's labeled locations found in the top k.
- `evidence_mrr_at_k`: the average of 1 / rank of the first correct result, with 0 when none is in the top k.
- `missed_cases`: the IDs of questions with no labeled evidence in the top k.

A slide or page counts only when its locator matches exactly. A recording counts when its time range overlaps the labeled range, so labels work across window sizes and both timestamp formats (`00:20:53,560–00:21:53,780` and `00:20:53–00:21:53`).

`eval` also runs the local `ask()` on every question, with the same retrieval and no answer model, and reports `route_accuracy`, `route_accuracy_by_route` and `wrong_route_cases`. The local `ask()` abstains unless one passage covers most of the question's keywords, so a low `answer` route accuracy can come from that rule and not from retrieval. Answer-quality scores stay empty.

One untimed warm-up query runs before timing starts. Local BM25 calls have zero API cost. Search hops count retrieval calls, and timing uses milliseconds.

## Testing

There are three checks, all offline:

```powershell
python -m unittest -v          # 100 tests on fictional data: 93 unit, 7 integration (1 expected failure)
python -m utils.check_eval     # eval.jsonl labels against the slides and captions
python rag.py --db semester.db eval private-course/eval.jsonl --corpus $corpus --split dev --top-k 5
```

- **Unit tests** (`tests/`) cover ingestion, search, routing, citation checks, retries of failed OpenAI requests (`tests/test_http_json.py`), the caption tools, the eval metrics, the label checker, the retriever plug-ins, the experiment grid with its prompts (`tests/test_experiments.py`), and the settings file and device choice (`tests/test_settings.py`, with a stand-in for torch, so real GPU problems aren't caught). Run one file with `python -m unittest tests.test_experiments`. They use only `examples/` and small fictional files, and they replace models and OpenAI with stand-ins. Report them as mocked tests, not live model runs.
  - `test_follow_up_without_context` is an expected failure: `ask()` sees one question at a time, so a follow-up such as "And what about question 4?" isn't recognized as a homework request.
- **Integration tests** (`tests/test_integration.py`) run whole workflows on the fictional example course with real BM25 search:
  - The command-line workflow from Open the website, as separate `rag.py` processes: `init`, `ingest` (twice, which must reuse the snapshot), `search`, `ask` on each route and `eval` on both splits. Mistakes such as an unknown corpus ID or a blank question must end with exit code 1 and a message, not a traceback.
  - The experiment grid and its analysis: `experiments.py` on the fictional course with BM25 and the extractive answer, then `analysis/analyze_grid.py` on its output.
  - The website, through Streamlit's test runner: it clicks the three demo questions with local evidence and BM25, and checks each reply's route, citations and trace. It needs `requirements-chat.txt` and is skipped without it, as in CI.
- **The label check** confirms that every evidence location in `eval.jsonl` exists, and prints coverage and the test split's fingerprint. See `private-course/EVAL-GUIDE.md` before adding questions.
- **The retrieval eval** scores real course questions (see Data format). Add `--retrieval` or `--retriever` to compare retrievers on the same corpus, split and top-k.
  - Tune on `dev`.
  - Run `test` once per configuration for final numbers. The latest comparison is in AGENTS.md under Status.
- **CI** (`.github/workflows/tests.yml`) runs the unit and integration tests and the label check on Ubuntu and Windows with Python 3.12 and 3.14 for every pull request and push to `main`. It installs only `numpy`, because the tests don't load real models, so the website test is skipped there.

## Answer modes

The website opens on the configuration that scored best on the dev split (see Results): `hybrid-rerank` retrieval, `gpt-5.4-mini-2026-03-17` with the `few-shot` prompt, and the top 5 passages. These defaults are the `DEMO_*` constants near the top of `app.py`, so editing `config.toml` doesn't change them. You can switch the retriever, answer mode, model, prompt and number of passages in the sidebar's Settings panel, which starts collapsed. Without `OPENAI_API_KEY`, the app shows a warning and answers with Local evidence.

Each reply has a badge for its route: Answer, Study hint, or Not in course materials. The three buttons above the chat ask one question per route, which makes them a quick check before a demo. Under each reply, "How it found this" lists the passages given to the answer step, with the cited ones marked, along with retrieval time, answer time, tokens and cost. For a quiz or homework request it says the hint rule replied before any search ran, so no course text reached a model. The app answers every question on its own and doesn't use earlier turns.

There are four answer modes in Settings. On the command line, `config.toml` `[answer]` sets the default.

- **Local evidence** (`model = "extractive"`) shows a short cited excerpt or a course definition. No model runs.
- **Local model (Qwen)** (`model = "qwen"` or `"qwen:<Hugging Face ID>"`) writes the answer with a local chat model on `[hardware] device`. The sidebar shows the device, the model ID can be edited, and **Prompt** picks `concise`, `grounded` or `few-shot` (see Experiments). The model is downloaded to `.rag-cache/models/` on first use: about 1 GB for Qwen2.5-0.5B, 4.5 GB for Qwen3.5-2B.
- **OpenAI** (`model = "openai"`) is available when `OPENAI_API_KEY` is set before launch. On the website it uses the same named prompts as the local model. Use it only for materials approved for sharing with the model provider.
- **Local QLoRA model** is described below.

On the command line, `rag.py ask --model` and `--prompt` choose the same modes (see Command cheat sheet).

**Local QLoRA model** is an optional generator experiment. With CUDA-enabled PyTorch, install `requirements-qlora.txt`, download the pinned Qwen model, and train the adapter:

```powershell
python -m pip install -r requirements-qlora.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision='7ae557604adf67be50417f59c2c2f167def9a775', cache_dir='.rag-cache/models', allow_patterns=['*.json','*.safetensors','merges.txt'])"
python train_qlora.py examples/qlora_train.jsonl .rag-cache/course-tutor-adapter
```

The provided training examples are fictional. The adapter affects answer generation. MiniLM and retrieval are evaluated separately.

```powershell
python -m unittest -v
```

## Retrievers

`src/retriever/` holds interchangeable retrievers behind one interface, for comparing retrieval methods. Install its dependencies first: `python -m pip install -r requirements.txt`.

```python
from src.retriever import create_retriever, load_chunks

retriever = create_retriever("hybrid")         # a preset name, or a spec dict
retriever.build(load_chunks(db, corpus_id))    # index once per corpus snapshot
result = retriever.retrieve(question, k=5)
result.hits        # rag.search() fields plus score and rank, best first
result.usage       # search_hops, llm_calls, embedding/LLM tokens, cost_usd
result.timings_ms  # total, cpu, and per step (e.g. bm25, dense, rerank, llm)
retriever.spec()   # JSON config; log it with every run
```

| Preset | Method | Needs |
|---|---|---|
| `bm25` | SQLite FTS5 BM25, same ranking as `rag.py search` | — |
| `dense-local` | `BAAI/bge-small-en-v1.5` embeddings, cosine similarity | local model |
| `dense-openai` | `text-embedding-3-small` embeddings | `OPENAI_API_KEY` |
| `hybrid` | `bm25` + `dense-local`, reciprocal rank fusion | local model |
| `hybrid-rerank` | `hybrid` top 30 reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2` | local models |
| `multi-query` | LLM writes 3 query rewrites; each is searched with `hybrid` and fused | `OPENAI_API_KEY` |
| `hyde` | LLM writes a hypothetical answer passage; `dense-local` searches with it | `OPENAI_API_KEY` |

A spec is a dict whose `type` names a registered class and whose other keys are its arguments; nested parts are specs too, for example `{"type": "rerank", "base": {"type": "bm25"}, "reranker": {"type": "cross_encoder", "model": "BAAI/bge-reranker-base"}}`. To add a retriever, subclass `Retriever` in `src/retriever/base.py` and register it with `@RETRIEVERS.register("name")`; embedders, rerankers, and LLMs plug in the same way through `EMBEDDERS`, `RERANKERS`, and `LLMS` in `src/retriever/components.py`.

Try them on a question from the project root: `python -m src.retriever search "What is beam search?" --corpus <id> --retriever bm25,hybrid-rerank`. Use `python -m src.retriever presets` to list presets and `--json` for full output.

The pipeline commands accept them too: add `--retriever <preset or spec.json>` to `rag.py search`, `ask` or `eval`, in place of `--retrieval`. With `--retriever`, `eval` logs the real search hops, cost and the retriever's full spec for each run.

- Models load during `build()`, so `retrieve()` timings exclude loading. Run one warm-up query before timing anyway.
- Dense chunk embeddings are cached in `data/index_cache/`. Delete it to measure real indexing time and cost.
- OpenAI prices live in `src/retriever/openai_api.py`. Check them before reporting costs. The OpenAI presets send course text to OpenAI.
- Caption tools in `utils/` run as modules from the project root: `python -m utils.captions_crawler` downloads Panopto captions, `python -m utils.captions_to_json` converts them, and `python -m utils.captions_to_sources` writes transcript source JSONL with 60-second windows (`--window` changes the length).

## GPU

Local models (the bge-small and MiniLM embedders, the cross-encoder reranker, Qwen and the QLoRA tutor) run on an NVIDIA GPU when PyTorch has CUDA. BM25 and OpenAI aren't affected.

```powershell
nvidia-smi                                   # shows the GPU and driver version
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt --force-reinstall --no-deps
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

- `[hardware] device = "auto"` in `config.toml` (the default) then uses the GPU, else Apple MPS, else the CPU.
- `device = "cpu"` or `"cuda"` forces one. `cuda` without a CUDA build of PyTorch is an error instead of a silent CPU fallback, so timings never mix devices.
- `--device` on `rag.py` (before the subcommand) and `experiments.py` overrides it for one run.
- `dtype = "auto"` loads the answer model in bfloat16 on GPUs that have it natively (RTX 30xx and newer), and in float32 everywhere else.
- `dtype = "float16"` halves the memory. Use it for a model float32 can't fit: Qwen2.5-0.5B peaks at about 2 GB in float32, but 1.5B needs about 6.5 GB, so a 6 GB GPU needs float16.
- The website shows the device under "Local model (Qwen)".
- `experiments.py` records the GPU name, CUDA version and dtype in `config.json`, and peak GPU memory per configuration (`gpu_peak_mb`) in `summary.csv`.
- On a GPU, CPU time (`*_cpu_ms`) measures only the host's work. Compare wall-clock latency across devices.
- Dense embeddings cached in `data/index_cache/` and `.rag-cache/` are reused across devices.

## Performance

Measured on the semester corpus (2,380 chunks) with an AMD 16-thread CPU and a GTX 1660 Ti (6 GB):

| Step | CPU | GPU |
|---|---|---|
| BM25 search | 2 ms | — |
| Dense or hybrid search (MiniLM, bge-small) | 6–13 ms | — |
| `hybrid-rerank`, 50 candidates for `ask()` | 1.4 s | 133 ms |
| Qwen2.5-0.5B answer, median | 9.7 s (195 ms/token) | 1.9 s (37 ms/token, float32) |
| gpt-5.4-mini answer, median | about 1 s (API) | — |

What keeps it fast:
- **No vector database.** Dense search is one matrix multiplication over normalized vectors, exact and a few milliseconds for a course-sized corpus.
- **Embeddings are computed once.** Chunk vectors are cached on disk (`.rag-cache/` for MiniLM, `data/index_cache/` for `src/retriever`), keyed by the model and the chunk text. Embedding the corpus takes 1.5–3 minutes the first time; later commands spend their roughly 15 s loading models.
- **Models load once.** Each local model is loaded once per process and shared by every retriever that uses it; the website keeps loaded models and indexes across questions with `st.cache_resource`.
- **Only what's needed is imported.** torch and transformers load only for dense retrieval or a local model, so BM25 commands start without loading them and the unit tests need only numpy.
- **Ingestion is idempotent.** A corpus snapshot is identified by a hash of its sources and chunk settings, so ingesting the same data again reuses it.
- **The grid doesn't repeat work.** `experiments.py` retrieves once per chunk size, retriever and question, and every model and prompt reads those passages, so an LLM-based retriever isn't paid for twice.
- **Fair timings.** Models load and warm up before timing starts, each retriever gets one untimed query, and torch uses a fixed number of CPU threads for every configuration.
- **Shorter answers from Qwen3.** `enable_thinking=False` skips the `<think>` block that would otherwise use up the token budget.
- **GPU memory.** float16 halves the answer model's memory, which fits Qwen3.5-2B (4.3 GB peak) on a 6 GB GPU; on GPUs without tensor cores float32 is faster when it fits (see GPU).

## Experiments: chunk size, retriever, model and prompt

`experiments.py` evaluates the whole pipeline, not just retrieval. Its defaults come from `[experiments]` in `config.toml` (plus `[corpus]` and `top_k`), so `python experiments.py` runs the team's grid, and the flags below change one run. Every combination of chunk size, retriever, answer model and prompt answers each question of a split through `rag.ask()`, the function the CLI and the website use. It needs `requirements.txt`, plus `requirements-dense.txt` for the `rag:*` retrievers.

```powershell
# Retrieval and the extractive answer only: fast, local, free
python experiments.py --split dev --chunks default 256 512 --retrievers bm25 hybrid hybrid-rerank

# Add the local Qwen model with three prompts (downloads Qwen2.5-0.5B-Instruct, about 1 GB, on first use)
python experiments.py --split dev --chunks default 256 512 --retrievers bm25 hybrid-rerank `
    --models extractive qwen --prompts concise grounded few-shot

# Smoke run: the first 8 dev questions
python experiments.py --split dev --limit 8 --retrievers bm25 --models extractive qwen

# The team grid in config.toml, as run for Results (OpenAI needs the instructor's approval)
python experiments.py --allow-openai --out .rag-cache/experiments/full-dev-gpu
```

**Choosing models.** List them in `[experiments] models` or `--models`:
- **Local:** `qwen:<Hugging Face ID>` loads a chat model through transformers. Only Qwen models have been tried; other models with a chat template should work. It must fit in GPU memory at the chosen dtype. On a 6 GB GPU, Qwen3.5-2B in float16 peaked at 4.3 GB. Qwen3.5-35B-A3B needs about 67 GB and doesn't fit.
- **OpenAI:** `openai:<model ID>`, e.g. `openai:gpt-5.4-mini-2026-03-17`. Prefer a dated ID so reruns use the same model, and add its price to `CHAT_PRICES` in `src/retriever/openai_api.py`, or the run stops with "No known price".

**Running the full grid:**
- It takes about 4 hours on a GTX 1660 Ti, almost all of it Qwen3.5-2B (about 13 s per answer). On Windows, transformers runs Qwen3.5's linear attention with slow reference code because `flash-linear-attention` and `causal-conv1d` aren't available. The "falling back to its reference PyTorch implementation" warnings in the log are this, not an error.
- Each configuration prints one progress line, and `summary.csv` and `config.json` in `--out` are rewritten after each one, so partial results survive an interrupted run. A model that runs out of GPU memory on a question is recorded as an `error` for that question, and the run continues.
- Check `nvidia-smi` first: other programs, such as open Jupyter kernels, can hold GPU memory.
- Start with `--limit 8` to check a new model or prompt before a long run.

| Option | Values |
|---|---|
| `--chunks` | `default` (the semester corpus: 180-word chunks, 30 overlap, transcript windows of at most 140 words / 90 s) or a size in words such as `256 512`: N-word chunks with N/8 overlap and transcript windows of N words / 90·N/140 s. Each size is ingested into `--db` once (default `semester.db`) and reused. |
| `--retrievers` | `src/retriever` presets (`bm25`, `dense-local`, `hybrid`, `hybrid-rerank`, `multi-query`, `hyde`, `dense-openai`), a JSON spec file, or `rag:bm25`, `rag:dense`, `rag:hybrid` for `rag.py --retrieval` |
| `--models` | `extractive` (the local `ask()` with no model), `qwen` (Qwen2.5-0.5B-Instruct on `[hardware] device`), `qwen:<Hugging Face ID>` (e.g. `qwen:Qwen/Qwen2.5-1.5B-Instruct`), `openai` (`[openai] chat_model`), `openai:<model ID>` |
| `--prompts` | `concise`, `grounded`, `few-shot`, defined in `generation.py`. All share one reply contract, an answer with `[n]` markers or exactly `INSUFFICIENT`, so each prompt runs unchanged on every model. `extractive` ignores prompts. |
| `--split`, `--limit`, `--top-k` | eval split, first N questions only, passages given to the model (default 5) |
| `--threads` | torch CPU threads, fixed for every configuration (default `[hardware] threads`, 4) |
| `--device`, `--dtype` | where local models run and the answer model's weights (default `[hardware]`; see GPU) |
| `--allow-openai` | required for any OpenAI model or retriever. Answer models and `dense-openai` send course text, which needs the instructor's approval. Command line only: the settings file can't grant it. |

**What it measures per question** (`results.jsonl`) and per configuration (`summary.csv`):

- **Latency:** `retrieval_ms`, `generation_ms` and end-to-end `e2e_ms` (wall clock, p50/p95), over the questions that reached retrieval. Hint requests return before retrieval.
- **Computation time:** `*_cpu_ms`, process CPU time summed over all threads, so it can exceed wall time. Windows counts it in 15.6 ms steps. Also one-time setup: `corpus_ms`, `index_ms` (embedding the corpus) and `model_load_ms`.
- **Search hops:** retrieval calls against an index per question, as the retriever reports them: 1 for BM25 or dense, 2 for hybrid, 1 + n for multi-query.
- **LLM use:** calls, input/output tokens and `cost_usd` (OpenAI prices in `src/retriever/openai_api.py`; local models cost 0).
- **Quality:** `context_hit/recall/mrr_at_k`, scored on the passages actually given to the model; `route_accuracy`; `answer_rate`; `invalid_outputs` (answers whose citations fail validation); `citation_precision` (cited passages that match labeled evidence); and `reference_f1`, a rough content-word overlap with the reference answer.

Retrieval runs once per chunk size, retriever and question, and every model and prompt reads the same passages. A local model is loaded and warmed up before timing, and each retriever gets one untimed query. Results go to `.rag-cache/experiments/<time>/` (gitignored) with `config.json`, which holds the settings file's text, every spec, prompt, corpus ID, the machine details and the versions of the libraries that affect results (torch, transformers, sentence-transformers and others). To reproduce a run, install `requirements-lock.txt`, check out its `git_commit`, and rerun its `command` with the same settings file.

Comparing chunk sizes:
- Recording evidence matches by time overlap, so longer transcript windows overlap labels more easily. Read context recall alongside `chunk_words_mean`.
- The dense embedders read at most 256 (MiniLM, `rag:*`) or 512 (bge-small) tokens, so 512-word chunks are truncated for dense search.

## Troubleshooting

| Problem | Fix |
|---|---|
| `.venv\Scripts\Activate.ps1` is blocked ("running scripts is disabled") | Allow it for this terminal: `Set-ExecutionPolicy -Scope Process Bypass`, or call `.venv\Scripts\python.exe` directly. |
| `no such module: fts5` | Your Python's SQLite lacks FTS5. Use a python.org or Anaconda build of Python 3.12 or later; check with the FTS5 command in `.github/workflows/tests.yml`. |
| `ModuleNotFoundError` or `ImportError` for a file in `src/` or `utils/` | Run packages as modules from the repo root: `python -m src.retriever`, `python -m utils.check_eval`, not by path. |
| `Dense retrieval requires dependencies in requirements-dense.txt`, or a missing `sentence_transformers` with `--retriever` | Install `requirements-dense.txt` for `--retrieval dense\|hybrid`, and `requirements.txt` for `--retriever` presets. |
| `Error: Unknown corpus ID` | Leave out `--corpus` to use the corpus in `config.toml`, or get the ID again by rerunning the same `ingest-captions` command; it prints the ID and adds no data. |
| The first dense, hybrid or rerank command seems stuck | It downloads the models and embeds every chunk: about 1.5 min for `--retrieval hybrid` and 3 min for the `--retriever` presets. Later runs take about 15 s. |
| Every command spends seconds checking Hugging Face, or warns about unauthenticated requests | The warning is harmless. Once the models are downloaded, `$env:HF_HUB_OFFLINE = "1"` skips the check. |
| `device = 'cuda', but PyTorch ... can't use a GPU` | Install the CUDA build (see GPU), or set `[hardware] device = "auto"`, or pass `--device cpu`. |
| `CUDA out of memory` | Run `nvidia-smi` and close programs holding GPU memory, such as Jupyter kernels. Use `--dtype float16`, or a smaller model; more than about 2B parameters doesn't fit in 6 GB. |
| Local Qwen answers are very slow on the CPU | `config.toml` sets `dtype = "float16"` for the GPU. Set `$env:COURSE_RAG_DTYPE = "auto"` (float32) in your terminal. |
| "falling back to its reference PyTorch implementation" warnings from Qwen3.5 | Expected on Windows, not an error: the fast linear-attention kernels aren't available there, so Qwen3.5 runs slower. |
| `Set OPENAI_API_KEY in .env or the environment ...`, or no OpenAI answer mode on the website | Put the key in `.env` (see `.env.example`) and restart the command or the website. |
| `OpenAI API returned HTTP 429` or `5xx` | This appears only after 4 attempts: rate limits and server errors are retried automatically. Wait a minute, or lower the request rate, for example with `--limit` on `experiments.py`. |
| `OpenAI API returned HTTP 401` or `404` | The key is wrong or lacks access to that model. Check the model ID in `config.toml` `[openai]` or on the command line. |
| `No known price for <model>` | Add the model's prices to `CHAT_PRICES` or `EMBEDDING_PRICES` in `src/retriever/openai_api.py`, or pass them in the spec. |
| `Uses the paid OpenAI API ... Pass --allow-openai to run.` | `experiments.py` refuses OpenAI without the flag. Pass it only once the instructor has approved sending course text. |
| `unknown setting ... in [section]`, `unknown section`, or `Settings file not found` | Fix the name in `config.toml` (the message lists the valid ones), or the `--config` / `COURSE_RAG_CONFIG` path. |
| The website shows only "Demo · fictional course materials" | `semester.db` doesn't exist yet. Build it (see Use the real course materials) and reload the page. |
| The website says the chunk size in `config.toml` "isn't built yet" | Run `python rag.py search "test"` once; it builds that corpus. |
| `UnicodeDecodeError: 'gbk' codec ...` (or another code page) from a tool such as `jupyter execute` | Windows with a non-UTF-8 locale. Run the command with `$env:PYTHONUTF8 = "1"` set in that terminal. |
| `Port 8501 is already in use` | Another Streamlit server is running. Stop it, or add `--server.port 8502`. |
| `captions_crawler` prints `FAIL ... empty response` for every recording | The Panopto cookie has expired. Copy a fresh `.ASPXAUTH` value into `.env` (see Rebuild the recording transcripts). |
| Eval numbers differ from Status in AGENTS.md | Check that you use the same corpus ID, split and top-k, and that `python -m utils.check_eval` prints the same test fingerprint. |

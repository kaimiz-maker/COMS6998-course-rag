# COMS6998 Course RAG

Ask questions about course slides and recordings. Answers cite a slide, page, or recording timestamp that you can expand to check the evidence.

## Setup

Use Python 3.10 or later with SQLite FTS5. From the project root in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-chat.txt -r requirements-dense.txt -r requirements.txt
python -m unittest -v
```

| File | Needed for |
|---|---|
| (none) | `rag.py` with BM25 and the caption scripts in `utils/` |
| `requirements-chat.txt` | The Streamlit website |
| `requirements-dense.txt` | `rag.py --retrieval dense` or `hybrid` |
| `requirements.txt` | `src/retriever` presets (`--retriever`) |
| `requirements-qlora.txt` | The optional QLoRA experiment (see Answer modes) |

Copy `.env.example` to `.env` and fill it in; `.env` is gitignored, so never commit it. It holds `OPENAI_API_KEY`, the model choices `OPENAI_MODEL` (answers and query rewriting, default `gpt-4.1-mini`) and `OPENAI_EMBEDDING_MODEL` (default `text-embedding-3-small`), and `PANOPTO_COOKIE` for downloading captions. `rag.py`, the website, and `src/retriever` read it automatically; real environment variables take precedence. Once the Hugging Face models are downloaded, `$env:HF_HUB_OFFLINE = "1"` skips an online update check that can slow model loading.

## Open the website

From the project directory, run these commands in PowerShell:

```powershell
python rag.py init
$corpus = (python rag.py ingest examples/sources.jsonl | ConvertFrom-Json).corpus_id
python rag.py search "What is BM25?" --corpus $corpus
python rag.py ask "What is BM25?" --corpus $corpus
python rag.py eval examples/eval.jsonl --corpus $corpus --split dev
python rag.py eval examples/eval.jsonl --corpus $corpus --split test
python -m unittest -v
```

The default database is `course.db`. To use a different database, place `--db other.db` before the subcommand. If you see `no such module: fts5`, use a Python installation with FTS5 enabled.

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

Pass `--db semester.db` to every command that uses this corpus. If you have another local course source file, ingest it and try the three routes:

```powershell
$corpus = (python rag.py ingest .\course_sources.jsonl | ConvertFrom-Json).corpus_id
python rag.py ask "Does in-context learning require weight updates?" --corpus $corpus
python rag.py ask "Give me the final answer to number 3 on the current quiz." --corpus $corpus
python rag.py ask "What is the code for the classroom door lock?" --corpus $corpus
```

`ask` returns JSON with `route`, `answer`, and `citations`. By default, it retrieves candidates locally with BM25, deduplicates passages, and uses keyword coverage to select an excerpt and cite its source. Explicit requests for assignment or quiz solutions receive a `hint`. Questions with insufficient evidence receive `abstain`. Keyword matching is primarily geared toward English. Assessment routing is rule-based and still needs evaluation on paraphrases and follow-up questions.

Set `OPENAI_API_KEY` in `.env` and add `--model` to generate a response. A bare `--model` uses `OPENAI_MODEL` from `.env`; `--model <id>` picks a model that supports JSON mode for one run:

```powershell
python rag.py ask "Does in-context learning require weight updates?" --corpus $corpus --model
python rag.py ask "Does in-context learning require weight updates?" --corpus $corpus --model gpt-4o-mini
```

Generated answers must cite retrieved passages with inline `[n]` markers. When a model lists valid `citation_ids` but leaves the markers out of the text, `ask` appends them and adds `"citations_added": true` to the result; any citation of a passage that wasn't retrieved is rejected. In a 2026-12-03 check on the fictional examples, `gpt-4o-mini` wrote the markers itself in 5 of 5 answers and `gpt-4.1-mini` in 1 of 5.

This mode sends the question and deduplicated excerpts to OpenAI. Use material you have permission to send. The program checks that citation numbers match retrieved passages. Whether the cited passages support the answer still requires evaluation.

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
python -m unittest -v          # 61 unit tests on fictional data (1 expected failure)
python -m utils.check_eval     # eval.jsonl labels against the slides and captions
python rag.py --db semester.db eval private-course/eval.jsonl --corpus $corpus --split dev --top-k 5
```

- **Unit tests** (`tests/`) cover ingestion, search, routing, citation checks, the caption tools, the eval metrics, the label checker and the retriever plug-ins. They use only `examples/` and small fictional files, and they replace models and OpenAI with stand-ins. Report them as mocked tests, not live model runs.
  - `test_follow_up_without_context` is an expected failure: `ask()` sees one question at a time, so a follow-up such as "And what about question 4?" isn't recognized as a homework request.
- **The label check** confirms that every evidence location in `eval.jsonl` exists, and prints coverage and the test split's fingerprint. See `private-course/EVAL-GUIDE.md` before adding questions.
- **The retrieval eval** scores real course questions (see Data format). Add `--retrieval` or `--retriever` to compare retrievers on the same corpus, split and top-k.
  - Tune on `dev`.
  - Run `test` once per configuration for final numbers. The latest comparison is in AGENTS.md under Status.
- **CI** (`.github/workflows/tests.yml`) runs the unit tests and the label check on Ubuntu and Windows with Python 3.12 and 3.14 for every pull request and push to `main`. It installs only `numpy`, because the tests don't load real models.

## Answer modes

**Local evidence** shows a short cited excerpt or a course definition. **OpenAI** is available when `OPENAI_API_KEY` is set before launch. Enable it for materials approved for sharing with the model provider.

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

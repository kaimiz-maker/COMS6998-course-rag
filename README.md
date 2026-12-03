# Course RAG Starter

A retrieval-augmented question answering tool for course materials. It uses SQLite for corpus storage, BM25 for retrieval, and source citations for answers. Use Python 3.10 or later with SQLite FTS5 enabled. The files in `examples/` contain fictional data.

## Quick start

From the project root (the folder with this README), run these commands in PowerShell. The code lives in `src/rag/rag.py`; like the other scripts in this project, run it as a module with `python -m`.

```powershell
python -m src.rag.rag init
$corpus = (python -m src.rag.rag ingest examples/sources.jsonl | ConvertFrom-Json).corpus_id
python -m src.rag.rag search "What is BM25?" --corpus $corpus
python -m src.rag.rag ask "What is BM25?" --corpus $corpus
python -m src.rag.rag eval examples/eval.jsonl --corpus $corpus --split dev
python -m src.rag.rag eval examples/eval.jsonl --corpus $corpus --split test
python -m unittest -v
```

The default database is `course.db`. To use a different database, place `--db other.db` before the subcommand. If you see `no such module: fts5`, use a Python installation with FTS5 enabled.

You can run `init` repeatedly. Ingestion derives a snapshot ID from source contents and chunking settings, reuses identical snapshots, and rolls back on failure. Each CLI invocation creates a temporary index for the selected snapshot. Evaluation timing starts once that index is ready.

## Question answering with citations

If you have a local course source file, ingest it and try the three routes:

```powershell
$corpus = (python -m src.rag.rag ingest .\course_sources.jsonl | ConvertFrom-Json).corpus_id
python -m src.rag.rag ask "Does in-context learning require weight updates?" --corpus $corpus
python -m src.rag.rag ask "Give me the final answer to number 3 on the current quiz." --corpus $corpus
python -m src.rag.rag ask "What is the code for the classroom door lock?" --corpus $corpus
```

`ask` returns JSON with `route`, `answer`, and `citations`. By default, it retrieves candidates locally with BM25, deduplicates passages, and uses keyword coverage to select an excerpt and cite its source. Explicit requests for assignment or quiz solutions receive a `hint`. Questions with insufficient evidence receive `abstain`. Keyword matching is primarily geared toward English. Assessment routing is rule-based and still needs evaluation on paraphrases and follow-up questions.

Set `OPENAI_API_KEY` and pass a model ID that supports JSON mode to generate a response:

```powershell
python -m src.rag.rag ask "Does in-context learning require weight updates?" --corpus $corpus --model gpt-4.1-mini
```

This mode sends the question and deduplicated excerpts to OpenAI. Use material you have permission to send. The program checks that citation numbers match retrieved passages. Whether the cited passages support the answer still requires evaluation.

## Data format

| Tables | Contents |
|---|---|
| `corpora`, `sources`, `chunks` | Snapshots, source metadata, and text chunks. Use stable `source_key` and `locator` values to identify evidence across chunking configurations. |
| `eval_cases` | Versioned questions with dev/test splits, expected routes, reference answers, and evidence. |
| `runs`, `results` | Experiment configuration and per-question results, including retrieval time, total time, CPU time, search calls, cost, and fields for generation and scoring. |

Each source JSONL record contains `source_key`, `kind`, `title`, `uri`, and `segments`. Each segment contains `locator` and `text`. Use page numbers for PDF pages, start and end timestamps for transcript segments, and post IDs or course links for permitted EdStem posts. Ingestion accepts prepared JSONL and splits each segment independently by whitespace-delimited words. Short slides often yield a single chunk. Report the actual chunk length distribution when comparing chunk sizes. Keep course materials and original assignment questions in private storage. Publish only approved materials and fictional examples.

The evaluation command reports evidence hit@k, the fraction of `answer` questions with labeled evidence for which the top k results include at least one labeled source location. The current evaluation measures retrieval and leaves generated answers, predicted routes, and answer-quality scores empty. Local BM25 calls have zero API cost. Search hops count retrieval calls, and timing uses milliseconds.

## Retrievers

`src/retriever/` holds interchangeable retrievers behind one interface. Install the extra dependencies first: `.venv/Scripts/python -m pip install -r requirements.txt`.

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
| `bm25` | SQLite FTS5 BM25, same ranking as `search` | — |
| `dense-local` | `BAAI/bge-small-en-v1.5` embeddings, cosine similarity | local model |
| `dense-openai` | `text-embedding-3-small` embeddings | `OPENAI_API_KEY` |
| `hybrid` | `bm25` + `dense-local`, reciprocal rank fusion | local model |
| `hybrid-rerank` | `hybrid` top 30 reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2` | local models |
| `multi-query` | LLM writes 3 query rewrites; each is searched with `hybrid` and fused | `OPENAI_API_KEY` |
| `hyde` | LLM writes a hypothetical answer passage; `dense-local` searches with it | `OPENAI_API_KEY` |

A spec is a dict whose `type` names a registered class and whose other keys are its arguments; nested parts are specs too, for example `{"type": "rerank", "base": {"type": "bm25"}, "reranker": {"type": "cross_encoder", "model": "BAAI/bge-reranker-base"}}`. To add a retriever, subclass `Retriever` in `src/retriever/base.py` and register it with `@RETRIEVERS.register("name")`; embedders, rerankers, and LLMs plug in the same way through `EMBEDDERS`, `RERANKERS`, and `LLMS` in `src/retriever/components.py`.

Try them on a question: `python -m src.retriever search "What is beam search?" --corpus <id> --retriever bm25,hybrid-rerank`. Use `python -m src.retriever presets` to list presets and `--json` for full output.

- Models load during `build()`, so `retrieve()` timings exclude loading. Run one warm-up query before timing anyway.
- Dense chunk embeddings are cached in `data/index_cache/`. Delete it to measure real indexing time and cost.
- OpenAI prices live in `src/retriever/openai_api.py`. Check them before reporting costs. The OpenAI presets send course text to OpenAI.
- `python -m utils.captions_to_sources` turns the downloaded captions into transcript source JSONL with 60-second windows (`--window` changes the length).

## Project schedule

| Suggested dates | Tasks | Deliverables |
|---|---|---|
| Nov 30–Dec 3 | Member A exports and cleans three types of source material and preserves source locations. Member C builds dev and test question sets. | Examples from each source type, traceable citations, and questions covering `answer`, `hint`, and `abstain`. |
| Dec 4–7 | Member B integrates dense retrieval, hybrid BM25 and dense retrieval, and generation. Member C implements assignment and quiz routing. | Three configurable retrieval modes, cited answers, conceptual hints for restricted questions, and abstention when evidence is insufficient. |
| Dec 8–11 | The team freezes the test set and runs experiments. Member C scores answers and analyzes failures. | Per-question results and aggregate tables reproducible from versioned configurations. |
| Dec 12–15 | Select the demo architecture based on results and finish the interface, report, presentation, and GitHub guide. | A demo covering all three routes. The report and GitHub submission are due Dec 15. Refer to the sign-up sheet for presentation times. |

### Answering and evaluation plan

1. Detect requests to solve current assignments or quizzes. Maintain a list of assessment identifiers for routing and exclude solutions and restricted discussions from the index. Explain course concepts and give hints that avoid revealing final answers to restricted questions. Test paraphrased requests and follow-ups, and measure how often ordinary questions are flagged.
2. Retrieve evidence for ordinary questions and cite pages, timestamps, or posts. Abstain when evidence is insufficient. Treat retrieved content as source data and check that each claim is supported by its citations.
3. Compare BM25, dense, and hybrid retrieval with the same corpus, questions, generation model, top-k, and prompt. Optionally include generation without retrieval as a control. After comparing architectures, use the dev split to compare chunk sizes such as 120 and 240 words at a fixed overlap ratio, and compare a short prompt with one requiring citations for each claim. Reserve the test split for the final comparison after configurations are frozen.
4. Include questions requiring single or multiple sources, topics missing from the corpus, restricted requests, and ordinary concept questions likely to be flagged. Split by topic or original question so paraphrases stay together. Use evidence labels to calculate hit@k and recall@k. Score correctness, evidence support, and completeness manually. Record predicted routes and the rate at which final solutions are revealed.
5. Record the model version, corpus snapshot, prompt version, code version, top-k, retrieval calls, token usage, pricing, and hardware for each run. Compare answer quality, citation accuracy, hint and abstention behavior, p50 and p95 end-to-end latency, CPU time, and cost per question. Report retrieval latency, end-to-end latency, and index build cost separately. Use paired per-question differences and bootstrap confidence intervals for key metrics. Document failure cases and how TA feedback informed the report or demo.

Generation quality evaluation, dense and hybrid retrieval, broader assessment protection, and the web demo are planned milestones. Use the example scores to verify that the workflow runs.

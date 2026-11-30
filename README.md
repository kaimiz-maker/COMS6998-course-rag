# Course RAG Starter

A retrieval-augmented question answering tool for course materials. It uses SQLite for corpus storage, BM25 for retrieval, and source citations for answers. Use Python 3.10 or later with SQLite FTS5 enabled. The files in `examples/` contain fictional data.

## Quick start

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

## Question answering with citations

If you have a local course source file, ingest it and try the three routes:

```powershell
$corpus = (python rag.py ingest .\course_sources.jsonl | ConvertFrom-Json).corpus_id
python rag.py ask "Does in-context learning require weight updates?" --corpus $corpus
python rag.py ask "Give me the final answer to number 3 on the current quiz." --corpus $corpus
python rag.py ask "What is the code for the classroom door lock?" --corpus $corpus
```

`ask` returns JSON with `route`, `answer`, and `citations`. By default, it retrieves candidates locally with BM25, deduplicates passages, and uses keyword coverage to select an excerpt and cite its source. Explicit requests for assignment or quiz solutions receive a `hint`. Questions with insufficient evidence receive `abstain`. Keyword matching is primarily geared toward English. Assessment routing is rule-based and still needs evaluation on paraphrases and follow-up questions.

Set `OPENAI_API_KEY` and pass a model ID that supports JSON mode to generate a response:

```powershell
python rag.py ask "Does in-context learning require weight updates?" --corpus $corpus --model gpt-4.1-mini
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

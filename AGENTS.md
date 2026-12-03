# Working on Course RAG

Course RAG answers questions about lecture slides and recordings with verifiable citations. See [README.md](README.md) for setup, dataset details, and commands for teammates.

## Where to work

- `app.py` runs the Streamlit chat. It calls the same `ask` function as the CLI.
- `rag.py` handles ingestion, SQLite BM25, evidence selection, answer routing, citation validation, and retrieval evaluation. `schema.sql` defines the database.
- `dense.py` implements local MiniLM vector search and Hybrid rank fusion. `course_chain.py` connects candidate retrieval and deduplication in the chat.
- `extract_course_slides.py` prepares slide JSONL. Keep page and slide numbers and recording time ranges intact through ingestion and retrieval.
- `local_tutor.py` and `train_qlora.py` implement the optional QLoRA generator experiment. Evaluate changes to retrieval and generation separately.

## Run and verify

```powershell
python -m pip install -r requirements-chat.txt
python -m streamlit run app.py --server.address 127.0.0.1
python -m unittest -v
```

Run the server and tests in separate terminals. A clean checkout uses the fictional data in `examples/`. For an end-to-end smoke test, ask **What is BM25?** and expand the citation. When changing routing, also check an explicit quiz-answer request and a question with insufficient evidence.

## Data and evaluation

- Keep real course materials, evaluation files, databases, model artifacts, and credentials in local paths such as `private-course/` or `.rag-cache/`. Use fictional data in committed tests and examples.
- Preserve the CLI and chat answer routes `answer`, `hint`, and `abstain`. Answer citations should point to evidence retrieved from the selected corpus.
- Compare retrievers on the same corpus snapshot, question split, and top-k. Keep the generator fixed when measuring the effect of retrieval on answers. Keep retrieved evidence fixed when comparing the base generator and its adapter.
- Use dev questions for tuning and reserve test questions for final evaluation. Report which checks ran and distinguish live model runs from mocked tests.

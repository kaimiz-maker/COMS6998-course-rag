@AGENTS.md

## Claude Code specifics

- **New teammate setup:** follow AGENTS.md "First run on a fresh clone" step by step and compare against its "Expected results". The real corpus is `semester.db`; `course.db` is an older local database that only some machines have.
- **Python:** the team works on Windows. The venv interpreter is `.venv\Scripts\python.exe`; in Git Bash use `.venv/Scripts/python.exe`. Use it for every `python` command in AGENTS.md.
- **Timeouts:** the first dense or hybrid run downloads models and embeds the whole corpus, which takes 1.5–3 minutes. Later runs take about 15 s each. Give those commands a long timeout instead of assuming they hung.
- **Corpus IDs:** list them with
  `python -c "import sqlite3; db=sqlite3.connect('semester.db'); print(db.execute('select distinct corpus_id from sources').fetchall())"`,
  or rerun the `ingest-captions` command from AGENTS.md, which prints the same ID.
- **OpenAI:** before running anything that sends course text to OpenAI (`ask --model`, the `dense-openai` retriever, the website's OpenAI mode), confirm with the user that the instructor has approved it.
- **Commits:** before committing, make sure `git status --short` shows no `.env`, `*.db`, `.rag-cache/` or `data/index_cache/` files. Course data under `private-course/` may be committed: the repo is private (team decision, 2026-12-03).
- **Status:** keep the "Status" section of AGENTS.md accurate when your work changes it.

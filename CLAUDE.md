@AGENTS.md

## Claude Code specifics

- **New teammate setup:** follow AGENTS.md "First run on a fresh clone" step by step and compare against its "Expected results". The real corpus is `semester.db`; `course.db` is an older local database that only some machines have.
- **Python:** the team works on Windows. The venv interpreter is `.venv\Scripts\python.exe`; in Git Bash use `.venv/Scripts/python.exe`. Use it for every `python` command in AGENTS.md.
- **Timeouts:** the first dense or hybrid run downloads models and embeds the whole corpus, which takes 1.5–3 minutes. Later runs take about 15 s each. Give those commands a long timeout instead of assuming they hung.
  - The first Qwen answer downloads the model to `.rag-cache/models/`: about 1 GB for Qwen2.5-0.5B, 4.3 GB for Qwen3.5-2B.
  - `experiments.py` runs longer than any tool timeout: about 4 hours for the full grid with Qwen3.5-2B. Run it in the background with `--out .rag-cache/experiments/<name>`, and follow its progress lines and `summary.csv`. Smoke-test with `--limit 8` first.
  - The "falling back to its reference PyTorch implementation" warnings from Qwen3.5 are expected on Windows; they aren't errors.
- **Corpus IDs:** list them with
  `python -c "import sqlite3; db=sqlite3.connect('semester.db'); print(db.execute('select distinct corpus_id from sources').fetchall())"`,
  or rerun the `ingest-captions` command from AGENTS.md, which prints the same ID.
- **OpenAI:** before running anything that sends course text to OpenAI, confirm with the user that the instructor has approved it. That covers:
  - `ask --model` with `openai`, `openai:<id>` or a bare OpenAI model ID;
  - `experiments.py --allow-openai` with an `openai:` model or the `dense-openai` retriever;
  - the website's OpenAI mode;
  - `[answer] model = "openai…"` in `config.toml`, which makes every `ask` use OpenAI.
  - Approval for `gpt-5.4-mini-2026-03-17` covered the 2026-12-06 dev-split grid only. Ask again for the test split, other models or other uses.
  - Never add `--allow-openai` on the user's behalf without that confirmation; the settings file can't grant it.
- **GPU:** this machine has a GTX 1660 Ti (6 GB) with CUDA PyTorch from `requirements-gpu.txt`, and `config.toml` sets `device = "auto"` (the GPU here), `dtype = "float16"`. Pass `--device cuda` to `experiments.py` for GPU timings, so a missing CUDA build is an error instead of a silent CPU run.
  - Run `nvidia-smi` before a GPU job. If other processes (e.g. Jupyter kernels) hold memory, tell the user and ask before stopping them.
  - A model bigger than about 2B parameters in float16 doesn't fit; say so instead of trying.
  - For a CPU-only check, set `COURSE_RAG_DEVICE=cpu` and `COURSE_RAG_DTYPE=auto` for that command instead of editing `config.toml`, which is shared.
- **Settings:** read defaults from `config.toml` through `rag.load_settings()`, never hard-code model IDs, devices or chunk sizes. Unit tests set `COURSE_RAG_CONFIG=none`, so their results don't depend on the file; expect 100 tests (93 unit, 7 integration) with 1 expected failure.
- **Commits:** before committing, make sure `git status --short` shows no `.env`, `*.db`, `.rag-cache/` or `data/index_cache/` files. Course data under `private-course/` may be committed: the repo is private (team decision, 2026-12-03).
- **Status:** keep the "Status" section of AGENTS.md accurate when your work changes it.

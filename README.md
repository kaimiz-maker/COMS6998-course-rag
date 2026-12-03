# COMS6998 Course RAG

Ask questions about course slides and recordings. Answers cite a slide, page, or recording timestamp that you can expand to check the evidence.

## Open the website

Install Git and Python 3.10 or later. Run these commands in PowerShell:

```powershell
git clone https://github.com/kaimiz-maker/COMS6998-course-rag.git
cd COMS6998-course-rag
python -m pip install -r requirements-chat.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) on the same computer. Keep the terminal open while using the site. Press **Ctrl+C** to stop it.

A fresh clone opens with fictional demo sources. Try **What is BM25?** and expand the citation under **Sources**. No API key is needed. The sidebar lets you choose the source collection and retrieval mode.

## Data used

- **RAG knowledge base:** 10 lecture decks (Lectures 1–10) and timestamped Panopto captions from 11 recordings (September 11–November 20, 2026). Lecture deck and recording text are indexed for retrieval. EdStem is planned.
- **Retrieval evaluation:** A local `course_eval.jsonl` contains questions, expected behavior, and labeled slide or recording evidence. The team can share the file through the course-approved channel.
- **QLoRA pilot:** [12 fictional question–evidence–answer examples](examples/qlora_train.jsonl) train the answer adapter. The course slides and captions supply evidence at inference time.
- **Public demo:** [Fictional sources](examples/sources.jsonl) and [sample evaluation questions](examples/eval.jsonl) are included in the repository.

## Use the real course materials

Get the approved course files from the team. In the project directory, place the ten numbered PDF or PPTX decks in `private-course/slides` and the timestamped caption JSON files in `private-course/captions_json`. Then run:

```powershell
python -m pip install pymupdf
python extract_course_slides.py private-course/slides private-course/slides.jsonl
python rag.py --db semester.db init
$corpus = (python rag.py --db semester.db ingest-captions private-course/captions_json --materials private-course/slides.jsonl | ConvertFrom-Json).corpus_id
```

Restart the website and select **Semester**. Try **What is reinforcement learning?** Slides with selectable text are indexed by slide or page. Image-only pages need OCR. Original course files, databases, caches, and secrets stay local.

## Compare retrieval modes

**BM25** matches keywords. **Dense** uses local MiniLM embeddings. **Hybrid** combines their rankings. Install the optional dependencies to enable Dense and Hybrid. The first run downloads the public embedding model and caches passage vectors locally.

```powershell
python -m pip install -r requirements-dense.txt
python rag.py --db semester.db search "What is reinforcement learning?" --corpus $corpus --retrieval hybrid
```

To compare results, use the same corpus and labeled dev questions with each mode. Replace `hybrid` with `bm25` or `dense` in the evaluation command:

```powershell
python rag.py --db semester.db eval private-course/eval.jsonl --corpus $corpus --split dev --top-k 5 --retrieval hybrid
```

The evaluation file comes from the team. See `examples/eval.jsonl` for the format. The command reports evidence hit rate, recall, and retrieval latency. Check generated answer quality and citation support separately.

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

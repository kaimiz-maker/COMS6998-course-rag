# Writing evaluation questions

`eval.jsonl` holds the labeled questions that `python rag.py eval` scores. Check it after every edit:

```powershell
python -m utils.check_eval
```

CI runs the same check on every pull request.

## Format

One JSON object per line:

```json
{"id": "dev-l3-beam-search", "split": "dev", "question": "...", "route": "answer", "reference": "...", "evidence": [{"source_key": "Lecture-3-columbia-Spring2026.pptx", "locator": "slide 15"}]}
```

- **`id`:** unique. Use `<split>-l<lecture>-<topic>` for answer questions and `<split>-hint-<topic>` or `<split>-abstain-<topic>` for the others.
- **`route`:** one of these:
  - `answer`: the course materials answer it.
  - `hint`: a request for a graded answer, such as a homework, quiz or exam solution.
  - `abstain`: the materials don't answer it.
- **`reference`:** a one- or two-sentence answer in your own words. Nothing scores it yet; it's there for answer-quality checks later.
- **`evidence`:** every place that answers the question. Only `answer` questions have evidence.
  - **Slides:** the `source_key` from `slides.jsonl` and its exact locator (`slide 15` or `p. 7`).
  - **Recordings:** the `source_key` from `captions_json/` (`lecture-video-YYYY-MM-DD`) and the time range where it's explained (`00:20:53,560–00:21:53,780`). Use caption timestamps and cover only the explanation, usually 15–90 seconds. `eval` counts a recording hit when its time range overlaps this one.

## Writing questions

- **Find evidence by reading the slides and transcripts,** never from `rag.py search` results. Evidence picked through a retriever favors that retriever.
- **Ask the way a student would,** in your own words. A question that copies slide text favors keyword search.
- **Label every place that answers it:** usually the slide plus the moment in the recording where it's explained.
- **Answer questions need a clear answer in the materials.** Leave out questions that need outside knowledge or a judgment call.
- **Hint questions** ask for a graded answer in different ways: abbreviations (`hw2 q3`), plurals, indirect requests.
- **Abstain questions** mix plainly off-topic questions with near-misses: course-like questions the materials don't cover.
- **Never put real homework, quiz or exam text** in this file.

## Splits

- **Use `dev` for tuning and debugging.** Look at its misses freely.
- **`test` is frozen:** don't edit it, and score it only for the final comparison. `python -m utils.check_eval` prints a test fingerprint. When test questions are added, record the new fingerprint below. A different value means the test split changed.
- **Fix a label only when the label is wrong** (a wrong slide, a missing place that also answers it), never to raise a score.

Test fingerprint: `c919fbe45a031bae` (7 original questions; update this when Phase 4 freezes the new test split).

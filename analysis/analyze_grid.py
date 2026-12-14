"""Summarize an experiments.py run: the tables in README "Results", plus charts.

    python analysis/analyze_grid.py                                  # the committed full grid
    python analysis/analyze_grid.py .rag-cache/experiments/<time>    # any other run
    python analysis/analyze_grid.py results/full-dev-gpu --no-charts

Reads summary.csv from the run folder (and results.jsonl when it is there) and writes
report.md next to it: answer models and prompts, chunk size and retriever, the best
configurations and, with results.jsonl, routing errors and the most-missed questions.
The tables need only the standard library; the charts need requirements-analysis.txt.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUN = ROOT / "results" / "full-dev-gpu"
NUMBER_FIELDS = {
    "context_hit_at_k",
    "context_recall_at_k",
    "route_accuracy",
    "citation_precision",
    "reference_f1",
    "retrieval_ms_p50",
    "e2e_ms_p50",
    "cost_usd_total",
    "cases",
    "evidence_cases",
}
# Categorical slots 1-3 of the dataviz reference palette, validated as a set (CVD-safe).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"


def read_summary(run):
    """The rows of summary.csv, with the metrics used here as floats (None when empty)."""
    with open(run / "summary.csv", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{run / 'summary.csv'} has no configurations")
    for row in rows:
        for field in NUMBER_FIELDS & set(row):
            row[field] = float(row[field]) if row[field] not in ("", "None") else None
    return rows


def short_model(model):
    """'openai:gpt-5.4-mini-2026-03-17' -> 'gpt-5.4-mini'; 'qwen:Qwen/Qwen3.5-2B' -> 'Qwen3.5-2B'."""
    name = model.split(":", 1)[-1].split("/")[-1]
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", name)


def ordered(rows, key):
    """The distinct values of a column in the order the grid ran them."""
    return list(dict.fromkeys(row[key] for row in rows))


def chunk_order(sizes):
    """'default' first, then word counts in increasing order."""
    return sorted(sizes, key=lambda size: (size != "default", int(size) if size.isdigit() else 0))


def average(rows, field):
    """Mean of a field over rows, skipping configurations where it is empty."""
    values = [row[field] for row in rows if row[field] is not None]
    return mean(values) if values else None


def percent(value):
    return "-" if value is None else f"{value:.0%}"


def model_prompt_table(rows):
    """One line per model and prompt, averaged over every chunk size and retriever."""
    table = []
    for model in ordered(rows, "model"):
        for prompt in ordered(rows, "prompt"):
            group = [row for row in rows if row["model"] == model and row["prompt"] == prompt]
            if group:
                table.append(
                    {
                        "model": short_model(model),
                        "prompt": prompt,
                        "configurations": len(group),
                        "route_accuracy": average(group, "route_accuracy"),
                        "citation_precision": average(group, "citation_precision"),
                        "reference_f1": average(group, "reference_f1"),
                        # Each configuration's median end-to-end time, averaged.
                        "answer_s": average(group, "e2e_ms_p50") / 1000,
                        "cost_usd": average(group, "cost_usd_total"),
                    }
                )
    return table


def retrieval_table(rows):
    """Context hit@k and median retrieval time per chunk size and retriever."""
    table = {}
    for chunk in chunk_order(ordered(rows, "chunk_size")):
        for retriever in ordered(rows, "retriever"):
            group = [
                row for row in rows if row["chunk_size"] == chunk and row["retriever"] == retriever
            ]
            if group:
                table[chunk, retriever] = (
                    average(group, "context_hit_at_k"),
                    average(group, "retrieval_ms_p50"),
                )
    return table


def best_configurations(rows, count=5):
    """The configurations with the highest context hit, then route accuracy, then citations."""
    return sorted(
        rows,
        key=lambda row: (
            -(row["context_hit_at_k"] or 0),
            -(row["route_accuracy"] or 0),
            -(row["citation_precision"] or 0),
        ),
    )[:count]


def read_results(run):
    """The per-question records of results.jsonl, or None when the run folder has none."""
    path = run / "results.jsonl"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def routing_errors(records):
    """Counter of (model, expected route, chosen route) for wrongly routed questions."""
    errors = Counter()
    for record in records:
        if record["route"] != record["expected_route"]:
            model = short_model(record["config"].split("|")[2])
            errors[model, record["expected_route"], record["route"]] += 1
    return errors


def missed_questions(records, count=10):
    """The answer questions whose labeled evidence most configurations failed to retrieve."""
    missed, total = Counter(), Counter()
    for record in records:
        if "context_hit" in record:
            total[record["case_id"]] += 1
            missed[record["case_id"]] += not record["context_hit"]
    return [
        (case, missed[case], total[case]) for case, _ in missed.most_common(count) if missed[case]
    ]


def report(rows, records, run):
    """The whole analysis as Markdown."""
    lines = [
        f"# Experiment grid: {run.name}",
        "",
        f"{len(rows)} configurations, {int(rows[0]['cases'])} questions each, "
        f"{int(rows[0]['evidence_cases'])} of them with labeled evidence. "
        "Generated by `analysis/analyze_grid.py` from `summary.csv`.",
        "",
        "## Answer models and prompts",
        "",
        "Each row averages the model and prompt over every chunk size and retriever. "
        "Answer time is the mean of each configuration's median end-to-end time.",
        "",
        "| Model | Prompt | Route accuracy | Citation precision | Reference F1 "
        "| Answer time (median) | Cost per run |",
        "|---|---|---|---|---|---|---|",
    ]
    for line in model_prompt_table(rows):
        f1 = "-" if line["reference_f1"] is None else f"{line['reference_f1']:.2f}"
        lines.append(
            f"| {line['model']} | `{line['prompt']}` | {percent(line['route_accuracy'])} "
            f"| {percent(line['citation_precision'])} | {f1} | {line['answer_s']:.1f} s "
            f"| ${line['cost_usd']:.3f} |"
        )
    retrievers = ordered(rows, "retriever")
    table = retrieval_table(rows)
    lines += [
        "",
        "## Retrieval",
        "",
        "Context hit@k: the share of questions with labeled evidence whose evidence is among "
        "the passages given to the model. Median retrieval time in brackets.",
        "",
        "| Chunk size | " + " | ".join(f"`{name}`" for name in retrievers) + " |",
        "|---|" + "---|" * len(retrievers),
    ]
    for chunk in chunk_order(ordered(rows, "chunk_size")):
        cells = []
        for retriever in retrievers:
            hit, ms = table.get((chunk, retriever), (None, None))
            cells.append("-" if hit is None else f"{percent(hit)} ({ms:.0f} ms)")
        lines.append(f"| {chunk} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Best configurations",
        "",
        "Ranked by context hit@k, then route accuracy, then citation precision.",
        "",
        "| Chunk size | Retriever | Model | Prompt | Hit@k | Route accuracy "
        "| Citation precision | Answer time (median) | Cost per run |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in best_configurations(rows):
        lines.append(
            f"| {row['chunk_size']} | `{row['retriever']}` | {short_model(row['model'])} "
            f"| `{row['prompt']}` | {percent(row['context_hit_at_k'])} "
            f"| {percent(row['route_accuracy'])} | {percent(row['citation_precision'])} "
            f"| {row['e2e_ms_p50'] / 1000:.1f} s | ${row['cost_usd_total']:.3f} |"
        )
    if records is not None:
        lines += ["", "## Routing errors", "", "Summed over every configuration of the model.", ""]
        lines += ["| Model | Expected | Chosen | Questions |", "|---|---|---|---|"]
        for (model, expected, got), count in sorted(routing_errors(records).items()):
            lines.append(f"| {model} | {expected} | {got} | {count} |")
        lines += ["", "## Most-missed evidence", "", "| Question | Configurations missing it |"]
        lines.append("|---|---|")
        for case, missed, total in missed_questions(records):
            lines.append(f"| `{case}` | {missed} of {total} |")
    return "\n".join(lines) + "\n"


def style_axes(axes, ylabel):
    """Recessive grid and axes, so the bars carry the reading."""
    axes.set_ylabel(ylabel, color=TEXT_SECONDARY)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(TEXT_SECONDARY)
    axes.tick_params(colors=TEXT_SECONDARY, length=0)


def grouped_bars(axes, groups, series, values, label):
    """Bars for each series within each group, a 2px gap between neighbors, values on top."""
    width = 0.8 / len(series)
    for index, name in enumerate(series):
        positions = [
            group + (index - (len(series) - 1) / 2) * width for group in range(len(groups))
        ]
        heights = [values.get((group, name)) for group in range(len(groups))]
        bars = axes.bar(
            positions,
            [height or 0 for height in heights],
            width,
            label=name,
            color=SERIES_COLORS[index],
            edgecolor="white",
            linewidth=2,
        )
        for bar, height in zip(bars, heights):
            if height is not None:
                axes.annotate(
                    label(height),
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=TEXT_PRIMARY,
                )
    axes.set_xticks(range(len(groups)), groups, color=TEXT_PRIMARY)


def charts(rows, out):
    """retrieval.png (hit@k by chunk size and retriever) and models.png (route accuracy and
    answer time by model and prompt). Returns the files written."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Charts skipped: pip install -r requirements-analysis.txt", file=sys.stderr)
        return []
    retrievers = ordered(rows, "retriever")
    chunks = chunk_order(ordered(rows, "chunk_size"))
    if len(retrievers) > len(SERIES_COLORS) or len(ordered(rows, "prompt")) > len(SERIES_COLORS):
        print("Charts skipped: more than 3 retrievers or prompts", file=sys.stderr)
        return []
    written = []

    hits = {chunk: {} for chunk in chunks}
    for (chunk, retriever), (hit, _) in retrieval_table(rows).items():
        hits[chunk][retriever] = hit
    figure, axes = plt.subplots(figsize=(8, 3.8), dpi=150)
    grouped_bars(
        axes,
        chunks,
        retrievers,
        {
            (index, name): hits[chunk].get(name)
            for index, chunk in enumerate(chunks)
            for name in retrievers
        },
        lambda value: f"{value:.0%}",
    )
    axes.set_ylim(0, 1.08)
    axes.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style_axes(axes, "Context hit@k")
    axes.set_xlabel("Chunk size (words)", color=TEXT_SECONDARY)
    axes.set_title(
        "Evidence retrieved, by chunk size and retriever", color=TEXT_PRIMARY, loc="left"
    )
    # Below the axis label, so it never covers a bar or the title.
    axes.legend(
        frameon=False,
        ncols=len(retrievers),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        labelcolor=TEXT_PRIMARY,
    )
    figure.tight_layout()
    written.append(out / "retrieval.png")
    figure.savefig(written[-1])
    plt.close(figure)

    table = model_prompt_table(rows)
    models = list(dict.fromkeys(line["model"] for line in table))
    prompts = list(dict.fromkeys(line["prompt"] for line in table))
    # Two measures on different scales: two panels, never two y-axes on one plot.
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)
    for axes, field, ylabel, label in (
        (left, "route_accuracy", "Route accuracy", lambda value: f"{value:.0%}"),
        (right, "answer_s", "Answer time, median (s)", lambda value: f"{value:.1f}"),
    ):
        values = {(models.index(line["model"]), line["prompt"]): line[field] for line in table}
        grouped_bars(axes, models, prompts, values, label)
        style_axes(axes, ylabel)
    left.set_ylim(0, 1.08)
    left.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    right.set_ylim(0, max(line["answer_s"] for line in table) * 1.15)
    left.set_title("Routing", color=TEXT_PRIMARY, loc="left")
    right.set_title("Speed", color=TEXT_PRIMARY, loc="left")
    right.legend(frameon=False, title="Prompt", loc="upper left", labelcolor=TEXT_PRIMARY)
    figure.tight_layout()
    written.append(out / "models.png")
    figure.savefig(written[-1])
    plt.close(figure)
    return written


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path, nargs="?", default=DEFAULT_RUN, help="run folder")
    parser.add_argument("--out", type=Path, help="output folder (default: the run folder)")
    parser.add_argument("--no-charts", action="store_true", help="write report.md only")
    args = parser.parse_args()
    out = args.out or args.run
    try:
        rows = read_summary(args.run)
        records = read_results(args.run)
        out.mkdir(parents=True, exist_ok=True)
        text = report(rows, records, args.run)
        (out / "report.md").write_text(text, encoding="utf-8", newline="\n")
        written = [] if args.no_charts else charts(rows, out)
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Error: {exc}")
    print(text)
    for path in [out / "report.md", *written]:
        print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()

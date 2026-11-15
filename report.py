"""Build P4 report tables from run_pipeline.py output."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from src.cost.p4_metrics import cost_usd


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value).replace("|", r"\|") for value in values) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def latency(row):
    return float(row["comp_time_s"]) + float(row["llm_time_s"])


def reuse_threshold(overhead, savings):
    return str(max(1, math.ceil(overhead / savings))) if savings > 0 else "None"


def report(source, failure_path, rates=None):
    with source.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"task", "ratio_target", "sample_id", "comp_time_s", "llm_time_s",
                    "in_tokens", "out_tokens", "cost_usd"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Input must be a raw pipeline results CSV")
        if "input_usage_source" not in reader.fieldnames and rates is None:
            raise ValueError("Legacy cost values are placeholders. Pass both token rates to reprice.")
        groups = defaultdict(dict)
        for row in reader:
            key = (row["task"], float(row["ratio_target"]))
            if row["sample_id"] in groups[key]:
                raise ValueError(f"Duplicate sample in {key}: {row['sample_id']}")
            row["price"] = (cost_usd(int(row["in_tokens"]), int(row["out_tokens"]), *rates)
                            if rates is not None else float(row["cost_usd"]))
            groups[key][row["sample_id"]] = row

    latencies, costs, comparisons = [], [], []
    for (task, ratio), samples in sorted(groups.items()):
        rows = list(samples.values())
        end_to_end = sorted(map(latency, rows))
        p95 = end_to_end[math.ceil(0.95 * len(rows)) - 1]
        wall = [float(r["request_wall_s"]) for r in rows if r.get("request_wall_s")]
        latencies.append((task, f"{ratio:g}x", len(rows),
                          f'{median(float(r["comp_time_s"]) for r in rows):.4f}',
                          f'{median(float(r["llm_time_s"]) for r in rows):.4f}',
                          f"{median(end_to_end):.4f}", f"{p95:.4f}",
                          f"{median(wall):.4f}" if wall else "Unavailable"))
        estimated = sum("estimated" in (r.get("input_usage_source"), r.get("output_usage_source"))
                        for r in rows)
        costs.append((task, f"{ratio:g}x", len(rows),
                      f'{mean(int(r["in_tokens"]) for r in rows):.1f}',
                      f'{mean(int(r["out_tokens"]) for r in rows):.1f}',
                      f'{mean(r["price"] for r in rows):.9f}', f'{sum(r["price"] for r in rows):.9f}',
                      estimated if rows[0].get("input_usage_source") else "Unknown"))
        if ratio == 1:
            continue
        baseline = groups.get((task, 1.0), {})
        paired = [(baseline[key], row) for key, row in samples.items() if key in baseline]
        if not paired:
            comparisons.append((task, f"{ratio:g}x", 0, "Unavailable", "Unavailable",
                                "Unavailable", "Unavailable", "Unavailable"))
            continue
        generation_savings = mean(float(a["llm_time_s"]) - float(b["llm_time_s"])
                                  for a, b in paired)
        overhead = mean(float(b["comp_time_s"]) for _, b in paired)
        metric = "f1" if task == "qa" else "rouge_l"
        quality = [(float(a[metric]), float(b[metric])) for a, b in paired
                   if a.get(metric) and b.get(metric)]
        comparisons.append((task, f"{ratio:g}x", len(paired),
                            f"{generation_savings - overhead:+.4f}",
                            f'{mean(a["price"] - b["price"] for a, b in paired):+.9f}',
                            reuse_threshold(overhead, generation_savings),
                            f"{sum(b < a for a, b in quality)}/{len(quality)}",
                            f"{mean(b - a for a, b in quality):+.4f}" if quality else "Unavailable"))

    failures = Counter()
    if failure_path.exists():
        with failure_path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    item = json.loads(line)
                    failures[item["task"], str(item["ratio_target"]), item["stage"],
                             item["error_type"], str(item.get("status_code") or "")] += 1

    price_note = (f"Repriced at USD {rates[0]} input and USD {rates[1]} output per million tokens."
                  if rates is not None else "Costs use the rates recorded by the runner in each row's cost.")
    return "\n\n".join([
        "# P4 benchmark results",
        f"Source file **{source.name}**. {price_note}",
        "## Latency\n\n" + table(
            ["Task", "Ratio", "N", "Compression p50 (s)", "Generation p50 (s)",
             "Combined p50 (s)", "Combined p95 (s)", "Request wall p50 (s)"], latencies),
        "Combined latency adds cached compression duration and successful request duration per sample. "
        "Request wall time includes throttling and retries. Model warm-up and scoring are excluded.",
        "## Inference cost\n\n" + table(
            ["Task", "Ratio", "N", "Mean input tokens", "Mean output tokens",
             "USD / request", "Total USD", "Estimated usage rows"], costs),
        "## Paired break-even and quality\n\n" + table(
            ["Task", "Ratio", "Pairs", "Mean seconds saved", "Mean USD saved",
             "Latency break-even requests", "Quality regressions", "Mean quality change"],
            comparisons),
        "Positive savings favor compression. Latency break-even assumes the same compressed context "
        "can be reused and equals the ceiling of mean compression time divided by mean generation "
        "time saved, with a minimum of one request. Positive inference savings give immediate "
        "API-cost break-even when compression has zero incremental monetary cost. For a paid "
        "compressor, divide its one-time cost by the per-request savings and round up. "
        "Quality change is compressed minus baseline for QA F1 or summarization ROUGE-L.",
        "## Execution failures\n\n" + (table(
            ["Task", "Ratio", "Stage", "Error type", "HTTP status", "Attempts"],
            [(*key, count) for key, count in sorted(failures.items())])
            if failures else ("No failures recorded." if failure_path.exists()
                              else "No failure log supplied or produced for this run.")),
        "Failure counts include repeated attempts across resumed runs. Successful calls are the "
        "denominator for timing and cost tables. Use the quality regressions column to select "
        "paired cases for manual review.",
    ]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/results.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/analysis/p4_report.md"))
    parser.add_argument("--failures", type=Path)
    parser.add_argument("--input-rate", help="USD per million input tokens")
    parser.add_argument("--output-rate", help="USD per million output tokens")
    args = parser.parse_args()
    rates = (args.input_rate, args.output_rate)
    if rates.count(None) == 1:
        parser.error("Supply both token rates when repricing")
    if args.output.resolve() in {args.input.resolve(),
                                (args.failures or args.input.with_suffix(".failures.jsonl")).resolve()}:
        parser.error("Report path must differ from both inputs")
    try:
        if None not in rates:
            cost_usd(0, 0, *rates)
        content = report(args.input, args.failures or args.input.with_suffix(".failures.jsonl"),
                         None if None in rates else rates)
    except (OSError, ArithmeticError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()

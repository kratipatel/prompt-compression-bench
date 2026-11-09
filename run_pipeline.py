import argparse
import csv
import json
import os

import yaml

from src.compress.compressor import compress
from src.llm.client import call_llm
from src.eval.metrics import score_qa, score_sum
from src.cost.cost import count_tokens, cost_usd

COLUMNS = ["sample_id", "task", "ratio_target", "ratio_achieved",
           "orig_tokens", "comp_tokens", "comp_time_s", "llm_time_s",
           "in_tokens", "out_tokens", "answer", "em", "f1",
           "rouge_l", "bertscore", "cost_usd"]


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["sample_id"], r["task"], r["ratio_target"])
                for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--task", default=None, help="qa or summarization")
    args = ap.parse_args()

    with open("configs/experiment.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_path = cfg["results_path"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = done_keys(out_path)
    new_file = not os.path.exists(out_path)

    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()

        for task in cfg["tasks"]:
            if args.task and task != args.task:
                continue
            records = load_jsonl(f"data/processed/{task}.jsonl")
            records = records[: args.limit or cfg["max_samples"]]
            prompt_file = "prompts/qa.txt" if task == "qa" else "prompts/summarize.txt"
            with open(prompt_file, encoding="utf-8") as pf:
                template = pf.read()

            for ratio in cfg["ratios"]:
                cache = {r["id"]: r for r in load_jsonl(
                    f"data/compressed/{task}_{ratio}.jsonl")}
                for rec in records:
                    if (rec["id"], task, str(ratio)) in done:
                        continue
                    try:
                        # Always prefer the pre-computed cache (Person 2), including 1x,
                        # so token counts use the same tokenizer at every ratio.
                        info = cache.get(rec["id"])
                        if info is None:
                            if ratio != 1:
                                # Never compress live here: it would silently use a
                                # different compressor and corrupt the comparison.
                                raise RuntimeError(
                                    f"no cached compression for {rec['id']} at {ratio}x "
                                    f"(expected data/compressed/{task}_{ratio}.jsonl)")
                            n = count_tokens(rec["context"])
                            info = {"text": rec["context"], "orig_tokens": n,
                                    "comp_tokens": n, "time_s": 0.0}
                        prompt = template.format(
                            context=info["text"],
                            question=rec.get("question", ""))
                        out = call_llm(prompt)
                        if task == "qa":
                            s = score_qa(out["answer"], rec["reference"])
                        else:
                            s = score_sum(out["answer"], rec["reference"])
                        writer.writerow({
                            "sample_id": rec["id"], "task": task,
                            "ratio_target": ratio,
                            "ratio_achieved": round(
                                info["orig_tokens"] / max(1, info["comp_tokens"]), 2),
                            "orig_tokens": info["orig_tokens"],
                            "comp_tokens": info["comp_tokens"],
                            "comp_time_s": info["time_s"],
                            "llm_time_s": out["time_s"],
                            "in_tokens": out["in_tokens"],
                            "out_tokens": out["out_tokens"],
                            "answer": out["answer"].replace("\n", " "),
                            "em": s.get("em", ""), "f1": s.get("f1", ""),
                            "rouge_l": s.get("rouge_l", ""),
                            "bertscore": s.get("bertscore", ""),
                            "cost_usd": cost_usd(out["in_tokens"], out["out_tokens"]),
                        })
                        f.flush()
                    except Exception as e:
                        print(f"ERROR {rec['id']} ratio {ratio}: {e}")


if __name__ == "__main__":
    main()
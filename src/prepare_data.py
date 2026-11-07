import json, os, random, sys
from src.compress.compressor import count_tokens, _enc

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30   # samples per task
MAX_TOK, MIN_TOK = 3000, 1000
random.seed(42)

def load(name):
    try:
        from datasets import load_dataset
        return list(load_dataset("THUDM/LongBench", name, split="test"))
    except Exception as e:
        print("load_dataset failed, trying data.zip:", str(e)[:100])
        import zipfile
        from huggingface_hub import hf_hub_download
        z = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
        with zipfile.ZipFile(z) as zf:
            with zf.open(f"data/{name}.jsonl") as f:
                return [json.loads(l) for l in f]

os.makedirs("data/processed", exist_ok=True)
for task, name in [("qa", "qasper"), ("summarization", "gov_report")]:
    rows = []
    for i, ex in enumerate(load(name)):
        ctx = ex["context"]
        toks = _enc.encode(ctx)
        if len(toks) < MIN_TOK:
            continue
        ctx = _enc.decode(toks[:MAX_TOK])
        rows.append({"id": f"{task}_{i}", "task": task, "context": ctx,
                     "question": ex.get("input", ""), "reference": ex["answers"][0]})
    random.shuffle(rows)
    with open(f"data/processed/{task}.jsonl", "w", encoding="utf-8") as f:
        for r in rows[:N]:
            f.write(json.dumps(r) + "\n")
    print(task, "saved", min(N, len(rows)), "of", len(rows))
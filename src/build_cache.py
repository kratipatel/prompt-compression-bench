import json, os, sys, time, yaml
from src.compress.compressor import compress, ratio_to_rate

cfg = yaml.safe_load(open("configs/experiment.yaml"))
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
os.makedirs("data/compressed", exist_ok=True)

compress("Warm up the model before timing starts.", 0.5)  # absorbs model load time

for task in cfg["tasks"]:
    samples = [json.loads(l) for l in open(f"data/processed/{task}.jsonl", encoding="utf-8")]
    if LIMIT:
        samples = samples[:LIMIT]
    done = {}
    for r in cfg["ratios"]:
        p = f"data/compressed/{task}_{r}.jsonl"
        done[r] = {json.loads(l)["id"] for l in open(p, encoding="utf-8")} if os.path.exists(p) else set()
    for s in samples:
        t0 = time.time()
        for r in cfg["ratios"]:
            if s["id"] in done[r]:
                continue
            try:
                out = compress(s["context"], ratio_to_rate(r))
                out["id"] = s["id"]
                with open(f"data/compressed/{task}_{r}.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(out) + "\n")
            except Exception as e:
                print("FAIL", s["id"], r, e, flush=True)
        print(task, s["id"], f"{time.time()-t0:.1f}s", flush=True)

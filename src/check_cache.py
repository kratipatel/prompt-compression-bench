import json, glob, random, statistics as st

for p in sorted(glob.glob("data/compressed/*.jsonl")):
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    print(p, len(rows), "rows | mean achieved ratio",
          round(st.mean(r["achieved_ratio"] for r in rows), 2),
          "| mean time", round(st.mean(r["time_s"] for r in rows), 2), "s")

random.seed(1)
rows = [json.loads(l) for l in open("data/compressed/qa_3.jsonl", encoding="utf-8")]
for r in random.sample(rows, min(5, len(rows))):
    print("\n", r["id"], r["orig_tokens"], "->", r["comp_tokens"]); print(r["text"][:400])

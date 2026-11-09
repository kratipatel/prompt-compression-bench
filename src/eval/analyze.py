"""Analysis for Person 3: quality vs compression ratio, compression limit,
noise check, and a hallucination check on summaries.

Usage (from repo root):
    python -m src.eval.analyze
    python -m src.eval.analyze --cutoff 0.05 --rerun results/results_rerun.csv

Outputs go to results/analysis/:
    summary.csv                  mean/sd/95% CI of every metric per task x ratio
    limits.csv                   paired drop vs 1x per ratio + pass/fail vs cutoff
    quality_vs_ratio.png         both tasks side by side (+ one png per task)
    hallucination_auto.csv       automatic proxy flags for every summary
    hallucination_manual.md      sample of summaries (1x vs highest ratio) to check by hand
    analysis_summary.md          numbers and the stated rule, ready to paste into the report

Compression-limit rule (state this in the report):
    Primary metric per task (QA: F1, summarization: ROUGE-L). For ratio r, the
    relative drop is (mean_1x - mean_r) / mean_1x, computed on the samples that
    were scored at BOTH 1x and r (paired). The limit is the highest ratio r
    such that r and every smaller ratio have relative drop <= cutoff
    (default 5%). We also report a paired-bootstrap 95% CI of the drop; a drop
    whose CI excludes 0 is distinguishable from sampling noise.
"""
import argparse
import json
import os
import re
from pathlib import Path

# pyrefly: ignore[missing-import]
import matplotlib
matplotlib.use("Agg")
# pyrefly: ignore[missing-import]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

TASK_METRICS = {"qa": ["em", "f1"], "summarization": ["rouge_l", "bertscore"]}
PRIMARY = {"qa": "f1", "summarization": "rouge_l"}
KEYS = ["sample_id", "task", "ratio_target"]

# validated categorical slots 1-2 (blue, orange) from the dataviz reference palette
COLORS = ["#2a78d6", "#eb6834"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ---------------------------------------------------------------- loading

def load_results(path):
    df = pd.read_csv(path)
    for c in ["ratio_target", "ratio_achieved", "orig_tokens", "comp_tokens",
              "comp_time_s", "llm_time_s", "in_tokens", "out_tokens",
              "em", "f1", "rouge_l", "bertscore", "cost_usd"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ratio_target"] = df["ratio_target"].astype(int)
    # a resumed/crashed run can leave duplicates; keep the latest
    return df.drop_duplicates(KEYS, keep="last").reset_index(drop=True)


def bootstrap_ci(x, n=2000, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.quantile(means, [alpha / 2, 1 - alpha / 2]))


# ---------------------------------------------------------------- tables

def summarize(df):
    rows = []
    for task, metrics in TASK_METRICS.items():
        t = df[df.task == task]
        for ratio, g in t.groupby("ratio_target"):
            for m in metrics:
                if m not in g.columns:
                    continue
                v = g[m].dropna()
                if v.empty:
                    continue
                lo, hi = bootstrap_ci(v)
                rows.append({"task": task, "ratio": ratio, "metric": m, "n": len(v),
                             "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                             "ci_lo": lo, "ci_hi": hi,
                             "mean_ratio_achieved": g["ratio_achieved"].mean()})
    return pd.DataFrame(rows)


def paired_drops(df, cutoff, n_boot=2000, seed=0):
    """Per task/metric/ratio: relative drop vs 1x on the paired samples."""
    rows = []
    rng = np.random.default_rng(seed)
    for task, metrics in TASK_METRICS.items():
        t = df[df.task == task]
        for m in metrics:
            if t.empty or m not in t.columns or t[m].notna().sum() == 0:
                continue
            wide = t.pivot(index="sample_id", columns="ratio_target", values=m)
            if 1 not in wide.columns:
                continue
            for r in sorted(c for c in wide.columns if c != 1):
                pair = wide[[1, r]].dropna()
                if len(pair) < 2:
                    continue
                b, x = pair[1].to_numpy(), pair[r].to_numpy()
                base = b.mean()
                rel = (base - x.mean()) / base if base > 0 else np.nan
                idx = rng.integers(0, len(b), size=(n_boot, len(b)))
                bm, xm = b[idx].mean(1), x[idx].mean(1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    boots = np.where(bm > 0, (bm - xm) / bm, np.nan)
                lo, hi = np.nanquantile(boots, [0.025, 0.975])
                rows.append({"task": task, "metric": m, "ratio": r, "n_paired": len(pair),
                             "mean_1x": base, "mean_r": x.mean(),
                             "rel_drop": rel, "rel_drop_ci_lo": lo, "rel_drop_ci_hi": hi,
                             "within_cutoff": bool(rel <= cutoff),
                             "drop_significant": bool(lo > 0)})
    return pd.DataFrame(rows)


def compression_limit(drops, task, cutoff):
    """Highest ratio r where r and all smaller ratios stay within the cutoff."""
    d = drops[(drops.task == task) & (drops.metric == PRIMARY[task])].sort_values("ratio")
    limit = 1
    for _, row in d.iterrows():
        if row.within_cutoff:
            limit = int(row.ratio)
        else:
            break
    return limit


def noise_floor(df, rerun_df):
    """Run-to-run noise from a second 1x run (same samples, same settings)."""
    out = {}
    for task in TASK_METRICS:
        m = PRIMARY[task]
        a = df[(df.task == task) & (df.ratio_target == 1)].set_index("sample_id")[m]
        b = rerun_df[(rerun_df.task == task) & (rerun_df.ratio_target == 1)].set_index("sample_id")[m]
        j = pd.concat([a, b], axis=1, join="inner").dropna()
        if len(j) < 2:
            continue
        base = j.iloc[:, 0].mean()
        out[task] = {"n": len(j),
                     "mean_abs_diff_per_sample": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().mean()),
                     "rel_diff_of_means": float(abs(j.iloc[:, 0].mean() - j.iloc[:, 1].mean()) / base) if base else None}
    return out


# ---------------------------------------------------------------- plots

def _style(ax):
    ax.set_facecolor("#fcfcfb")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9)


def _draw_task(ax, summ, task, limit=None):
    s = summ[summ.task == task]
    ratios = sorted(s.ratio.unique())
    xpos = {r: i for i, r in enumerate(ratios)}
    last = {m: s[s.metric == m].sort_values("ratio")["mean"].iloc[-1]
            for m in TASK_METRICS[task] if (s.metric == m).any()}
    collide = len(last) == 2 and abs(list(last.values())[0] - list(last.values())[1]) < 0.05
    for color, m in zip(COLORS, TASK_METRICS[task]):
        d = s[s.metric == m].sort_values("ratio")
        x = [xpos[r] for r in d.ratio]
        ax.errorbar(x, d["mean"], yerr=[d["mean"] - d.ci_lo, d.ci_hi - d["mean"]],
                    color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.5,
                    capsize=3, elinewidth=1, label=m)
        if len(d) and not collide:  # direct label at the last point (legend covers collisions)
            ax.annotate(m, (x[-1], d["mean"].iloc[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", color=INK2, fontsize=9)
    if limit is not None and limit in xpos:
        ax.axvline(xpos[limit], color=INK2, linestyle=":", linewidth=1)
        ax.text(xpos[limit], 1.02, f"limit {limit}x", ha="center", va="bottom",
                color=INK2, fontsize=9, transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(ratios)))
    ax.set_xticklabels([f"{r}x" for r in ratios])
    ax.set_xlim(-0.3, len(ratios) - 1 + 0.9)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("target compression ratio", color=INK2)
    ax.set_ylabel("score", color=INK2)
    ax.set_title(f"{task}: quality vs compression", color=INK, fontsize=11, loc="left", pad=18)
    ax.legend(frameon=False, fontsize=9, loc="best")
    _style(ax)


def make_plots(summ, limits, outdir):
    tasks = [t for t in TASK_METRICS if (summ.task == t).any()]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 3.8), squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, t in zip(axes[0], tasks):
        _draw_task(ax, summ, t, limits.get(t))
    fig.text(0.01, 0.01, "mean ± 95% bootstrap CI over samples", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(outdir / "quality_vs_ratio.png", dpi=200)
    plt.close(fig)
    for t in tasks:
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        fig.patch.set_facecolor("#fcfcfb")
        _draw_task(ax, summ, t, limits.get(t))
        fig.tight_layout()
        fig.savefig(outdir / f"quality_vs_ratio_{t}.png", dpi=200)
        plt.close(fig)


# ---------------------------------------------------------------- hallucination check

_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _numbers(text):
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(text)}


def _mid_sentence_caps(text):
    caps = set()
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        words = re.findall(r"[A-Za-z][A-Za-z'\-]*", sent)
        for w in words[1:]:  # skip sentence-initial word
            if w[0].isupper():
                caps.add(w.lower())
    return caps


def hallucination_auto(df, processed_path):
    """Cheap proxy: numbers / capitalised words in the summary that never
    appear in the ORIGINAL source. Not proof of hallucination (paraphrase,
    arithmetic) but a good flag, and it shows the trend across ratios."""
    if not os.path.exists(processed_path):
        return None
    src = {}
    with open(processed_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                src[r["id"]] = r["context"]
    s = df[df.task == "summarization"].copy()
    rows = []
    for _, r in s.iterrows():
        ctx = src.get(r.sample_id)
        if ctx is None:
            continue
        ans = str(r.answer)
        src_nums, src_words = _numbers(ctx), {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'\-]*", ctx)}
        ans_nums = _numbers(ans)
        bad_nums = sorted(ans_nums - src_nums)
        bad_names = sorted(w for w in _mid_sentence_caps(ans) if w not in src_words)
        rows.append({"sample_id": r.sample_id, "ratio": r.ratio_target,
                     "n_numbers": len(ans_nums), "unsupported_numbers": len(bad_nums),
                     "unsupported_names": len(bad_names),
                     "bad_numbers": ";".join(bad_nums), "bad_names": ";".join(bad_names)})
    return pd.DataFrame(rows)


def write_manual_sample(df, processed_path, outpath, n=8, seed=42, max_src_chars=None):
    s = df[df.task == "summarization"]
    if s.empty or not os.path.exists(processed_path):
        return
    ratios = sorted(s.ratio_target.unique())
    hi = ratios[-1]
    src = {}
    with open(processed_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                src[r["id"]] = r["context"]
    ids = sorted(set(s[s.ratio_target == 1].sample_id) & set(s[s.ratio_target == hi].sample_id) & set(src))
    rng = np.random.default_rng(seed)
    pick = list(rng.choice(ids, size=min(n, len(ids)), replace=False)) if ids else []
    lines = [f"# Hallucination spot check ({len(pick)} summaries, 1x vs {hi}x)\n",
             "For each: list claims in the summary not supported by the source. "
             "Mark verdict: faithful / minor / hallucinated.\n"]
    for sid in pick:
        a1 = s[(s.sample_id == sid) & (s.ratio_target == 1)].iloc[0].answer
        ah = s[(s.sample_id == sid) & (s.ratio_target == hi)].iloc[0].answer
        text = src[sid]
        lines += [f"\n## {sid}\n", f"**Source (full text):**\n\n{text[:max_src_chars]}\n",
                  f"\n**Summary @1x:** {a1}\n", f"\n**Summary @{hi}x:** {ah}\n",
                  "\n**Verdict 1x:** ____  **Verdict {}x:** ____  **Notes:** \n".format(hi)]
    Path(outpath).write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- report

_INT_COLS = {"ratio", "n", "n_paired", "summaries", "numbers", "unsupported_numbers"}


def _md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in _INT_COLS and not pd.isna(v):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default="results/analysis")
    ap.add_argument("--cutoff", type=float, default=None, help="max relative drop vs 1x (default 0.05)")
    ap.add_argument("--rerun", default=None, help="second 1x run CSV for the noise floor")
    ap.add_argument("--processed-dir", default="data/processed")
    args = ap.parse_args()

    with open("configs/experiment.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    results = args.results or cfg["results_path"]
    cutoff = args.cutoff if args.cutoff is not None else cfg.get("compression_cutoff", 0.05)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_results(results)
    if df.empty:
        raise SystemExit(f"{results} has no rows")

    summ = summarize(df)
    drops = paired_drops(df, cutoff)
    limits = {t: compression_limit(drops, t, cutoff) for t in TASK_METRICS if (df.task == t).any()}
    summ.to_csv(outdir / "summary.csv", index=False)
    drops.to_csv(outdir / "limits.csv", index=False)
    make_plots(summ, limits, outdir)

    noise = None
    if args.rerun and os.path.exists(args.rerun):
        noise = noise_floor(df, load_results(args.rerun))

    proc = f"{args.processed_dir}/summarization.jsonl"
    hal = hallucination_auto(df, proc)
    if hal is not None and not hal.empty:
        hal.to_csv(outdir / "hallucination_auto.csv", index=False)
        write_manual_sample(df, proc, outdir / "hallucination_manual.md")

    # ---- markdown summary
    L = [f"# Analysis summary\n", f"Rows: {len(df)}. Cutoff: {cutoff:.0%} relative drop vs 1x (paired samples).\n",
         "## Compression limit\n"]
    for t, lim in limits.items():
        L.append(f"- **{t}** (primary metric `{PRIMARY[t]}`): useful limit = **{lim}x**")
    L.append("\nRule: highest ratio whose relative drop vs 1x is <= cutoff, with all smaller ratios also within cutoff.\n")
    L.append("## Paired drop vs 1x\n")
    L.append(_md_table(drops[["task", "metric", "ratio", "n_paired", "mean_1x", "mean_r", "rel_drop",
                              "rel_drop_ci_lo", "rel_drop_ci_hi", "within_cutoff", "drop_significant"]]))
    L.append("\n`drop_significant` = 95% paired-bootstrap CI of the drop excludes 0.\n")
    L.append("## Mean scores\n")
    L.append(_md_table(summ[["task", "ratio", "metric", "n", "mean", "ci_lo", "ci_hi", "mean_ratio_achieved"]]))
    if noise:
        L.append("\n## Run-to-run noise (1x rerun)\n")
        for t, v in noise.items():
            L.append(f"- {t}: n={v['n']}, mean |diff| per sample={v['mean_abs_diff_per_sample']:.4f}, "
                     f"relative diff of means={v['rel_diff_of_means']:.4f}")
    else:
        L.append("\n## Run-to-run noise\n\nNo rerun supplied. Pass `--rerun results/results_rerun.csv` "
                 "(a second 1x run) to quantify it. The bootstrap CIs above cover sampling noise only.")
    if hal is not None and not hal.empty:
        g = hal.groupby("ratio").agg(summaries=("sample_id", "count"),
                                     unsupported_numbers=("unsupported_numbers", "sum"),
                                     numbers=("n_numbers", "sum"),
                                     unsupported_names_per_summary=("unsupported_names", "mean")).reset_index()
        g["unsupported_number_rate"] = g.unsupported_numbers / g.numbers.replace(0, np.nan)
        L.append("\n## Hallucination proxy (summaries)\n")
        L.append(_md_table(g))
        L.append("\nProxy only: numbers / mid-sentence capitalised words in the summary absent from the source. "
                 "Manual sample in `hallucination_manual.md`.")
    (outdir / "analysis_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nWrote outputs to {outdir}/")


if __name__ == "__main__":
    main()
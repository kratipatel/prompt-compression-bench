import numpy as np
import pandas as pd
from src.eval import analyze


def _df(means, n=60, task="qa", metric="f1", seed=0):
    """means: {ratio: mean score}. Scores are per-sample with shared sample ids."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.4, 1.0, n)
    rows = []
    for r, m in means.items():
        scale = m / base.mean()
        for i in range(n):
            v = float(np.clip(base[i] * scale, 0, 1))
            rows.append({"sample_id": f"s{i}", "task": task, "ratio_target": r, "ratio_achieved": r,
                         metric: v, "em": v, "answer": "x"})
    return pd.DataFrame(rows)


def test_limit_is_highest_ratio_within_cutoff():
    df = _df({1: 0.80, 2: 0.79, 3: 0.77, 5: 0.60})
    d = analyze.paired_drops(df, 0.05)
    assert analyze.compression_limit(d, "qa", 0.05) == 3
    r5 = d[(d.metric == "f1") & (d.ratio == 5)].iloc[0]
    assert not r5.within_cutoff and r5.drop_significant


def test_limit_stops_at_first_failure_even_if_higher_ratio_recovers():
    df = _df({1: 0.80, 2: 0.60, 3: 0.80, 5: 0.80})
    d = analyze.paired_drops(df, 0.05)
    assert analyze.compression_limit(d, "qa", 0.05) == 1


def test_no_drop_means_top_ratio():
    df = _df({1: 0.8, 2: 0.8, 3: 0.8, 5: 0.8})
    d = analyze.paired_drops(df, 0.05)
    assert analyze.compression_limit(d, "qa", 0.05) == 5
    assert not d.drop_significant.any()


def test_pairing_uses_only_common_samples():
    df = _df({1: 0.8, 5: 0.8}, n=10)
    df = df[~((df.ratio_target == 5) & (df.sample_id.isin(["s0", "s1"])))]
    d = analyze.paired_drops(df, 0.05)
    assert d[(d.metric == "f1")].iloc[0].n_paired == 8


def test_summarize_and_load_dedup(tmp_path):
    df = _df({1: 0.8, 2: 0.7}, n=20)
    dup = pd.concat([df, df.iloc[:3]])
    p = tmp_path / "r.csv"
    dup.assign(comp_time_s=0.0).to_csv(p, index=False)
    loaded = analyze.load_results(p)
    assert len(loaded) == len(df)
    s = analyze.summarize(loaded)
    assert set(s.ratio) == {1, 2} and (s.n == 20).all()


def test_hallucination_proxy(tmp_path):
    import json
    proc = tmp_path / "summarization.jsonl"
    proc.write_text(json.dumps({"id": "a", "context": "Alice paid 1,200 dollars to Bob in 2019."}) + "\n")
    df = pd.DataFrame([
        {"sample_id": "a", "task": "summarization", "ratio_target": 1,
         "answer": "Alice paid 1200 dollars to Bob in 2019."},
        {"sample_id": "a", "task": "summarization", "ratio_target": 5,
         "answer": "Alice paid 1500 dollars to Carol in 2018."}])
    h = analyze.hallucination_auto(df, str(proc)).set_index("ratio")
    assert h.loc[1, "unsupported_numbers"] == 0 and h.loc[1, "unsupported_names"] == 0
    assert h.loc[5, "unsupported_numbers"] == 2 and h.loc[5, "unsupported_names"] == 1

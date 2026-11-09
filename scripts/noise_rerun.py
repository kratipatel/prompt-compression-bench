"""Second 1x run to measure run-to-run noise (Person 3).

    python scripts\\noise_rerun.py --limit 30

Runs ratio 1 only, for both tasks, and writes results/results_rerun.csv.
Does NOT touch configs/experiment.yaml or results/results.csv.
Then:  python -m src.eval.analyze --rerun results\\results_rerun.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402
import run_pipeline  # noqa: E402

_orig_safe_load = yaml.safe_load


def _patched(*a, **k):
    cfg = _orig_safe_load(*a, **k)
    if isinstance(cfg, dict) and "ratios" in cfg:
        cfg["ratios"] = [1]
        cfg["results_path"] = "results/results_rerun.csv"
    return cfg


def run():
    yaml.safe_load = _patched
    run_pipeline.main()


if __name__ == "__main__":
    run()
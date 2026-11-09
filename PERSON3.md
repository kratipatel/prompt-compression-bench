# Person 3: LLM client, metrics, experiments, analysis

## Setup
    cp .env.example .env        # set LLM_API_KEY (+ LLM_BASE_URL for non-OpenAI providers)
    # set `model:` in configs/experiment.yaml (or LLM_MODEL in .env)
    pip install -r requirements.txt

## Files
- `src/llm/client.py`    `call_llm(prompt)`: temp 0, timeout, retry+backoff, API token counts, timing
- `src/eval/metrics.py`  `score_qa` (EM, F1), `score_sum` (ROUGE-L, BERTScore)
- `src/eval/analyze.py`  tables, plots, compression limit, noise check, hallucination check
- `tests/`               `python -m pytest -q tests`

## Run
    python run_pipeline.py --limit 20 --task qa     # inspect first 20 rows before the full run
    python run_pipeline.py                          # full run (resumable)
    python -m src.eval.analyze                      # -> results/analysis/

## Noise floor (optional but recommended)
Temp 0 is not perfectly deterministic. Copy results.csv aside, set `ratios: [1]` and
`results_path: results/results_rerun.csv` in the config, run ~50 samples, restore the config, then
    python -m src.eval.analyze --rerun results/results_rerun.csv

## Compression limit rule (paste into report)
Primary metric: QA F1, summarization ROUGE-L. Relative drop vs 1x on paired samples. Limit = highest
ratio whose drop <= 5% with all smaller ratios also within 5%; a drop is distinguishable from noise
when its 95% paired-bootstrap CI excludes 0.

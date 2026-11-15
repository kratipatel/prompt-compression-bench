# Person 4 benchmark measurements and demo

## Run P4 reporting

Copy the three files into the repository at the paths shown in this archive.
Use the existing benchmark runner to generate results/results.csv. The report
can also read an existing raw results CSV. Pass both token prices in USD per
million tokens to recalculate the legacy CSV's placeholder costs. The zero rates
below are for a free-tier run. Replace both rates for a paid model.

    python -m src.cost.report --input results/results.csv --input-rate 0 --output-rate 0

The report uses compression and LLM timings already recorded in the CSV. The
new p4_metrics module provides token counting and cost helpers. The existing
runner continues to use its original instrumentation. Provider usage provenance,
retry-inclusive latency, and structured failure logging require runner changes.
If you already have a compatible failure log, pass it with --failures.

## Report and rehearsal

Open results/analysis/p4_report.md. Compare latency and inference cost by
task and ratio. Use the paired comparison against 1x to explain whether
generation time savings cover compression time, and describe any drop in
QA F1 or summarization ROUGE-L. Inspect a paired example for missing
numbers, names, or negation before attributing a regression to compression.
Show one sample at 1x and one compressed setting with the same sample ID.

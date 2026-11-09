# Analysis summary

Rows: 240. Cutoff: 5% relative drop vs 1x (paired samples).

## Compression limit

- **qa** (primary metric `f1`): useful limit = **1x**
- **summarization** (primary metric `rouge_l`): useful limit = **1x**

Rule: highest ratio whose relative drop vs 1x is <= cutoff, with all smaller ratios also within cutoff.

## Paired drop vs 1x

| task | metric | ratio | n_paired | mean_1x | mean_r | rel_drop | rel_drop_ci_lo | rel_drop_ci_hi | within_cutoff | drop_significant |
|---|---|---|---|---|---|---|---|---|---|---|
| qa | em | 2 | 30 | 0.233 | 0.200 | 0.143 | 0.000 | 0.500 | False | False |
| qa | em | 3 | 30 | 0.233 | 0.167 | 0.286 | 0.000 | 0.667 | False | False |
| qa | em | 5 | 30 | 0.233 | 0.200 | 0.143 | -0.500 | 0.571 | False | False |
| qa | f1 | 2 | 30 | 0.378 | 0.311 | 0.178 | 0.013 | 0.392 | False | True |
| qa | f1 | 3 | 30 | 0.378 | 0.281 | 0.257 | 0.023 | 0.503 | False | True |
| qa | f1 | 5 | 30 | 0.378 | 0.250 | 0.338 | 0.085 | 0.599 | False | True |
| summarization | rouge_l | 2 | 30 | 0.159 | 0.147 | 0.077 | 0.032 | 0.119 | False | True |
| summarization | rouge_l | 3 | 30 | 0.159 | 0.145 | 0.089 | 0.053 | 0.123 | False | True |
| summarization | rouge_l | 5 | 30 | 0.159 | 0.141 | 0.111 | 0.068 | 0.153 | False | True |
| summarization | bertscore | 2 | 30 | 0.856 | 0.849 | 0.008 | 0.006 | 0.010 | True | True |
| summarization | bertscore | 3 | 30 | 0.856 | 0.849 | 0.008 | 0.005 | 0.011 | True | True |
| summarization | bertscore | 5 | 30 | 0.856 | 0.846 | 0.012 | 0.009 | 0.015 | True | True |

`drop_significant` = 95% paired-bootstrap CI of the drop excludes 0.

## Mean scores

| task | ratio | metric | n | mean | ci_lo | ci_hi | mean_ratio_achieved |
|---|---|---|---|---|---|---|---|
| qa | 1 | em | 30 | 0.233 | 0.100 | 0.400 | 1.000 |
| qa | 1 | f1 | 30 | 0.378 | 0.242 | 0.515 | 1.000 |
| qa | 2 | em | 30 | 0.200 | 0.067 | 0.367 | 2.015 |
| qa | 2 | f1 | 30 | 0.311 | 0.174 | 0.449 | 2.015 |
| qa | 3 | em | 30 | 0.167 | 0.033 | 0.300 | 2.973 |
| qa | 3 | f1 | 30 | 0.281 | 0.151 | 0.419 | 2.973 |
| qa | 5 | em | 30 | 0.200 | 0.067 | 0.333 | 5.082 |
| qa | 5 | f1 | 30 | 0.250 | 0.115 | 0.394 | 5.082 |
| summarization | 1 | rouge_l | 30 | 0.159 | 0.146 | 0.172 | 1.000 |
| summarization | 1 | bertscore | 30 | 0.856 | 0.853 | 0.860 | 1.000 |
| summarization | 2 | rouge_l | 30 | 0.147 | 0.136 | 0.158 | 2.095 |
| summarization | 2 | bertscore | 30 | 0.849 | 0.846 | 0.853 | 2.095 |
| summarization | 3 | rouge_l | 30 | 0.145 | 0.134 | 0.156 | 3.064 |
| summarization | 3 | bertscore | 30 | 0.849 | 0.846 | 0.853 | 3.064 |
| summarization | 5 | rouge_l | 30 | 0.141 | 0.131 | 0.153 | 5.153 |
| summarization | 5 | bertscore | 30 | 0.846 | 0.843 | 0.849 | 5.153 |

## Run-to-run noise (1x rerun)

- qa: n=30, mean |diff| per sample=0.0271, relative diff of means=0.0127
- summarization: n=30, mean |diff| per sample=0.0138, relative diff of means=0.0100

## Hallucination proxy (summaries)

| ratio | summaries | unsupported_numbers | numbers | unsupported_names_per_summary | unsupported_number_rate |
|---|---|---|---|---|---|
| 1 | 30 | 7 | 268 | 2.367 | 0.026 |
| 2 | 30 | 2 | 285 | 2.267 | 0.007 |
| 3 | 30 | 2 | 288 | 2.133 | 0.007 |
| 5 | 30 | 4 | 291 | 1.867 | 0.014 |

Proxy only: numbers / mid-sentence capitalised words in the summary absent from the source. Manual sample in `hallucination_manual.md`.

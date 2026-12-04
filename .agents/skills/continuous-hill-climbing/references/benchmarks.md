# Reporting a performance change

For an authorized performance PR, put a **Benchmarks** section after the summary.
Name the control, candidate, measured interval, workload and hardware. Show each
comparison in this form, with delta equal to candidate minus control.

| Workload and sample size | Metric | Before | After | Delta |
| --- | --- | ---: | ---: | ---: |
| Paced replay, 5–15 s, … clips and … requests per arm | Stop to formatted text p50 | … ms | … ms | … ms |
| Same | p95 | … ms | … ms | … ms |
| Same | p99 | … ms | … ms | … ms |

Separate warm screens, paced replay and live Stop to dispatch. For a single clip,
give repeat counts and the statistic measured. Include uncertainty, repeat
spread, exact raw and formatted match counts, resource costs and relevant
failure counts. Explain outliers, mark provisional results and give reproduction
commands or shareable evidence. Keep private recordings and transcripts local.

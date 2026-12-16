# Reporting a performance change

For any performance PR (or Overnight Autopilot Draft PR), put a **Benchmarks**
section right after the summary. Prefer the table generated directly by
`scripts/qualify-candidate.py --markdown-out <path>` rather than hand-copying
numbers.

## Standard benchmark table

Name the control SHA, candidate SHA, judge verdict, measured interval,
workload, hardware and the power source you actually used (e.g. Apple M5 Max,
AC power, single-GPU serialized).
Always use **`Delta = Candidate - Control`**.

| Workload and sample size | Metric | Before (control) | After (candidate) | Delta (95% CI) |
| --- | --- | ---: | ---: | ---: |
| Paired ABBA `stop-workload` normal pauses (`n=24`, 5–15 s) | Stop to formatted text p50 / p95 / p99 | … / … / … ms | … / … / … ms | … / … / … ms `[…, …]` |
| Paired ABBA `stop-workload` abrupt 50 ms (`n=24`, 5–15 s) | Stop to formatted text p50 / p95 / p99 | … / … / … ms | … / … / … ms | … / … / … ms `[…, …]` |
| Same (`stop-workload`) | Exact raw / formatted match | 24/24 | 24/24 | 0 diffs |
| Paced human speech, 0–50 ms endings (`n=8` per capture size) | Stop to formatted text p50 / p95 / p99 | … / … / … ms | … / … / … ms | … / … / … ms |
| LibriSpeech-150 unpaced (`n=150`, 3,539 words) | Overall WER (errors) | …% (…) | …% (…) | … pp (…) |
| Same (LibriSpeech-150) | Exact raw / formatted match | 150/150 | 150/150 | 0 diffs |
| Resource cost (full qualification) | Peak `phys_footprint` / SoC GPU+DRAM | … GiB / … J | … GiB / … J | … MiB / … J (…%) |

Separate warm screens, paced replay (`stop_to_text_ms`), and live installed
telemetry (`stop_to_dispatch_ms`). Include decision mix (`speaker` vs. `score`),
failure counts, repeat spread, and any notable outliers.

## Additional section required for `PASS_NEEDS_REVIEW` Draft PRs

When `scripts/qualify-candidate.py` emits `PASS_NEEDS_REVIEW`, open a **Draft
PR** (do not merge or install) and include a **Review Required** section
listing every trigger explicitly:

- **Transcript diffs (`>=1`):** A table showing every differing clip ID,
  reference text, control output, candidate output, and word-error delta.
- **Default changes (`--declared-default-change`):** Old default, new default,
  affected setting/flag, and user-visible impact.
- **Memory increase (`>+32 MiB`):** Measured delta and
  why the latency or reliability gain justifies the cost.

## Required PR body checks (`pr-body.sh`)

Every PR description must include:
1. A **Tested / Verified** section naming the exact commands run (e.g.
   `.agents/skills/use-mbx/scripts/xtask check --require-mlx`,
   `scripts/qualify-candidate.py --mode full`, and reproduction flags).
2. A **Not run** section naming anything skipped and why (e.g. live microphone
   / paste check during an unattended overnight run, or `Not run: nothing`).
3. Zero private or local artifacts: no `/Users/...` or `/home/...` paths, no
   personal email addresses, and no private opted-in recordings or transcripts.

Verify the PR body file (or published PR number) before shipping:

```sh
~/.agents/skills/github/scripts/pr-body.sh <body.md | PR-number>
```

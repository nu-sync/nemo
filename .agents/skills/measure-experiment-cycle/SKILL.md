---
name: measure-experiment-cycle
description: Measure Nemo hill-climbing experiment cycle time from selection to evidence-backed decision, profile development phases, and compare campaign throughput and qualification yield.
---

# Measure experiment cycle time

Use one local SQLite file per campaign on a single Mac. Start timing prospectively at selection, even if the control, recording or prediction still needs investigation. Use the same ID for retries. Give a materially different hypothesis a new ID and identify its predecessor in the hypothesis. Keep the campaign together across builds, worker handoffs and idle periods.

Run from the checkout. The relative path below is an example; share the absolute database path when workers use different worktrees.

```sh
mkdir -p artifacts/performance/my-campaign
db="$PWD/artifacts/performance/my-campaign/cycles.sqlite"
clock() { uv run --no-project scripts/experiment_clock.py --db "$db" "$@"; }
clock start swiglu 'A narrower tile should cut encoder time on 5 s clips.'
clock phase swiglu implement
clock run swiglu build -- cargo build --release --locked
clock gpu swiglu -- uv run --no-project scripts/frontier_budget.py screen -- \
  uv run --no-project scripts/qualify-candidate.py --control-dir "$control" \
  --candidate-dir "$candidate" --mode screen --skip-tests --output "$screen_json"
clock stop swiglu advance "$decision_receipt"
clock report
```

The coordinator owns selection and the verdict. Whoever owns the activity holding up this candidate marks its phase. Use `run` to timestamp a foreground command and return its status. It records review on exit unless ownership already moved. For a benchmark CLI that supervises itself, invoke it directly inside `clock gpu`. For a custom sequence use one outer frontier budget as shown. The experiment clock spans the whole hypothesis, including preparation before the bounded screen.

The reviewer records the control and candidate revisions, affected recording, guard, timing boundary, decision rule, observed results and disposition in the evidence file. After cleanup, close as **advance**, **drop** or **inconclusive**. Use inconclusive for timeouts or unusable evidence. The clock pins the file digest; review establishes its contents. After an interruption, inspect `clock history ID` and reconcile any outstanding process before closing. To revisit a closed hypothesis, use `clock reopen ID 'reason'`, run the new screen, and close again. Full-cycle latency includes the gap before reopening. Previous receipts remain in history.

Record combined qualification as a separate linked experiment with `clock start stack 'Qualify the combined revision' --qualifies ID1 ID2`. Mark its paced comparison as a screen under the existing checkpoint budget. Record advance only when the [full qualification](../continuous-hill-climbing/SKILL.md#stage-4--full-qualification-1520-min) passes.

## Read the v2 report

- **Active ECT** counts design, implementation, build, screen, and review. It excludes recorded GPU queue intervals and closed intervals before reopening. The scheduler records queue entry and admission automatically.
- **Elapsed ECT** is elapsed wall time from first selection to latest reviewed disposition. Report p50 (median), p95 (nearest rank), and n for all closed hypotheses and for decisive outcomes. Report open ages, oldest open age, and inconclusive fraction alongside them.
- **Decisive experiments per campaign hour** divides unique hypotheses currently closed as advance or drop by elapsed hours from first selection through the latest close, or now while work is open. Count a reopened hypothesis once after its latest close. Show stack qualification outcomes separately.
- **Phase totals** are candidate-seconds. They include parallel work on different candidates and therefore may exceed campaign wall time. The gap between a close and a reopen has its own bucket. Screen time includes command startup and cleanup. The campaign queue report shows current depth, oldest wait and completed wait p50/p95. Older manually marked queue intervals also contribute. Qualification yield divides passing stacks by closed stacks, including inconclusives; publish the counts.
- Baseline the first 20 prospectively timed hypotheses. Compare like campaigns using consistent selection, evidence, and qualification criteria. Preserve the separate screen deadline. Old runs with missing start timestamps can establish screen duration only.

There is no baseline for the current engine yet. The December 1, 2026 cohort timed a Rust and Metal engine that has since been removed. Time 20 new hypotheses first. Record gaps between selection and the previous verdict alongside phase totals so the throughput figure is explainable.

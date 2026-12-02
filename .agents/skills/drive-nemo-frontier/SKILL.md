---
name: drive-nemo-frontier
description: Run an unattended Nemo performance session toward 50 ms. Start with the Rust/Metal inference path, test changes against stock MLX and the qualified native control, and report what qualifies.
---

# Drive Nemo's frontier yourself

Drive the Rust/Metal path toward 50 ms from Stop to paste dispatch on typical
5–15 s dictations. Start with the current research baseline, independent
holdout results and next investigation in the
[Rust/Metal performance frontier](../../../docs/performance.md#rustmetal-performance-frontier).
The agent chooses experiments, runs them, and reports decisions. MLX Audio
supplies the product reference, correctness oracle and fallback.

Use [push-nemo-frontier](../push-nemo-frontier/SKILL.md) to rank ideas and
[drive-mlx-rust-port](../drive-mlx-rust-port/SKILL.md) for native measurement
and promotion. When the assigned change targets the MLX helper itself, use
[fast-benchmark-nemo](../fast-benchmark-nemo/SKILL.md) for its warm screen
and paced confirmation. Run commands from the repository root.

## Hand off one bounded check

Before starting a routine screen, supply the built candidate, one command that exercises the affected case and a guard, a predicted gain and the decision rule. Run that command once through `scripts/frontier_budget.py screen` using uv. Record the measurement or timeout and decide advance, drop or inconclusive. Include all repetitions and visits in the same deadline. Use an explicitly budgeted checkpoint for paced qualification, a specific regression investigation or promotion. Record the reason before running it. [Screen and checkpoint commands](../drive-mlx-rust-port/SKILL.md#screen-a-built-candidate-within-60-seconds)

## Never hand the maintainer a command

If a step can be done with the tools you have, do it and report what it showed.
For a live recording check, the agent can speak a fixture, drive the CLI,
focus a scratch editor, verify insertion and restore the clipboard. Use
[operate-nemo](../operate-nemo/SKILL.md) when the requested session covers
those effects. Ask the maintainer only for a missing grant or a decision they
own. Reuse authorization already given for the current work.

## What you may do without asking

This is the maintainer's standing policy for a frontier session. It holds
unless they say otherwise in the conversation.

| Do it | Ask first |
| --- | --- |
| Inspect daemon identity, activity and field telemetry | Install the app, or quit, restart or reconfigure the installed one |
| Run the silent benchmarks and scratch experiments | Keep any change that alters a transcript |
| Record native experiment receipts and maintain the MLX helper ledger | Keep a change that adds retained memory, increases power draw or changes a default |
| Edit code, tests and docs on a branch | Download or install tools |
| Open a pull request for each kept idea, and merge it once `cargo xtask check` and the Python tests pass | An acoustic or visible-paste check whose microphone, speaker, clipboard or foreground use is outside the agreed scope |
| Record dropped ideas with their numbers | Delete data, or touch another session's processes |

When a check needs additional access, record the pending check and continue
independent work. Park the idea only if the missing evidence blocks its
decision. Group outstanding decisions in the hand-back.

## Measure Experiment Cycle Time

Start the clock when the coordinator selects a new candidate, before design
or implementation. Give it a unique ID and record the predicted saving,
control, affected recording and guard as they become known. Set
`campaign_db` to one absolute SQLite path shared across the campaign's
worktrees on the same host. Run the repository clock from the checkout.

```sh
uv run --no-project scripts/experiment_clock.py --db "$campaign_db" start "$id" "$hypothesis"
uv run --no-project scripts/experiment_clock.py --db "$campaign_db" phase "$id" "$phase"
uv run --no-project scripts/experiment_clock.py --db "$campaign_db" stop "$id" "$outcome" "$receipt"
uv run --no-project scripts/experiment_clock.py --db "$campaign_db" report
```

Start opens the design phase. The worker responsible for the next step on
the critical path records each phase as it begins. The phases
are `design`, `implement`, `build`, `queue`, `screen` and `review`. Use
the [15-second evidence cutoff](../drive-mlx-rust-port/SKILL.md#decide-a-warm-two-recording-screen-at-15-seconds)
for comparable native screens. After review and cleanup, the coordinator
stops the clock with `advance`, `drop` or `inconclusive` and a nonempty
decision receipt. Leave historical selection times unknown when they were
never recorded.

Report counts by outcome and open count, plus cycle p50 and p95 for all
closed candidates and separately for decisive ones (advance or drop).
Use the report's campaign elapsed time and decisive experiments per hour.
Elapsed time runs from first selection to the latest close, or through the
present while a candidate is open. Phase totals count overlapping candidates
separately in candidate-seconds.

## A session

1. **Identify the baseline.** Read the frontier report and latest native
   experiment receipt. Record the research worker, qualified Rust control
   and pinned stock MLX identities. Run
   `uv run --no-project scripts/telemetry-report.py --comparison --by profile`
   for installed field evidence. Keep its build and actual route with the
   Stop-to-dispatch figures.
2. **Close what the field has answered.** Several open ideas wait on field
   data. When the log now holds it, read it and close or advance them before
   starting anything new.
3. **Trace the clips that set the tail.** Use `telemetry-report.py --tail` and
   `--dictation` for field outliers. Rank replay clips by request time, then
   profile the clips that set p95 and p99 and a nearby control. Follow the
   preview from its scheduled or pause-triggered cutoff through publication,
   hint selection, accepted tokens and extra verification rounds. Confirm
   which stage could pay back the predicted saving. Search the pinned runtime
   source and upstream research for that mechanism. If research agents are
   authorized, have them search independently while you inspect telemetry.
   Record the source, the idea it suggested and the smallest test that could
   rule it out. Use the rules in push-nemo-frontier to choose and record the
   idea with a prediction.
4. **Measure the change.** For Rust, check exact tensors and token
   decisions and screen resident target scoring in both orders. Follow the
   [calibrated screen budget](../drive-mlx-rust-port/SKILL.md#calibrate-the-rust-screen-budget).
   Stack provisional winners and retain each revision so a regression can be bisected.
   At the end of the workstream, run the stock and qualified-control paced
   gates on the combined revision before promotion. Assign
   measurement on the M5 Max to one worker at a time.
5. **Verify the affected behavior** using the route below.
6. **Record the decision.** Retain the native timing and correctness receipts,
   sample counts, resource costs and the winning or failing cases. Keep the
   existing qualified control when an experiment wins on only one workload.
   Ship qualifying changes within the maintainer's rollout authorization.
7. **Go again** until a stop rule below applies.

Use the affected captures for a quick diagnosis. For a native qualification,
budget time for both visit orders, the speech-ending workload and its
disjoint holdout, then the standard corpus and guards if both workloads
pass. Report p50, p95, p99, visit order, sample size and timing boundary.

For a custom native recording replay, use the same input as
`benchmark-stop.py --calibrate`. Pass a clip from `stop_workload.prepare(...,
cache=None)` to `recording_replay_wav`. The Rust recorder converts those source
samples once. Direct helper requests use the clip's already converted `pcm`.
For a Rust comparison across worktrees, record the SHA-256 of each executable
actually launched and its helper identity. A shared target directory can give
both arms the same binary. Match the formatter setting and check raw and
formatted outputs independently.

Compare whole-recording joules and average watts on the same clips with
matched observation windows and balanced visit orders. A larger saved visit
can supply per-clip latencies and transcript references. Its energy reading
covers every recording in that visit. Report GPU, CPU and memory counters
with their own units and identify overlapping channels.

For a 15–30 s change, screen the affected recording and a nearby control.
Use `benchmark-stop.py --suite long` for a helper change. Use the Rust
recorder when the proposed saving depends on which preview completes or
expires. In the six-clip long suite, nearest-rank p95 and p99 both select
the slowest clip. Name it and report all three percentiles with n=6. An
extended set of 24 clips gives p95 and p99 different ranks. Run it with
`--suite long --workload benchmarks/speech/long-stop-workload.json`.
Report the source count and whether the same recording supplies both
tails. The six original clips also appear in the extended set.

If a recording gets faster even though the proposed change never ran on
it, repeat that recording in both orders. Compare time from Stop to the
final handler with time inside it. In one library recording, all four
visits used the same 24 draft heads and three recovery rounds, while
time outside the final handler ranged from about 3 to 22 ms.

When an earlier draft supplies a correction, keep the original offer and
the first rejected token in the evidence. Try the same rule on a recording
where the newer word was correct. An earlier spelling can save a full
target pass or add one, even when both final transcripts match.

Keep a short evidence trail from the observation through the hypothesis, search
source, probe and decision. Retain the counterexample that changed the design,
along with result paths and the scope of each check. The
[pause confirmation case study](../benchmark-nemo/references/evidence.md#how-the-pause-confirmation-baseline-was-found)
shows what to preserve.

## Verify the affected behavior

Start unattended sessions with a read-only check of the normal daemon. From
the repo root, in the usual install location:

```sh
app="$HOME/Applications/Nemo.app"
"$app/Contents/MacOS/nemo" identity
"$app/Contents/MacOS/nemo" status --json
```

Record the executable, SHA-256 and activity. If the app is busy, leave the
person’s recording alone and defer checks that compete for the Mac. If the
daemon is stopped or lacks structured status, continue with offline work.
Use `assist --dry-run` to identify a readiness blocker.

| Change under test | Evidence to collect |
| --- | --- |
| Inference, previews or formatting | Run the silent frozen-corpus loop. Compare raw and formatted transcripts and report paced p50/p95/p99 with sample size. |
| Recording lifecycle or clipboard delivery | When acoustic testing is authorized, run the [operate-nemo acoustic check](../operate-nemo/SKILL.md#run-the-acoustic-acceptance-check). It exercises repeated Start and Stop, matches the completed ID, and verifies recall after a clipboard overwrite. |
| Paste dispatch or visible insertion | When foreground paste is authorized, run the [scratch-editor journey](../operate-nemo/SKILL.md#verify-stop-to-paste-in-a-scratch-editor). It also covers recording and recall, so one run serves both checks. |

For a live candidate check, pass `--app` with the exact staged bundle. For
an installed-build check, select the installed bundle. Match the executable
and hash in `steps.json` to the intended artifact. The helper owns its test
daemon, private config and scratch editor. It drives the commands and cleanup
itself. If focus, clipboard ownership or permissions change, inspect the
failed step, recheck readiness and retry in a fresh output directory once the
condition clears. Leave OS grants and other sessions with their owners.

For visible paste, require the matching dictation ID, a focused editor receipt
with matching fixture and clipboard, exact recall, and clipboard restoration.
Report the evidence path and build. Label the single fixture’s daemon
Stop-to-dispatch and CLI Stop-to-insertion separately. Use the paired paced
runs for performance decisions and ordinary 5–15 second dictations for field
percentiles.

## When to stop

- After several drops, reprofile the stage that sets the median or tail.
  Continue with a new mechanism when the evidence supports an experiment.
  Hand back the measured constraint if the remaining ideas need new evidence
  or a maintainer decision.
- Everything left is waiting on the maintainer or on field data.
- The machine cannot be measured: on battery, capped after sustained load, or
  busy with someone else's work. Wait and retry a few times first.
- The time or token budget they gave is spent.
- The goal is met in a real-time run at p50, p95 and p99.

Stopping early with a clear report is better than running ideas nobody would
keep.

## Unattended runs

When the maintainer wants this to continue while they are away, run it as a
self-paced loop (`/loop` with no interval) or a scheduled task, one idea per
wake-up. Before each idea, check that the machine is free: AC power, no
dictation in progress, no other benchmark or build. Leave no helper process
running at the end of a turn, and never stop the app's own.

## The hand-back

End every session with this, and nothing they have to act on to understand it:

```
Stop to paste today: <field p50 / p95 / p99, n> on build <id>; benchmark <metric, p50 / p95 / p99, n>
Verification: <artifact, journey, result and evidence path; any pending check>
Budget: <table: finalization, worker wait, request, delivery, against 50 ms>

Kept:    <idea, measured change with interval, PR link>
Dropped: <idea, why, in one line>
Parked:  <idea, and the one thing it waits for>

Needs you: <each decision as a question with my recommendation, or "nothing">
Merged but not installed: <yes or no; say what installing would change>
Next: <the idea I would take first next time, and why>
```

Lead with the outcome. Name the finding that changed the implementation and
link the supporting evidence. Include any pending verification and the
installed build identity if you installed the candidate.

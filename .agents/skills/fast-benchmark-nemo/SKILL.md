---
name: fast-benchmark-nemo
description: Screen and confirm changes to the legacy MLX Audio helper using benchmark-stop.py and its experiment ledger. For Nemo Fast use continuous-hill-climbing.
---

# Benchmark the legacy MLX Audio helper

For the preferred Nemo Fast engine, use [continuous hill climbing](../continuous-hill-climbing/SKILL.md)
and [packaged replay](../../../docs/nemo-fast.md#measure-the-right-interval).

Use this loop for changes to the MLX helper. For a Rust/Metal worker or
controller change, use the [native replay protocol](../drive-mlx-rust-port/SKILL.md#qualify-one-change-at-a-time).
Run commands from the repository root.

## What we are optimising

- **The goal:** text pasted within 50 ms of Stop on 5–15 second recordings, at
  p50, p95 and p99, with no loss of transcript quality.
  [Product goal](../../../AGENTS.md#product-goal-instant-dictation)
- **Warm operation only.** The model is loaded before use, so cold starts and
  model loads are not what we tune.
- **Speed of iteration over a perfect measurement.** A screen answers in about
  15 seconds. Minutes are spent only on a change that passed a screen.
- **Every gain counts.** A 1% gain that a longer run confirms is kept. Small
  gains add up, and the goal is far enough away to need all of them.

## The loop

| Step | Command | Time |
| --- | --- | ---: |
| 1. Save a reference | `uv run scripts/benchmark-stop.py --candidate installed --save-reference` | 13 s |
| 2. Screen a change | `uv run scripts/benchmark-stop.py --reference` | 13 s |
| 3. Confirm a difference | `uv run scripts/benchmark-stop.py --baseline installed` | 50 s |
| 4. Keep a change | `uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 900 -- uv run scripts/benchmark-stop.py --baseline installed --real-time` | 5 min |

Direct invocations have a 60-second total deadline, including waits and repeats. Use `screen --seconds N` on the wrapper for shorter tests, including fractional seconds. Exit 124 means the comparison is inconclusive.

`--candidate` defaults to the checkout's helper, `scripts/mlx-runner.sh`. Use
another launcher path in place of `installed` to compare against a different
helper. `--env NAME=VALUE` tests a setting instead of a code change.

This is the inner loop. A paced comparison in both arm orders can qualify a total request saving
strictly above 1% when its paired 95% interval excludes zero, p50/p95/p99
hold or improve, and text is exact. Read repeat spread alongside the
interval. A warm screen still needs a live paired confirmation.

When the change belongs to an idea recorded by
the [helper ledger](references/ledger.md), attach each run to it:
`uv run scripts/frontier.py attach I-NNN RUN_DIRECTORY`. The script reads the
verdict and says which step comes next.

Make one change per screen, then go by the verdict line:

| Verdict | Do this |
| --- | --- |
| slower | Drop the change. |
| no measurable difference | If you expected a small gain, run step 3 with `--rounds 4` (about 4 minutes), which narrows the interval to well under 1%. Otherwise drop it. |
| faster | Run step 3. A screen compares with a saved measurement, so it is provisional. |
| faster in step 3 | Run step 4 before keeping it. |
| not judged | The run could not be trusted. See [When a result looks wrong](#when-a-result-looks-wrong). |
| transcripts changed | Stop. A changed transcript is the maintainer's decision, however much time it saves. |

Each run appends a line to `artifacts/performance/stop-ledger.jsonl`. Record a
kept change, and a rejected one worth remembering, in
[the performance notes](../../../docs/performance.md).

## Keep it warm

- **Warm is the default pace.** Requests run back to back on a loaded helper,
  and a pass over the 24 clips takes about 4 seconds.
- **Keep the cache.** `artifacts/performance/stop-cache/` holds the decoded
  clips, the preview hints and the reference. A run without it takes about 19
  seconds, because it decodes and computes them again.
- **Refresh the reference** at the start of a session, when a run says it is
  more than 30 minutes old, and after the machine's state changes. A slower
  rerun of the same helper never replaces a faster reference.
- **Leave the installed app running.** The benchmark starts its own helper and
  waits while Nemo dictates. Never quit, restart or reconfigure the app for a
  run.
- **Keep the machine steady.** Stay on AC power. Do not run builds, tests,
  other benchmarks or other GPU work during a run, including your own parallel
  work. Other work only ever makes a request slower, and it is the main source
  of wrong answers.
- **Keep the machine cool.** Warm passes draw about 60 W on the GPU, and after
  about 15 seconds of that macOS caps the GPU's frequency: requests run 3–24%
  slower for minutes. The run sets capped passes aside and rests, but each rest
  costs 15 seconds or more. Prefer short runs with a pause between them to one
  long run.
- **Warm numbers are not the goal's numbers.** They are within a few percent of
  real dictation, faster on some clips and slower on others. Compare helpers
  with warm numbers. Quote only `--real-time` numbers against the goal.

## Squeeze the run

A 13-second screen spends about 3 seconds loading the model, 1 second checking
hints, 1 second warming up and 7 seconds on two passes.

- **`--quick`** uses every other clip. Passes take half as long, so more fit
  the budget. Use it for a first look at a risky idea.
- **`--budget SECONDS`** sets how long each helper load may take (default 15).
  Do not raise it for a tighter interval: a longer load heats the machine. Add
  `--rounds` to a `--baseline` run instead.
- **`--passes N`** fixes the number of passes instead of filling the budget.
- **Do not run screens in parallel.** Warm mode already keeps the GPU busy.
  Two warm streams at once made every request about six times slower, and
  overlapping real-time replays corrupted hints and the slow tail.
- **One helper at a time.** `scripts/mlx-runner.sh` allows two engines, and the
  app's own engine is usually one of them.

## When a result looks wrong

| You see | It means | Do this |
| --- | --- | --- |
| not judged: the machine's own speed differed | The GPU ran faster for one measurement than the other | Run it again. |
| No two of this load's passes agree within 3% | Other work is using the machine | Find and stop it, or wait, then run again. |
| a pass was set aside, the GPU spent N% of it below its fastest state | macOS capped the GPU after sustained load | Nothing: the run rests and repeats the pass. If it happens in every run, pause longer between runs. |
| Four passes in a row were disturbed … macOS is capping the GPU | The machine is too hot to measure | Leave it idle for a few minutes, then run a short screen. |
| a pass was set aside, NAME used the GPU for N ms | Another process drew on the GPU, often a browser tab | Close or hide what is animating, or run again. `--max-other-gpu` sets the limit. |
| The machine is hot and macOS is slowing it down | macOS reports thermal pressure | The run waits for it to clear. |
| not judged: the candidate is the reference helper itself | The checkout matches the reference | Expected before you change anything. |
| A gain of several percent from a small change | Possibly a reference saved while the machine was slow | Save a fresh reference and screen again, then run step 3. |
| This helper's previews differ from the saved hints | The change alters how previews decode | Judge it with `--real-time`. |
| refusing to start: 2 engine process(es) already running | Another benchmark, or a leaked helper | Wait for it. Stop only a helper you started; never the app's. |

Three kinds of change are invisible to a warm run and need `--real-time` from
the start: anything that depends on how long the GPU sat idle, the recording
preview schedule, and what happens when Stop arrives during a preview.

## Report

Give the command, the verdict line, total-time, p50, p95 and p99 changes with their
intervals, the noise, the sample count and the pace. Say whether step 3 or
step 4 confirmed it. State a warm number as a comparison, never as progress
toward 50 ms.

[The benchmark guide](../../../docs/benchmarking.md#hill-climb-the-request-after-stop)
explains how the verdict and the guards work. To find where a request spends
its time, use [optimize-nemo-inference](../optimize-nemo-inference/SKILL.md).
For corpus accuracy and word error rate, use [benchmark-nemo](../benchmark-nemo/SKILL.md).

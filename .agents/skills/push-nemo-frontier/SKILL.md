---
name: push-nemo-frontier
description: Choose and test the next Rust/Metal dictation performance experiment toward 50 ms. Use for open-ended latency work, prioritizing native bottlenecks, and decisions to keep or drop a measured change.
---

# Push Nemo's performance frontier

Start with the [Rust/Metal performance frontier](../../../docs/performance.md#rustmetal-performance-frontier).
Choose the next experiment from the stages that set Stop-to-dispatch latency
on 5–15 s recordings. The goal is 50 ms at p50, p95 and p99 with exact
transcripts. Predict the end-to-end saving, test it, and use the result to
choose the next experiment.

To run a whole session unattended, with what you may ship without asking and
how to hand back, follow [drive-nemo-frontier](../drive-nemo-frontier/SKILL.md).

| Need | Skill |
| --- | --- |
| Profile, screen and qualify a Rust/Metal change | [drive-mlx-rust-port](../drive-mlx-rust-port/SKILL.md) |
| Measure a change to the MLX helper | [fast-benchmark-nemo](../fast-benchmark-nemo/SKILL.md) |
| Investigate a kernel or stage of the MLX reference | [optimize-nemo-inference](../optimize-nemo-inference/SKILL.md) |
| What real dictations did | [read-nemo-telemetry](../read-nemo-telemetry/SKILL.md) |

## Measure the gap

Estimate how much of the measured critical path each change could remove.
Compare the possible saving with the promotion threshold and repeat spread.

1. Read the field with `uv run --no-project scripts/telemetry-report.py --comparison --by profile`.
   Take p50, p95 and p99 of `stop_to_dispatch_ms` and `request_ms` for 5–15
   second recordings on the installed build, with the sample size.
2. Read the latest native controller replay. Keep the stock comparison,
   qualified native control and experimental worker identities with their
   respective p50/p95/p99 and route counts. Include both the speech-ending
   recordings and the disjoint holdout.
3. Budget finalization, worker wait, audio preparation, initial target score,
   repair passes and delivery using measurements from the same requests.
4. Check the [native experiment archive](../../../docs/rust-metal-experiments.md)
   and [frontier ledger](references/ledger.md) before revisiting an idea.
   Record which new mechanism or observation justifies another run.

If the field and the benchmark disagree, that disagreement is the first thing
to explain. A benchmark that flatters the field hides the real problem.

## Where ideas come from

Rank candidates by expected milliseconds at p50 and at p95, then by how cheap
they are to test. Look in this order, because the earlier sources have paid
best:

- **Move work before Stop.** Look for existing recording-time work that
  can be reused exactly. Measure the startup, memory and power cost of any
  additional work.
  Recording previews, the GPU hold and the early model load all came from here.
- **Remove waiting that is not work.** Idle hardware ramping up, a resource
  closed before it needed to be, a process started late, a queue. These hide
  between the steps that get profiled. Closing the microphone after sending
  the recording saved 19 ms and was found by fitting `finalization_ms` against
  recording length.
- **Do less work at Stop.** Fewer positions in the pass, fewer decode rounds,
  less copied or converted.
- **Make the same work faster.** Kernels, memory layout, runtime settings.
  Measure the ceiling on the actual shapes first.
- **The slow tail.** p95 and p99 have causes of their own: a preview that had
  not finished, a cold start, a hot machine. Trace individual slow dictations
  with `telemetry-report.py --tail` instead of tuning the median harder.

Research when the local ideas run thin. Read how the runtime behaves (MLX
issues and release notes, Metal and IOReport behaviour, Apple's power
management), how other dictation and streaming speech systems hide latency, and
what [Handy](../research-handy/SKILL.md) does. Bring back a mechanism and a way
to measure it here, not a claim from someone else's hardware.

Find a quantity nobody has looked at. Two of the largest wins came from reading
something new: the GPU's frequency states, and how long ago the person last
touched the keyboard. `scripts/gpu_state.py` reads states, energy and each
process's GPU time without root.

## Native experiments

Record a prediction in milliseconds at the affected full-request boundary
and the cheapest check that could disprove it. Preserve the native worker,
flags, waveform and oracle identities with the exactness checks and paired
results. Use the [native measurement and promotion protocol](../drive-mlx-rust-port/SKILL.md#qualify-one-change-at-a-time)
to decide whether an isolated saving survives controller replay. Keep the
dated decision and evidence path in the session index, including drops.

## MLX helper experiments and historical ledger

For an explicit change to the MLX helper, use the warm screen, bracketed
confirmation and paced run in [fast-benchmark-nemo](../fast-benchmark-nemo/SKILL.md).
`scripts/frontier.py` keeps one record per idea in `references/ideas.jsonl`
and renders the ledger. Its `attach` command reads the MLX Stop benchmark's
`results.json` schema. Native replays have their own paired summaries.

| Outer loop step | Command | What the script enforces |
| --- | --- | --- |
| Record the idea | `uv run scripts/frontier.py propose "TITLE" --predict-ms N --why "..."` | No idea without a prediction and its reasoning |
| After each run | `uv run scripts/frontier.py attach I-NNN RUN_DIRECTORY` | Status only moves forward; it says what to run next, and when to stop |
| Keep it | `uv run scripts/frontier.py close I-NNN kept --result "..." --pr N` | A faster real-time run, and no changed transcript without the maintainer |
| Drop it | `uv run scripts/frontier.py close I-NNN dropped --why "..."` | A reason, with its numbers |
| See what is open | `uv run scripts/frontier.py status` | |

`RUN_DIRECTORY` is the directory the MLX benchmark prints under
`artifacts/performance/`. The ledger's `--evidence` option can cite a
measurement outside that harness. The native promotion checks still apply
when recording a Rust decision.
After three runs in a row without a gain the script says to drop the idea:
take that advice unless something has changed, and say what.

A scratch idea can skip the record until it survives a first look. Once it is
worth a second run, propose it.

## What must hold

- **Silent.** No microphone, speaker, clipboard or keystrokes. Replay saved
  audio.
- **The installed app is the maintainer's.** Do not quit, restart, reconfigure
  or reinstall it without being asked. Installing is how a change reaches the
  field, so say when one is waiting.
- **A cool, quiet machine.** Stay on AC power, run one benchmark at a time, and
  run no builds or tests during a timing run. Sustained benchmark load makes
  macOS cap the GPU; prefer short runs with pauses.
- **Report the tail with the median.** A p95 or p99 regression rules out
  promotion even when p50 improves. Check each workload and visit order.
- **Count the cost.** Memory held, power drawn and behaviour changed are part
  of the result. A gain that costs the person something is their decision.
- **Never paste raw log lines** into a PR or an outside service. The log's
  `error` field can name a microphone or a path.

## Report

Use the [frontier PR benchmark table](../../../AGENTS.md#frontier-pr-benchmarks)
when publishing a performance pull request.

After each idea, and at the end of a session, give:

```
Idea: <one line>
Predicted: <ms and why>
Measured: <total and p95 change with intervals, pace, samples, noise>
Transcripts: <changed count>
Cost: <memory, power, behaviour, or none>
Decision: kept (PR link) | dropped (why) | needs the maintainer (what to decide)
Next: <what this result suggests trying>
```

End a session with the budget table again, so the distance to 50 ms is plain,
and with what is merged but not yet installed.

---
name: push-nemo-frontier
description: Drive Nemo's Stop-to-paste wait toward the 50 ms goal by finding, testing and shipping new ideas. Use whenever the work is to make dictation faster and no single change has been chosen yet: "push performance", "hill-climb", "what should we try next", "find the next win", "research ways to speed this up", "get us to 50 ms", a performance session with standing permission, or a request to brainstorm and try latency ideas. It decides what to try and in what order; fast-benchmark-nemo then measures each try.
---

# Push Nemo's performance frontier

The goal is in [AGENTS.md](../../../AGENTS.md): text pasted within 50 ms of Stop
on 5–15 second recordings, at p50, p95 and p99, with every transcript intact.
This skill is the outer loop that gets there: choose an idea, predict what it
should save, measure it in seconds, keep it or drop it, write down what you
learned, and choose again. Run commands from the repository root.

To run a whole session unattended, with what you may ship without asking and
how to hand back, follow [drive-nemo-frontier](../drive-nemo-frontier/SKILL.md).

Three other skills do the measuring. Use them; do not rebuild them.

| Need | Skill |
| --- | --- |
| Is this change faster, in 15 seconds | [fast-benchmark-nemo](../fast-benchmark-nemo/SKILL.md) |
| Where a request spends its time, kernel by kernel | [optimize-nemo-inference](../optimize-nemo-inference/SKILL.md) |
| What real dictations did | [read-nemo-telemetry](../read-nemo-telemetry/SKILL.md) |

## Start from the gap, not from an idea

Before choosing anything, say where the time goes today. An idea aimed at a
step that takes 2 ms cannot matter, however clever it is.

1. Read the field: `uv run --no-project scripts/telemetry-report.py --by build`.
   Take p50, p95 and p99 of `stop_to_dispatch_ms` and `request_ms` for 5–15
   second recordings on the installed build, with the sample size.
2. Read the benchmark: `uv run scripts/benchmark-stop.py --candidate installed
   --real-time` gives the same request under controlled conditions.
3. Write the budget as a table: finalization, wait for the worker, request,
   delivery. The request has 47 ms of the 50.
4. Read [the ledger](references/ledger.md), or run `uv run scripts/frontier.py
   status`. It lists what has shipped, what was tried and dropped and why, and
   the ideas still open. Trying a dropped idea
   again is fine when something has changed; say what.

If the field and the benchmark disagree, that disagreement is the first thing
to explain. A benchmark that flatters the field hides the real problem.

## Where ideas come from

Rank candidates by expected milliseconds at p50 and at p95, then by how cheap
they are to test. Look in this order, because the earlier sources have paid
best:

- **Move work before Stop.** The person speaks for seconds and waits for
  milliseconds. Anything that can run while they speak is nearly free.
  Recording previews, the GPU hold and the early model load all came from here.
- **Remove waiting that is not work.** Idle hardware ramping up, a resource
  closed before it needed to be, a process started late, a queue. These hide
  between the steps that get profiled. Closing the microphone after sending
  the recording saved 19 ms and was found by fitting `finalization_ms` against
  recording length.
- **Do less work at Stop.** Fewer positions in the pass, fewer decode rounds,
  less copied or converted.
- **Make the same work faster.** Kernels, memory layout, runtime settings.
  This is the most studied and now the least fertile; measure a ceiling first.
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

## Two loops and the contract between them

The **outer loop** is this skill: choose an idea, decide its fate, choose
again. The **inner loop** is one benchmark run, which fast-benchmark-nemo
describes. An idea passes through the inner loop up to three times, as a
screen, a bracketed confirmation and a real-time run.

`scripts/frontier.py` holds the contract. It keeps one record per idea in
`references/ideas.jsonl` and renders the ledger from them, so the ledger cannot
drift from the runs behind it.

| Outer loop step | Command | What the script enforces |
| --- | --- | --- |
| Record the idea | `uv run scripts/frontier.py propose "TITLE" --predict-ms N --why "..."` | No idea without a prediction and its reasoning |
| After each run | `uv run scripts/frontier.py attach I-NNN RUN_DIRECTORY` | Status only moves forward; it says what to run next, and when to stop |
| Keep it | `uv run scripts/frontier.py close I-NNN kept --result "..." --pr N` | A faster real-time run, and no changed transcript without the maintainer |
| Drop it | `uv run scripts/frontier.py close I-NNN dropped --why "..."` | A reason, with its numbers |
| See what is open | `uv run scripts/frontier.py status` | |

`RUN_DIRECTORY` is the directory a benchmark run prints, under
`artifacts/performance/`. A change the Stop benchmark cannot see, such as the
daemon or a cold start, is kept with `--evidence "what was measured instead"`.
After three runs in a row without a gain the script says to drop the idea:
take that advice unless something has changed, and say what.

A scratch idea can skip the record until it survives a first look. Once it is
worth a second run, propose it.

## One idea, one loop

1. **State the idea and predict the saving** in milliseconds, with the
   reasoning, and record it with `frontier.py propose`. A prediction makes a
   surprise visible. When the result is far from it, find out why before going
   on: that is usually where the next idea is.
2. **Measure the ceiling cheaply** if you can. Fake the best case with a
   scratch script before building the real thing. If the best case saves 1 ms,
   stop.
3. **Build the smallest version** that the benchmark can see.
4. **Screen, confirm, then run in real time**, as fast-benchmark-nemo
   describes. Only a real-time run counts against the goal. A change that
   depends on what happens before the request (idle time, previews, holds)
   needs `--real-time` from the start.
5. **Check the transcripts.** Any changed transcript stops the idea until the
   maintainer decides, however much time it saves.
6. **Keep it or drop it, and say which.** Keep a confirmed gain however small:
   1% is worth merging. Drop a change that is not measurably faster, even when
   it ought to be.
7. **Record it** with `frontier.py close`, and in `docs/performance.md`, kept or
   dropped. A dropped idea with its numbers saves the next person the same hour.

Keep the loop short. Aim for an answer on each idea within ten minutes, and do
not start a validation that takes an hour without saying so first. Scratch
scripts and their results go in `artifacts/performance/<topic>-<date>/`, which
git ignores.

## What must hold

- **Silent.** No microphone, speaker, clipboard or keystrokes. Replay saved
  audio.
- **The installed app is the maintainer's.** Do not quit, restart, reconfigure
  or reinstall it without being asked. Installing is how a change reaches the
  field, so say when one is waiting.
- **A cool, quiet machine.** Stay on AC power, run one benchmark at a time, and
  run no builds or tests during a timing run. Sustained benchmark load makes
  macOS cap the GPU; prefer short runs with pauses.
- **Report the tail with the median.** A change that helps p50 and hurts p95 is
  a regression.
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

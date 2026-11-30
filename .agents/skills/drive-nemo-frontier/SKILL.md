---
name: drive-nemo-frontier
description: Run a whole Nemo performance session on your own, from reading the numbers to merged changes, without asking the maintainer to run anything. Use whenever the maintainer hands over the push toward 50 ms and steps back - "push the frontier", "go make it faster", "keep hill-climbing", "run a performance session", "work on latency while I'm away", "what's next for performance, and do it" - and whenever you are about to tell them to run a benchmark, a report or a frontier.py command themselves. You run it.
---

# Drive Nemo's frontier yourself

The maintainer wants dictation to reach 50 ms after Stop and does not want to
operate the tools that get it there. Their words: "I don't want to run any of
those skills myself. This should be entirely agent driven." So this skill is
about who does the work. You do: you read the numbers, choose the ideas, run
the benchmarks, write the code, and ship what holds up. They hear about
results and make the few decisions that are theirs.

[push-nemo-frontier](../push-nemo-frontier/SKILL.md) says how to choose and
judge an idea, and [fast-benchmark-nemo](../fast-benchmark-nemo/SKILL.md) how to
measure one. Read both at the start of a session. This skill is how to run them
unattended. Run commands from the repository root.

## Never hand the maintainer a command

If a step can be done with the tools you have, do it and report what it showed.
A reply that says "run this and tell me what you see" has given them the job
back. The exceptions are real: something only a person can do (dictate into the
microphone, grant a macOS permission), and the decisions listed below. For
those, say exactly what you need and carry on with everything that does not
depend on it.

## What you may do without asking

This is the maintainer's standing policy for a frontier session. It holds
unless they say otherwise in the conversation.

| Do it | Ask first |
| --- | --- |
| Read the dictation log through `telemetry-report.py` | Install the app, or quit, restart or reconfigure the installed one |
| Run the silent benchmarks and scratch experiments | Keep any change that alters a transcript |
| Propose, attach and close ideas with `frontier.py` | Keep a change that costs the person something new: memory held, power drawn, a changed default |
| Edit code, tests and docs on a branch | Download or install tools |
| Open a pull request for each kept idea, and merge it once `cargo xtask check` and the Python tests pass | Anything that uses the microphone, speaker, clipboard or keystrokes |
| Record dropped ideas with their numbers | Delete data, or touch another session's processes |

An "ask first" item does not stop the session. Park the idea as open with
`--needs`, say so in the report, and take the next one.

## A session

1. **Orient, in five minutes.** Sync `main`. Run `uv run --no-project
   scripts/telemetry-report.py --by build` and `uv run scripts/frontier.py
   status`. Check whether `main` is ahead of the installed build: a build that
   is not installed has no field numbers yet. Write the budget table.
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
4. **Run the inner loop yourself**: screen, confirm, real time, attaching each
   run. Follow what `attach` says, including when it says to drop the idea.
5. **Ship or drop.** A kept idea gets tests, docs, a pull request and a merge,
   then `frontier.py close`. A dropped one gets `close ... dropped --why`.
6. **Go again** until a stop rule below applies.

Use the quick screen or a replay of the affected clips for each edit. After
a promising screen, aim for a decision in about five minutes when an eligible
same-session baseline is available. A single paced typical arm can answer
p95 and p99, and a faster guard replay can check exact text. State the reused
baseline, replay order, sample sizes and pacing. Run any additional arms the
maintainer requests, and give the timing estimate before starting them.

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

## When to stop

- Three ideas in a row dropped with no measurable gain: the cheap ideas are
  used up. Stop and say which structural idea is next and what it would take.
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
Stop to paste today: <field p50 / p95 / p99, n> on build <id>; benchmark <p50 / p95>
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

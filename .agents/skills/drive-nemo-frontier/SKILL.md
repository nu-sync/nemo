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
3. **Pick the idea with the most to give** by the rules in
   push-nemo-frontier, and record it with a prediction.
4. **Run the inner loop yourself**: screen, confirm, real time, attaching each
   run. Follow what `attach` says, including when it says to drop the idea.
5. **Ship or drop.** A kept idea gets tests, docs, a pull request and a merge,
   then `frontier.py close`. A dropped one gets `close ... dropped --why`.
6. **Go again** until a stop rule below applies.

Keep the maintainer's pace in mind: an answer on each idea within about ten
minutes, and no hour-long validation without saying so. Every confirmed gain
counts, even 1%.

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

Lead with the outcome. They were not watching, so write it for someone
arriving cold.

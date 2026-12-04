---
name: continuous-hill-climbing
description: Start or resume an autonomous Nemo performance session while the maintainer uses the app. Use live evidence to choose, implement and test improvements across capture, Nemo Fast, delivery, reliability and resource use. Keep improving the slow tail after the 50 ms goal holds.
---

# Improve Nemo while the maintainer keeps dictating

Run the experiments yourself. A bare `$continuous-hill-climbing` resumes local
work for up to one hour. Honor a requested duration, focus or stopping condition.
For a timed session, keep choosing useful work while time remains. Reserve time
for cleanup and handoff. For “overnight”, state the assumed local end time.
A new invocation can pick up where this one ends.

Read the [dictation spec](../../../docs/dictation-spec.md) and
[performance mapping](../../../docs/performance-mapping.md). Follow the
[repository approval rules](../../../AGENTS.md). The maintainer likes how Nemo
works today. Preserve that experience.

## Find what matters now

Read the last local handoff (below) and check which changes actually reached the
installed app. Use [ordinary dictations](../read-nemo-telemetry/SKILL.md) and
[performance history](../../../docs/performance.md) to choose the next question.
Start with Nemo Fast and the whole interaction. Follow the evidence into any
component. If field data is sparse, use isolated replay and label the uncertainty.

- For 5–15 s recordings, track live Stop to automatic paste dispatch at p50,
  p95 and p99, sample count and share over 50 ms. Separate builds, routes and
  outcomes. Some logs count clipboard-only success as delivered. Say when
  dispatch is uncertain. Inspect individual misses, including time between stages.
- Work on unmet goals first. Once all three percentiles reliably meet 50 ms,
  preserve them and reduce the frequency and severity of remaining delays.
  Look beyond typical clips at abrupt endings, long speech, cold starts and retries.
- Watch for lost words, duplicate delivery, failures, slow microphone opening
  and slow return to ready. Consider energy during speech, peak memory and idle
  cost. Choose by impact and frequency. Improve measurement when it would
  change the decision.

## Keep the daily app available

Use a separate checkout or snapshot, build outputs, app bundle and data directory.
Preserve uncommitted work when choosing the control. Set absolute `NEMO_APP_PATH`
and `NEMO_DATA_DIR` for test processes only. Replay saved speech silently.
Keep opted-in recordings and their results private. Leave the installed process,
settings, microphone, speakers, focus, shortcuts and clipboard alone.

Use the [idle guard](scripts/while_idle.py) for competing benchmark work on the
daily Mac. From the repo root, wrap the entire comparison, including cleanup.

```sh
guard=.agents/skills/continuous-hill-climbing/scripts/while_idle.py
uv run --no-project "$guard" screen -- COMMAND ARGS...
uv run --no-project "$guard" checkpoint --reason qualification --seconds 900 -- COMMAND ARGS...
```

Replace `scripts/frontier_budget.py` in existing examples with the guard. It
invokes that supervisor itself. If a clean worktree lacks the skill, use the
guard's absolute path in the primary checkout. An ordinary built candidate
gets 60 seconds total across visits and retries. Budget longer qualification,
regression diagnosis or promotion explicitly within the session. Treat timeout,
overlap and interrupted trials as inconclusive. Repeat cleanly when feasible.
Exit 75 from the guard invalidates the visit even if the inner command succeeded.
Exit 124 means the budget expired. Use foreground commands that clean up on
interruption. Verify separately grouped helpers retired before resuming.
For a custom live data directory pass `--live-data-dir PATH` before the mode.

Polling can miss brief activity and the GPU and memory are shared. Check for
overlap in the log, serialize heavy work and defer it under pressure. If live
activity cannot be observed, work on analysis, tests or instrumentation instead.

## Test an improvement and decide

Pick a measurable hypothesis, predict the effect and run the cheapest useful
comparison with an affected case and a regression check. Implement promising
changes. Revisit the evidence after each decision and continue with the best
remaining opportunity. Follow the [measurement guide](references/measurement.md) for the
actual route. Keep the same model, recordings, Stop boundaries and settings
unless a setting is the variable. Revisit rejected ideas only with new evidence.

Confirm gains against a matched control, including independent cases and both
visit orders where timing matters. Check the combined candidate if stacking
changes. Protect the median and both tails. A noisy or incomplete comparison
stays provisional. Compare exact raw and formatted text on the frozen corpus,
score word errors against human references and exercise affected spec cases.
Any changed transcript needs the maintainer's decision.

Keep qualified changes locally for review. Park decisions requiring approval
and continue independent work. Never infer permission to commit, publish, merge,
install or change the daily app from a successful test. Distinguish replay gains,
authorized live checks and results actually observed on the installed build.

## Leave the next session a starting point

Use `artifacts/performance/hill-climbing/` in the primary checkout (first entry
of `git worktree list`) across worktrees. Create it on first use. Keep private
evidence there, outside version control.

- Append each decision to `experiments.md` as you go. Include the hypothesis,
  control and candidate identities, commands, results, costs and evidence path.
  Record advances, drops and inconclusive attempts. Preserve the reproducible
  patch or working directory for pending candidates.
- Refresh `current.md` with installed versus tested baselines, outstanding
  checks, pending decisions and the strongest next question. Verify saved paths
  on resume. Keep previous evidence when the baseline changes.

Stop early if only blocked or uninformative work remains. Retire only your own
workers. Report what improved, what remains uncertain, where to resume and any
decision needed. See the [reporting example](references/benchmarks.md).

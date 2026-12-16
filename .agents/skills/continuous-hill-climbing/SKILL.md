---
name: continuous-hill-climbing
description: >-
  Start or resume an autonomous Nemo performance session on the Cohere
  Transcribe 2 streaming MLX engine. Supports safe local-only interactive runs
  (default) and explicitly authorized overnight autopilot loops with automated
  qualification and rollback-protected installs. Don't use for one-off log
  reads (use read-nemo-telemetry) or live acoustic checks (use verify-nemo).
---

# Continuous hill-climbing for Nemo

Improve Stop-to-paste latency, slow tails, reliability, memory, and energy on
**Cohere Transcribe 2 (2B)** (`engine/` + Rust workspace) while keeping the
daily `Nemo.app` safe and available.

Read the [dictation spec](../../../docs/dictation-spec.md),
[performance mapping](../../../docs/performance-mapping.md),
[Cohere Transcribe 2 engine docs](../../../docs/cohere-transcribe-2-prototype.md),
[Metal & MLX kernel optimization guide](../optimize-metal-kernels/SKILL.md),
and [repository approval rules](../../../AGENTS.md).

## Autonomous Ownership (Default)

The agent owns the code, skill, benchmark harness, and end-to-end performance outcomes for Nemo:
- **Act autonomously without waiting for approval:** commit cleanly, open PRs (`pr-body.sh`), squash-merge wins to `main`, fast-forward `main`, and install via `.agents/skills/use-mbx/scripts/xtask install --verify-or-rollback`.
- **Pause the live app safely during GPU benchmarks:** use `while_idle.py --preempt-live` (acquires a crash-safe PID+TTL pause lease on `~/Applications/Nemo.app` and resumes automatically on exit).
  If Nemo is already closed on macOS, use `while_idle.py --require-stopped`. It checks the existing daemon lock and socket without launching the app. Discard the visit on exit 75 if Nemo opens during the run.
- **Guardrails that still hold:**
  - Always pass `.agents/skills/use-mbx/scripts/xtask check --require-mlx` before merging.
  - Never regress WER or tail latency; report Joules and any transcript diffs transparently in PR bodies and `experiments.md`.
  - If `xtask install --verify-or-rollback` triggers a rollback, halt auto-installing for the rest of the session and record the incident in `current.md`.
  - Never force-push, touch signing keys/keychain, or publish private recordings, private transcripts, or local `/Users/...` paths.
  - Only park locally without merging if the user explicitly asks for dry-run / review-only mode.

## The 5-stage monotonic ratchet loop

```mermaid
flowchart TD
    S1["1. Observe, Roofline & Rank: telemetry + $optimize-metal-kernels bound/IR"] --> S2["2. Hypothesize & Implement: fresh worktree + cold-SLC microbench"]
    S2 --> S3["3. Fast Screen (<60s): xtask check --require-mlx + qualify --mode screen"]
    S3 -->|"REJECT / fail"| R1["Discard worktree, log REJECT"]
    S3 -->|"INCONCLUSIVE / exit 75"| I1["Retry once if transient; else defer to CPU work"]
    S3 -->|"Screen pass"| S4["4. Full Qualification (~15-20m): while_idle + qualify --mode full"]
    S4 -->|"REJECT (exit 1)"| R2["Discard worktree, log REJECT"]
    S4 -->|"INCONCLUSIVE (exit 2)"| I2["Retry once if transient; else defer"]
    S4 -->|"PASS_NEEDS_REVIEW (exit 0)"| D1["Interactive: park locally / Autopilot: open Draft PR"]
    S4 -->|"PASS_EXACT (exit 0)"| P1{"Mode?"}
    P1 -->|"Interactive"| P2["Park locally for review"]
    P1 -->|"Autopilot"| P3["PR (pr-body.sh) -> squash-merge -> ff main"]
    P3 --> P4["xtask install --verify-or-rollback"]
    P4 -->|"Health gate PASS"| S1
    P4 -->|"Rollback triggered"| H1["Halt auto-install for night; park future winners as PRs"]
    R1 --> S1
    R2 --> S1
    D1 --> S1
```

### Stage 1 — Observe & Rank
1. Read `artifacts/performance/hill-climbing/current.md` and recent entries in
   `experiments.md` (in the primary checkout: first line of `git worktree list`).
2. Check installed identity and live dictations via
   [read-nemo-telemetry](../read-nemo-telemetry/SKILL.md):
   ```sh
   "$HOME/Applications/Nemo.app/Contents/MacOS/nemo" identity
   uv run --no-project scripts/telemetry-report.py --by build
   ```
3. **Mandatory GPU Speed-of-Light & IR gate (`$optimize-metal-kernels`):**
   Before creating a worktree for any inference, kernel, or MLX dispatch
   hypothesis, load [optimize-metal-kernels](../optimize-metal-kernels/SKILL.md),
   compute the Speed-of-Light floor (`max(DRAM_bytes/BW, FLOPs/C_peak)`), and
   verify library fusion/dispatch with `mx.export_to_dot` or Metal profiling.
   Reject any idea whose theoretical ceiling is `< 1 ms` end-to-end without
   writing code.
4. Pick the highest-leverage untested hypothesis from the orthogonal backlog
   (full details in [autopilot reference](references/autopilot.md)):
   1. **Tail latency & dispatch** (Metal NAX kernels, hidden MLX runtime flags, `mx.compile`, exact dispatch cuts)
   2. **Preview GPU energy & duty cycle**
   3. **Cold start & `microphone_start_ms`**
   4. **Memory & idle cost**
   5. **Measurement & test fidelity**
5. Never retry a `REJECT`ed idea from `experiments.md` without new evidence.
   In particular, bidirectional cached-prefix encoder windowing was already
   evaluated and `REJECT`ed on `d16fbbc` (see
   [encoder windowing postmortem](../../../docs/next-optimization-encoder-windowing.md)).

### Stage 2 — Hypothesize & Implement
- Implement **one focused hypothesis** per fresh isolated `git worktree`
  branched from current `main`, with its own build target (use
  [mbx](../use-mbx/SKILL.md) locally when available) and temporary absolute
  `NEMO_APP_PATH` and `NEMO_DATA_DIR` for test processes only.
- For GPU kernel, fusion, or MLX runtime-flag hypotheses, follow
  [optimize-metal-kernels](../optimize-metal-kernels/SKILL.md): verify edge-case
  correctness and run an interleaved **read-only `> 128 MB` SLC-evicting**
  isolated microbenchmark before spending GPU qualification budget.
- On multi-hour sessions, delegate each hypothesis to a **fresh subagent or
  worker** so coordinator context stays lean across the full run.

### Stage 3 — Fast Screen (< 60 s)
1. Run full Rust + locked MLX Python tests (Apple Silicon macOS):
   ```sh
   .agents/skills/use-mbx/scripts/xtask check --require-mlx
   ```
   (Use `cargo xtask check --require-mlx` if `mbx` is unavailable; `--skip-mlx`
   exists only for non-Apple-Silicon hosts.)
2. Run the idle-guarded screen via `scripts/qualify-candidate.py` (pass
   `--skip-tests` when `xtask check --require-mlx` just ran so locked
   `engine/tests` do not consume the 60 s screen budget):
   ```sh
   guard=.agents/skills/continuous-hill-climbing/scripts/while_idle.py
   uv run --no-project "$guard" screen -- \
     uv run --no-project scripts/qualify-candidate.py \
       --control-dir <control-dir> --candidate-dir <candidate-dir> \
       --mode screen --skip-tests --allow-battery --output <screen.json>
   ```
3. Kill losers immediately: remove the worktree and append `REJECT` to
   `experiments.md`.

### Stage 4 — Full Qualification (~15–20 min)
Run the idle-guarded deterministic judge (`n=24` paired ABBA `stop-workload`
normal ~7.5 min + abrupt 50 ms ~7.5 min, two paced human-speech panels of 8 clips,
unpaced `n=150` LibriSpeech-150 ~2 min for word errors only, peak RAM, SoC GPU+DRAM Joules, and host guardrails):

```sh
guard=.agents/skills/continuous-hill-climbing/scripts/while_idle.py
uv run --no-project "$guard" checkpoint --reason qualification --seconds 1800 -- \
  uv run --no-project scripts/qualify-candidate.py \
    --control-dir <control-dir> --candidate-dir <candidate-dir> \
    --mode full --allow-battery --output <qualify.json> --markdown-out <qualify.md>
```

Pass `--declared-default-change` whenever a default setting or mode changes.
**Let `scripts/qualify-candidate.py` — never self-judgment — emit the verdict:**

- `PASS_EXACT` (exit `0`): 100% raw & formatted transcript match on
  `stop-workload` + LibriSpeech-150, 95% CI excludes zero on target metric,
  zero regression at p50/p95/p99, at most +32 MiB RAM, all tests green. Higher Joules is
  acceptable for faster performance (still report Joules in tables).
- `PASS_NEEDS_REVIEW` (exit `0`): wins without tail regression, but has `>=1`
  transcript diff with no added word errors, a changed default, or `>+32 MiB` RAM.
- `REJECT` (exit `1`): test failure, any added word error, tail regression, a
  paced p50, p95 or p99 over 50 ms, or more than 38 GiB of memory.
- `INCONCLUSIVE` (exit `2`): thermal throttling, GPU contention,
  idle-guard exit `75`, or noisy CI crossing zero.

### Stage 5 — Ratchet & Ship
- `PASS_EXACT` (or `PASS_NEEDS_REVIEW` when WER improves or holds neutral with no tail/RAM regression) -> Commit cleanly, open a PR using the judge's `--markdown-out` table verified by `pr-body.sh` (see [benchmarks](references/benchmarks.md) — zero local paths or private recordings), squash-merge to `main`, fast-forward local `main`, and install with automatic rollback protection:
  ```sh
  .agents/skills/use-mbx/scripts/xtask install --verify-or-rollback
  ```
  If a rollback triggers, **halt auto-installing for the rest of the session**, park remaining winners as PRs, and record the incident in `current.md`.
- `REJECT` -> Discard the worktree and log why in `experiments.md`.
- `INCONCLUSIVE` -> Retry once if transient (e.g. brief GPU contention or exit `75`), or diagnose harness/measurement bottlenecks (and improve the harness/skill if needed).

## Idle guard & hard guardrails

- Wrap every competing GPU benchmark with [while_idle.py](scripts/while_idle.py)
  (pass `--live-data-dir PATH` before the mode if non-default). Exit `75`
  invalidates the visit even if the inner command exited `0`; exit `124` means
  the budget expired. Never touch the installed app, settings, microphone,
  speakers, focus, shortcuts, or clipboard outside `xtask install --verify-or-rollback`.
- **Time budget & wind-down:** Honor the requested duration/end time and
  reserve the **final 15 minutes** to prune dead worktrees, retire subagents,
  verify `main` is clean, and write the morning handoff in `current.md`.
- **Circuit breakers:**
  1. **Rollback halt:** Any install rollback stops auto-installing for the rest
     of the session (keep ratcheting via PRs only).
  2. **Thermal throttling:** Pause GPU qualification and pivot to CPU-only work
     (tests, telemetry analysis, instrumentation, code prep). Battery power is
     allowed (`--allow-battery`).
  3. **Consecutive failures:** Stop looping after **3 consecutive failed
     hypotheses** or when only blocked/uninformative work remains.
  4. **Never** force-push, touch signing keys/keychain, or publish private
     recordings, private transcripts, or local `/Users/...` paths.

## Persistent handoff (`artifacts/performance/hill-climbing/`)

Store all session state in `artifacts/performance/hill-climbing/` inside the
primary checkout (outside version control):

- Append every attempt to `experiments.md` (hypothesis, control/candidate SHAs,
  commands, judge verdict & metrics, evidence paths).
- Refresh `current.md` with installed vs. tested baselines, merged PRs, Draft
  PRs awaiting review, any rollback incidents, and the strongest next question.

## Example overnight invocation

```text
/goal Run $continuous-hill-climbing in Overnight Autopilot mode for 10 hours
(until 08:00 local time) while I sleep. You are explicitly authorized to commit,
open PRs, squash-merge PASS_EXACT winners to main, and run
`.agents/skills/use-mbx/scripts/xtask install --verify-or-rollback` after each
merged win. Open Draft PRs for PASS_NEEDS_REVIEW candidates without merging or
installing. Reserve the final 15 minutes for cleanup and a morning handoff in
artifacts/performance/hill-climbing/current.md.
```

## References

- Read [Metal & MLX kernel optimization guide](../optimize-metal-kernels/SKILL.md)
  **before** selecting, profiling, or implementing any GPU/MLX/Metal hypothesis
  (Speed-of-Light roofline gate, IR inspection, GPU counters, read-only SLC
  eviction, and audited `mlx==0.32.4` flags).
- Read [autopilot runbook](references/autopilot.md) before starting an
  Overnight Autopilot session (idea backlog, judge verdict matrix, rollback
  health gates, subagent/worktree hygiene, and morning handoff format).
- Read [measurement guide](references/measurement.md) when choosing what to
  measure, diagnosing live telemetry vs. replay, or profiling Cohere Transcribe 2.
- Use [measure-experiment-cycle](../measure-experiment-cycle/SKILL.md) to time how long
  each hypothesis takes from selection to verdict.
- Read [benchmark PR format](references/benchmarks.md) before opening a PR or
  Draft PR (`--markdown-out`, `pr-body.sh` checks, and required tables).

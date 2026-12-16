# Overnight Autopilot Runbook

Read this reference when running `$continuous-hill-climbing` in explicitly
authorized **Overnight Autopilot Mode**.

## Orthogonal idea backlog

Paced replay already clears 50 ms: `stop-workload` abrupt endings ran at
**20.0 / 27.2 / 28.0 ms** (p50/p95/p99, `n=24`) after `10717cd`. Live dictation does
not: 48 of 81 pastes between 5 and 15 seconds took longer. Read
[current results](../../../../docs/instant-dictation-results.md) and `current.md`, then pick
the highest-leverage untested hypothesis from live telemetry and these tracks:

**Mandatory gate:** For any Track 1 GPU/engine hypothesis, load
[optimize-metal-kernels](../../optimize-metal-kernels/SKILL.md) first to verify
its Speed-of-Light ceiling (`>= 1 ms` possible end-to-end gain) and check MLX IR
(`mx.export_to_dot`) or Metal captures before creating a worktree.

1. **Tail latency, encoder dispatch, `mx.compile` & Metal kernels**
   - **Command-buffer & hidden MLX runtime flags:** Test
     `MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER`, and
     `MLX_METAL_FAST_SYNCH=1` (alone and alongside `mx.async_eval` Stop
     pipelining) — zero-code runtime levers audited in
     [optimize-metal-kernels](../../optimize-metal-kernels/references/metal-profiling-and-mlx-flags.md).
   - **Encoder NAX kernel & fusion audit (`cohere_kernels.py`, `cohere_v2.py`):**
     Audit the separate `quantize_activations_row_i8` step that remains at 64–96
     frames, `nax_quant_swiglu` dual-accumulator occupancy, and `m_off`
     tile overlap / low TG-per-core at `M=97..128` using `.gputrace` counters
     and read-only SLC-evicting microbenchmarks.
   - **Tile-bucketed `mx.compile` on `EncoderLayer`:** Verify via
     `mx.export_to_dot` and `Metal System Trace` that opaque
     `mx.fast.metal_kernel` nodes do not fragment graphs or underperform
     lighter `mx.async_eval` / `MLX_MAX_OPS_PER_BUFFER` tuning.
2. **Preview GPU energy & duty cycle**
   - Adaptive preview cadence, early pause settling, or eliminating redundant
     rolling preview passes while preserving exact Stop transcripts and `<50 ms`
     tails.
3. **Cold start & `microphone_start_ms`**
   - Faster lazy warmup, reduced `warm_ms` / tile-bucket priming latency, or
     lower audio-capture startup delay without touching the UI thread.
4. **Memory & idle cost**
   - Lower peak `phys_footprint` / resident RAM, cleaner buffer-cache limits,
     or faster idle cleanup without hurting warm-start rates.
5. **Measurement & test fidelity**
   - Deterministic regression tests, better stage telemetry, or tighter harness
     signal when measurement gaps block confident decisions.

### Known rejected ideas (do not retry without new evidence)

- **Bidirectional cached-prefix + trailing-overlap encoder windowing**
  (evaluated and `REJECT`ed on `d16fbbc`): failed LibriSpeech-150 accuracy by
  12x–588x (`+0.59 to +29.39 pp` WER) due to 48-layer bidirectional
  self-attention seam shifts while saving only `-1.13 ms` p50 (not significant).
  See [encoder windowing postmortem](../../../../docs/next-optimization-encoder-windowing.md).
- **Incremental cross-attention KV cache append (de-prioritized by roofline):**
  `compute_cross_kv` already stacks all 8 layers into one `16.8 MB`
  `cross_kv_mega` GEMM (`0.032 ms` Speed-of-Light floor, `< 0.3 ms` ceiling on
  M5 Max). Do not spend overnight iterations here while the 48-layer encoder
  sits `~3.6–4.6x` above its `~4.4–5.3 ms` Speed-of-Light floor.

- **Kernel ideas rejected on `10717cd`** (details in `experiments.md`):

  | Idea | Result |
  | --- | --- |
  | Fused RMS norm with INT8 output | Less than 0.3 ms possible |
  | Split SwiGLU-to-INT8 path at 32–96 frames | 0.60–1.77 ms slower |
  | SwiGLU with `KS=1` | 0.42 ms slower |
  | `64x128` and `32x128` gate/up tiles | 0.36–1.36 ms slower |
  | `mixed_a8` encoder | +0.057 pp word errors |
  | 4-bit weights, group size 64 | +0.085 pp word errors |

- **Scheduling ideas rejected on the previous engine, November 2026.** They
  concern the GPU and the schedule more than the model, so expect the same
  result until measured: short GPU pulses to hold the top clock, an unconditional
  GPU wake at Stop (10% slower), two warm streams at once (about 6x slower), and
  discarding drafts made in an early pause (p95 7.5 ms faster, p99 11.1 ms slower).
- **Worked on the previous engine, not measured on Cohere:** continuous small GPU work
  from the first audio to Stop. Requests took 9.4% less time and p95 fell 11.0%, for
  about 9 W while recording. See
  [the GPU clock](../../../../docs/performance.md#the-gpu-clock-also-drops-when-idle).

## Deterministic qualification judge (`scripts/qualify-candidate.py`)

Always let `scripts/qualify-candidate.py` — never manual eye-balling — issue
the verdict.

```sh
uv run --no-project scripts/qualify-candidate.py \
  --control-dir <path> \
  --candidate-dir <path> \
  --mode <screen|full> \
  --output <result.json> \
  [--markdown-out <summary.md>] \
  [--declared-default-change]
```

Wrap both modes with [while_idle.py](../scripts/while_idle.py):
- **Screen (< 60 s):** `uv run --no-project "$guard" screen -- uv run --no-project scripts/qualify-candidate.py ... --mode screen --skip-tests --output <screen.json>` (pass `--skip-tests` when `xtask check --require-mlx` just ran)
- **Full (~15–20 min: ~7.5 min normal + ~7.5 min abrupt-50 ms + ~2 min LS-150):** `uv run --no-project "$guard" checkpoint --reason qualification --seconds 1800 -- uv run --no-project scripts/qualify-candidate.py ... --mode full --output <qualify.json> --markdown-out <qualify.md>`

The judge checks thermal state and GPU contention. It runs paired ABBA
`stop-workload` (`n=24` normal pauses + `n=24` abrupt 50 ms endings), two paced
human-speech panels of 8 clips, and unpaced LibriSpeech-150 (`n=150`) for word
errors. Battery power is allowed unless you pass `--require-ac-power`.

| Verdict | Exit | Criteria | Autopilot action |
| --- | ---: | --- | --- |
| `PASS_EXACT` | `0` | 100% raw & formatted transcript match on `stop-workload` + LibriSpeech-150; 95% CI excludes zero on target metric; zero regression at p50/p95/p99; at most +32 MiB RAM; all tests green | Open PR with `--markdown-out` (verified via `pr-body.sh`), squash-merge, ff `main`, run `xtask install --verify-or-rollback` |
| `PASS_NEEDS_REVIEW` | `0` | Wins without tail regression, but has `>=1` transcript diff with no added word errors, `--declared-default-change`, or `>+32 MiB` RAM. Report Joules, but they do not change the verdict | Open **Draft PR** listing every differing transcript, changed default, or RAM/energy table; do **not** merge or install |
| `REJECT` | `1` | Test failure, any added word error, tail regression, a paced p50, p95 or p99 over 50 ms, or over 38 GiB | Discard worktree; append `REJECT` + reason to `experiments.md` |
| `INCONCLUSIVE` | `2` | Thermal throttling, GPU contention, idle-guard exit `75`, or noisy CI crossing zero | Retry once if transient; otherwise defer GPU run and switch to CPU/analysis work |

## Safe install & rollback gate (`xtask install --verify-or-rollback`)

After fast-forwarding local `main` to a merged `PASS_EXACT` PR, run:

```sh
.agents/skills/use-mbx/scripts/xtask install --verify-or-rollback
```

What the command enforces automatically:
1. Snapshots the existing `~/Applications/Nemo.app`.
2. Installs the new `Nemo.app` build from `main`.
3. Runs the automated post-install health gate:
   - valid `codesign`
   - matching build SHA (`nemo identity`)
   - `sandbox: true`
   - `engine_loaded: true`
   - `model_ready: true`
   - `accessibility_ready: true`
   - `paste_ready: true`
   - `relaunch_required_for_paste: false`
   - self-confined `nemo transcribe --json` exact match
4. If **any** gate fails, automatically restores and relaunches the snapshotted
   backup `Nemo.app` and exits non-zero.

**Rollback circuit breaker:** If a rollback ever occurs, immediately stop
auto-installing for the remainder of the session. Record the failing gate,
commit SHA, and restored backup identity in `current.md`. You may continue the
loop by opening PRs for subsequent `PASS_EXACT` winners without installing them.

## Long-session isolation & hygiene

- **One hypothesis per worktree:** Create a fresh `git worktree` from `main`
  for each experiment and build through [mbx](../../use-mbx/SKILL.md) with a
  worktree-local target directory so worktrees never clobber one another.
- **Fresh subagent per hypothesis:** On multi-hour runs, spawn a fresh
  subagent/worker per hypothesis with the exact hypothesis, control SHA, and
  required checks. Retire it as soon as its worktree is merged, parked, or
  discarded so context never degrades over 10 hours.
- **Test gate:** Always run `.agents/skills/use-mbx/scripts/xtask check --require-mlx`
  (automatically includes locked MLX `engine/tests` on Apple Silicon macOS)
  before spending GPU budget on `qualify-candidate.py`.
- **Circuit breakers:**
  - Stop auto-installing after any rollback.
  - On thermal throttling, pause GPU qualification and work on
    CPU-only tasks (unit tests, telemetry analysis, instrumentation, cleanups).
  - Stop looping after **3 consecutive failed hypotheses** or when only blocked
    or low-signal work remains.
  - Never force-push, alter signing identities/entitlements, or leak private
    audio/transcripts/local paths.

## Final 15-minute wind-down & morning handoff

With 15 minutes remaining (or when a circuit breaker trips):
1. Do not start a new qualification run.
2. Retire all active subagents/workers and prune discarded scratch worktrees.
3. Confirm `main` in the primary checkout is clean and matches the latest
   merged SHA (and report whether `~/Applications/Nemo.app` matches it or was
   halted after a rollback).
4. Rewrite `artifacts/performance/hill-climbing/current.md` with:
   - Session window, starting `main` SHA -> ending `main` SHA, installed app SHA
   - Table of merged `PASS_EXACT` PRs (with p50/p95/p99, WER, RAM, Joules deltas)
   - Links to `PASS_NEEDS_REVIEW` Draft PRs awaiting morning decision
   - Summary of `REJECT`ed / `INCONCLUSIVE` attempts (pointing to `experiments.md`)
   - Any rollback or host-pressure incidents
   - Strongest next hypothesis for the next session

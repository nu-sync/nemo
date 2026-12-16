# Choose a measurement that covers the change

Use measurements matched to **Cohere Transcribe 2 (2B)** (`engine/` + Rust
workspace) and the actual stage you changed.

| Question | Starting point |
| --- | --- |
| Is a GPU kernel near hardware Speed-of-Light, or silently falling back / stalled in Metal? | Load [optimize-metal-kernels](../../optimize-metal-kernels/SKILL.md): check Speed-of-Light roofline, inspect MLX IR (`mx.export_to_dot`), capture `Metal System Trace` / `.gputrace`, and benchmark with read-only `> 128 MB` SLC eviction before changing code. |
| Where does a live delay occur? | Match `$HOME/Applications/Nemo.app/Contents/MacOS/nemo identity` to `uv run --no-project scripts/telemetry-report.py --by build` and `--tail` ([read-nemo-telemetry](../../read-nemo-telemetry/SKILL.md)). Trace one slow dictation and a nearby normal one from capture to delivery. |
| Does an engine or daemon change pass correctness + fast screen? | Run `.agents/skills/use-mbx/scripts/xtask check --require-mlx` (Rust workspace + locked MLX `engine/tests`), then wrap `scripts/qualify-candidate.py --mode screen` with [while_idle.py](../scripts/while_idle.py) (`screen`, 60 s budget). |
| Does a candidate qualify on latency, accuracy, RAM, and energy? | Wrap `scripts/qualify-candidate.py --mode full` with `while_idle.py checkpoint --reason qualification --seconds 1800` (host guardrails + paired ABBA `stop-workload` `n=24` normal & abrupt 50 ms + LibriSpeech-150 `n=150` + peak `phys_footprint` + SoC GPU+DRAM Joules). |
| Did capture, cancellation, or delivery improve? | Exercise the Rust app state transitions and controlled failure tests (`xtask check --require-mlx`). With explicit live authorization use [verify-nemo](../../verify-nemo/SKILL.md) and the [scratch editor](../../operate-nemo/SKILL.md#verify-stop-to-paste-in-a-scratch-editor). Keep pending live checks visible. |
| Is a newly installed `Nemo.app` healthy? | Use `.agents/skills/use-mbx/scripts/xtask install --verify-or-rollback` (runs `codesign`, build SHA, `sandbox: true`, `engine_loaded: true`, `model_ready: true`, `accessibility_ready: true`, `paste_ready: true`, `relaunch_required_for_paste: false`, and self-confined `nemo transcribe --json` exact match, rolling back automatically on failure). |

## Keep comparisons honest

- **Measure the actual interval.** Paced replay (`nemo-replay` inside
  `scripts/qualify-candidate.py`) ends at formatted text; it does not establish
  clipboard write, Cmd+V dispatch, or visible insertion. If the engine finishes
  early (`encode_ms` + `score_ms` small) but live `stop_to_dispatch_ms` is late,
  measure the event-loop and delivery handoff ([delivery latency](../../../../docs/delivery-latency.md))
  rather than tuning inference.
- **Separate stages inside Stop.** Distinguish `pending_ms` (waiting on a
  running rolling preview), `encode_ms` (48-layer FastConformer), `score_ms`
  (`verify_and_continue` + tail decode), and `delivery_ms`. Confirm `Decision`
  counts (`speaker` fast-accept vs. `score`) in both arms.
- **Verify identical controls.** Run control and candidate from separate
  isolated worktrees/bundles with matching model files (`models/manifest.json`,
  `cohere-transcribe-2`), settings (`clean_transcript`), audio inputs, and Stop
  boundaries. Use original 48 kHz recordings once through capture resampling.
  Re-measure uninstrumented timings after profiling.
- **Avoid SLC-warm microbenchmark bias.** One Cohere encoder layer (`41 MB`)
  fits in Apple Silicon SLC while 48 layers (`1.97 GB`) stream cold from DRAM.
  In isolated kernel/layer benches, evict SLC with a **read-only** reduction
  over a `> 128 MB` buffer before each timed sample—never write-evict (dirty
  writebacks pollute DRAM counters). See
  [optimize-metal-kernels](../../optimize-metal-kernels/references/metal-profiling-and-mlx-flags.md).
- **Protect accuracy beyond aggregate WER.** An unchanged aggregate WER can
  still hide a changed name, number, punctuation mark, or dropped ending.
  Always inspect exact raw and formatted match counts on both `stop-workload`
  and LibriSpeech-150; any transcript diff (`>=1`) prevents `PASS_EXACT` and
  routes to `PASS_NEEDS_REVIEW`. Any added word error is a `REJECT`.
- **Keep tails, cold starts, and contention visible.** Report p50, p95, and p99
  alongside sample counts, 95% confidence intervals, and repeat spread. Keep
  cold starts and long (>20 s / >35 s chunk-split) clips identifiable. Serialize
  GPU benchmarks on one Mac and treat `while_idle.py` exit `75`, budget exit
  `124`, or thermal throttling as `INCONCLUSIVE`. Record the power source.
- **Expect the GPU to slow down.** A sustained benchmark heats the Mac and lowers
  the clock, and an idle GPU needs time to reach full speed. See the
  [lessons in performance history](../../../../docs/performance.md).

## Related references

- [Metal & MLX kernel optimization guide](../../optimize-metal-kernels/SKILL.md)
  for Speed-of-Light roofline gating, zero-GPU IR checks, Metal traces/counters,
  read-only SLC eviction, and audited `mlx==0.32.4` runtime flags.
- [Cohere Transcribe 2 architecture & benchmarks](../../../../docs/cohere-transcribe-2-prototype.md)
  for current engine internals, tile buckets, and baseline numbers.
- [Encoder windowing postmortem](../../../../docs/next-optimization-encoder-windowing.md)
  for why approximate bidirectional windowing failed and which exact follow-ups
  remain open.
- [Benchmarking guide](../../../../docs/benchmarking.md) and
  [dictation spec](../../../../docs/dictation-spec.md#acceptance-checks-for-streaming-changes)
  for corpus definitions, harness mechanics, and streaming acceptance cases.

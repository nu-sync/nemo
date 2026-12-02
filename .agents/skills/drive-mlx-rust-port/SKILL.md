---
name: drive-mlx-rust-port
description: Measure and qualify Nemo's Rust/Metal performance frontier on Apple M5 Max. Use for native target scoring, GPU waits, field-shaped latency, exactness against stock MLX, and rollout decisions.
---

# Drive Nemo's opt-in Rust/Metal profile

Aim for about 50 ms from Stop to paste dispatch at the median of 5–15 s
dictations, or establish the device limit with measurements. Keep p95 and p99
healthy and preserve exact output. Use NVIDIA Nemotron 3.5 Transcribe 30B-A4B
NVFP4, the pinned tokenizer, and the locked MLX Audio stack with MLX 0.32.4 as
the correctness oracle and product reference.

## Screen a built candidate within 60 seconds

Start the entire foreground check with `uv run --no-project scripts/frontier_budget.py screen -- COMMAND [ARGS...]`.
The command owns warmup, one affected capture, one guard, alternating control and candidate scores, parity checks and the timing decision. For changes to recording-time scheduling, use a short paced recording that exercises the timing. Report advance for a repeatable gain with exact outputs, drop for a mismatch or repeatable regression, and inconclusive for noise or timeout. Exit zero from the wrapper means the command completed successfully; read the comparison for the performance decision.

The runner reserves the last two seconds of the default minute for cleanup. Keep children in the command's process group; a supervisor that creates separate sessions must dispose of them on SIGINT. Avoid daemonizing. The final JSON line on stderr records elapsed time, budget and outcome. Exit 124 indicates deadline exhaustion. For the complete paired replay, wrap the whole visit sequence once, for example:

```sh
uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 900 -- \
  uv run --no-project scripts/rust_frontier_workload.py --output "$new_dir" --profile "$profile" --controller "$controller"
```

## Calibrate the Rust screen budget

Use a 15-second evidence cutoff for comparable warm two-recording first-score screens. It agreed with all 20 full-screen decisions. Keep the 60-second hard ceiling including cleanup. [20-candidate screen calibration](../../../docs/performance.md#20-candidate-screen-calibration)

When the workload, warm state or protocol changes, recalibrate on 20 consecutive real Rust/Metal candidates, including noisy runs and timeouts. Before each run, record the candidate and control revisions, affected recording, guard, and advance/drop rule. Run each comparison once under the ordinary 60-second ceiling and let it finish or time out.

Timestamp completed comparisons from screen start and retain the evidence as each arrives. From that single timeline, record **advance**, **drop**, or **inconclusive** at 15, 20, 30, and 60 seconds using only the evidence available by each cutoff. Carry a completed verdict forward if the screen finishes early. A verified mismatch can justify an immediate drop. Advancing requires exact outputs and a repeatable gain on the affected case with a passing guard.

After 20 candidates, compare each cutoff with the full-screen verdicts. Select the shortest that agrees on at least 19 of 20, never drops a candidate the full screen advances, and saves total wall time after follow-ups. Record actual retry costs, and label estimates for hypothetical retries. Keep 60 seconds if the trial cannot establish a faster choice.

## Start with the qualified profile and field evidence

- Read the [Rust/Metal performance frontier](../../../docs/performance.md#rustmetal-performance-frontier)
  for the research revision, build entry point, latest stock comparison
  and experiments in priority order. Reproduce the research baseline
  before modifying it. Keep its worker identity separate from the qualified
  opt-in control used for promotion.
- Open the [qualified profile guide](../../../docs/rust-metal-verifier.md#use-the-optional-rust-profile).
  Use the sealed replay receipt and launcher to identify the newest qualified
  Rust profile. On the installed app the launcher must be registered before
  choosing **Rust/Metal (Experimental)** in **Dictation settings → Speech
  engine**. The selection takes effect after restarting Nemo. For local
  experiments use the isolated configuration and preserve the verified assets
  at their recorded paths. MLX Audio remains the product default.
- Read ordinary dictations with
  `uv run --no-project scripts/telemetry-report.py --comparison --by profile`.
  `speech_profile` records the configured Settings choice. The
  `runtime_profile` on model load and transcription records the actual
  runtime, including demotion. The Rust/Metal runtime can still use MLX
  for individual stages. Check helper logs for acoustic admission, native
  finals, MLX recovery or bypass, and requests without a draft. Match build,
  recording duration, and cold or warm state before comparing results.
  [Delivery events](../../../docs/delivery-latency.md#timing-events) ·
  [Telemetry workflow](../read-nemo-telemetry/SKILL.md)
- Keep timing boundaries explicit. An ordinary file transcription measures
  its request path. Paced `--replay-recording` measures Stop to formatted
  text on frozen audio. Live `stop_to_dispatch_ms` includes delivery through
  paste dispatch when paste is enabled. Read ordinary user-initiated dictation
  telemetry to check delivery on the maintainer's Mac. Use the
  [installed verification skill](../verify-nemo/SKILL.md) for the applicable
  authorized journeys.

## Work on the largest measured cost

Start with the stages that set the field or paced median and tail. Account
for audio finalization, waits, acoustics, decoding and delivery. Look for a
whole pass to remove or exact work to move before Stop. Compare with
pinned MLX on the same input and checkpoint when tracing a divergence
or investigating a faster upstream path. Check relevant upstream source
and device documentation when it changes the mechanism worth testing.

For the December 1 holdout, compare the first Rust and pinned MLX target
scores on the identical inputs from the 9.310 s and 11.390 s recordings that
finish in one score. Use the 5.010 s and 9.520 s one-repair recordings to
check whether the same cost reaches corrected drafts. Keep input geometry,
timed boundary and greedy IDs with each comparison. Capture diagnostics
separately from ordinary timing.

Expert blocks account for most decoder GPU command time in the measured
Rust traces. Reprofile after a new qualification. Distinguish active packed
weight bytes from physical DRAM traffic and count padded matrix work.
Compare both with same-device bandwidth and BF16 TensorOps references.
Treat any estimate of the device limit as conditional on observed activity,
cache traffic, overlap and the other stages. Establish a limit from
sustained throughput and concurrent end-to-end measurements.
[Experiment archive](../../../docs/rust-metal-experiments.md) ·
[Metal profiling and conditional roofline](references/metal-profiling.md#build-a-comparison-when-counters-are-missing)

Screen credible ideas expected to save more than 0.50 ms at the affected
full-request boundary. Record the shape, predicted milliseconds and
percentage, and cheapest observation that would disprove the hypothesis.
Parallelize independent source research and isolated prototypes where
authorized. Keep timed GPU visits exclusive.

## Decide a warm two-recording screen at 15 seconds

For a built candidate, compare one affected terminal recording and one guard
through EOS in both visit orders. Carry forward a verdict completed within
15 seconds. For a screen still running at 15 seconds, use pairs through
second 13, matching the calibration's cleanup reserve. Require three or
more pairs per case and order for a timing decision. Advance when outputs
are exact and, in each order, the affected median saves over 0.50 ms, at
least two thirds of its pairs improve, and the guard median regresses by
at most 0.50 ms. Drop for a verified mismatch or repeatable regression on
either case. Record an inconclusive result when the evidence cannot decide.
Reopen it only for a specific unresolved question.

Keep the 60-second hard supervisor limit, including its two-second cleanup
reserve. Record supervisor or cleanup failures as inconclusive. The cutoff
agreed with all 20 full-screen decisions on this warm workload. Use paced
replay to qualify the resulting candidate. [20-candidate screen calibration](../../../docs/performance.md#20-candidate-screen-calibration)

## Qualify one change at a time

1. Work in an isolated checkout or snapshot of the baseline under test.
   Preserve in-progress source. Use separate release binaries and build outputs.
   Verify the worker, controller, model, prepared banks and environment
   against the qualified receipt. Check which route actually ran.
2. Use the [expert replay screen](references/metal-profiling.md#run-an-expert-projection-screen)
   for an exact tensor and phase comparison. Compare affected BF16 bytes
   in logical row order, including routed FC1 and FC2 where applicable.
   Then run ordinary resident A/B in both orders with exact pinned greedy
   IDs and acceptance on terminal and rejection captures. For recording,
   idle or residency changes, use paced replay at the affected boundary.
3. Compare the candidate with fresh pinned stock MLX in both visit orders
   on original WAVs. Use the same uninstrumented controller and each engine's
   actual profile. Judge the speech-ending and disjoint holdout cohorts
   separately. Each needs exact raw and formatted text, expected routes, a
   paired median saving strictly above 0.50 ms in each order and no p95 or p99
   regression. Report repeat spread and pooled results alongside the order
   results. If both cohorts pass, run the [24-clip qualification against the
   qualified Rust control](references/metal-profiling.md#qualify-and-promote-a-control)
   in both orders, including the 8.95 s and 10.87 s guards.
4. Run `cargo xtask check` for Rust changes and relevant Python checks
   through uv for helper or harness changes. Seal the qualified opt-in
   control and retain evidence for drops. Report p50, p95 and p99, clip
   and request counts, exact matches, route counts, and the clip setting
   the tail at the measured boundary. [Experiment ledger and receipts](references/metal-profiling.md#keep-the-experiment-ledger)

## Establish field coverage before changing the default

The qualified profile is hybrid. Rust owns recording, preview scheduling,
formatting and delivery. Its acoustic bridge prepares final BF16 audio
and prompt embeddings for admitted sample lengths. The Metal verifier
handles eligible terminal drafts through all 52 decoder blocks and the
vocabulary head. Python/MLX provides recording previews, ordinary
generation, nonterminal recovery, draft embeddings and text rendering.
Cached native recovery and Rust tokenization need their own qualification
before enabling them in the profile. A broader native runtime is a
longer-term path to test one stage at a time.
[Port and rollout contract](../../../RUST-MLX-SPEC.mc) ·
[Preserve exactness when moving a stage](references/metal-profiling.md#preserve-exactness-when-moving-a-stage)

Before a default decision, establish matched improvement over product MLX
in actual Stop-to-dispatch timings and in outcome rates. Include cold
preparation, short recordings without drafts, arbitrary lengths outside the
acoustic bank, and rejected or nonterminal drafts. Exercise native startup
failure, stalls and malformed replies. Verify bounded same-request MLX
recovery where the request remains live, cancellation without stale
delivery, and idle unload of both runtimes. Measure startup, retained and
peak memory, and power on supported hardware. Bring installed defaults,
changed transcripts and user-visible memory or power costs to the
maintainer. Follow the session's authorization for installing, switching
the active profile, live checks, and shipping.

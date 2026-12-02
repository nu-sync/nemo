# Nemo Rust/Metal inference specification

Rust/Metal is the primary performance research track and an optional speech
profile. This specification governs the native verifier and its integration
into Nemo. The [performance frontier](docs/performance.md#rustmetal-performance-frontier)
records the current research candidate, its measured limits and the next
experiment. The [mainline verifier guide](docs/rust-metal-verifier.md)
describes the qualified profile.

## Scope and reference

Target the Apple M5 Max with 128 GiB of unified memory and the
[NVIDIA Nemotron 3.5 Transcribe 30B-A4B NVFP4 profile](models/manifest.json).
Use Nemo's production MLX-Audio path at a recorded Git revision as the
reference. Both arms must start from the same pinned checkpoint, tokenizer,
audio inputs, and dictation formatting settings. Record the digest of the
source profile and the identity of the prepared native bank. Retain the license
notices for any reused MLX code and generated Metal shaders.

The first deliverable is a Rust/Metal **final-draft verifier** within Nemo's
existing dictation flow. MLX supplies the audio and prompt embeddings, preview
draft, and text decoding. Rust owns the target forward pass through all 52
blocks, final normalization, and vocabulary scoring. Native recovery is the
second deliverable. Moving the acoustic encoder, preview generation, or
tokenizer to Rust requires a separate design decision.

Develop on a feature branch in a dedicated worktree. Keep the prepared weights
and run evidence outside Git. Record the candidate and reference revisions for
each experiment.

## Verification contract

The final request takes the complete audio-conditioned prefix and the preview
tokens selected by Nemo's recording controller. The Rust worker loads the
prepared model once per helper lifetime. It checks the device, block layout,
and tensor sizes before reporting ready. The launcher validates that the bank
comes from the active MLX profile.

The prototype's local pipe protocol starts with the worker's four-byte
`NVR1` readiness message. Each request sends little-endian `u32` values for
the number of rows and the number of scored positions, followed by row-major
BF16 embeddings with a width of 2,688. It accepts up to 512 rows and scores
between one and the number of input rows. The reply contains one little-endian
`u32` greedy token ID per scored position, in causal order. Logging goes to
stderr. The caller serializes requests to each worker.

For a draft of length *k*, score its *k* proposed tokens and the next
position. Accept the longest contiguous prefix that agrees with target
predictions. At a disagreement, use the target token and score any further
proposal against that corrected history. End-of-sequence and the generation
limit stop decoding. A preview is provisional until final verification.

| Condition | Controller behavior |
| --- | --- |
| Native verifier disabled, draft absent, or input outside the native context | Use the ordinary MLX final path. |
| Native verification produces a complete result | Decode the verified tokens and apply Nemo's existing formatter. |
| Native verification needs recovery | Run MLX verification and cached recovery from the original request until native recovery passes the parity gate. |
| Startup failure, timeout, malformed reply, or worker exit | Before product rollout, retire the failed worker and give a still-live final request one clean attempt through MLX. Discard incomplete native results. |
| Cancellation or unload | Before product rollout, demonstrate that stale replies cannot be delivered and the worker releases its model allocations. |

Verify failure, cancellation and unload through each candidate's process and
pipe implementation before rollout. Record the runtime and controller revisions
used to exercise recovery and final delivery.

## Implementation milestones

1. **Batch Metal submission.** Measure a single pass on drafts that end in
   one pass. Group commands across decoder blocks, preserve execution order,
   and compare greedy token IDs with the existing implementation before
   measuring latency. Record GPU execution, host waits, and scratch memory.
2. **Add native cache rollback.** Preserve attention K/V and the recurrent and
   convolution state at the accepted boundary. Roll back rejected positions,
   advance from the target correction, and reuse the accepted history.
   Compare against MLX's cached path on immediate rejection, partial
   acceptance, full acceptance, EOS, and the generation limit.
3. **Validate through the controller.** Replay original WAVs with Nemo's
   recording triggers and verify exact raw and formatted output on both arms.
   Preserve the 8.95 s design-review recording as a regression case. Its
   controller-selected draft exposed a punctuation difference that the
   scheduled-preview benchmark missed.

## Match upstream behavior and performance first

While Rust materially trails MLX, use the pinned upstream implementation and
Nemo's MLX integration as an executable reference. Trace both on the same
embeddings, draft, and checkpoint. Compare the first divergent stage, including
pass count and shapes, accepted and rejected tokens, cached state, GPU kernels,
submission and synchronization, and bytes moved. Measure the gap at that stage
and port the upstream behavior responsible for the largest verified difference.
Use a paired native control to measure the patch and MLX to check how much of
the original gap remains.

The order below is a starting hypothesis. A trace can move a larger upstream
gap ahead of a smaller one. While closing the gap, use kernel and scheduler
work to reproduce the behavior that makes MLX fast, including incremental
recovery where it avoids a full pass. Treat new algorithms and model-specific
optimizations as a later phase. Open that phase for a path when repeated,
matched replays show exact output and near-MLX latency relative to measured
spread or a justified tolerance set before the run. Use paced median and tail
results for the whole dictation path, and record which requests actually
completed natively. A material regression returns the affected path to
upstream comparison.

## Model-specific execution plan

Use the pinned model's 23 Mamba-2 blocks, 23 routed and shared expert blocks,
and six attention blocks to plan execution at load time. Rust should own the
Metal pipelines, immutable weights, reusable scratch buffers, and the committed
decode state for each request. Use the same step interface for full-prefix
verification and short recovery batches. Specialize for the model's fixed
widths and the M5 Max while leaving sequence length and routes as runtime inputs.

| Build in this order | Change | Measurement that decides whether to keep it |
| --- | --- | --- |
| Capture a replay | Save the BF16 inputs and exact MLX greedy IDs from actual final requests, plus the split between prefix and draft and the expected first rejection. Cover an immediate rejection, a partial acceptance, a terminal draft, and the design-review punctuation case. | Run the same captures through the current Rust build and MLX. Separate a numerical mismatch from a difference in preview selection. |
| Batch submission and reuse buffers | Encode multiple blocks per command buffer and wait at the token readback boundary. Try bounded groups before one full pass. Reuse scratch after its last GPU use. | Compare identical terminal drafts, recording CPU submission time, GPU time, total pass time, and peak scratch memory. Expect identical greedy IDs and intermediate outputs for scheduling-only changes. |
| Make recovery incremental | Keep committed attention K/V, Mamba recurrent and convolution state, and the state needed by the draft path. Stage speculative updates, commit the accepted positions, and discard updates for the rejected suffix. Advance from the target correction using that committed state. | Compare post-rollback state and next-token IDs against a fresh replay of precisely the accepted history. Time one rejection and several successive rejections independently. |
| Match and then tune the dominant Metal stage | Port the upstream fast path first. At latency parity, test further specialization. For experts, retain packed NVFP4, specialize the 2,688 and 1,856 widths, and dispatch by actual route occupancy. For dense projections, compare MLX's tiled kernels with the prototype's baseline and test packed attention and shared-expert weights. For the head, try tiled projection and hierarchical argmax with the reference tie rule. | Replay captured activations and route assignments. Check reduction order, BF16 rounding boundaries, per-token greedy IDs and end-to-end text. Measure bytes read, scratch footprint and wall time before keeping a kernel. |
| Move work before Stop | Once a fast verifier exists, reuse only model state proven valid for the final input. Start with invariant prompt state. Treat the changed acoustic window as a separate experiment because extending audio can change earlier embeddings. | Replay with the controller's preview schedule. Compare final IDs and text, work done while recording, cancellation latency, and the Stop tail. |

Keep the verifier and recovery work in the existing Rust crate and keep the
current MLX boundary during these stages. Port the remaining inference stages
only after controller measurements show which part limits the Stop budget.
This lets each kernel or scheduling change use the same targets, inputs, and
benchmark harness.

## Two feedback loops

Speed is part of every porting milestone. Keep a runnable native control and
an identified MLX reference. Compare changes against the native control for
fast feedback, and use MLX to check parity and measure the remaining product
gap. Refresh the stage timings after a gain lands because the bottleneck can
move. Use [drive-mlx-rust-port](.agents/skills/drive-mlx-rust-port/SKILL.md)
to run both loops end to end.

### Outer loop — choose, integrate, and repeat

1. **Find the limiting stage.** Read the last port results and inspect the
   slowest relevant clips. Account for time before and after Stop, including
   preview availability, submission and synchronization, weight movement,
   target work, and recovery. While Rust trails MLX, rank measured upstream divergences by expected
   milliseconds saved on the median or tail, evidence quality, and time to test. Estimate the most
   the affected stage could save. Include ideas that remove an entire pass or
   move valid work before Stop alongside kernel changes.
2. **Make one prediction and test one change.** Record the control, workload,
   expected saving, parity check, and cheapest way to disprove the idea.
   Start with the smallest cap on work you can measure, such as removing
   a wait, skipping a redundant copy, or replaying an accepted prefix.
   Check the existing Nemo performance history before repeating an experiment.
3. **Integrate confirmed gains into the feature branch.** Make a confirmed,
   parity-preserving improvement part of the next native control as soon as
   its affected checks pass. Run a short combined check after stacking
   changes, especially when they share scratch buffers, command boundaries,
   or cache state. Compare the accumulated effect with MLX at milestones.
   Drop a repeatable regression or a change inside noise. Park a result that
   needs missing evidence or a maintainer decision. Preserve its evidence
   and continue with the next independent idea.
4. **Improve the loop itself.** Track time from edit to a trustworthy result.
   When captures, rebuilds, full model startup, or output comparison block
   repeated experiments, fix the dominant delay. Reuse compatible captures and
   prepared weights, build just the verifier, and automate the repeatable
   comparison. Keep cold startup and residency as separate measurements.
   A faster developer loop helps us try more ideas. Count production gains
   only at the measured runtime boundary.

### Inner loop — use the cheapest test that can answer the question

1. **Replay captured tensors.** Build a release worker once per code change.
   Reuse the prepared bank and run repeated requests against a resident worker.
   Begin with one terminal draft and one rejection case. Keep the binaries
   under distinct paths, alternate arm order, and compare exact greedy IDs,
   accepted length, and corrected state where applicable. Measure full pass
   wall time along with the stage the change targets. Use the
   [target-pass capture and replay instructions](docs/rust-metal-verifier.md#capture-and-replay-target-passes)
   for the mainline verifier and the recorded research worker's protocol for
   cached continuation.
2. **Confirm the native scoring change.** Repeat the comparison with
   uninstrumented workers in both visit orders on the same captures. Check
   terminal and rejected drafts against the pinned MLX scorer. Compare
   full-request time and repeat spread with the [Rust/Metal promotion
   criteria](docs/performance.md#rustmetal-performance-frontier). For an
   MLX helper change, use the [warm Stop screen](.agents/skills/fast-benchmark-nemo/SKILL.md).
3. **Confirm in paced replay.** Recheck final-request changes at their
   intended integration boundary. Use paced replay from the start when an
   idea depends on when a preview finishes or how long the GPU idles.
   Run the controller on original WAVs to verify exact raw and formatted text.
   Use current MLX for parity and product comparisons, with the short and long
   guards at rollout milestones. Follow the
   [paired Stop benchmark guide](docs/rust-metal-verifier.md#compare-final-request-latency).

Each inner run returns the workload, pace, binary and model identities, exact
parity result, measured effect and spread, and an evidence path. Preserve
those results and the outer decision under `artifacts/performance/`. Use
`frontier.py` for ideas that qualify under Nemo's product frontier rules.
Native route or tensor results can justify a new experimental baseline once
confirmed at that scope. The acceptance gates below govern product rollout.

## Acceptance and rollout

- **Correctness.** Require exact raw and formatted transcript matches against
  the recorded MLX reference across the frozen replay corpus. Check token
  acceptance, correction, and rollback boundaries for native recovery. Record
  how many finals completed natively, used MLX recovery, or lacked a draft.
  MLX recovery results count toward controller parity. Native recovery parity
  requires exercising the native recovery path itself.
- **Performance.** Run paired, paced replays on the same M5 Max with the same
  weights and corpus. Compare p50, p95, and p99 for 5–15 s clips and report the
  clip count, requests per arm, run order, and disturbed runs. Report final
  request latency and Stop-to-text separately. Measure Stop-to-paste dispatch
  through the actual delivery path before judging the 50 ms product target.
  Record warm and cold behavior, peak memory, and unload behavior.
- **Promotion.** Keep the verifier opt-in while evaluating it. Consider a
  default change only after repeatable controller parity, robust failure
  recovery, and an end-to-end improvement across the median and tail.
  Changes to transcript text or the installed default require a maintainer
  decision.

The initial controller replay matched all 38 raw and formatted transcripts.
Rust completed 27 finals directly, nine used MLX recovery, and two lacked a
draft. For the 24 typical clips, Stop-to-text p50/p95/p99 was 483/584/1,015 ms
with the hybrid verifier and 93/109/111 ms with MLX. These figures describe one
sample per clip per arm. The 50 ms product target remains a separate
Stop-to-paste measurement.

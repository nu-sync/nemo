# Profiling Metal kernels on M5 Max

Use this workflow when a paced Nemo run spends material time in a GPU stage
and you need to distinguish memory traffic, arithmetic throughput, and
execution inefficiency. Name the suspected limiter, the evidence that would
change your mind, and the timing spread the experiment must clear.

## Use the diagnostic tools from the repository

- `scripts/replay-expert-projections.py` runs FC1 and FC2 from one frozen
  NVR1 capture. It records the original routing and launch geometry,
  checks each BF16 result, and compares paired weight-address conditions.
- `scripts/metal-reference-bench.swift` measures same-device streaming copy
  bandwidth and dense BF16-to-FP32 TensorOps throughput. Preserve the buffer
  sizes, byte convention, and timing spread with the projection results.
- `scripts/check-metal-trace.py` joins the replay's labeled dispatches to
  verifier GPU intervals and checks for populated counter samples in each
  retained window. Keep the trace exports and worker log from the same run.

Use the [diagnostic commands](../../../../docs/rust-metal-verifier.md)
from the repository checkout. The local receipt
`artifacts/performance/rust-metal-observability.kHv2Jp/validation.json`
records the design-review fixture, worker and settings identities, device
references, and a trace where all 12 labeled dispatches matched with an empty
counter export. Start each new experiment with the current qualified control
receipt.

## Trace the critical path

1. Select a median request and the clip that sets the tail of the current
   exact paired Rust replay. Record Stop to formatted text, final request,
   acoustic and prompt preparation, verifier and emission, and the residual
   elapsed time. Use the components from the same requests. Keep paste
   dispatch separate unless the measurement includes it.
2. Use the recorded Rust worker and assets to replay the corresponding
   NVR1 captures. Check pinned greedy IDs and acceptance. Record original
   rows, suffix rows, scored rows, prefix admission, the final expert pruning
   decision, and the active kernel variants. Retain the ordinary release
   trace alongside the diagnostic. Keep one timed GPU session active.
3. Locate the actual Rust worker and its queue in a live GPU timeline.
   Correlate CPU encoding, commits, GPU start and end, inter-command gaps,
   overlap, the final wait, and reply. Report the time covered by GPU
   intervals separately from the sum of their durations. The sum can count
   overlapping commands twice. Command time also includes stalls within a
   command. Keep host and GPU time origins separate unless the trace relates
   them.
4. Narrow a hot block to the relevant dispatches. For an expert block, start
   with route, bucket and descriptor construction, pack, FC1, FC2, the shared
   branch, and combine. Profile an early and a middle full-suffix layer and
   the pruned final expert layer when relevant. Distributions and loader paths
   can differ. Preserve overlap in the release timeline. One command per block
   or phase and debugger replay can change barriers, cache state, and overlap.
   Use those measurements for attribution and ordinary paced runs for latency
   claims.

## Collect the counters the tool actually exposes

**Instruments live timeline.** In Metal System Trace, select **Performance
Limiters** in the recording options if the installed tool offers it. Confirm
the native verifier PID and the warmed final window. Pin Neural Accelerator
Utilization, ALU utilization and limiters, GPU memory read and write bandwidth,
cache activity, and occupancy as available. Inspect neighboring CPU, GPU,
and queue tracks for gaps, dependencies, and competing work. Confirm metric
scope before attributing device-wide samples to an individual dispatch. A
sampling interval spanning multiple dispatches gives aggregate evidence.
Record the OS, Xcode, SDK, device, template, counter set, and populated series.
[Apple M5 machine learning profiling](https://developer.apple.com/videos/play/tech-talks/111432/)
· [Metal System Trace](https://developer.apple.com/documentation/xcode/analyzing-the-performance-of-your-metal-app)

**Xcode Metal debugger.** Capture the smallest warmed worker queue or scope
that contains the real FC1 and FC2 dispatches, with their original resources.
Check support for a GPU trace document before using `MTLCaptureManager` on a
CLI worker. Enable `MTL_CAPTURE_ENABLED=1` for that diagnostic process. Start
capture before creating the scoped command buffers and stop after committing
them. Keep the exact generated shader sources and use dispatch or encoder
labels if the diagnostic has them. Open the trace in Xcode and inspect the
Performance timeline, GPU Commands, and shader cost graph. Use per-dispatch
counter replay for attribution and the overlap timeline for execution order.
Keep these timings separate from each other and from the paced baseline.
[Programmatic Metal capture](https://developer.apple.com/documentation/xcode/capturing-a-metal-workload-programmatically)
· [Apple GPU counter statistics](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics)
· [Apple GPU shader cost graph](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-shader-cost-graph-a17-m3)

**Headless capture.** Use `xcrun xctrace list templates` and `list instruments`
to discover local support. A stock Metal System Trace can provide the timeline.
Use the configured Instruments template by path if one is available. Launch
the verifier with the receipt's flags and weights, or filter a replay trace
to the verifier child process. An `.nvr1` fixture already has the worker wire
format. A standalone worker launch can consume several repeated captures
and retain later requests after warmup. Redirect binary stdout and diagnostic
stderr separately inside the launch wrapper if needed. Verify the `NVR1`
handshake, exact IDs, and rejection boundary before using the profile.

```sh
xcrun xctrace record --template "$template" --output "$trace" \
  --time-limit 30s --launch -- "$launcher"
xcrun xctrace export --input "$trace" --toc > "$evidence/toc.xml"
xcrun xctrace export --input "$trace" \
  --xpath '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]' \
  > "$evidence/metal-gpu-intervals.xml"
```

Discover schema names from the TOC. Export scoped counter metadata and
intervals when present. Confirm counter names, units, populated rows, and
overlap with the requested window. Resolve XML `id` and `ref` fields when
filtering. Generic command labels may require an independent mapping to the
worker log. Use measured memory traffic for DRAM analysis. The generic
command interval `bytes` field can be zero while a kernel executes. A trace
saved with a counter warning can still provide timeline evidence.

On the reference macOS 26.5.2 and Xcode 26.6 host, the local `MTLCounter`
probe exposed stage timestamps and reported dispatch sampling unavailable.
The public Metal 4 heap type in the installed SDK exposes timestamps.
Adding `--instrument 'Metal GPU Counters'` selected Performance Limiters
in two headless captures, and the GPU service reported an unsupported
profile in both. The trace settings listed the set, but the counter exports
were empty. One recording exited successfully and returned all 12 exact
replies. Use the timeline and the controlled comparisons below when this
happens. Recheck the counter path when the tool, template, or OS changes.
Use newer tools such as `gpucapture`, `gpudebug`, or `metalperftrace` when
the installed OS and tools provide them.
[Metal counter samples](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers)
· [Metal 4 counter heap type](https://developer.apple.com/documentation/metal/mtl4counterheaptype)
· [Apple's newer capture tools](https://developer.apple.com/videos/play/wwdc2026/357/)
· [Apple's `metalperftrace` workflow](https://developer.apple.com/videos/play/wwdc2026/388/)

## Distinguish the limiting resource

| Hypothesis | Look for together | Controlled check |
| --- | --- | --- |
| DRAM bandwidth | GPU memory read/write throughput near a sustained streaming result on this device, with cache misses or external traffic where exposed | Keep the math, live tile counts, and grid fixed. Compare reused weights with disjoint, preallocated, bit-identical weight and scale copies. Sweep the footprint to establish whether the arms exercise different cache regimes. Locality sensitivity by itself supports a data-movement cost. Compare observed DRAM throughput with the measured ceiling to establish saturation. |
| Neural accelerator throughput | High accelerator utilization while ordinary ALU and memory units have headroom. Time follows issued matrix work. | Hold the active weights and loader family fixed. Vary the number of full row tiles and account for additional reads. Compare with a sustained, full-tile BF16-to-FP32 TensorOps reference using the same math mode. |
| ALU, conversion, or synchronization | Heavy ALU work or stalls, underused accelerators, and shader costs at unpack, scale, cast, indexing, activation, or barriers | Change one exact operation or isolate it with matched operands and traffic. A comparison with predecoded BF16 changes weight traffic as well as dequantization work. Use a cache-resident or unpack-only diagnostic to separate those effects. |
| Occupancy and dispatch efficiency | Low active occupancy alongside idle execution units, empty or partial tiles, unbalanced experts, or a low occupancy target with register, L1, or memory-stall pressure | Hold live tiles, operands, and arithmetic fixed. Change the grid ordering, compaction of dead slots, or placement of independent work one at a time. Check cache traffic and tail tasks to distinguish locality from occupancy. Inspect occupancy target and its influences where available. |

Look at both utilization and limiters. A limiter can include work and stalls.
Low occupancy can coexist with a saturated unit. Verify a proposed limiter
with a second independent observation, such as counter evidence and a timing
response to one controlled change. Keep the result mixed or unresolved when
several factors move together. A timeline with no gaps can still contain
kernels stalled on dependencies or memory.
[Apple M5 occupancy analysis](https://developer.apple.com/videos/play/tech-talks/111431/)
· [Shader limiters](https://developer.apple.com/documentation/xcode/reducing-shader-bottlenecks)
· [GPU memory bandwidth](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth)

## Build a comparison when counters are missing

- Freeze the real packed activations, routed expert histogram, offsets or tile
  descriptors, weights, scales, compiled kernel, grid, and residency policy.
  Record active experts, live rows per tile, padded rows, and empty launched
  tiles. Reserve any duplicate buffers before timing and verify the intended
  work ran. Distinguish cold and cache-warm measurements. Check synthetic
  shapes against their own reference results. For changes intended to be
  exact, compare projection outputs at the original numerical boundary
  before replaying the pinned greedy IDs and acceptance.
- Use a GPU streaming read or copy over a working set larger than cache and a
  dense BF16 input, FP32 accumulation TensorOps workload as empirical ceilings.
  Record whether the bandwidth convention counts reads plus writes, the span,
  size, math mode, and steady-state spread. Apple's published bandwidth is a
  peak reference. Allocation or residency totals describe bytes held, while
  measured bandwidth needs observed traffic over the same interval.
- Count useful dot FLOPs as `2 * K * N * sum(live rows)`. For the current
  32-row expert tiles with 16-row SIMD math tiles, model padded dot work as
  `2 * K * N * sum(16 * ceil(live tile rows / 16))` over live tiles. This
  estimate excludes unpacking, scaling, conversion, activation, and other
  instructions. The current loader changes above 16 live rows in a tile.
  Compare within each loader regime or label the change explicitly. A row
  sweep can test arithmetic throughput when it changes issued math.
- Count logical unique packed bytes separately. The current 4-bit weights
  use half a byte per weight plus a one-byte scale per 16 weights and one
  FP32 factor per active expert per projection. Include active lookup data,
  activations, and outputs as appropriate. Estimate possible tile re-reads
  separately. Call the resulting ratio *logical* FLOPs per byte when cache
  and DRAM traffic are unknown. Use measured DRAM bytes for a DRAM roofline.

With measured inputs, useful throughput is FLOPs divided by kernel time.
The DRAM roofline compares that throughput with the lesser of the measured
compute ceiling and the product of sustained bandwidth and FLOPs per DRAM
byte. Use this comparison to choose experiments. Controlled slopes can
support an explanation when counters are absent, with the remaining
alternatives recorded in the result.
[Original Roofline report](https://digicoll.lib.berkeley.edu/record/136692)
· [Empirical Roofline methodology](https://amcr.lbl.gov/departments/computer-science-department/ppan/roofline-performance-model/empirical-roofline-tool-ert/)
· [Apple Metal Performance Primitives guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)

### Start with the design-review capture

The recorded 14.55 s case has 289 original rows, 233 suffix rows, and 44
scored rows. On a full-suffix layer, six routes per row give 1,398 packed
rows. With dimensions 2,688 and 1,856, each projection performs about
13.95 billion useful dot FLOPs and has about 2.81 MB of logical packed
weights and scales per active expert. Use the actual expert tile histogram
to estimate the issued work and distinguish the pruned final layer. The
diagnostic attributed 50.9 ms of GPU command time to expert blocks with
exact pinned IDs and acceptance. The limiting resource remains unresolved.
The local attribution is in
`artifacts/performance/rust-stop-50.gbT8HG/active-bottleneck-profile.o43vma/single-block/block-attribution.json`.
[Rust performance archive](../../../../docs/rust-metal-experiments.md)

## Choose the next experiment

- Use the current paired paced results to rank stages by contribution to
  the median and tail. Sample the controlling clip, then check whether the
  same mechanism appears at a typical geometry. Compare early and middle
  full-suffix layers with the pruned final expert before extrapolating a
  projection gain across the pass.
- Estimate the saving on the release critical path from the affected work
  and its observed overlap. State the expected milliseconds and percentage
  of the target runtime. Screen credible ideas with more than 0.50 ms expected
  improvement. Record the comparison, sample plan, repeat spread, and
  what result would advance the candidate before running it.
- Change one factor. Keep weights, capture, warmup, toolchain, residency,
  and other settings fixed unless one is the factor under test. Use separate
  release binaries and fresh evidence directories. Source inspection and
  builds can run in parallel before a measurement. Keep timed GPU work
  exclusive during each visit.

## Run an expert projection screen

From the repository checkout, set `receipt` to the qualified settings
receipt, `capture` to the frozen `.nvr1` with its MLX sidecar, `control` and
`candidate` to distinct release workers with projection replay support, and
`evidence` to an existing new directory. If the qualified worker predates
the diagnostic, verify the corresponding diagnostic build against it with
ordinary NVR1 replay before using it as a projection control. This example
uses layer 1 and the same settings for two binary variants. For a flag
experiment use separate receipts that differ only at the tested setting.

```sh
uv run --no-project python scripts/replay-expert-projections.py \
  --worker "$control" --receipt "$receipt" --layer 1 \
  --warmups 2 --samples 6 --weight-sets 3 \
  --output "$evidence/control-layer-1" "$capture"
uv run --no-project python scripts/replay-expert-projections.py \
  --worker "$candidate" --receipt "$receipt" --layer 1 \
  --warmups 2 --samples 6 --weight-sets 3 \
  --output "$evidence/candidate-layer-1" "$capture"
```

Inspect `replay.json` and `worker.log`. The replay checks each projection
against the same worker's original BF16 boundary and separately checks
all greedy IDs and the acceptance boundary against the pinned MLX capture.
Compare the control and candidate boundary hashes as an independent check.
For a projection change that preserves logical input and output order, use
this check on the two reports.

```sh
jq -se '
  def boundaries:
    [.geometries[] | {projection, input_sha256, reference_output_sha256}]
    | sort_by(.projection);
  length == 2
  and all(.[]; .greedy_ids_and_acceptance_exact
              and all(.timings[]; .bf16_exact))
  and .[0].capture_sha256 == .[1].capture_sha256
  and .[0].oracle_sha256 == .[1].oracle_sha256
  and (.[0] | boundaries) == (.[1] | boundaries)
' "$evidence/control-layer-1/replay.json" "$evidence/candidate-layer-1/replay.json"
```

For an intentional packing change, compare BF16 outputs in common logical
row order before accepting it. Inspect the reported grid, tile histogram,
and pipeline digest to verify the intended arm ran. `reused` and `rotating`
are address conditions within a single worker. Compare the same condition
across workers for a kernel change. Reverse a promising comparison in fresh
directories. Repeat on the relevant contrasting layer or loader regime.
Limit the claim to the measured GPU command window. The first two-layer
locality screen in the tool receipt was inconclusive within measured spread.

Escalate a repeatable projection gain to `scripts/replay-native-verifier.py`
with the ordinary resident control and candidate on the same captures.
Use the pinned verifier flags and weights from the receipt and the paired
command in [Capture and replay target passes](../../../../docs/rust-metal-verifier.md#capture-and-replay-target-passes).
Include terminal and rejection cases. In the output
require each expected arm and sample, check every ID list against
`oracle.mlx_ids`, and check each acceptance boundary against `oracle.accepted`.
The replay writes comparison evidence even when a reply differs. Check
both correctness and repeatable full-request savings before pacing.

When a mechanism needs more evidence, run `uv run --no-project scripts/benchmark-metal.py`
under comparable device conditions or collect a trace of the same layer.
Compare actual counter windows using `check-metal-trace.py`. Passing the
projection join means dispatch intervals are attributable to the worker.
A bandwidth or utilization conclusion requires the corresponding samples
and a discriminating timing response.

## Qualify and promote a control

1. Start with the [current stock comparison and independent holdout](../../../../docs/performance.md#rustmetal-performance-frontier).
   Once both cohorts clear the stock gate, compare the candidate against the
   qualified Rust control on the standard 24 frozen identities in both
   orders (48 requests per arm), with the 8.95 s design-review and 10.87 s
   field-report guards. Use the same uninstrumented controller and original
   waveforms. Reverse both the arm and clip orders. Match worker flags,
   weight bank and helper settings apart from the change under test.
   See the [optional Rust profile guide](../../../../docs/rust-metal-verifier.md#use-the-optional-rust-profile).
   The [combined qualification](../../../../docs/rust-metal-experiments.md#qualified-paced-stop-to-formatted-text-on-the-128-gib-m5-max)
   shows the evidence shape. Label the final request, Stop to formatted
   text, and actual Stop-to-paste dispatch boundaries separately.
2. Compare exact raw and formatted text for every request. Count native
   completions, MLX fallbacks, and requests without drafts for each arm.
   Check that the expected native and fallback routes ran. Report distinct
   clips, requests per arm, p50, p95, p99, and repeat spread. Inspect each
   order and its tail. Require a paired median saving strictly above
   0.50 ms in each order and beyond repeat spread. Require p95 and p99
   to hold or improve in each order and pooled. A correctness mismatch
   leaves the control in place.
3. Promote only a qualified improvement within the optional Rust scope.
   Run the combined correctness checks and repository tests. Seal the new
   binary, settings, model and weight-bank identities, oracle and fixture
   hashes, and the paired reports as the next control receipt. Reprofile
   that control to select the next hotspot. Opt-in qualification preserves
   the product default. A Settings default change needs separate
   authorization and [rollout qualification](../../../../RUST-MLX-SPEC.mc#acceptance-and-rollout).

## Preserve exactness when moving a stage

- Match the first 56 BF16 prompt rows byte for byte before reusing Mamba
  boundary state or attention K/V. Preserve the original pass shape,
  dispatch and split-K choices while scoring the suffix. Compare normalized
  suffixes byte for byte and check all pinned IDs. Group projection plans
  only after qualifying each admitted shape.
- Keep bounded command submission, pinned packed NVFP4 projections and
  their scaling, accumulation and rounding boundaries. Profile Metal
  weight residency and idle refresh with paced requests and record memory.
  The interleaved shared and routed waves use tracked resources and explicit
  dependency barriers. Plain concurrent encoding in the existing order
  and scratch recycling previously lacked a reliable gain. Reprofile
  before revisiting those changes. Retain the contiguous Mamba X/B/C layout
  unless a measurement justifies changing it.
- When moving acoustic preparation to Rust, use frozen WAVs and the pinned
  checkpoint. Compare BF16 audio and prompt embeddings and downstream IDs.
  Time copies, layout conversions, allocations and waits with the rest of
  the stage. Check mlx-c or Metal versions, relevant NVFP4 support and
  tensor ownership. Measure draft lookup and detokenization separately.
  [Acoustic bridge](../../../../docs/rust-metal-verifier.md#run-the-rust-acoustic-and-prompt-path) ·
  [Rust token experiments](../../../../docs/rust-metal-verifier.md#opt-into-rust-token-lookup-and-detokenization)
- When testing cached native recovery, include immediate and partial
  rejection and successive corrections on live proposals. Check greedy
  IDs, acceptance, corrected history, EOS, generation limits, no drafts
  and the 512-row verifier boundary. A broader native runtime needs
  startup, previews, finals, recovery, cancellation, unload and delivery
  checks with the Python helper unavailable.

## Keep the experiment ledger

For every hypothesis, retain the prediction and gate, the control and
candidate identities, workload and visit order, raw reports with units,
correctness evidence, and the disposition. Include startup, scratch or
residency costs when affected. Keep null results, slower ideas, and
competing explanations with the condition that would justify revisiting
them. Record diagnostic and release timing boundaries separately. When an
idea is in the product frontier, link its native receipts in the decision.
The existing frontier ledger accepts Stop-helper `results.json` via
`attach` and can cite other evidence with `close --evidence`. Evaluate
the native gates directly from the paired native summaries.

Move on after an exact screen is flat or slower. Revisit an inconclusive
result when another comparison can resolve its uncertainty. When a
projection win vanishes at the full-request or paced boundary, trace the
affected work on the release path and record where the saving was lost.

Treat native low-precision TensorOps support as SDK and hardware dependent.
Check the installed headers and the actual instruction and operand path.
Any new FP4 or INT4 path needs independent checks of E2M1 weights, E4M3
group scales, global scale, BF16 rounding, and FP32 reduction before it
becomes an exact Nemo candidate. Verify arithmetic semantics and accelerator
use on the installed path. [Metal Shading Language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)

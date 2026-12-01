# Rust verifier performance and experiment archive

The qualified opt-in profile combines mapped routed FC1 input with a fused
acoustic Q/K LayerNorm and partial rotary position encoding. Select
**Rust/Metal (Experimental)** in Dictation settings after preparing the
launcher. MLX Audio is the product default.
[Activate the optional profile](rust-metal-verifier.md#use-the-optional-rust-profile)

## Qualified paced Stop to formatted text on the 128 GiB M5 Max

The uninstrumented replay compared the combined profile with the stacked
Rust control, using the same controller and 24 frozen clips. The reverse
visit reversed the order of the arms and clips. Values are p50 / p95 / p99
in milliseconds. A negative delta favors the combined profile.

| Visit order | Requests per arm | Stacked Rust | Combined profile | Combined minus stacked |
| --- | ---: | ---: | ---: | ---: |
| Forward | 24 | 80.659 / 94.638 / 94.776 | 76.240 / 89.713 / 90.536 | −4.418 / −4.925 / −4.240 |
| Reverse | 24 | 80.623 / 97.403 / 148.351 | 77.043 / 88.828 / 95.069 | −3.580 / −8.576 / −53.283 |
| Pooled | 48 | 80.623 / 96.874 / 148.351 | **76.797 / 89.713 / 95.069** | −3.826 / −7.161 / −53.283 |

The paired median savings were 3.558 ms forward and 3.468 ms in reverse.
Both cleared the revised gate of more than 0.50 ms in each order, with
p95 and p99 lower in both orders. The reverse control's 148.351 ms
field-report outlier widened the pooled p99 gap. The combined profile's
14.55 s design-review clip set its p99 and was faster than its matched
control in both visits.

Raw and formatted text matched pinned MLX on all 24 clips in each order
and all 48 requests per arm. Each arm completed all 48 finals natively
with zero MLX fallbacks. The 8.95 s design-review and 10.87 s field-report
guards passed. The prepared acoustic graph reproduced the pinned BF16
prompt embeddings for all 38 qualified waveform geometries.
See `rust-metal-frontier.8lcCnA/combined-mapped-qk/paced/summary.json`,
`rust-metal-frontier.8lcCnA/combined-mapped-qk/paced-qualification.json`
and `rust-metal-frontier.8lcCnA/audio-qk-fusion/combined-bank-seal.json`
under `artifacts/performance`.

The combined median is 26.797 ms above the 50 ms target at this replay
boundary. Field Stop-to-dispatch also includes delivery. Local telemetry
records the configured `speech_profile` and the `runtime_profile` that
handled model loading or transcription. The Rust/Metal runtime can use
MLX within a request. [Compare field timings by profile](delivery-latency.md#timing-events)

## Earlier paced Stop to formatted text on the 128 GiB M5 Max

| Comparison | Clips / requests per arm | Reference p50 / p95 / p99 | Rust p50 / p95 / p99 | Exact raw and formatted pairs / native completions |
| --- | ---: | ---: | ---: | --- |
| Pruned Rust vs stacked Rust, same controller | 24 / 48 | 82.260 / 100.499 / 101.153 ms | **81.085 / 95.945 / 97.206 ms** | 48/48 exact, 48/48 native per arm |
| Pinned MLX vs rebuilt stacked Rust, both prefix banks | 5 / 10 | 87.549 / 102.575 / 102.575 ms | **79.916 / 92.140 / 92.140 ms** | 10/10 exact, 10/10 native Rust |
| Historical pinned MLX vs rebuilt pruned Rust | 24 / 48 | 89.835 / 102.047 / 111.435 ms | 80.883 / 95.560 / 97.407 ms | 48/48 exact, 48/48 native Rust |
| Historical pinned MLX vs 2 GiB arena screening build | 24 / 48 | 89.959 / 111.055 / 130.695 ms | 80.000 / 95.067 / 96.993 ms | 48/48 exact, 48/48 native Rust |

The arena screen had the lowest absolute times among these earlier
24-clip runs. The matched Rust replay was the basis for choosing the
original stack. It
reversed visit and clip order, used the same controller and assets, and
improved 44 of 48 paired Stop times by a median of 1.699 ms. Its pooled
p50/p95/p99 improved by 1.175/4.554/3.947 ms. The five-clip MLX tail varied by
7.917 ms across visits and Rust beat it in each visit. For five clips in
two orders, p95 and p99 both select the largest sample.

The earlier 24-clip stacked worker was about 31 ms from the 50 ms
target at the median and 47 ms at p99. Before the stack was added, expert
blocks accounted for 53.794 ms of GPU time in the
profiled 14.55 s design-review tail, followed by Mamba at 14.147 ms.

## Correctness and scope

- All 38 frozen clips matched BF16 audio and prompt embeddings, final greedy
  IDs, and raw and formatted transcripts. All 29 admitted native first passes
  matched pinned greedy IDs and acceptance boundaries.
- The 38-clip audit included 18 native terminal completions, 11 MLX nonterminal
  fallbacks, seven prefix bypasses, and two requests without a draft. Both
  paced suites had zero Rust fallbacks. The broader audit exercises paths
  outside the timed cohorts.
- The 20 saved cached passes matched the prior Rust worker. Native
  nonterminal recovery remains unqualified. Cached recovery has two known
  differences against pinned MLX. The opt-in profile uses MLX for recovery,
  recording previews and text rendering.
- In the five-clip comparison, Rust loaded in 8.25–9.07 s versus 2.93–3.34 s for
  MLX. The primed scratch arena retained about 1.53 GiB under its 2 GiB cap.
  The FP32 scale factors add 5.75 MiB. The real microphone, paste dispatch,
  and production failure and resource lifecycle remain product rollout gates.
- An isolated profile generated from the five-clip replay completed five
  native finals, one prefix bypass, and one no-draft final. All seven raw and
  formatted results matched pinned MLX. `rust-stop-50.gbT8HG/optional-profile.json`
  records the local profile and smoke-test evidence.

## How the selected stack was built

Build the release controller and verifier, then export the base bank and
packed attention/shared sidecar from the pinned NVFP4 checkpoint and locked
helper. Capture the first 56 BF16 prompt rows and qualify the full and suffix
projection plans before admitting a geometry. Build the Rust acoustic bridge
against the pinned mlx-c and MLX 0.32.4 libraries. Export the warmed audio
graph bank for the controller waveform shapes and compare the imported
graphs with the original Python embeddings. The [verifier build guide](rust-metal-verifier.md)
has the commands for each component.

- Weight residency and acoustic warmup move first-use work out of Stop.
  Fixed-prefix reuse keeps the shape-specific Metal dispatch and skips rows
  verified byte for byte. The last expert block scores only the required
  rows when the pruning gate applies.
- Exact BF16 GELU and SiLU tables reduce activation work. The primed scratch
  arena reuses completed Metal buffers, and the routed FC1 projection fuses
  ReLU² after the existing BF16 round.
- The stacked worker selects and groups experts in parallel without changing
  routing order. Its compact lookup precomputes FP32 group scale factors while
  retaining FP4 conversion and the BF16 round. Static tile descriptors reuse
  the bucket dispatch and apply to the qualified 261-, 275-, and 289-row
  requests and their pruned final expert blocks.
- The rebuilt controller assembles each telemetry line before writing it. A
  separate same-worker trace measured median emission dropping from 0.136 to
  0.020 ms. Both arms in the wide Rust comparison use this controller.

The earlier `rust-stop-50.gbT8HG/next-control.json` receipt records
the stacked control and links its verification evidence. That session's
`static-tile-integration/paced-pinned-five/identities.json` also pins the
archived helper, launcher, model, and banks. The qualified combined replay
and acoustic bank receipts are listed above.

## Archived variants

Paths below are relative to the main checkout's `artifacts/performance`
directory. The measured binaries, source snapshots or patches, replay
scripts, and receipts stay at their recorded paths so the existing launchers
and checks can resolve them.

| Experiment | What it established | Reproduction and evidence |
| --- | --- | --- |
| Pruned control and 2 GiB arena screen | The arena and priming qualified on paced replay and became the substrate for the stack. The standalone screen recorded an 80.000 ms median. | `rust-port-stretch.NclTZB/lookup-primed-arena/arena-capacity-screen/paced-wide-cap2/summary.json` and `integrated-capacity.k6auo6/paced-wide/summary.json` in the same `lookup-primed-arena` directory |
| Parallel routing only | Exact in the wide replay. Final request got faster, while Stop p95 increased 0.197 ms. | `rust-stop-50.gbT8HG/integrated-routing/paced-wide` and `parallel-routing/integrate.patch` in that session |
| Parallel routing and FP32 lookup | The lookup saved 1.16–1.31 ms on three exact captures. The seven-clip and two-clip paced tail missed the Stop criterion. | `rust-stop-50.gbT8HG/routed-scale-lut/run.sh` and `parallel-plus-scale` in that session |
| Tile descriptors in the existing bucket dispatch | Saved another 0.59–0.70 ms on three captured tail shapes with all 72 replies exact. The combined stack cleared both wide orders. | `rust-stop-50.gbT8HG/static-tile-descriptors/README.md`, `static-tile-integration/README.md`, and `static-tile-descriptors/paced-wide/summary.json` |
| Ballot grouping and tile-major layout | Ballot grouping trailed the selected SIMD prefix method. The tile-major layout moved single-layer time by about 0.1 ms or less across the three shapes. | `rust-stop-50.gbT8HG/ballot-buckets` and `routed-tile-layout/README.md` in that session |
| Full BF16 dequantization lookup and direct conversion | Both were exact. The full table added 2.1–2.2 ms and direct conversion added about 21 ms to captured scoring. | `rust-stop-50.gbT8HG/routed-dequant-lut/README.md` and `routed-direct-dequant/README.md` in that session |
| FC2 sparse activations and idle prelude | At 84–86% zero activations, at most 4.8% of the original K16 tiles were entirely zero. The acoustic prelude shrank the isolated GPU idle penalty from 8.29 to 0.07 ms. | `rust-stop-50.gbT8HG/expert-sparsity`, `idle-with-acoustics/report.json`, and `decisions.md` |
| Rust draft-token lookup and detokenization | Matched frozen rows and streaming text, including special tokens and split UTF-8. The five-clip Stop change was below 0.2 ms. | `rust-token-runtime.fFxqkM/token-parity.json` and `paced-five-verified/summary.json` in that session |
| Native nonterminal and cached recovery | Full replay could be much slower or change punctuation. The combined cached arithmetic fixed both field-report cases and still differed on the design-review case. | `rust-port-parity-next.3MPVSx/mamba-replay.sh` and `session-notes.md` in that session |

The [older verifier measurements](rust-metal-verifier.md#m5-max-results-on-november-30-2026)
record the first controller replay. The Rust Stop session's `decisions.md`
records the full sequence of screens and the reasons for each decision.

# Performance on the M5 Max

## Start or resume a session

Open a chat in this checkout and invoke
[$continuous-hill-climbing](../.agents/skills/continuous-hill-climbing/SKILL.md).
On its own it works for up to an hour. You can give it a duration or a focus.

```text
$continuous-hill-climbing for 30 minutes
$continuous-hill-climbing overnight, focusing on delays after inference
```

Keep using Nemo. The agent tests locally and leaves candidates for review.
The next session reads `artifacts/performance/hill-climbing/current.md` in the
primary checkout. The handoff and experiment history stay on this Mac.

## Where to start

[Cohere Transcribe 2](cohere-transcribe-2-prototype.md) is the current engine. See the [December evaluation](instant-dictation-results.md) for field and isolated replay evidence.
Start with recent [live measurements](benchmarking.md#observe-real-usage-separately)
from the installed build. The [dictation spec](dictation-spec.md) defines success
and the [performance mapping](performance-mapping.md) connects each delay to code.

For 5–15 second recordings, aim for **50 ms or less from Stop to paste dispatch**
at p50, p95 and p99. Once all three hold, track how often people still wait
longer, how long they wait and why. Protect accuracy, reliability and the gains
already measured. Look for improvements in readiness, longer recordings, energy
and memory as well.

### Historical Nemo Fast replay

In the [December 4 packed run](nemo-fast.md#what-the-extra-11-gb-bought-on-the-m5-max),
24 paced recordings took **20.1 / 103.0 / 112.8 ms** at p50 / p95 / p99 from
Stop to formatted text. Four needed extra scoring. The slowest observation
sets p99 here. Use this as a clue when investigating similar delays. Only live
dispatch measurements can establish whether the installed app meets the goal.

The sections below preserve earlier experiments and their original controls.
Check the engine, build and timing boundary before reusing a result.

## Rust/Metal performance frontier

For work specifically on the native port, the December campaign used stock
MLX Audio with MLX 0.32.4 as its reference for latency, greedy tokens and exact
text. The qualified one-pass Rust profile
verifies eligible terminal drafts and hands other requests to MLX. The
experimental continuation profile can keep the accepted prefix and score
the rest of a draft after correcting a token. The December 1 research
baseline (`d6fb5ea`) registers the fused Mamba time-step library at startup.
The registered worker and two variants, stable SIMD grouping and mapped FC1
input, each ran against fresh stock visits on a 128 GB M5 Max using the
pinned Nemotron 3.5 Transcribe 30B-A4B checkpoint. [Qualified Rust profile](rust-metal-verifier.md#use-the-optional-rust-profile)

The [December 2 campaign checkpoint](rust-metal-dec02-checkpoint.md) records the paired public and microphone results, the daily release decision, and the first comparison to resume.

### December 2 continuation baseline

The M5 Max campaign started with the opt-in tagged continuation worker
`6eb01770` as its working baseline. The maintainer chose it for
dictations that previously paid for a native score and an MLX recovery.
The one-pass profile remains the qualified frozen-24 control.

| Paced Stop to formatted text on M5 Max | Requests per arm | Comparator p50 / p95 / p99 (ms) | Continuation p50 / p95 / p99 (ms) |
| --- | ---: | ---: | ---: |
| 7 speech endings, stock MLX | 14 | 105.31 / 137.68 / 137.68 | 96.00 / 108.57 / 108.57 |
| 8 public holdouts, stock MLX | 16 | 111.85 / 154.79 / 154.79 | 102.47 / 145.59 / 145.59 |
| 24 frozen clips, qualified one-pass Rust | 48 | 76.21 / 89.88 / 91.49 | 76.55 / 91.27 / 92.48 |
| 2 microphone recordings selected for one-pass recovery, stock MLX | 4 | 138.52 / 145.51 / 145.51 | 141.04 / 148.12 / 148.12 |

Each clip ran in both visit orders. On the two microphone recordings,
continuation saved about 60 and 68 ms relative to one qualifying
one-pass Rust visit per clip. Continuation finished all four requests
natively and matched stock raw and formatted text. Stock averaged
138.78 ms and continuation averaged 142.22 ms on these recordings.
At this sample size both tail percentiles select the maximum.
Helper startup and paste dispatch are outside every interval in the table.

A subsequent comparison used the signed production controller and the
installed continuation runtime on the retained 11.029 s recording. From
paced Stop to formatted text, continuation took **138.92 and 142.04 ms**
and stock took **144.89 and 145.29 ms**, in stock-first and Rust-first
orders respectively. All four outputs matched. Rust accepted 32 of 33
draft tokens, then 8 of 8 on the repair, and completed natively both
times. The first Rust score alone took 70.4 ms in both orders. The repair
score took 33.5 and 36.0 ms. These two observations describe one waveform.

Checking for EOS after four proposals instead of eight saved time on two
public early endings. Across those two recordings and the 11.029 s
microphone recording (two visits each), the candidate moved paced
Stop-to-formatted p50 from 117.21 to 113.24 ms and p95/p99 from
142.04 to 145.83 ms. The microphone recording needed all eight proposals
in both visits. All 12 Rust outputs matched stock, with zero decoder
fallbacks. The tail regression kept this candidate out of the baseline.

### December 1 research workers

| December 1, 2026, paced Stop to formatted text | Rust worker | Requests per engine | Stock MLX p50 / p95 / p99 | Rust p50 / p95 / p99 | Paired median saved by Rust, forward / reverse |
| --- | --- | ---: | ---: | ---: | ---: |
| Seven 5–15 s speech endings | Registered | 14 | 105.9 / 142.3 / 142.3 ms | 101.7 / 121.3 / 121.3 ms | +1.09 / +3.39 ms |
| Eight disjoint 5–15 s holdouts | Registered | 16 | 102.3 / 157.0 / 157.0 ms | 106.8 / 155.4 / 155.4 ms | −0.49 / −0.72 ms |
| Same seven speech endings | SIMD grouping | 14 | 106.1 / 145.5 / 145.5 ms | 101.9 / 159.1 / 159.1 ms | +2.18 / +4.14 ms |
| Same eight holdouts | SIMD grouping | 16 | 105.7 / 162.9 / 162.9 ms | 107.9 / 156.8 / 156.8 ms | −0.63 / +5.22 ms |
| Same seven speech endings | Mapped FC1 input | 14 | 107.2 / 140.2 / 140.2 ms | 103.1 / 172.6 / 172.6 ms | +4.89 / +4.78 ms |
| Same eight holdouts | Mapped FC1 input | 16 | 108.8 / 159.1 / 159.1 ms | 101.1 / 153.7 / 153.7 ms | +6.41 / +2.53 ms |

The two orders used the same controller and frozen public WAVs. Their recipe
includes one PCM16 quantization before the controller's own conversion.
A change to that recipe requires new measurements for both engines. At these
sample sizes p95 and p99 both select the slowest request. Including three
shorter clips twice, each Rust worker matched all 36 raw and formatted
transcripts, reached end-of-sequence on all 30 native attempts, and served
six short requests through MLX.
Registering the same Metal library at startup removed a measured 142.5 ms
first-use compile from a repair. In the registered-worker comparison, registration took 14–15 ms. Total
model load to readiness took 10.0–11.8 s for that worker and 2.9 s for stock. In a separate same-worker test, prepared prefix state
added 126–137 MiB of warm physical memory. The registered worker remains
the research baseline.

### First-score experiments and promotion criteria

The 9.31 s and 11.39 s holdouts both finished in one target pass. In the
paced run, Rust scoring and IPC took 73.2 and 77.3 ms. A warm replay of
the captured inputs isolated the first score, with six repeats per clip
in each order. It took about 68 and 73 ms on Rust versus 65 and 69 ms on
pinned MLX. The MLX timer starts with GPU-ready embeddings and stops when
greedy IDs return. The Rust timer includes pipe transfer and readback of
both IDs and normalized BF16 hidden rows. On the 5.01 s and 9.52 s holdouts,
which later needed a repair, Rust's first score was already 5–11 ms faster.
The four captures matched on greedy token IDs and acceptance. These
recordings were held out of the original speech endings and now inform
tuning. The separate 24-clip qualification checks whether a gain
generalizes. [Capture and replay target passes](rust-metal-verifier.md#capture-and-replay-target-passes)

A diagnostic trace with one command buffer per layer measured 48.7 and
51.8 ms of GPU time in the 23 expert blocks on the one-pass holdouts.
Grouping token rows by expert in parallel, preserving their order, saved
1.01/1.10 ms across four captures and 0.77/2.23 ms across seven frozen
captures in the two resident visit orders. In paced replay, the grouping
variant cleared both cohort gates in reverse and missed both in forward.
On the 6.115 s speech ending, the first score held at 62 ms while the
second score took 65 ms forward and 22 ms reverse. The grouping variant
remains available for experiments. [Stable SIMD grouping recipe](https://github.com/nu-sync/nemo/blob/4b17ebda937d3d987ca367c51095df942bfb494c/experiments/native-continuation/README.md#stable-simd-bucketing-in-prepared-expert-passes)

The mapped FC1 candidate starts from the registered worker and
uses sorted offsets to read input rows directly in the first expert
projection. This removes the six BF16 input copies per token. Comparisons
at two expert layers predicted a 1.6–2.4 ms saving per first score.
Integrated across the decoder, it saved 1.64 and 2.73 ms at the paired
median against the registered worker in two resident visit orders (seven
frozen captures, 98 pairs per order). On four captured recordings, all
six initial and repair scores matched on target IDs, hidden rows, both
checked expert projections and retained state.

In paced replay, mapped FC1 cleared both holdout orders and the reverse
speech-ending order. In the forward speech-ending order, the slowest
request rose from 136.0 ms on stock to 172.6 ms. On that 6.115 s clip,
both Rust visits accepted 15 of 16 proposed IDs and finished in one more
score. First score plus IPC took 58.3 and 59.5 ms forward and reverse.
The repair took 83.0 and 23.2 ms. Across both visits, the median first
score took 68.3 ms (30 requests), and the median follow-up score after a
correction took 25.4 ms (14 scores). Mapped FC1 remains experimental.
Measure what happens on the first repair of a fresh worker and retest the
tail on this endpoint before advancing the candidate to the 24-clip gate. [Mapped FC1 build and replay recipe](https://github.com/nu-sync/nemo/blob/d6f52790c5171e257c90f5b62bbef850e6f24220/experiments/native-continuation/README.md#mapped-fc1-input-on-prepared-expert-passes)

**Qualification.** Require identical raw and formatted
text, the expected native and fallback routes, a paired median saving
**strictly above 0.50 ms in each order**, and stable or improved p95 and
p99. Apply those gates separately to the speech endings and holdouts
against stock. Then run the frozen 24 clips against the qualified Rust
control in both orders, including the 8.95 s and 10.87 s guards. A
rollout decision also needs live Stop-to-dispatch, startup, memory and
power evidence. [Qualification procedure](../.agents/skills/drive-mlx-rust-port/references/metal-profiling.md#qualify-and-promote-a-control)

**Budget for 50 ms.** The two one-pass recordings spent 17–18 ms outside
the first score. If that time holds, reaching 50 ms to formatted text
leaves 32–33 ms for scoring and IPC, before paste dispatch.

The first 56 text rows are already cached. In a same-recording probe on
the 9.31 s and 11.39 s clips, replacing the last 100 ms with silence
while preserving final length changed every acoustic BF16 row (117/117
and 143/143). The same happened at 160 ms. Across 24 clips the 100 ms
forecast matched the complete prompt on nine and changed every acoustic row
on each of the other 15. To test whether ordinary recording previews can
save more, compare their per-row embeddings with final inputs on the same
recording and record when each preview was ready. A decoder checkpoint
beyond row 56 needs identical input rows through the split and identical
retained state. [Recording-preview reuse evidence](#what-can-be-reused-from-a-recording-preview)

### 20-candidate screen calibration

**Use 15 seconds as the evidence cutoff for comparable warm, two-clip
first-score screens.** Keep the 60-second supervisor. A 15-second hard
limit starts terminating work at 13 seconds to allow for shutdown.
On the 11.390 s recording and 9.310 s guard, the first 15 seconds of
evidence reproduced all 20 decisions. Two candidates advanced, eight
dropped and ten were inconclusive. All screens finished within 20 seconds
and took 273.32 seconds total, including worker setup and teardown.
With no automatic reruns, 15 seconds would have saved 0.93 seconds in
total. The 20- and 30-second cutoffs saved zero. Rerunning the three
truncated, inconclusive screens at their measured full cost would have
added a net 45.00 seconds. [All 20 candidates and cutoff decisions](https://github.com/nu-sync/nemo/blob/0ec0f4cf49ad5b888e54100f1e00771df4728813/experiments/native-continuation/screen-trial-20.md)

The combined research worker uses mapped FC1 inputs and stable SIMD
grouping. Four paced visits took 9 min 52 s. The worker matched stock
on all 36 raw and formatted transcripts. Rust reached EOS on all 30
eligible requests, including 16 that required continuation. Six short
requests used MLX. [Build the combined worker](https://github.com/nu-sync/nemo/blob/7f59fd9d1482b7fcf425809b330e1970423682e1/experiments/native-continuation/README.md#bisect-the-resident-full-decode-screen)

| 5–15 s paced Stop to formatted text | Requests per engine | Stock MLX p50 / p95 / p99 | Combined Rust p50 / p95 / p99 | Paired median saved, forward / reverse |
| --- | ---: | ---: | ---: | ---: |
| Seven speech endings | 14 | 106.3 / 143.8 / 143.8 ms | 102.2 / 156.6 / 156.6 ms | +5.08 / +3.57 ms |
| Eight disjoint holdouts | 16 | 111.7 / 157.7 / 157.7 ms | 100.2 / 153.1 / 153.1 ms | +1.68 / +1.27 ms |

Both holdout orders and the reverse speech-ending order passed. The
forward speech-ending tail rose from 136.4 to 156.6 ms on the 6.115 s
clip, ending qualification before the 24-clip and guard comparison. In
both orders, Rust accepted all 13 proposed tokens on the first score
and all four on the second to reach EOS. First score including IPC
took 60.2 and 60.3 ms forward and reverse. The continuation score took
64.6 and 22.3 ms. Four isolated repeats across two fresh helpers all
returned the exact text. The two repeats with that same token schedule
took 26.5 ms on a fresh helper and 22.6 ms on a warm one for the
continuation. Next, replay the recordings that preceded the slow visit
in their original order. Time host input preparation, IPC submission
and GPU execution separately on the second score, and check any compile
events against the measured wait.

### Reproduce the paced comparison

Direct invocations have a 60-second deadline. For a shorter test, wrap the command with `uv run --no-project scripts/frontier_budget.py screen --seconds 2.5 -- COMMAND [ARGS...]`. The four-visit replay below uses an explicit qualification budget.

From a fresh checkout on macOS, generate all 18 WAVs with the system
`afconvert` utility and the [public workload](../benchmarks/speech/rust-frontier-workload.json).

```sh
uv run --no-project scripts/rust_frontier_workload.py --output artifacts/performance/rust-frontier-workload
```

The [mainline verifier guide](rust-metal-verifier.md#build-and-prepare-the-model)
covers the qualified profile and preparation of the provisioned model. To
rebuild the separate research candidate, use revision `d6fb5ea`. Its recipe
pins the worker, patch sequence, model-bank prerequisites and launcher
settings. [Research build and staging instructions](https://github.com/nu-sync/nemo/blob/d6fb5eac9104ce66713465a5c7dd9a4de041d986/experiments/native-continuation/README.md#register-the-mamba-time-step-library-at-startup)

The four inference visits also require provisioned weights and prepared
banks, a staged research profile with the qualified reference receipt and
38 pinned acoustic assets, and the release controller identified in that
receipt. Supply the profile and controller paths below. Use a fresh output
directory and read `summary.json` for results by cohort and visit order.

```sh
uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 900 -- \
  uv run --no-project scripts/rust_frontier_workload.py \
  --profile "$research_profile_dir" --controller "$nemo_release_binary" \
  --output artifacts/performance/rust-frontier-comparison
```

## Earlier measurements

For a dated reference run with a pinned reproduction command, per-clip results,
and aggregate Stop-to-dispatch timings, see the
[November 30 M5 Max baseline](performance-baseline-m5-max-2026-11-30.md).

For an illustrated walkthrough of the installed MLX decoder, its accuracy checks,
and the next stages to profile, see [How Nemo turns speech into text](dictation-performance/index.html).

For the versioned synthetic speech corpus and repeatable runtime/model comparison
harness, see [speech benchmarking](benchmarking.md). It reports per-duration HTTP
latency and word error rate separately from real installed-app delivery timings.

For how a dictation becomes text, which stage costs what, and how to find a
bottleneck before optimizing it, see [the inference pipeline](inference-pipeline.md).

The [delivery latency update](delivery-latency.md) describes the October 30
delivery changes and paste measurements. The engine comparison and 48 kHz
resampling measurements below are from November.

The current MLX profile uses 2/4/8/12/18/24-second recording previews, eight draft tokens, a 1 GB buffer cache and a 20-minute idle timeout. Recording triggers previews when the required audio arrives. After eight seconds, speech pauses and resumptions can also wake the GPU. Periodic wakes remain off. The November 19 reference profile kept the model resident, used a 2 GB cache, and issued one GPU wake per second during recording.

## Benchmark numbers for the README

Both series used the same frozen [speech fixtures](../benchmarks/speech/README.md)
on a 128 GB Apple M5 Max. Each median describes repeated runs of one English
passage with the model loaded. The two series have different timing endpoints.

| Fixture | Default engine request, median | MLX-Audio Stop to formatted text, median | MLX-Audio samples |
| --- | ---: | ---: | ---: |
| 5 s lunch message | 310 ms | 137.6 ms | 12 |
| 10 s garden note | 465 ms | 184.6 ms | 6 |
| 30 s project update | 1,072 ms | 312.9 ms | 6 |
| 60 s design review | 1,916 ms | 1,053.6 ms | 6 |

The [November 9 engine comparison](engine-comparison-2026-11-09.md#warm-requests)
measured 15 warm `nemo-speech` inference requests per clip through Nemo's
`transcribe` command. Its timer starts when the app sends the final audio and
ends when the inference response arrives.

The November 25 AC-powered MLX-Audio series used the `a5a3f12` preview schedule,
MLX 0.32.4, MLX-Audio 0.6.3, and the Nemotron 30B NVFP4 checkpoint. Isolated
Nemo CLI processes replayed 48 kHz mono audio at recording speed, with recording
previews enabled. The timer ran from simulated Stop through formatting. The
5-second value pools 12 control visits from the preview-policy screen. The other
three values are the unmodified schedule's six control visits per held-out clip.
The local `artifacts/performance/overnight-preview-ac-nov25/` run retains the
protocol, build and model identities, and per-trial timings.

## Where an MLX request spends its time

On November 28, 2026, the MLX helper gained an opt-in stage clock. `scripts/profile-mlx-stages.py` replays frozen 48 kHz recordings through `nemo transcribe --replay-recording` at recording speed, so the helper serves the same previews and final request as live dictation. A launcher in the output directory sets `NEMO_MLX_STAGES=1`, and the helper logs each request's stages to `inference.log`. The app clears the helper's environment, so an installed app cannot enable the clock.

```sh
uv run --no-project scripts/profile-mlx-stages.py \
  --output artifacts/performance/mlx-stages-NAME
```

The table shows medians of the final request on the 128 GB M5 Max on AC, in milliseconds, measured on the morning of November 28 with the helper as committed before the changes in the following sections. Request is the app's `request_ms` with the clock off, over four replays. The stages come from three replays with the clock on. The fourth round's clocked replay was disturbed when another GPU job started, and the run stopped there; the script now waits for such a job and discards the replay it disturbed.

| Recording | Request | Resample | Encode | Verify hint | Prefill | Draft | Verify | Repair | Passes | Hint accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 s confirmation | 170 | 2 | 26 | 0 | 108 | 8 | 17 | 3 | 1 | none offered |
| 5 s lunch | 144 | 5 | 25 | 75 | 0 | 8 | 15 | 3 | 1 | 15 of 15 |
| 10 s garden | 183 | 6 | 42 | 84 | 0 | 8 | 21 | 3 | 1 | 27 of 27 |
| 20 s weekend | 231 | 14 | 45 | 122 | 0 | 8 | 18 | 3 | 1 | 59 of 60 |
| 30 s project update | 308 | 17 | 47 | 135 | 0 | 22 | 56 | 5 | 2 | 73 of 73 |

With a preview, the final request is mostly one target pass over the audio prompt and the preview's tokens. That pass takes about half of each request: 46–56% of the clocked request from 5 to 30 seconds. One or two decode rounds follow: 26–32 ms up to 20 seconds and 83 ms at 30 seconds. The encode stage is the first GPU work after the gap since the last preview, so it also absorbs the GPU's delay after idle; on a GPU kept busy, encoding took 10–29 ms from 1 to 30 seconds (see the residency section below). Cache repair and time outside the helper's stages are each under 15 ms. A recording under two seconds has no preview, so it paid a 108 ms prefill at 77 positions; the filler change below brings that pass to about 65 ms.

The same profile of the helper after the November 28 changes below (`artifacts/performance/mlx-stages-20261129/`, five rounds, none disturbed):

| Recording | Request | Resample | Encode | Verify hint | Prefill | Draft | Verify | Repair | Passes | Hint accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 s confirmation | 127 | 1 | 19 | 0 | 71 | 8 | 17 | 0 | 1 | none offered |
| 5 s lunch | 133 | 3 | 24 | 77 | 0 | 8 | 16 | 0 | 1 | 15 of 15 |
| 10 s garden | 156 | 4 | 30 | 85 | 0 | 8 | 22 | 0 | 1 | 27 of 27 |
| 20 s weekend | 192 | 8 | 34 | 123 | 0 | 8 | 18 | 0 | 1 | 59 of 60 |
| 30 s project update | 300 | 8 | 41 | 140 | 0 | 25 | 60 | 4 | 2 | 73 of 73 |

These recordings end soon after a preview, so they show little of the residency gain; the replays of recordings that end later are in "GPU residency after idle".

Decode rounds dominate the previews, which run during recording. The 24-second preview of the project update decoded 80 tokens in nine rounds: 112 ms of prefill, 69 ms of drafting, 231 ms of verification and 18 ms of repair. Its encode stage ranged from 53 to 269 ms across three replays, which is the residency loss after idle described below. The six previews of that recording kept the helper busy for 2.7 seconds in total.

Until November 28 the clock's encode mark also evaluated the embeddings that `_prepare_inputs` returns. That changed scheduling, as the next section explains, so requests with the clock on ran 2–8% faster than those with it off. The stage columns above therefore include that effect and the Request column does not. The clock no longer evaluates anything, and the helper itself now evaluates the embeddings. One clocked 30-second request took 887 ms, with 717 ms in hint verification, and did not recur. All transcripts matched across both modes. Raw responses are in `artifacts/performance/mlx-stages-20261128/`.

### Evaluating the embeddings before decoding

mlx-audio's `_prepare_inputs` returns `embeddings[0]`, a lazy slice recorded on MLX's default stream, and the decoder runs on `generation_stream`. When the decoder's first pass consumes an unevaluated array from another stream, MLX 0.32.4 encodes a fence wait into the decoder's command buffers. The fence is signalled only after the other stream's command buffer is committed, which happens when MLX's active-task guard or the end of the evaluation forces it (`eval_impl` in [`mlx/transforms.cpp`](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/transforms.cpp)). So the GPU starts the first pass late. `audio_tokens` now evaluates the slice before decoding. This only changes when a view is materialised, so outputs are bit-identical.

| Recording | Replay A/B, 10 clean pairs | In-process A/B, 16 pairs |
| --- | ---: | ---: |
| 1 s confirmation | 6.5% faster (0.910–1.020) | 2.1% faster (0.956–1.022) |
| 5 s lunch | 9.4% faster (0.862–0.960) | 5.6% faster (0.900–1.033) |
| 10 s garden | 4.1% faster (0.895–0.979) | 4.1% faster (0.914–0.978) |
| 20 s weekend | 7.0% faster (0.893–1.051) | 4.1% faster (0.924–0.989) |
| 30 s project update | 4.3% faster (0.940–0.974) | 7.1% faster (0.889–0.970) |

Each cell is the median paired change, with the bootstrap 95% confidence interval of the time ratio in parentheses. The replay A/B ran `nemo transcribe --replay-recording` through two helper copies in 20 alternating pairs. After the run, 10 pairs were excluded because one side ran more than 1.25 times its recording's median. The first eight pairs were checked for the other session's render jobs only between replays, and those renders ran during them; five later exclusions passed the in-replay check, so their cause is unknown (other sessions' builds and this session's own research agents were running). Across all 20 pairs the median paired change was 2.8% at 10 s and 3.3% at 30 s. The in-process A/B loaded the model once and alternated the two decoder copies, with a 0.5 s idle gap before each request. Every transcript matched. On the 30-second recording the two runs average a 5.7% gain. Evidence is in `artifacts/performance/eager-encode-20261128/`.

### Short prompts and MLX's batched MoE kernel

MLX 0.32.4 multiplies the sorted MoE rows (prompt positions times six experts per token) one expert at a time only from 512 rows. Below that, each row reads its expert's weights again. One 52-layer pass took 88 ms at 64 positions and 113 ms at 85, then 61 ms at 86 and 66 ms at 127. The MoE layers account for the whole step: 104 ms at 85 positions and 53 ms at 86. A final request has no preview hint when the recording ends before the first preview at 2 s, so recordings under about 1.8 s (fewer than 86 positions) took the slow path. In the local log that was 27 of 371 delivered dictations, with a median `request_ms` of 248, against 188 for recordings of 1.8–2.5 s.

`verified_tokens` now verifies such a prompt with filler tokens up to 86 positions, the same way it verifies a preview hint. Verification keeps a filler token only where greedy decoding would emit it, and the Mamba rollback discards the rest. The in-process A/B covered 21 short clips: the 1 s fixture and the first 0.6–1.7 s of four others. Sixteen of the 17 clips under 1.7 s were 23–35% faster, and the 1 s fixture went from 160 to 122 ms. The 0.9 s project-update cut, whose transcript changed (below), was 10% faster (ratio 0.897, faster in 8 of 8 pairs). The pooled median ratio was 0.752 (95% CI 0.743–0.761). Clips at 1.7 s already reach 86 positions and were unchanged.

This change is not bit-identical: short prompts now use the kernel MLX already uses for every longer request. Transcripts matched on 20 of 21 clips. On the 0.9 s project-update cut, which ends mid-word ("Here is a quick up|"), the last mark changed from "up." to "up-". Evidence is in `artifacts/performance/pad-short-20261128/` and `artifacts/performance/hillclimb-20261128/bench-layers-1.json`.

### Both changes through the app

`artifacts/performance/qualify-20261128/qualify.py` compared the committed helper with a working-tree snapshot that had both changes (`qualify-20261128/candidate/`, taken before the smaller changes below) through `nemo transcribe`. Both helpers transcribed all twelve frozen fixtures from 1 to 300 seconds, and every raw transcript and word-error count matched. Eight alternating `--replay-recording` pairs then timed Stop to text with previews, waiting out other GPU jobs and builds; four disturbed replays were repeated:

| Recording | Committed | Both changes | Median paired change | 95% CI of the ratio | Faster in |
| --- | ---: | ---: | ---: | --- | ---: |
| 1 s confirmation | 168 ms | 121 ms | 26.9% faster | 0.567–0.782 | 8 of 8 |
| 5 s lunch | 140 ms | 129 ms | 8.2% faster | 0.806–1.080 | 5 of 8 |
| 10 s garden | 185 ms | 175 ms | 5.5% faster | 0.855–1.061 | 5 of 8 |
| 20 s weekend | 224 ms | 220 ms | 2.4% faster | 0.940–1.033 | 5 of 8 |
| 30 s project update | 313 ms | 301 ms | 3.4% faster | 0.878–1.112 | 6 of 8 |

From 5 to 30 seconds the app-path medians are within noise of the in-process results above: larger at 5 and 10 s and smaller at 20 and 30 s, with wider intervals at every length, because each replay also includes recording previews, process scheduling and HTTP. Most of the 1-second gain comes from the filler change.

### Smaller exact changes

Three further changes keep every token identical on all twelve fixtures:

- The 48 kHz to 16 kHz resampler filters its overlap-save blocks on four threads, because numpy's FFT releases the GIL. A 30-second capture took 6.6 ms instead of 13.2 ms, a 5-second one 1.3 ms instead of 2.5 ms and a 60-second one 12.6 ms instead of 24.7 ms, with samples identical on all twelve fixtures (`bench-resample-2.json`).
- The hint and prefill passes run through `target_hidden`, which starts the GPU on each 12-layer group while Python builds the next.
- The decode round that ends the transcript skips the cache repair, which only prepares a next round.

Against the previous decoder, the last two changes measured 5.7% faster at 1 s, 1.3% at 5 s, 3.6% at 10 s, 3.0% at 20 s and 0.5% at 30 s over 16 in-process pairs. Each is below the 5% gate on its own. They ship with the larger changes above because they cannot change output. Their token identity comes from that in-process comparison on all twelve fixtures (16 kHz arrays, no hints); they were not rerun through the `nemo transcribe` corpus. Evidence is in `artifacts/performance/hillclimb-20261128/bench-resample-2.json` and `artifacts/performance/bundle-20261128/`.

### GPU residency after idle

The first GPU work after an idle gap paid a penalty that grew with the gap, and all of it landed in the encode stage. In-process, the same request's encode took 10–11 ms back to back, 27–31 ms after 0.5 s of idle, 44–49 ms after 2 s and 231–243 ms after 8 s; the decoder stages did not change. macOS drops the GPU residency of MLX's wired memory about 2 s after the last GPU work ([mlx#4609](https://github.com/ml-explore/mlx/issues/4609)), and the next command buffer makes it resident again. Previews and speech-boundary wakes keep the GPU busy during most recordings, so the cost falls on recordings under 2 s and on recordings that end more than about 2 s after their last preview. The local log shows the pattern: across 281 warm MLX dictations since November 23, the median `request_ms` was 182 ms for 2–6 s recordings but 307 ms for 6–8 s, 305 ms for 10–12 s, 395 ms for 18–24 s and 326 ms under 2 s. About 42% of those dictations fell in the slow lengths.

MLX 0.32.4 can re-request residency from a background thread (`MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS`, off by default). In-process, with 10 samples per cell, requests after 3–8 s of idle took 313–344 ms as committed and 131–152 ms with the refresh. A higher or fixed wired limit alone did not help. A 250 ms interval slowed 8 of 20 back-to-back requests to 126–164 ms, against 97–107 ms without it: the refresh thread holds the residency-set lock while it requests residency, and the per-request wired-limit resize and request-time allocations need the same lock. A 1000 ms interval, or a wired limit that no longer changes per request, avoided that.

`mlx-runner.sh` now exports a 1000 ms refresh, and the helper sets one wired limit at startup (the GPU's recommended working set unless `NEMO_MLX_WIRED` caps it) instead of raising and restoring it around every request. Through the app, eight alternating replay pairs timed Stop to text:

| Recording | Before | After | Median paired change | 95% CI of the ratio | Faster in |
| --- | ---: | ---: | ---: | --- | ---: |
| 7 s cut | 331 ms | 187 ms | 45.7% faster | 0.461–0.584 | 8 of 8 |
| 11 s cut | 315 ms | 202 ms | 34.6% faster | 0.559–0.970 | 7 of 8 |
| 16 s cut | 399 ms | 253 ms | 37.9% faster | 0.611–0.650 | 8 of 8 |
| 22 s cut | 474 ms | 331 ms | 28.6% faster | 0.614–0.835 | 8 of 8 |
| 1 s confirmation | 114 ms | 119 ms | 7.8% slower | 0.774–1.126 | 2 of 8 |
| 5 s lunch | 128 ms | 123 ms | 4.0% faster | 0.654–1.109 | 5 of 8 |
| 30 s project update | 293 ms | 293 ms | 2.8% slower | 0.932–1.251 | 3 of 8 |

The cuts are the first 7–22 s of the 40-second fixture, chosen to end more than 2 s after their last preview. The 1, 5 and 30 s recordings end soon after a preview and serve as warm controls. Their app-path point estimates moved by up to 8% in both directions with wide intervals; in-process, warm requests stayed within 2% of the committed helper. Every transcript matched. The refresh wakes the helper once a second while it idles (20 minutes by default); its energy cost on battery is unmeasured. Evidence is in `artifacts/performance/hillclimb-20261128/` (`bench-idle-1.json`, `residency-*.json`, `residency2-*.json`), `artifacts/performance/residency-20261128/` and `artifacts/performance/residency-config-20261128/`.

With the refresh on, a shorter cost remains. After 0.6 or 1.5 s of idle, the next request's encode took 20–23 ms, against 9–10 ms back to back, and GPU pulses from the helper during the gap did not change that: neither a tiny op every 100 or 200 ms nor a 2048-square BF16 matmul every 200 ms (`bench-warm-1.json`). It behaves like the GPU's clock ramping up again, which only sustained load would prevent. Reading the frequency states confirmed that, and a hold of sustained small work now prevents it: see [Holding the GPU at speed until Stop](#holding-the-gpu-at-speed-until-stop).

### Ceilings and where a pass goes

With the model loaded, this Mac read memory at 531 GB/s (a sum over 1 GiB) and ran BF16 matrix multiplies at 57–61 TFLOPS (4096 and 8192 square). One full pass reads about 18.7 GB of weights: 16.5 GB of NVFP4 routed experts, about 1.8 GB of Mamba projections that load as BF16, and the shared experts and attention. Reading those weights takes at least about 37 ms. At 374 and 512 positions the matrix multiplies alone would take about 39 and 53 ms even at the BF16 rate, which the NVFP4 kernels do not reach. Passes of 142 to 512 positions took 72–141 ms at best, 1.9–3.1 times the larger of the two floors.

At 142 positions an MoE block took 2.46 ms. Its two expert matmuls took 2.2 ms, about 62% of read bandwidth, and across 23 layers they are roughly 50 ms of a 69 ms pass. A Mamba block took 0.77 ms against about 0.2 ms of weight reads, because it issues about 20 small kernels. Python builds a 52-layer graph in 1–3 ms, so overlapping graph construction with execution cannot save much. Compiling the Mamba gated norm with `mx.compile` was bit-identical but saved under 0.1 ms per layer. Evidence is in `artifacts/performance/hillclimb-20261128/` (`THEORY.md`, `bench-blocks-1.json`, `bench-passes-1.json`).

Reusing resampled audio blocks from the previews produced bit-identical 16 kHz audio and saved about 5 ms on a 30-second recording and under 1 ms on shorter ones. We did not pursue it. The probe is in `artifacts/performance/resample-cache-20261128/`.

### Published speed claims for this model

We compared these numbers with public claims on November 28, 2026.

| Source | Hardware | Claim |
| --- | --- | --- |
| [NVIDIA technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Transcribe-Technical-Report.pdf) | RTX PRO 6000 Blackwell, NVFP4, DFlash2 | A 30-second excerpt in 0.13 s as a single request |
| Same report | Same GPU | Single-request latency improves 1.4–1.5 times with MTP and 2.0–2.5 times with DFlash2 |
| [mlx-audio PR 1092](https://github.com/Blaizzy/mlx-audio/pull/1092) | M5 Max | 30 seconds and 80 tokens in 1.04 s with MTP, 1.46 s without |
| [divergentlabs MLX port](https://huggingface.co/divergentlabs/Nemotron-3.5-Transcribe-30B-A4B-MLX) | M5 Pro, 3-bit experts | 154 tokens per second with a fused Mamba Metal kernel |
| [REAP64 MLX port](https://huggingface.co/mchen04/Nemotron-3.5-Transcribe-30B-A4B-REAP64-mixed4bit-MLX) | 24 GB M4 | About 31 tokens per second with half the experts pruned and 1.2 points more WER |

We found no faster published result for this model on a Mac. None of these techniques has been tried in Nemo.

- **DFlash2** is a 570M-parameter draft model with [public weights](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2). It proposes 15 tokens in one pass, where MTP runs one pass per token. It shortens decode rounds, so it could help recordings beyond the 24-second preview and reduce preview cost. A final request under 30 seconds has only one or two rounds left to shorten. NVIDIA reports 4.8 tokens per round on long recordings, against 7.8 for MTP. It has no MLX port.
- **A fused Mamba kernel** would shorten every target pass, including hint verification. The claim comes from one model card and has no published method.
- **[ReplaySSM](https://arxiv.org/abs/2610.13778)** removes cache rollback cost. Here the repair after a decode round costs about 3 ms, and the final round now skips it.
- **Expert pruning and 3-bit weights** reduce memory at a cost in accuracy. This Mac has memory to spare.
- **NVIDIA's serving optimizations** target CUDA and are not open source.

## Previews every second

On November 29, 2026, we moved the recording previews from 2, 4, 8, 12, 18 and 24 seconds to every second from 2 to 16, then 18 and 24. The hint at Stop is now at most a second old on recordings up to 16 seconds, so the final request has fewer words left to decode. The daemon also sends one preview at a time: the helper drops the preview it is answering when another arrives, so previews slower than their spacing would otherwise never finish.

Measured with `scripts/benchmark-stop.py` on the 24 typical clips (5–15 seconds), same helper on both sides:

| Run | Total request time | Median | p95 | Transcripts changed |
| --- | ---: | ---: | ---: | ---: |
| Real time, 48 pairs | −14.4% (interval −21.2% to −8.0%) | 157 → 133 ms | 239 → 203 ms | 0 |
| Warm screen against a saved reference | −13.9% (interval −20.9% to −7.7%) | 141 → 120 ms | 209 → 176 ms | 0 |

The new binary's own replay (`nemo transcribe --replay-recording`) agreed with the benchmark on 19 clips from all three suites: the same transcript on every clip, the same hint on 18, and request times within 0.3% at the median. The one clip with a different hint stops 0.31 seconds after a preview starts, so that preview is sometimes still running at Stop.

The cost is GPU work while recording. A typical recording now gets 8.6 previews instead of 2.8. The battery cost is not measured.

### What this does not fix

A hint cannot remove the pass that checks it. With one preview ending half a second before Stop, the warm request still took 119 ms at the median, against 151 ms with the old schedule and a budget of about 79 ms at the time. We tested four ways around that pass:

- **A preview at the last pause in speech.** The daemon already notices a pause after 140 ms of quiet. With a hint from a preview sent then, the warm request fell 24% on typical clips (163 → 125 ms in a run with the stage clock on), the hint was accepted whole on 22 of 24, and no transcript changed. The preview took 243 ms at the median, so it only helps when Stop comes about 0.4 seconds or more after the last word. Not built yet.
- **Answering with the transcript made at the pause**, so nothing runs at Stop. It matched the transcript of the whole recording on 34 of 38 clips. One of the four differences was a wrong word ("photographed" became "foreground"). It changes transcripts, so it is parked for a decision.
- **Reusing a preview's decoder state.** The audio encoder is not causal: between the first 8 seconds of a recording and the whole of it, every audio embedding differed, by up to 2.6 against a mean magnitude of 0.1. Only the 56 positions of text before the audio are the same in every request.
- **Reusing the state of those 56 positions.** A 13-second screen showed −1.1% (interval −4.8% to +2.0%). Recordings under 8 seconds gained 3–6% and longer ones nothing. It moved the tie in `typical-13-design-review` to the reading the reference text has. To be measured again with a longer run.

The scripts and results are in `artifacts/performance/pre-stop-20261129/`.

## Seeded previews at speech pauses

A 70 ms pause can advance the next preview through the 16-second slot.
Each early preview uses the latest completed scheduled hint as a seed.
An interrupted pause preview can still contribute tokens at Stop. The
helper keeps the older hint if the new one is too short or changes the
opening words. A per-recording preview identifier prevents tokens from a
discarded or earlier recording from reaching the next request. The
18- and 24-second previews keep their scheduled times, and the final
decoder verifies all offered tokens against the full recording.

In the continuous 24-clip prototype replay, p50/p95/p99 request time
fell from 120/172/252 ms to 105/148/170 ms, with exact transcripts and
7.8% lower measured GPU energy on AC. The integrated controller's
silent `nemo transcribe --replay-recording` comparison measured
123/210/283 ms on the installed baseline and 106/158/211 ms on the
candidate for the same 24 typical clips. These distributions time the
inference request. Controller replay does not operate the microphone or
paste text. Evidence and the replay driver are in
`artifacts/performance/controller-baseline-lMBzJv/`.

## Staying loaded while the person is at the Mac

From November 22 to 29, 2026, the dictation log holds 449 dictations. In 34 of them (7.6%) the model was not loaded when recording began, and 11 (2.4%) were still waiting for it after Stop, for 137 to 4,705 ms. A load took 2.9 seconds at the median and 5.3 at the 90th percentile, and 20% of recordings are shorter than 3 seconds.

| Why the model was not loaded | Dictations | Waited after Stop |
| --- | ---: | ---: |
| The 20-minute idle timeout had passed (20 minutes to 24 hours since the last dictation) | 29 | 8 |
| The dictation before it was canceled during its load, which stops the load | 4 | 2 |
| The first dictation after the app started | 1 | 1 |

The timeout counted from the last dictation, so it unloaded the model under someone who was still working. With MLX it now counts from the last keyboard, mouse or trackpad input. The model stays loaded while the person is at the Mac, unloads once they have been away for the timeout, and is loaded again when they return. An unloaded daemon looks for input every 2 seconds. `CGEventSourceSecondsSinceLastEventType` gives the time of the last hardware input without a permission, and Nemo's own paste keystroke does not count. `stay_loaded_while_present = false` restores the old count, and the included engine keeps it.

A worker test drives the real engine through an absence with a clock in place of the person: it stayed loaded while they were present, unloaded when they left, loaded nothing while they were away, and was loaded again 2.3 seconds after their return.

**Cost.** The model holds about 25 GB whenever the person is at the Mac, where it used to hold it for 20 minutes after each dictation. On this Mac an earlier what-if put never unloading at 78 of 79 awake hours loaded, against 35 for a one-hour timeout.

**Not measured.** How many of the 29 this avoids: the log does not record input, so it cannot say how often the hotkey is the first thing a person touches after an absence. Builds with this change write `model_unload` with its reason, and `telemetry-report.py` reports `warm_start_rate` and `ready_at_stop_rate` (92.4% and 97.6% over these 449), so the next week of use answers it. Of the other five, the two whose earlier dictation was discarded during recording are also addressed: the load a recording starts now belongs to the engine, so discarding the recording leaves it running. Canceling during transcription still stops the engine, load and all.

## Holding the GPU at speed until Stop

A request sent after idle time was slower than the same request sent back to back, and on November 28 we could only say it "behaves like the GPU's clock ramping up again". On November 29 we read the GPU's frequency states directly. `libIOReport` reports, without root, how long the GPU spent in each state (`OFF`, then `P1` to `P13` on the M5 Max) and the energy it used. `scripts/gpu_state.py` reads them.

The GPU powers down within 50 ms of going idle. When work arrives it starts in `P1` and climbs through `P4`, `P7` and `P10` to `P13` inside the request. Each row is the 24 typical clips, requested after that much idle time:

| Idle before the request | Total, 24 requests | In `P13` | In `P1`–`P10` | `OFF` |
| ---: | ---: | ---: | ---: | ---: |
| 0 ms | 3,018–3,030 ms | 92–93% | 1% | 7% |
| 50 ms | 3,096 ms | 88–89% | 1% | 10% |
| 200 ms | 3,214–3,225 ms | 83% | 2% | 14% |
| 500 ms | 3,289–3,326 ms | 76–80% | 5–8% | 13–14% |
| 1,000 ms | 3,381–3,397 ms | 72–73% | 12–13% | 13% |

One second of idle cost 12%. Later runs of the same gaps split between a quick climb and a slow one (3,193–3,232 ms and 3,352–3,404 ms after 500 ms), so the idle time also made requests less predictable.

Pulses do not prevent it: one evaluation every 100 or 200 ms left the cost unchanged on November 28, and work at half or a fifth of full duty held `P13` for 96% and 67% of the request. Small evaluations sent back to back do. The helper multiplies a 64-square matrix in a loop until the next request is waiting:

| Idle before the request | No hold | Held | Change | In `P13`, held | GPU energy to hold |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200 ms | 3,200–3,387 ms | 2,988–2,992 ms | −6.5% to −11.8% | 99% | 5.1 J per request |
| 500 ms | 3,193–3,352 ms | 2,986–2,994 ms | −6.2% to −10.9% | 99% | 12.8 J |
| 1,000 ms | 3,205–3,329 ms | 2,995–2,997 ms | −6.6% to −10.0% | 99% | 24.8 J |

Those holds multiplied a 1,024-square matrix, which draws 25 W. Squares of 32, 64, 128 and 256 held `P13` for 98–99% of the request at 5.4 W, and the requests took the same time (2,963–3,002 ms). A held request is slightly faster than a back-to-back one, because the GPU no longer powers down between the stages of a request: `OFF` falls from 7% of the request to under 1%.

The daemon asks for the hold with an `X-Nemo-Hold-Ms: 2500` header on three requests: the wake it sends when a recording's first audio arrives, every recording preview, and the wake at a pause in speech after eight seconds. The helper answers first, then holds until another request is waiting or 2.5 seconds have passed. A typical recording is held from its first audio to Stop. A recording that outlasts its previews is held for 2.5 seconds after its last preview or pause.

In real time, against the helper without the hold, two rounds of the 24 typical clips:

| | Without the hold | With it | Change (95% interval) |
| --- | ---: | ---: | --- |
| Total request time | 3,330 ms | 3,016 ms | −9.4% (−11.8% to −7.1%) |
| Median request | 128 ms | 120 ms | |
| p95 | 202 ms | 180 ms | −11.0% (−18.2% to −5.6%) |
| Transcripts changed | | 0 of 24 | |

Noise between a helper's own rounds was 0.6% on the total. The real-time replay is now 2.2% faster than the warm pace at the median, where it was 7.8% slower.

Recordings under two seconds have no preview, so only the hold sent with their first audio reaches them. On the 8 short clips the total fell 16.3% (−18.5% to −13.8%), the median from 117 to 100 ms and p95 from 141 to 115 ms, with no transcript changed.

`nemo transcribe --replay-recording` on the 24 typical clips, with the new daemon and helper, gave request times 0.1% below the benchmark's replay at the median, the same hint on 24 of 24 and the same transcript on 24 of 24. The daemon's own path holds the GPU as the benchmark's does.

**Cost.** While it holds, the helper draws about 4 W on the GPU and 5 W on one processor core, against under 1 W idle. A 10-second recording spends about 85 J on the hold (0.02 Wh). Its nine previews spend about as much, by estimate: each is 0.1–0.25 seconds of GPU work at 57 W. A recording left running in silence is held for 2.5 seconds after its last preview or pause, then not at all. The cost on battery over a day of dictation is not measured.

Evidence is in `artifacts/performance/drift-20261129/` (`gap-1.json`, `hold-2.json` to `hold-4.json`, `hold_power.py`) and `artifacts/performance/hold-20261129/`.

## Sustained load caps the GPU

For days, benchmark runs met a machine that was 8–48% slow for a while with idle processors, and identical code compared as 7–17% apart. The frequency states explain it. Warm passes draw 57–60 W on the GPU. From a cool start the GPU held `P13` for 97% of its working time for about 14 seconds, then macOS moved it to `P12` and `P11`:

| Seconds of back-to-back passes | In `P13` | GPU power | Pass over 24 clips |
| ---: | ---: | ---: | ---: |
| 0–14 | 97% | 57–59 W | 3,005–3,033 ms |
| 17–40 | 18–57% | 55–57 W | 3,088–3,156 ms |
| 48–127 | 2–13% | 49–51 W | 3,153–3,222 ms |

A 20-second rest did not lift it. A deeper cap followed some rests: passes with 11–12% of their working time in `P13` took 3,677–3,728 ms, 24% over. macOS's thermal pressure level read 0 for the first 48 seconds of capping, and through whole runs of shorter bursts, so it cannot stand in for the states. The Mac was in High Power mode on AC throughout.

Other processes on the GPU cost less: a browser tab that drew 100–250 ms of GPU time during a 3-second pass slowed it 1.5–2.5%. The IORegistry lists each process's accumulated GPU time, so the benchmark can name it.

Dictation does not reach the cap. A request every second with the hold between them, as a recording's previews arrive, kept `P13` for 99–100% of each request over 70 seconds, at 98–99 ms a request.

`benchmark-stop.py` now sets aside a warm pass that left `P13` for more than 10% of its working time or shared the GPU for more than 3% of the pass, rests after a capped pass, and spaces its loads. Two rounds of one helper against a copy of itself then gave +0.2% on total time (−0.1% to +0.5%), with one capped pass set aside. Evidence is in `artifacts/performance/drift-20261129/` (`run-2.json`, `cycles.py`, `long_hold.py`, `same-2` to `same-4`).

## Sending the recording before the microphone closes

Until November 29, 2026, Stop closed the microphone, then built the recording and sent it. Over 177 warm field dictations of 5–15 seconds, `finalization_ms` was 20.0 ms at the median and 23.9 ms at p95. Across all lengths it fitted 17.6 ms plus 0.28 ms per second of audio. The fixed part was closing the audio stream, which the transcript does not need.

The daemon now builds the recording, sends it, and closes the microphone afterwards. It also writes the WAV in one pass, not sample by sample:

| Recording | Sample-by-sample writer | One pass |
| --- | --- | --- |
| 5 s | 0.50 ms | 0.03 ms |
| 10 s | 0.97 ms | 0.05 ms |
| 15 s | 1.45 ms | 0.08 ms |
| 60 s | 6.07 ms | 0.33 ms |

Medians of 200 runs in a release build, 48 kHz mono. The bytes are identical to the old writer's, which a unit test checks. The whole of finalization (the two checks on the samples, the WAV and the count of trailing quiet) took 0.05 ms for 10 seconds and 0.53 ms for 60.

Outside finalization and the request, the same 177 dictations spent 2.1 ms at the median and 4.3 ms at p95 between Stop and paste dispatch. So about 3 ms of the 100 ms goal now lies outside the request, down from 22 ms, and the request's share of the goal rises from 79 ms to 97 ms. `scripts/benchmark-stop.py` uses those figures by default.

Two things follow from the order. The recording ends at Stop, where it used to run on for up to one audio buffer (about 10 ms) while the stream closed. And these are measurements of the parts, not of an installed build: the field value of `finalization_ms` on the first build with this change is the confirmation.

## Transcripts that turn on a tie

On November 29, 2026, a benchmark run that gave one clip a shorter preview hint changed its transcript from "We checked the database" to "We check the database". The hint was not at fault. The decoder's logits are BF16, and at that word the two candidates were 0.5 apart, one or two BF16 steps at that magnitude. Passes of different sizes round slightly differently, so the hint decides which pass evaluates the word, and with it which candidate wins.

We measured how common such decisions are. One pass over each of the 24 typical Stop-benchmark clips and its accepted transcript gave the logits at all 679 decisions. Three were within 0.5 of the runner-up, and two of those were exact ties:

| Clip | Decision | Runner-up | Margin |
| --- | --- | --- | ---: |
| `typical-03-incident-handoff` | " checked" | " check" | 0.5 |
| `typical-13-design-review` | "," | "." | 0.0 |
| `typical-22-weekend` | end of text | "," | 0.0 |

Every other decision was more than 0.5 clear. For the first clip, prefixes of its usual 13-token hint gave the accepted text at 0 tokens and at 3 or more, and "check" at 1 and 2.

So a change to the preview schedule, the hint or the pass shape can flip these three clips without being wrong elsewhere, and the same holds for any recording with a near-tie. Treat a transcript change on one of them as a tie that moved, and a change anywhere else as a real difference. We left the decoder as it is: a rule that breaks ties the same way in every pass would change accepted transcripts, which is a quality decision. The scripts and per-clip margins are in `artifacts/performance/hint-ties-20261129/`.

## Using CTC to finish a short recording preview

The downloaded NVFP4 Transcribe checkpoint includes a CTC head that can suggest the last words of a recording from the audio encoder's existing output. We tested using those words as drafts for the full 30B decoder on the 128 GB M5 Max. The experiments used warm requests on AC and frozen 48 kHz mono audio. Each helper comparison timed resampling through raw text. Each signed recording replay timed simulated Stop through formatted text.

Appending CTC words after a matching preview ending improved helper time by 5.1% across nine equally weighted passages, with five alternating pairs at each of 18 new cutoffs. Six cutoffs improved by over 5%, and four slowed by over 5%. All 120 timed pairs, including six additional guards, produced identical raw text. The main saving occurred when the extra words eliminated an entire target verification pass.

A second candidate let CTC complete a clipped last word or remove provisional punctuation after three preceding words matched. It averaged 14.5% faster on 18 independent interior excerpts. On the 7.4-second recipe excerpt starting at 20 seconds, it dropped the final period in all five pairs. The signed app reproduced this in both run orders. The joint target verification gave the period and end-of-text equal BF16 scores of 222. The installed decoder gave the period 223 and end-of-text 222. The audio embeddings matched byte for byte. Removing trailing periods in the formatter hid the difference with the default setting. The raw transcript gate rejected this candidate.

The final candidate skipped CTC before encoding if the preview ended in a period, question mark or exclamation mark. It kept the clipped-word repair for open previews. Across 45 short excerpts, all 225 pairs matched in raw and formatted text. The 18 newly selected excerpts averaged 3.46% faster. Nine improved by more than 5%, six slowed by more than 5%, and four avoided a verification pass. The separate reruns of the previous 18 excerpts and nine guards averaged 7.30% and 8.46% faster. The fresh sample missed the predeclared 5% gate.

In a signed-app replay with three alternating pairs per recording, the candidate averaged 12.57% faster from simulated Stop through formatting on six short clips. Lunch fell from 142 to 124 ms, while the 9.25-second river excerpt rose from 173 to 180 ms. The separate 30-second project-update guard measured 315 vs 306 ms. A second signed comparison selected nine interior excerpts, one per source, with equal representation of the 2-, 4- and 8-second preview thresholds. It averaged 1.38% **slower** by the same paired statistic. The mean of the nine source medians was 204 ms for the installed app and 205 ms for the candidate. All 48 signed pairs across the two comparisons matched in raw and formatted text.

For full-corpus accuracy, each signed helper generated previews and transcribed all twelve original recordings through its normal HTTP endpoints, including 200 and 300 seconds. All preview IDs and raw and formatted transcripts matched. Both helpers had 13 word errors in 2,312 reference words (0.56% WER).

A five-pair focused replay revisited the two slowest sources in the broader signed comparison. The 3.4-second customer-feedback excerpt was slower in all five pairs with a median paired slowdown of 9.31%. The original three-pair block measured 59.86% on this excerpt, with wide variation between visits. The 3.3-second project update was 5.34% slower by paired median. All ten pairs returned identical text.

We also tested retrying the original verifier only when the CTC-assisted pass tied on its highest target score. The retry reused the audio embeddings and rebuilt the decoder caches. It recovered all 88 timed transcripts on 22 excerpts, but the two clips that consistently retried added 84 and 87 ms, respectively. That fallback was rejected for its effect on those short requests.

Keep the original preview verifier as the default. CTC can save tens of milliseconds when it finishes the transcript, but the gain did not repeat across the two signed workloads. The tested source patch, protocols, raw responses, and reproduction commands are in `artifacts/performance/ctc-qualification-20261124/REPORT.md`.

## Extending the decoder's eight draft tokens with CTC

NVIDIA's serving engine extends a draft during decoding when six consecutive MTP proposals agree with CTC. On 18 frozen short utterances, the installed decoder proposed end-of-text within the first six tokens in 14 of its 26 verification passes. Replaying those proposals showed that starting every round at six could save at most one net pass under optimistic matching. [NVIDIA's draft design](https://arxiv.org/html/2611.20095v1#S6)

We also measured a variant that keeps Nemo's eight proposals and runs CTC on demand. When all eight agree with a confident CTC sequence, it appends up to seven tokens and lets the full model verify them. The weekend and library excerpts each eliminated a pass and saved 23.2 and 18.9 ms respectively. Eleven of the 18 excerpts invoked CTC. Across all nine sources the warm helper improved by 0.08%, and pooled p95 increased from 186.3 to 194.5 ms. The AC screen used four alternating pairs per excerpt and two additional guards. All 80 paired raw transcripts matched. Keep the installed short-utterance decoder. The local report links the code and per-clip timings and gives replay commands in `artifacts/performance/research-swarm-20261124/REPORT.md`.

On 40, 60 and 90 s recordings the final prompt alone exceeded 512 positions, so the installed decoder could no longer reuse the 24 s preview. CTC reduced the number of continuation passes from 14 to 8, 20 to 14, and 30 to 19 respectively. Warm final requests improved by 15.6%, 6.7% and 11.0% by the median of three alternating AC pairs per recording. All nine pairs finished faster and returned the original raw text.

A full-corpus trial restricted CTC to final requests with multi-chunk prompts. All 49 recording previews and nine of 12 final transcripts matched. The 50 s recipe, 200 s library proposal and 300 s river restoration recordings changed punctuation. Both decoders made 13 normalized word errors across 2,312 words. In each case the first differing token came from a 16-position target pass. For the recipe the unchanged nine-position verifier tied on comma and period and selected comma. The wider verifier scored period one BF16 logit point higher. Disabling the CTC extension while retaining the alignment encoder outputs restored all three installed decisions.

Retrying an ambiguous punctuation decision with the original eight proposals restored the recipe and library transcripts. The river recording still inserted a comma. By that point earlier widened calls had changed the target-cache history. The retry began at token 819, whereas the installed pass for the same disputed word began at token 824. The local traces and reproduction sources are under `artifacts/performance/research-swarm-20261124/ctc-long/`.

Using CTC to supply the next eight guesses after an exact eight-token match kept the original verification width. It matched all 12 full recordings, 49 previews and all 1,040 emitted IDs across six independently selected interior excerpts. The 40, 60 and 90 s timing screen averaged 4.998% faster. The six independent excerpts averaged 4.74% faster, with 15 of 18 pairs improving. The 41.65 s recipe was 5.58% slower and needed 19 target passes where the installed decoder needed 16. Both timing screens fell short of the 5% criterion.

We also used the ready 24 s preview to supply the first eight-token blocks on long files, with either ordinary MTP or CTC afterward. Both variants changed the 200 s library transcript. The first installed MTP round accepted zero proposals, while the ready preview had eight accepted. The different cache history eventually changed punctuation even with equal nine-position verification widths. Keep the installed long-recording decoder.

We also compared Apple's November 20 MLX nightly with the installed 0.32.4 runtime. Warm helper latency improved by 3.2%, 1.6% and 1.8% on the 5, 10 and 30 s clips in five alternating pairs each. A separate sparse Metal projection for the original NVFP4 expert weights improved the 30 s project update by 5.9–6.2% across two visits. On eight other 26.5–30 s recordings it averaged 1.6% faster and required another 8.26 GB of model memory. Both experiments fell below the 5% threshold on the broader comparisons. [Upstream MLX build](https://github.com/ml-explore/mlx/actions/runs/44689659918)

## Warm requests under 30 seconds

On the 128 GB M5 Max, an extra preview at 18 seconds reduced warm final helper time by 17.03% across six recordings ending at 19.1–23.4 seconds. The preview itself cost a median 371 ms during recording. All twelve complete corpus recordings matched. A 23.4-second excerpt exposed a punctuation change on all three helper pairs. Signed recording replay reproduced the extra comma, taking 388 ms versus 415 ms for the installed schedule. This disqualifies the unconditional 18-second preview.

The revised schedule uses the longer preview only when it retains every token of the completed 12-second preview as a prefix. At Stop, Nemo snapshots both available hints. The finalized recording's frame count selects the new hint only below 24 seconds, even if a last microphone buffer arrives after Stop. Across six fresh excerpts with five alternating helper pairs each, this rule improved warm final helper time by 11.23%. It selected the longer offer on three of the six. Across another 36 cutoffs it selected the longer offer on 20, and all 36 complete target token sequences matched through end-of-text.

Three paired signed-app visits per passage measured real-time replay of saved audio through formatted response. The mean of the three per-passage median paired gains was 23.47% on the earlier guarded build. The 19.59-second project excerpt fell from 446 to 211 ms and the 23.37-second incident from 338 to 278 ms. The 21.36-second recipe retained the 12-second preview and went from 591 to 588 ms. Every timed raw and formatted transcript matched. All twelve full-corpus recordings retained 13 errors in 2,312 reference words. Preparing the additional preview occupied the helper for a median 383 ms during recording, including cases that later used the older hint. The replay timings are on AC and end before paste dispatch.

The final signed binary replayed the same recipe at 23.99 and 24.00 seconds. The shorter recording used all 63 tokens from its 18-second preview. At exactly 24 seconds, and at 24.04 and 24.25 seconds with an active 24-second preview, it selected the same 43 tokens as the installed app. A separate 18.04-second Stop interrupted the new preview and returned the same text in 420 ms versus 422 ms. Each cutoff had one pair.

Of 222 historical MLX deliveries, 190 ended before the extra preview could start, 11 ended between 18 and 24 seconds, and 21 reached the 24-second fallback. Only 11 of 208 sub-30-second recordings (5.3%) could use the new hint. Four of the eleven slowest short recordings fell in that window. Across all durations, none of the twelve slowest did. These counts describe opportunities on earlier builds. A recording in the window still needs a finished, matching preview.

A speaker-to-microphone test played a 20.75-second reference through the MacBook speakers. The signed candidate captured 22.51 seconds, dispatched paste 343 ms after Stop, and inserted all 55 words with the expected formatting in a focused native editor. The final request reused 37 preview tokens. The live log records the count without identifying the selected checkpoint. The MLX helper exited between 1,199.866 and 1,200.033 seconds after transcription. The daemon stayed ready and reported the model unloaded.

A separate prototype woke the GPU at Stop for recordings under 30 seconds when the helper had completed a job, had no outstanding recording work and had been idle for at least three seconds. The wake could run while the microphone closed. Live telemetry placed capture finalization at a median 19.79 ms on 204 earlier short deliveries. The benchmark used saved audio and varied the finalization interval from 15 to 25 ms. It measured Stop through formatted text. The prototype helper rejected late or duplicate wakes and gave queued final audio priority. Custom helpers had to advertise support before the controller sent this wake.

An unconditional wake made five short sources average 10.26% slower. Requiring the helper to be idle gave a 5.50% improvement on four eligible sources at 20 ms. Four other recordings on the guarded preview schedule averaged 8.30% faster across the three finalization intervals. A signed implementation with a freshness check averaged 6.53% faster across three eligible clips at 7.6, 15.7 and 21.9 seconds. All 18 paired raw and formatted transcripts, including the ordinary replay and 3 ms guards, matched. The last prototype averaged 3.89% faster in a one-pair confirmation. Four further counterbalanced rounds on the same three sources averaged 5.25% faster independently. Including the original confirmation, the three source medians improved by 2.64%, 7.05% and 4.61%, averaging 4.77%. This missed the required 5% pooled gain, so the Stop wake remains a prototype. Historical durations alone ruled out 166 of the 204 recordings. Battery, GPU energy consumption and physical Stop-to-paste speedups remain unmeasured.

Two changes preserved every observed target decision. Keeping the process's configured wired memory limit and checking for end-of-text after the first three speculative proposals saved 3.21% together on nine independently selected recordings of 1.29–7.68 seconds. Five counterbalanced three-way comparisons per source showed a 1.96% gain from wiring alone. The earlier check reduced speculative projections from 88 to 63. The three longer guards averaged within 0.1% of control. The combined change missed the 5% short-request target. [MLX wired memory limit](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_wired_limit.html)

A separate kernel avoided computing unused Mamba outputs when repairing a rejected preview. All 230 inspected FP32 layer states matched byte for byte. Complete helper latency across 18 short clips was within 0.02% of control, and pooled p95 increased from 183 to 187 ms. The per-source measurements, trial protocols and reproduction scripts are in `artifacts/performance/short-swarm-nov24b/REPORT.md`.

To exercise the updated app's normal saved-recording path with an accepted 18-second hint and a 24-second fallback, run the local signed bundle against the archived test audio.

```sh
run=artifacts/performance/short-swarm-nov24b
"$run/product/Nemo.app/Contents/MacOS/nemo" transcribe --replay-recording --json \
  "$run/schedule/consistent/audio/project19.59.wav" \
  "$run/schedule/consistent/audio/recipe24.000.wav"
```

## Longer 24-second recording previews on AC

The 48 kHz mono MLX capture path now offers up to 80 tokens at the 24-second preview. Earlier previews keep the 64-token cap. At Stop, the helper uses the extra tokens only when they fit in the existing 512-position verification window.

Two five-pair AC series on the 128 GB M5 Max measured warm replay from simulated Stop to formatted text. The 30-second project update fell from 368 to 334 ms, then from 366 to 328 ms with initial order reversed. The paired median reductions were 9.3% and 9.5%. The mixed-duration runs had a guard miss at five seconds (8.0% slower) and at ten seconds (9.8% slower). In focused five-pair runs those clips were 1.3% slower and 1.8% faster respectively. All 12 frozen recordings through 300 seconds matched raw and formatted text exactly. Both builds interrupted an active preview at the 24.4-second cutoff and returned identical text. Battery and live visible insertion were outside this run.

The local evidence and replay command are in `artifacts/performance/swarm-20261124-ztzoJv/REPORT.md`.

### Deeper drafting after an extended hint

When verification accepts more than 64 preview tokens, the default eight-token configuration uses up to 11 drafts for the remaining final decode. In five alternating pairs on AC, the 30-second replay median went from 327 to 311 ms. The paired median gain was 4.89%, just below the 5% screen. The five-second guard was 1.0% slower by paired median. All timed transcripts matched exactly. All 12 frozen recordings through 300 seconds matched raw and formatted text exactly.

The local protocol and paired results are in `artifacts/performance/swarm-next-aNGulz/PLAN.md`.

## Recovering long-clip latency on battery

The November 23 regression added a median **124 ms inside the MLX request** on both the 15- and 30-second clips. Audio finalization and formatting together changed by less than 2 ms. The last completed previews offered the same 40 and 64 tokens in both builds. What changed was the gap since the last GPU submission. The previous build issued a small Metal operation every second during capture. With periodic wakes disabled, the last previews started three and six seconds before Stop. Earlier interval experiments on this Mac also found a latency increase between two and three seconds of GPU inactivity.

The new build keeps the preview schedule, cache, draft depth and idle timeout. After eight seconds of capture it can submit one small Metal operation when speech falls quiet for 140 ms or resumes after at least half a second. It leaves at least half a second between a preview or wake and the next optional wake. Steady input produces only the scheduled previews. The same decision runs on microphone blocks and saved PCM. A pause-only prototype recovered the 30-second clip in its screen but missed at 15 seconds, where the recording ends in the next phrase.

Two five-round battery series on the M5 Max compared three warm profiles on the same 48 kHz PCM. The current control and candidate used signed Nemo app recording replay. The previous profile used its saved Rust capture adapter and original signed helper. Cases and visit order varied, and the second series reversed arm order. Each measurement starts at simulated Stop and ends after formatting.

| Clip | Previous profile | Current control | Speech boundaries, median [range] | Paired wait reduction vs current, first / repeat |
| --- | ---: | ---: | ---: | ---: |
| 5 s | 169 ms | 143 ms | 143 ms [124–161] | −6.2% / 3.9% |
| 10 s | 239 ms | 186 ms | 179 ms [171–200] | 2.6% / 2.5% |
| 15 s | 249 ms | 386 ms | 243 ms [232–259] | 39.3% / 35.6% |
| 30 s | 380 ms | 524 ms | 359 ms [350–390] | 27.6% / 32.7% |

All 40 matched triplets produced identical raw and formatted text. The candidate issued 0, 1, 3 and 11 speech-boundary submissions per recording respectively. The old periodic worker issued 5, 10, 15 and 30. These are request counts. Battery energy was not measured. The two longer inputs come from the same project update, so the results apply to those speech patterns. A user who holds the microphone open through extended silence can still encounter the GPU wake delay.

At five seconds the candidate gained 15.7% and 17.8% over the previous profile. The first series missed the 5% tolerance against the current control. Both series met that tolerance on the other three clips. Two follow-up blocks directly paired the current build and candidate on the five-second clip with only a one-second warmup. In ten pairs per block, the candidate was 0.35% slower and 0.80% faster by paired median. All 20 pairs matched exactly, and the candidate issued zero speech-boundary submissions on every five-second run.

The installed app then replayed the four clips on battery in 145, 183, 235 and 354 ms from Stop to formatted text. All four matched both controls. The signed running daemon and installed executable had the same SHA-256 prefix, `61e021af07ca`. The qualified bundle and the installed copy carried identical release executable and runtime digests in their install receipts. The installed recording replay also matched the capture-path control on all 12 frozen fixtures, through 300 seconds. Both had 13 word errors across 2,312 reference words. No ordinary dictation was logged for the new build during this verification, so the controlled timings cover Stop through formatted text.

The local protocol, signed controls, per-visit logs and paired results are under `artifacts/performance/pause-recovery/`. Reproduce in a fresh output directory on battery from the repository root.

```sh
p=artifacts/performance/pause-recovery
out=$(mktemp -d "$p/repeat-XXXXXX")
uv run --no-project --no-cache "$p/compare.py" qualify --candidate "$p/Candidate.app" --out "$out"
uv run --no-project --no-cache "$p/short.py" --app "$p/Candidate.app" --out "$out"
uv run --no-project --no-cache "$p/compare.py" corpus --candidate "$HOME/Applications/Nemo.app" --out "$out"
```

## Installed MLX profile on battery

On November 23, 2026, the signed app running on the M5 Max (`2fad8f6cb8e0`) moved previews to 2/4/8/12/24 seconds, used the 1 GB cache and eight draft tokens, and unloaded after 1,200 idle seconds. Each audio threshold queues one preview. Periodic GPU wakes are off.

The previous installed profile (`d92527c6b66e`) kept the model resident and issued one GPU wake per second during recording. This differs from the wake-free baseline in the original tuning experiment below. Two independent five-pair series ran on battery in the Mac's existing power mode. The new signed executable ran `transcribe --replay-recording`. The old Rust replay adapter drove the previous signed app's helper with the previous schedule and wakes. Both arms used the same 48 kHz PCM, warm model, and simulated Stop-to-formatted-text boundary. Visit and clip order alternated.

| Clip | Previous median | Installed median | New wait, first / repeat | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| 5 s | 170 ms | 145 ms | 14.1% / 17.5% shorter | 10/10 |
| 10 s | 237 ms | 188 ms | 23.5% / 17.8% shorter | 7/10 |
| 15 s | 251 ms | 377 ms | 45.1% / 50.5% longer | 0/10 |
| 30 s | 368 ms | 494 ms | 32.8% / 38.2% longer | 0/10 |

All 40 timed pairs returned identical raw and formatted transcripts. The installed app replayed all 12 frozen recordings in real time, including 200 and 300 seconds. Every raw and formatted transcript matched the earlier capture-path control, with the same 13 errors across 2,312 reference words. A separate old-versus-new ordinary file CLI comparison on identical WAV bytes also matched 12/12. Comparing a direct file input with the capture-converted input changed the result on three fixtures in the initial diagnostic, so each accuracy comparison uses its own input path.

The menu-bar daemon released its MLX helper 1,200.97 seconds after its last model job. On the next real dictation, the model reloaded during recording. Two ordinary recordings of 4.74 and 6.19 seconds supplied 23 and 16 preview tokens at Stop and reached paste dispatch in 197 and 207 ms. These observations verify live delivery. The paired speed comparisons above use saved audio.

The local evidence and reproduction commands are in `artifacts/performance/shipping-preview/PROTOCOL.md`. Run `uv run --no-project --no-cache artifacts/performance/shipping-preview/verify.py report` to regenerate the paired ranges and per-fixture checks.

## MLX previews with a finite idle timeout

On November 23, 2026, we replayed saved 48 kHz mono PCM on the 128 GB M5 Max on AC power. The app installed before the experiment coupled recording previews to its resident-mode GPU wakes. An isolated Rust controller drove recording ticks and PCM into the worker so every experimental arm could use a 1,200-second idle timeout, eight draft tokens and zero GPU wake requests. Each visit used the installed signed MLX helper, the same NVFP4 weights, a 25 GB wired limit, and a warm model. Elapsed timing starts at simulated Stop and ends when Rust finishes formatting the transcript. Hardware capture closure, paste and visible insertion are outside this measurement.

**Previews off versus on.** At the existing 3/6/12/24-second schedule and 2 GB cache, only the 15-second clip cleared the 5% gate in both independent series. Each series used five alternating pairs per clip. The second reversed the initial order. The 5- and 10-second inputs were the frozen lunch and garden clips. The 15-second input was the opening of the project update.

| Recording | Median Stop, off → on, ten pairs | Median paired reduction, first / repeat | Faster pairs |
| --- | ---: | ---: | ---: |
| 5 s | 316 → 307 ms | 2.7% / 1.8% | 7/10 |
| 10 s | 410 → 387 ms | 4.3% / −2.8% | 6/10 |
| 15 s | 500 → 391 ms | 21.0% / 21.7% | 9/10 |

**Schedule and cache screening.** Five matched rounds per clip crossed the two schedules with decimal 1 GB and 2 GB cache limits. Each cell below is a median in milliseconds. At the same cache size, the earlier schedule increased the number of preview tokens available at Stop from 10 to 15 on the 5-second clip and from 20 to 27 on the 10-second clip. Both schedules offered 40 tokens on the 15-second clip.

| Preview times | MLX cache | 5 s | 10 s | 15 s | Highest sampled helper footprint on the full corpus |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3/6/12/24 s | 2 GB | 321 | 392 | 409 | 27.78 GB |
| 3/6/12/24 s | 1 GB | 292 | 378 | 375 | 26.74 GB |
| 2/4/8/12 s | 2 GB | 143 | 353 | 411 | 27.79 GB |
| 2/4/8/12 s | 1 GB | 144 | 339 | 385 | 26.74 GB |

**Independent repeat.** The earlier schedule with a 1 GB cache qualified for five fresh pairs against the existing schedule with 2 GB. On the 5-second clip its median paired gains were 54.1% in screening and 26.9% on repeat. The 10-second gains were 13.2% and 52.9%. The candidate won all ten pairs at both durations, although the size of the gain varied. At 15 seconds it gained 1.1% and 14.3%, which missed the repeatable 5% gate. In the fixed-cache 2 GB comparison, the earlier schedule alone gained 55.0% and 10.4% at 5 and 10 seconds and lost 5.9% at 15 seconds. The clearest standalone benefit of the smaller cache was about 1 GB of sampled physical footprint.

All five configurations, including previews off, returned identical raw and formatted transcripts on all twelve frozen fixtures, including 200 and 300 seconds. Every configuration recorded the same 13 word errors across 2,312 reference words. This corpus check shortened the intervals between previews. All short-clip timing series used full elapsed recording intervals.

**The 24-second refresh matters on longer speech.** Five matched rounds on the full 30-second project update measured 522 ms with the existing schedule and 2 GB cache. Ending previews at 12 seconds took 622 ms at 2 GB and 605 ms at 1 GB. At 1 GB, adding 24 seconds as a fifth refresh raised the available hint from 40 to 64 tokens, brought the median to 507 ms and saved a paired median of 98 ms against the four-refresh 1 GB arm. All five pairs favored the fifth refresh. Against the original schedule and 2 GB, the paired gain was 4.4%, below the 5% gate. The five-refresh version matched the control's raw and formatted text on the entire frozen corpus and the 15-second excerpt. The repeated short-clip gains above were measured with the four-refresh implementation. Both versions schedule the same prefixes before 24 seconds.

**Idle expiry.** The production worker released a CPU-only test process after 1,199.996 seconds of actual idle time. A separate three-second timeout check used the real MLX helper, kept it available through a five-second recording, observed its exit after Stop and saw a new helper PID return the same transcript after reload.

**Cost of the earlier previews.** On the 15-second clip, a single refresh at 12 seconds and three refreshes at 3, 6 and 12 seconds each offered 40 tokens and returned identical raw and formatted text. Across two five-pair series, the helper used about 3.6–3.7 ms of CPU before Stop, down from 14.1 ms in both controls. Median paired Stop latency improved by 6.4% and 4.0%, missing the repeatable 5% gate. The 12/24-second schedule also matched all twelve frozen transcripts. Energy use was unmeasured.

Across all comparisons, the worker and helper logs corroborated 190 elapsed timing replays and 85 accuracy replays with zero GPU wake requests. The experimental controller, matched rows, excluded visits, helper logs, and timing protocol are under `artifacts/performance/finite-preview-nov23/`. The reproduction script `artifacts/performance/finite-preview-nov23/reproduce.sh` expects the original checkout at `af310317` and the pre-change signed helper.

## Short dictation previews

On November 19, the signed MLX update reached short dictations by refreshing at 3, 6, 12 and 24 seconds. Stop uses the most recent completed preview. The full model checks its proposals and retains the matching opening. On disagreement, the decoder trims attention state and repairs recurrent state before continuing. It keeps the existing single-window limit of 512 positions. Native nemo-speech uses its existing decoder.

| Saved audio | Previous policy | Updated policy |
| --- | ---: | ---: |
| 4 s | 202 ms | 135 ms |
| 5 s | 213 ms | 186 ms |
| 7 s | 258 ms | 169 ms |
| 10 s | 299 ms | 240 ms |
| 20 s | 434 ms | 312 ms |

Six alternating pairs per duration on AC measured simulated Stop through raw transcript receipt. The candidate won all 30 pairs. The earlier single four-second preview gave up the 30-second gain. Refreshing without keeping the verified opening made the seven-second clip slower when it encountered a disagreement. Retaining that opening avoided the full restart. On the seven-second case the previews occupied the helper for a median 422 ms during capture. Energy use is unmeasured.

**Fresh signed-bundle comparison on battery.** Three pairs per recording alternated the order using the same M5 Max, power source, model, waveform and one-second wake interval. A Rust replay adapter supplied PCM as it became available over the full recording duration, then timed the Stop command through receipt of the formatted transcript. The 30-second recording took **366 ms** with the previous helper and **373 ms** with the update. The held-out seven-second recording took **238 ms** and **169 ms** respectively. Reported AC and battery results use separate controls and timing boundaries.

| Stop during preview | Previous Stop to text | Updated Stop to text | Updated Stop to observed interruption |
| --- | ---: | ---: | ---: |
| 3.05 s | 148 ms | 146 ms | 8–10 ms |
| 6.075 s | 205 ms | 176 ms | 11–17 ms |
| 12.15 s | 305 ms | 227 ms | 4–6 ms |

Two pairs per cutoff used a shortened replay of the earlier recording ticks. For each candidate visit the driver observed the real helper start its latest preview, issued Stop while that preview was computing, and observed its interruption. The first cutoff had no completed draft. Later cutoffs could use an earlier one. Across the six visits, the helper yielded within 4–17 ms and returned the final text in 144–230 ms. Every raw and formatted transcript matched the control for the same cutoff.

**Installation and accuracy.** All twelve frozen clips, five acoustic variants and six additional cutoffs matched control raw transcripts byte for byte. We repeated the 23 comparisons through the installed helper and the archived previous bundle, including Rust PCM conversion and formatting. All 23 raw and formatted transcripts matched. The installed copy also repeated the 30-second case (374 ms), held-out seven-second case and three active-preview cutoffs. All five matched control, and the three interruptions took 5–14 ms. The signed app passed signature verification and the installer confirmed the running executable. The replay covers WAV finalization from saved PCM, local HTTP, inference and receipt of text. Hardware capture closure, Paste dispatch and visible insertion have separate timing boundaries.

Local evidence and replay scripts are in `artifacts/performance/short-swarm-FJyPvH/`. The AC observations are in `bounded/confirm-full-4-5-7-10-20.jsonl`, exact transcript checks in `bounded/accuracy-full.jsonl`, the installed corpus comparison in `resume-corpus.jsonl`, and the complete on-battery pairs and post-install cutoff observations in `resume-qualify.jsonl` and `resume-installed.jsonl`. Run `uv run --no-project python artifacts/performance/short-swarm-FJyPvH/resume-gates.py --gate --installed` from the checkout to check the recorded results without running the model.

**Follow-up battery experiments.** None of three experiments met the repeatable 5% short-dictation target. Reusing overlap-safe resampling would save 1.74 ms on the held-out seven-second clip, where the entire resampling stage took 2.23 ms. Skipping terminal draft-cache work saved 1.83 ms in the compressed paired screen on that clip. The independent elapsed replay instead ran 2.77 ms slower by paired median. Its 30-second median was 364 ms versus 359 ms for the installed control, and all 23 raw and formatted transcripts matched. Trimming the second preview to a pause reduced helper busy time by 9.74 ms on a separate seven-second clip, but added 4.66 ms after Stop. The two active previews in that test yielded within 4 ms. The protocol, exact patches and replay commands are in `artifacts/performance/short-round-MlJ26o/REPORT.md`.

## Recording-time MLX preview

In the earlier single-preview installation on November 19, 2026, the MLX helper returned the same 87 words and
punctuation on the 30-second project update in **371 ms** from simulated Stop
to private clipboard readback, down from **592 ms** without a preview. All nine
preview-ready replays across packaging and installation finished below 500 ms.

| 48 kHz project update, M5 Max on AC | Pairs | Ordinary decode, median | Ready preview, median (range) | Median paired reduction |
| --- | ---: | ---: | ---: | ---: |
| Signed package | 6 | 587 ms | 362 ms (352–377) | 38.0% |
| Installed bundle | 3 | 592 ms | 371 ms (369–378) | 37.4% |

**Where the time went.** A seven-run profile of the previous decoder put
275 ms in target verification, 129 ms in prompt prefill and 91 ms in draft
generation on the 30-second clip. Nemo now takes one snapshot of the first
24 seconds of microphone samples while the recording continues. The packaged
helper spent a median 455 ms generating up to 64 candidate tokens before
Stop. Once the full audio arrives, a single model pass reads both the final
prompt and those tokens. Nemo keeps them only if the model predicts every
one and the sequence fits in its 512-position prefill window. A disagreement
causes a fresh decode. In the earlier room-echo experiment that retry cost
135 ms (683 vs 548 ms) and preserved the original transcript.

**What happens if you stop early.** Stop reads the current recording’s ready
tokens once and submits all the audio. An unfinished preview produces no
dependency on its result. The helper checks for a waiting request between
groups of 12 decoder layers and abandons the preview. We issued Stop at 0, 75
and 150 ms after the helper acknowledged starting a real preview. Each final
WAV ended at the corresponding 24.000, 24.075 or 24.150 seconds.

| Interruption test | Trials | Stop to interruption observed | Stop to copied text with overlap | Exact matches to ordinary decoding of the same cutoff |
| --- | ---: | ---: | ---: | ---: |
| Signed package | 6 | 4–34 ms | 575–678 ms | 6/6 |
| Installed bundle | 3 | 7–19 ms | 487–501 ms | 3/3 |

**Accuracy.** We replayed all twelve frozen recordings (1–300 seconds) and
five variants of the project update covering lower volume, ambient noise,
room echo, trailing silence and combined changes. Their raw transcripts,
including punctuation, matched the previous signed helper byte for byte
after the same Rust PCM-to-WAV conversion. The 30-second reference had zero
word errors. A second check sent the original WAVs directly through the installed
helper with preview tokens where eligible. All 17 matched the frozen raw
transcripts from the previous decoder. The installed CLI also returned the
exact 30-second reference.

**Measurement boundary.** A replay controller supplied saved PCM to the
production recording-preview, WAV, backend and output code. We alternated
the order within each timing pair, used the same resident NVFP4 model,
eight-token draft depth and one-second GPU wakeups in both conditions, and
waited six seconds after the 24-second mark before Stop. The timer included
WAV conversion, local HTTP, inference, formatting, writing to a private
macOS clipboard and reading it back. Physical microphone shutdown, the menu
event loop and visible insertion into a foreground app require separate
measurements. The installed executable and runtime resources matched the
signed package. Its executable SHA-256 was
`8cf7ea69458ce64f43c5584630e8b4d5aa571c40bae58c578a286d7cdac0cf0b`.

**Why the one-second wake interval.** The earlier two-second interval performed
well on short speech. In the preview prototype, a one-second interval put
12/12 finished previews below the 500 ms Stop target. At two-second spacing,
5/6 qualified. Wakeups and previews run only during recording on resident
MLX. Short recordings skip the preview. Native nemo-speech uses its ordinary
decoder. These trials measured latency. Energy use is unmeasured.

The [illustrated guide](dictation-performance/index.html#recording-preview)
shows the comparison. The local trial directory
`artifacts/performance/mlx-preview-install-yAl09E/` contains the replay
controller, `validate.py`, and per-trial JSON. From the repo root, rerun
the post-install series with
`uv run --no-project python artifacts/performance/mlx-preview-install-yAl09E/validate.py installed`.
The historical interruption and token verification tests are available at
`9e1327c6ec:scripts/tests/test_mlx_capture.py` and
`9e1327c6ec:scripts/tests/test_mtp.py`.

## Reducing warm latency below 585 ms on the 30-second project update

The final signed candidate took **552 ms** in the first six pairs and **558 ms**
in an independent six-pair repeat. The installed build took **684 ms** and
**693 ms** in those same series. All twelve measured warm requests on the
candidate finished below 585 ms and returned the control's 87-word transcript.

On November 19, 2026, the installed app had the full-vocabulary MLX draft decoder.
The earlier 585 ms measurement used an experimental decoder with a 16-token
shortlist and asynchronous submission every twelve target layers. For this
comparison we copied the installed, signed app and used its controller for
all candidates. We kept the shortlist and twelve-layer scheduling and made
two further changes in the historical decoder (`9e1327c6ec:scripts/nemo_mtp.py`).

1. The draft decoder now keeps up to eight proposed token IDs on the GPU,
   reads them back together and truncates at the first proposed end token.
   This removes a CPU wait between successive proposals and preserves the
   target's verification batch shape.
2. While processing the prompt and updating the draft after verification, the
   draft attention layer still updates its cache for every input position.
   Only the last position supplies the next proposal. Running the draft expert
   layer on that one position skips work on the discarded outputs. The target
   model still verifies each batch and chooses the emitted tokens.

Each row uses six pairs of signed app visits on AC power on the 128 GB M5 Max
(macOS 26.5.2). The pair order alternates. Each visit loads the NVFP4 model and
transcribes the same saved 48 kHz mono WAV twice through `nemo transcribe --json`.
The table reports the second request on the warm helper, from request submission
through the returned text. Live Stop-to-text also includes capture finalization
and text delivery.

| Clip and trial | Installed median (range) | Final candidate median (range) | Median paired reduction |
| --- | ---: | ---: | ---: |
| 30 s project update, first series | 684 ms (680–809) | 552 ms (547–559) | 19.5% |
| 30 s project update, independent repeat | 693 ms (686–707) | 558 ms (556–566) | 19.4% |
| 5 s lunch message | 188 ms (188–195) | 161 ms (158–162) | 15.3% |

We also reran the decoder that originally produced 585 ms against the final
candidate using the same controller. It took **603 ms** (593–819) versus
**563 ms** (559–571). The final candidate won all six pairs with a median
paired reduction of **6.5%**. The historical 585 ms and the new 603 ms both
measure the earlier implementation under their respective run conditions.

Median sampled peak helper footprint on the 30-second file was 27.6 GB for
the installed build and 27.8 GB for the candidate in both series. Median
model load took 2.92 and 2.91 s for the control, and 3.01 and 2.92 s for the
candidate. The live app stayed available. When a real dictation overlapped a
comparison, we retained the incomplete run and started a new series when idle.

The first candidate only batched the draft reads on top of the earlier
prototype. Its 30-second medians were 567 and 612 ms against installed controls
of 676 and 708 ms. It won all twelve pairs but missed the absolute target in
the second series, so we looked for work we could remove. Against the
twelve-layer prototype itself, batching alone won four of six pairs, with a
3.2% median paired reduction (618 to 597 ms). Changing the shortlist selection
order saved only another 2.5 ms in the helper screen, so we kept the original
tie handling.

In a six-round helper screen, computing the draft expert output only at the
last position reduced the 30-second median from 625 to 585 ms, winning five of
six rounds against the adjacent control runs. The 5-second median went from
168 to 160 ms. Submitting the draft cache update asynchronously took 608 ms
alone and 611 ms combined with the last-position change. We kept the synchronous
cache update for the final signed comparison.

The two signed bundles returned byte-identical text on all twelve frozen
recordings (1–300 seconds) and five versions of the project update with changes
to volume, noise, echo or trailing silence. The 30-second original and all five
variants had zero word errors. Both builds made the same 506 errors against
499 reference words on the 200-second library proposal. The comparison checks
punctuation and capitalization as well as word errors.

The local evidence directory is `artifacts/performance/sub585-pmwykO`. It
contains signed app copies, the input hashes, exact responses and individual
timings. `trial1` and `trial2` record the first candidate. `refined-1`,
`refined-2`, `refined-short-retry3` and `prototype-vs-final` record the
final decoder. `accuracy` and `refined-accuracy` hold the per-file transcripts
and word-error counts. The control and measured build have code-signing hashes
`d2b83d5c7463c8a2763cd93c9e24f286411fa47a` and
`b28113184ded5be644f039ba1b6325553f4d8a83`. The signed handoff bundle
(`56a39e031c5324b0b11b3e2756bc82381fcdd7cb`) adds a source attribution
comment. Its compiled Python code is byte-identical to the measured build.
Two more pairs with that bundle took 561 and 571 ms and returned exactly the
same text. The installed controls took 696 and 703 ms. These visits are in
`handoff`. To repeat the silent comparison from the repository root, use a
fresh output directory.

```sh
run=artifacts/performance/sub585-pmwykO
out=$(mktemp -d "$run/replay-XXXXXX")
uv run --no-project .agents/skills/optimize-nemo-inference/scripts/compare-bundles.py \
  --baseline "$run/Control.app" --candidate "$run/Nemo.app" \
  --seconds 30 --rounds 6 --output "$out/30s"
```

The signed handoff bundle was installed at `~/Applications/Nemo.app` on
November 19. The menu bar daemon reported the installed executable's SHA-256
and ran the bundled MLX helper. A silent replay through the installed binary
returned the same 87-word transcript on both requests. The warm request took
546 ms. The terminal launcher recognized the signed receipt and connected to
the running app. The installer log, backup path and replay evidence are in
`artifacts/performance/sub585-pmwykO/installation-2FGtxr`.

## Faster speculative decoding on 30-second dictation

On November 19, 2026, the signed Nemo app on the 128 GB M5 Max transcribed the
same 87-word project update in **601 ms**, down from **688 ms** on the previous
build. These are median warm file-request times. The helper proposes up to eight
tokens at a time. Each proposal previously read the original 131,072-row BF16
vocabulary projection, about 705 MB. The new path first scores the vocabulary
using a groupwise 4-bit copy, then scores the best 16 token IDs again using the
original BF16 rows. The full target model still chooses the first token and
verifies every subsequent batch. The additional resident weights occupy 189 MiB.
They are prepared once during model load and require no work between requests.

Six alternating pairs of signed app runs used `nemo transcribe --json`, an
isolated config per build, and the same 48 kHz PCM16 files. Each visit loaded
the model, then transcribed 5, 30, 5 and 30 seconds. The first request primed
the model. All 12 warm 30-second requests on the new build beat their paired
controls, with a 12.7% median paired reduction. Warm 5-second requests fell
from 187 to 170 ms (six pairs). Median model load was 2.19 s before and 2.20 s
after. File replay exercised Nemo's normal inference request and returned text
to stdout without operating the speakers, microphone or clipboard.

The separate in-process experiment measured the helper itself.

| Warm measurement | Original | Shortlist | Median reduction within pairs |
| --- | ---: | ---: | ---: |
| 30 s speech, helper | 736.2 ms | 667.2 ms | 12.2% |
| 5 s speech, helper | 206.1 ms | 192.7 ms | 6.8% |

Eight pairs per duration alternated which decoder ran first. Each candidate
beat its paired control on both durations. The two timing columns are medians
of the individual builds. The percentage column is calculated within each pair.
Both paths ran in the same process with the same resident NVFP4 model, eight
draft tokens, 25 GB wired limit and 2 GB cache. Input was mono 48 kHz PCM16 on
AC power. Helper timing includes resampling and detokenization.

### Where the decoder spent its time

This profile predates recording previews. See [the current stage breakdown](#where-an-mlx-request-spends-its-time).

Seven warm profiles of the original 30-second path had a median of 698 ms.
The input produced 439 prompt positions and 95 output tokens. Across 11 target
verification passes, the target accepted 85 of 86 proposed tokens.

| Stage | Median |
| --- | ---: |
| Resample microphone-format audio | 12 ms |
| Encode audio and prepare prompt | 29 ms |
| Prefill decoder and initialize draft state | 136 ms |
| Draft tokens | 187 ms |
| Verify proposals with the target | 291 ms |
| Repair caches and prepare next draft | 38 ms |
| Finish transcript | <1 ms |

Following the [inference optimization skill](https://github.com/sybil-solutions/inference-optimisation-skill),
we timed the decoder at its existing CPU/GPU synchronization boundaries. Target
verification was the largest stage. Drafting offered a smaller, independently
testable change because it read the full vocabulary matrix 86 times for this
clip. A cached recurrent scan improved the exploratory median by 4.2%, below
the 5% retention threshold. Deferring draft-token reads improved it by 0.6%.

### Accuracy and reproduction

Both builds returned byte-identical text on every frozen fixture from 1 to
300 seconds, including punctuation and capitalization. The 30-second clip had
zero word errors. Both builds made 506 word errors against 499 reference words
on the 200-second stress case. Directly using a 4-bit or 8-bit head for draft
selection changed the transcript on that case, so neither passed. Re-scoring
the shortlist restored the baseline transcript. Different draft proposals can
change target batch shapes and low-precision rounding near ties, so future
changes still need the full corpus comparison.

Five additional silent replays varied volume, background noise, room echo,
padding and combined quiet speech with noise. Both decoders returned identical
text with zero word errors on each identical input.

Earlier live checks delivered the project update to the clipboard in 759 ms on
the control and 747 and 707 ms on the candidate. Playback and microphone
capture produced a different waveform on every take. The control matched the
reference. Both candidate takes differed, and the second added three words.
A same-waveform comparison of those microphone takes was unavailable. These
are individual Stop-to-clipboard observations, not an estimate of typical
delivery latency or proof of equivalence on those captures.

The installed bundle uses the previous controller payload and the new runtime
receipt `d66f6be4bc8548501b12eb2c998377d270715c7eb8f379cbc331498b01917b57`.
Its signature verified after a silent transcription through the installed
binary. That final 30-second request took 640 ms and matched all 87 words.

Validate the frozen corpus with `uv run --no-project scripts/speech_corpus.py`.
For an A/B, start the pinned helper with the old and new runtime on the same
48 kHz copies of the fixtures, warm both, alternate first position and compare
raw transcripts before calculating latency. The local run in
`artifacts/performance/decoder-ZqoljL/` includes the pinned baseline helper,
signed-package pairs (`app.json`), helper samples (`production.json`),
stage samples (`stages.json`), perturbed inputs (`variants.json`) and the
final installed verification (`installed-silent.json`). Target verification
remains the largest stage in the baseline profile.

For a quiet spot check, pass a decoded fixture directly to the signed app:

```sh
wav=$(mktemp -d)/project-update.wav
afconvert -f WAVE -d LEI16@48000 -c 1 benchmarks/speech/audio/030s-project-update.flac "$wav"
"$HOME/Applications/Nemo.app/Contents/MacOS/nemo" transcribe --json "$wav" "$wav"
```

The second result uses the resident model in the same CLI process. For actual
Stop-to-dispatch timings, `uv run --no-project scripts/latency-report.py`
reads the daemon's existing timing events from ordinary dictation. Both checks
can run without playback or test microphone capture.

The follow-up [target verification profile](target-verification-m5-max.md)
measures the installed shortlist decoder and breaks down its expert layers.

## Engines

Measured November 9, 2026 through the app's own request path, five alternating rounds,
medians with min–max. Full tables, cold loads, failures and limits are in the
[engine comparison](engine-comparison-2026-11-09.md).

| clip | `nemo-speech` warm | `mlx-audio` warm (MTP, 8 drafts) | speedup | word errors |
| --- | ---: | ---: | ---: | --- |
| 5 s | 310 ms (304–334) | 188 ms (183–192) | 1.65x | 0 / 0 |
| 20 s | 761 ms (748–803) | 468 ms (458–488) | 1.63x | 0 / 0 |
| 30 s | 1072 ms (1056–1140) | 670 ms (657–695) | 1.60x | 0 / 0 |
| 60 s | 1916 ms (1891–2003) | 1235 ms (1213–1298) | 1.55x | 2 / 2 |
| 100 s | 3036 ms (2998–3139) | 1974 ms (1936–2019) | 1.54x | 0 / 0 |

- **What shipped:** both engines sit behind one interface and are selected by `backend`
  in `config.toml`. The default is unchanged: the bundled `nemo-speech` runtime (still
  `mtp_draft = 0`). `mlx-audio` is opt-in with `nemo backend setup mlx-audio` and
  `nemo backend use mlx-audio`.
- **Memory:** `nemo-speech` 20.2 GB; `mlx-audio` 27.0 GB after a warm pass and 28.5 GB
  at peak, with its buffer cache now bounded at 2 GB. Unbounded it reached 38–40 GB.
- **Process-cold, file cache warm:** both engines load in 2.2–2.4 s; a cold 30 s request
  totals 3.5 s on `nemo-speech` and 2.9 s on `mlx-audio`.
- **One second of audio is not faster** (1.05x): that request is fixed cost.
- **Not measured on this build:** capture, clipboard, visible insertion, and p95.

Setting it up by hand is [documented here](mlx-audio-setup.md). The earlier HTTP-level
[MLX-Audio experiment](mlx-audio-experiment.md) and the
[interface proposal](pluggable-inference-backend.md) are kept as history.

A separate [conservative VAD experiment](vad-experiment.md) tested trimming leading and trailing silence before inference. It preserved reference words in the tested speech cases, but the delivery-time gains missed the experiment's retention gate, so VAD was not added to the app. The report records the measurements, limits, and conditions for revisiting that decision.

## MLX-Audio resampling for 48 kHz microphones

On November 19, 2026, faster resampling reduced warm MLX-Audio request latency by
9–14% for 5–30 second recordings on the 128 GB M5 Max. All 48 warm transcript
pairs matched exactly. Each duration had 12 warm requests per build across six
alternating rounds through `nemo transcribe` in the signed test package.

| Audio | Before | After | Median paired reduction |
| --- | ---: | ---: | ---: |
| 5 s | 210.5 ms | 191.6 ms | 8.6% |
| 10 s | 348.8 ms | 308.6 ms | 10.7% |
| 20 s | 566.4 ms | 481.7 ms | 14.2% |
| 30 s | 825.4 ms | 707.0 ms | 14.2% |

The frozen corpus decodes at 16 kHz, which skips the resampling used by the
laptop's 48 kHz microphone inputs. Timing the audio reader separately on 48 kHz
copies of the same speech exposed about 130 ms of CPU work for the 30-second
clip. Using overlap-add FFT convolution with the same anti-alias filter, edge
padding, and decimation phase cut the audio reader and resampling stage to
about 9 ms. The helper uses this path for 48 kHz mono PCM16 going into the 16 kHz
model. Other formats use MLX-Audio's existing reader.

The experiment held the NVFP4 weights, eight-token speculative decoding, and
2 GB buffer cache fixed. Early exploratory timings were set aside after Blender
overlapped the cache experiment and a live dictation interrupted the first
resampling screen. The first screen also shared a control path with the working
tree and picked up an edit. The final comparison used separate helper paths and
retried interrupted pairs. The two stress clips produced identical text between
builds, including the existing 200-second recognition failure. Peak helper memory
through 100 seconds rose from 28.50 GB to 28.85 GB. These file replays measured
request latency and did not measure microphone-to-paste latency.

To reproduce the workload, convert the frozen FLAC fixtures with
`afconvert input.flac output.wav -f WAVE -d LEI16@48000 -c 1`. Give both builds
the same WAVs and use the same installed weights with isolated configurations.
Use one fresh CLI process per visit, record its first request separately, and
compare the subsequent `request_ms` events and transcripts for matched clips.
Alternate build order and repeat a pair if another GPU workload or live
dictation overlaps it. The local run retains its launch scripts, fixture hashes,
raw transcripts, and decision log in
`artifacts/performance/m5-max-fHQUHk/`. See the
[inference optimization guide](https://github.com/sybil-solutions/inference-optimisation-skill)
for the one-variable and alternating-control method.

After installation, the running app reported MLX-Audio and a 48 kHz mono input.
The installed bundle passed signature verification and its CLI transcribed the
5-second 48 kHz fixture with the expected words.

## First request after model loading

A profile of 48 kHz capture pointed to SciPy's first import on the resampling path.
We tested two changes against the installed overlap-add build on November 19.
Importing SciPy concurrently with model loading shortened the first request, but
increased median load plus first request from 2.76 to 2.84 seconds. We dropped it.

The installed version computes the same 385-tap Kaiser filter with NumPy and
uses 8,192-frame overlap-save FFT blocks. NumPy already loads with the model.
Across all 12 frozen 48 kHz fixtures (1–300 seconds), the largest absolute
sample difference from the pinned MLX-Audio reader was below 1.17 × 10⁻¹⁰ at full scale.

| Median across six fresh processes per build | SciPy overlap-add | NumPy overlap-save |
| --- | ---: | ---: |
| First 5 s request after model load | 625 ms | 229 ms |
| Model load plus first 5 s request | 3,034 ms | 2,824 ms |
| Repeat 5 s request | 192 ms | 192 ms |
| Warm 30 s request | 723 ms | 737 ms |

Each pair alternated build order on AC power and used the same weights, draft
length, cache settings and three recordings (5 s, 5 s, 30 s). All 18 transcript
pairs matched exactly. The installed CLI also matched the previous build on
60-, 200- and 300-second recordings and on 16 kHz mono, 44.1 kHz mono and
48 kHz stereo inputs. The 200-second stress case still had 101.4% word error
rate. The 30-second median rose 2%. These are process-cold
comparisons with normal macOS file caching. Model load and request medians
come from different observations and need not sum to the median total.
The local comparisons, fixture checks and scripts are in
`artifacts/performance/first-request-REO5q7/`.

To replay the three requests on the installed build from the repository root:

```sh
capture_dir=$(mktemp -d)
for clip in 005s-lunch 030s-project-update; do
  afconvert "benchmarks/speech/audio/$clip.flac" "$capture_dir/$clip.wav" -f WAVE -d LEI16@48000 -c 1
done
"$HOME/Applications/Nemo.app/Contents/MacOS/nemo" transcribe --json \
  "$capture_dir/005s-lunch.wav" "$capture_dir/005s-lunch.wav" "$capture_dir/030s-project-update.wav"
```

The CLI starts its own model process. Read its `model_load` and `transcription`
events on stderr to distinguish loading, first-use work, and reuse. The desktop
app has a separate resident engine.

## Keeping the model ready between dictations

The installed M5 Max configuration uses these preferences in
`~/Library/Application Support/Nemo/config.toml`. Restart Nemo after editing them.

```toml
idle_unload_seconds = 0
preload_model = true
```

Zero disables idle expiry. The model loads in the background as Nemo opens. A
hotkey press can start recording immediately, and transcription reuses that
worker. Stopping a very short recording during the initial load can still wait
for readiness. Quitting Nemo releases the model. To restore the previous
five-minute profile, use `idle_unload_seconds = 300` and `preload_model = false`.

On the resident build before the recording-only GPU change, one observation spanning 310.16 idle seconds kept
the same engine PID. Its footprint was 26.67 GB at both endpoints. It accrued
3.7 ms of process CPU time and logged zero reloads or transcriptions. This
measures the engine process only. The next live dictation emitted a successful
transcription with `reused_model = true`, zero model-load time and successful
delivery.

A five-second fixture took 188–191 ms in two immediate repeats, then 505 ms
after 310 seconds without a request to the same isolated model. This single
idle trial demonstrates reuse and shows how much HTTP response time varied within one
resident process. The measurement includes both host and device work.

To test periodic warming, we used 100 ms of 48 kHz silence, capped generation
at one token, and let the engine sit for 15 seconds before each comparison.
Four alternating pairs produced these medians:

| Work issued after the idle interval | Probe occupancy | Following 5 s request |
| --- | ---: | ---: |
| Real dictation only | 0 ms | 386 ms |
| Silent probe immediately followed by real dictation | 325 ms | 190 ms |

The helper processes one request at a time. A dictation arriving during a probe
could wait for its remaining runtime. The installed profile sends zero synthetic
transcriptions.

A second experiment replaced decoding with a 32-element MLX GPU reduction.
After 15 seconds, the median control request took 378 ms. Issuing the small
operation immediately before transcription occupied the helper for 183 ms,
then the request took 206 ms. With five seconds between the operation and
transcription, the request took 411 ms. Each condition had four observations,
in alternating order. The measured cost includes the local HTTP round trip.
We then varied the gap between two synchronized GPU operations. Across three
observations per gap, the second operation took a median 2.3 ms at one second,
7.2 ms at two seconds and 225 ms at five seconds, including local HTTP. These
measurements bracket the useful interval on this laptop. They do not establish
a hardware timeout across workloads or power modes.

The initial resident MLX profile submitted the 32-element operation every two seconds **only while the microphone is recording**. The call submits GPU work
asynchronously. The worker can accept a real job between pulses, and a failed
wake request disables pulses for that recording. The app caps the optional
HTTP wait at 50 ms. Leaving the recording state on Stop, Cancel or input loss
releases the recording's token. A queued pulse checks that token before it runs.
Neither audio nor a generated token is involved.

To screen the recording-only approach, each visit had six seconds idle and a simulated
five-second recording, followed by the same real five-second speech fixture.
Four alternating pairs compared capture with and without one asynchronous
submission per second. Median request latency immediately after the simulated
Stop fell from **395 to 223 ms (43%)**. The 20 submission acknowledgments took
**0.7–1.5 ms** each, with a 0.95 ms median. That measures CPU-side request
occupancy, not GPU execution time or battery energy. Transcripts matched in
every pair. This comparison used the production MLX endpoint. Physical capture
and clipboard correctness were checked separately.

To select the longest useful interval, each trial waited six seconds after the
previous request, sent two asynchronous GPU submissions at the tested spacing,
then waited one full interval before sending real speech. This measures the case
where the user stops just before another submission would be due. Four rounds
rotated the interval order and retained identical transcripts.

| Interval during recording | Median 5 s speech request |
| --- | ---: |
| 1 s | 222 ms |
| **2 s** | **227 ms** |
| 3 s | 406 ms |
| 4 s | 412 ms |

The two-second interval halves the number of submissions and stays within the
preselected 3% median latency tolerance of one second. It was the longest
tested interval that qualified. Intervals between two and three seconds were
not measured. A four-second trial reached 635 ms. Desktop activity and clock
changes remain sources of variation.

The signed app also captured a spoken fixture through the Samson Q9U and
delivered the expected words to the clipboard in the isolated acoustic check.
The final installed build transcribed 7.34 seconds of captured audio in 269 ms,
with zero additional loading time. Stop to clipboard dispatch took 289 ms. A separate startup check held model
preparation open, issued the recording command, and observed microphone
capture while the loader was still running. In a lifecycle check with the
installed executable and an instrumented helper, the helper saw zero wake
requests before recording, three during capture at 2.006-second intervals,
and zero in the 2.3 seconds after cancellation. The final bundle passed code
signature verification and matched the responding installed executable.

The decoder experiment below uses the November 19 resident build as its
baseline. Its installed executable had SHA-256
`1f699d7e88e3b333b54ffe9001567681adaa10ba642099955e85874f4dd364ce`.
The acoustic acceptance record is `artifacts/performance/first-request-REO5q7/a3/roundtrip/results.json`;
the wake interval and cancellation check is `two-seconds.log` in the same run.

### Recording-only GPU warming on nemo-speech

In the original two-second experiment, we kept GPU wakeups specific to resident MLX. On November 19,
2026, we tested the default `nemo-speech` Metal backend on the 128 GB M5 Max
running macOS 26.5.2 on AC power. We looked for at least a 5% median reduction
in Stop-to-text time, with warming faster in at least five of six pairs.
None of the tested intervals met both criteria.

| Speech | Idle before recording | Pulse interval during recording | Median paired change in Stop-to-text | Pairs faster |
| ---: | ---: | ---: | ---: | ---: |
| 30 s | 8 s | 2 s | 0.3% faster | 3/6 |
| 30 s | 190 s | 2 s | 5.2% slower | 1/4 |
| 5 s | 6 s | 1 s | 0.6% faster | 4/6 |
| 5 s | 6 s | 2 s | 1.5% faster | 4/6 |

Each pair used the same resident decoder and frozen recording, with and without
pulses. The test server submitted a 32-thread Metal kernel that wrote 128 bytes
on its own queue at recording start and at the listed interval. The timer ran
from captured PCM being ready at simulated Stop through WAV conversion, native
inference, text formatting and a private macOS pasteboard write. This excludes
model loading, physical microphone shutdown and the foreground app's paste.

One long-idle pair went from 4,426 ms to 1,117 ms. Median system-wide GPU use
during those simulated recordings was 55% without warming and 12.5% with it.
The other three pairs favored the control. We retained all four and ended the
comparison once five wins in six pairs was impossible. A separate eight-second
screen with just two pulses, nominally 50 ms or one second apart, also missed
the threshold on both clips.

All 74 timed transcripts matched the shipped native decoder byte for byte and
had zero word errors against the two reference recordings. The measurements
establish no useful maximum pulse interval for this backend on this machine.
The trial data include each control, its matched candidate and the measured
gap between the last pulse and replay. [Download the trial timings (CSV)](native-gpu-warming-m5-max.csv).

### Ranked latency opportunities on this Mac

| Priority | User outcome and baseline | Target and experiment |
| --- | --- | --- |
| 1. Avoid reloads after a pause | Five-minute expiry previously discarded a roughly 2.3 s load | Keep the same engine past 300 s with zero inference jobs. Observed on the installed app. |
| 2. Reduce the first real request | The 5 s recording previously took 625 ms after loading | Save at least 150 ms, with 350 ms as the stretch target. Six alternating pairs showed a 396 ms difference between medians. |
| 3. Reduce steady decoding latency | The new build measured 737 ms for a warm 30 s recording | Proposed goal of 5%, stretch 15%. Profile token generation and replay identical audio before changing the decoder. Token-level time has yet to be measured in this experiment. |

Metal already offloads the decoder to the GPU. The pinned llama.cpp includes M5 tensor support. `serve --threads 4` controls HTTP workers; actual inference CPU threads are `--asr.backend.threads` (zero selects up to eight). The bundled nemo-speech engine cannot use MTP or DFlash on Metal. The MLX-Audio results above use MTP. The high-concurrency 128 GB server preset targets throughput, whereas Nemo submits one dictation at a time. See the pinned [platform support](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/6a62501107e1894723880f1094a286ea996a0ec7/docs/salm/models.md), [configuration](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/6a62501107e1894723880f1094a286ea996a0ec7/docs/salm/configuration.md), and [Metal device implementation](https://github.com/ggml-org/llama.cpp/blob/bd4f514db14d87fded667787a7a963bfbaa98e89/ggml/src/ggml-metal/ggml-metal-device.m).

The laptop was on AC power with `powermode = 2` for both AC and battery. High Power Mode was already enabled. Apple describes it as extra cooling capacity for sustained intensive workloads; these tests do not establish a benefit over Automatic Mode. See [Apple's power mode guidance](https://support.apple.com/en-us/101613).

## October installation history

The combined performance/settings update was installed at `~/Applications/Nemo.app` with five-minute retention, parallel loading during recording, local JSON telemetry, trailing-period settings, launch-on-startup controls, and recording sound packs. Its executable matches the signed package, and code-signature verification passes. Its settings were `idle_unload_seconds = 300`, `preload_model = false`, `model_warmup = false`, `inference_threads = 8`, and `encoder_batch_size = 1`. The final app passed cold/warm acoustic transcription and visible paste into an unsent ChatGPT draft, which was cleared without submission. Both daemon permissions are authorized. The final executable's full isolated idle-expiry check also passed. See [combined installation verification](combined-install-verification.md) for exact evidence and coverage limits, including the unverified TextEdit target and isolated timer scope.

For the earlier performance-only installation, the original ad hoc code identity differed, so the installer initially refused replacement. After explicit user approval for the possible permission reset, installation succeeded and retained the previous app at `~/Applications/.Nemo.backups/d10f8081b5e945acb3ef1293eb875817.app`. The initial daemon reported Accessibility disabled and Microphone not determined. That earlier verification refreshed a stale Accessibility grant and confirmed both permissions, then exercised the speaker-to-microphone path described below. Those grants and acoustic results do not establish the final combined build's permissions or paste behavior.

## Measurements

Measured October 28, 2026 on macOS 26.5.2, Apple M5 Max, 18 CPU cores, 40 GPU cores, 128 GB unified memory. Native runtime revision `6a62501107e1894723880f1094a286ea996a0ec7`; llama.cpp `bd4f514db14d87fded667787a7a963bfbaa98e89`. Release build with native CPU tuning, Accelerate, and Metal enabled; pinned IQ4_NL decoder and F16 encoder from `models/manifest.json`.

Each candidate used five fresh server processes, alternating candidate order between rounds. Each process received the same recording twice: its first request, then a warm request. The timer includes HTTP upload, inference, response reading, and JSON decoding. Loading is measured separately from process creation to the successful health check, at 100 ms polling resolution. No profiling was enabled in comparison runs. Results below are medians with min–max in parentheses.

| Inference CPU threads | Warm request, 5.8635 s recording | First request |
| --- | --- | --- |
| 8 (original default) | 348 ms (343–352) | 367 ms (366–396) |
| 4 | 370 ms (345–438) | 368 ms (364–385) |
| 6 | 344 ms (344–372) | 366 ms (365–369) |
| 18 | 344 ms (344–347) | 367 ms (365–374) |

The small 6/18-thread differences overlap normal variation. Keep eight threads; this experiment does not establish a meaningful CPU-thread improvement. Typical process loading added 2.6–2.9 seconds; the first baseline launch took 17.4 seconds. OS file caches were not flushed, so this is process-cold latency with uncontrolled disk caching, rather than a cold-disk benchmark.

| Encoder batch size | Warm request, 63.90125 s recording | First request |
| --- | --- | --- |
| 1 | 2.141 s (2.132–2.270) | 2.167 s (2.153–2.169) |
| 4 | 2.289 s (2.146–2.601) | 2.193 s (2.157–2.314) |
| 8 | 2.151 s (2.142–2.419) | 2.165 s (2.162–2.170) |

| Startup warmup | Load to readiness | First request | Warm request |
| --- | --- | --- | --- |
| Off | 2.716 s (2.623–2.928) | 367 ms (366–371) | 346 ms (345–349) |
| On | 2.915 s (2.818–2.923) | 362 ms (347–374) | 363 ms (345–379) |

These are another five alternating rounds per candidate on the short fixture, with 20 correct reference transcriptions. Warmup added about 0.2 seconds before readiness and did not establish a useful steady-state gain. Overlapping loading with recording and five-minute retention address the substantial cost.

Larger encoder batches did not improve this multi-window fixture. Keep one. Increasing decoder `n_batch` would not raise its physical Metal microbatch above the pinned runtime's `n_ubatch` cap of 512.

All 70 transcriptions in the CPU/encoder comparisons matched their synthetic reference words, ignoring case and punctuation. This verifies that the timed requests performed the intended work. It is not a broad accuracy evaluation. Other desktop applications remained open; the benchmark can reject a busy Nemo daemon at request boundaries, but does not isolate system-wide contention or detect a dictation beginning midway through a request. The numbers exclude microphone startup, recording, WAV finalization, and clipboard/paste delivery (which includes an intentional 100 ms delay).

Raw results, fixture text/audio, logs, and runtime binary identities are in ignored `artifacts/performance/`. The retained script recreates the method; model weights are never duplicated.

## Lifecycle and recording overlap

The real daemon retained the same model PID beyond the old 60-second timeout with `idle_unload_seconds = 300`; a warm request reused it, and SIGTERM reaped it. A separate one-second timeout unloaded correctly. This verifies the timeout path and retention beyond 60 seconds; it does not claim an observed full 300-second expiry. Cancellation during startup preserved the clipboard and reaped the child.

A separate real microphone check started with no model loaded and startup preloading disabled. Capture remained in Recording while the model started and finished loading in **2.600 seconds**. Canceling after readiness kept the prepared model available; early cancellation produced a failed model-load event after **104 ms** and reaped the runtime. No transcription or paste was requested, no audio file was saved, and the clipboard was unchanged. The verifier's overall early-cancel cleanup duration also includes sound helpers and should not be interpreted as model cancellation latency. Both checks used isolated data/config directories and left the installed daemon's microphone session alone.

```sh
python3 scripts/verify-performance.py \
  --runtime "$HOME/Applications/Nemo.app/Contents/Resources/runtime/nemo-speech" \
  --model "$(target/release/nemo model path)" \
  --output artifacts/performance/new-lifecycle

# Requires already-authorized microphone access; capture is canceled without transcription.
python3 scripts/verify-performance.py --recording-only \
  --runtime "$HOME/Applications/Nemo.app/Contents/Resources/runtime/nemo-speech" \
  --model "$(target/release/nemo model path)" \
  --output artifacts/performance/new-recording-check
```

The recording check reports inconclusive without requesting permission when microphone access is missing. Static checks and all 28 non-model tests passed; the real-model reuse test also passed with content-free JSON timings. One initial parallel test-suite run hit an existing lock-release test flake; it passed alone and in subsequent complete runs. An initial recording-verifier attempt counted the sound helper as another model process; the verifier now identifies the runtime by executable path and preserves all owned children for cleanup.

## Installed-app acoustic verification

The installed app captured the known reference phrase through the MacBook Pro microphone while `say` played it through the built-in speakers. Output volume was already 100 and input volume 59; neither routing nor volume was changed. The app created runtime PID 66818 under daemon PID 64630 while Recording and completed model loading in 2.807 seconds before capture stopped. Its 7.168-second recording transcribed successfully in 0.415 seconds, with `reused_model = true` and zero additional loading time. These are one functional run's timings, not a new performance comparison.

The clipboard words matched the known reference. Foreground focus changed from the scratch TextEdit document to ChatGPT, and Nemo logged its actual paste destination as ChatGPT; the user returned the exact reference sentence in the chat. This verifies transcription and delivery there, but does not establish controlled TextEdit paste. The empty test document was closed; no captured audio file was saved. Later dictations continued to reuse the same model PID.

The full helper's original idle observation was marked inconclusive when further dictation began. A separate read-only observer is used to measure an uninterrupted five-minute interval without blocking user activity. New dictation resets that interval. `status` and `permissions` queries do not enqueue work or reset the timeout. Raw evidence is in `artifacts/performance/installed-full-verification/` and `installed-idle-verification/`.

A full-duration controlled check then used the **same installed executable** with a private data directory, a different hotkey, and no microphone or clipboard operations. The model remained present through **299.063 seconds** and was first absent at **300.049 seconds**, using one-second process snapshots. Its daemon stayed ready after expiry, and both owned test processes were reaped afterward. The installed executable SHA-256 matched before and after. This measures expiry after a preload job in the isolated instance; it does not claim that the user's continuously used desktop session sat idle for five minutes. Raw evidence is `artifacts/performance/installed-isolated-full-expiry-retry/results.json`, including 300 samples and the loaded/absent interval.

The first controlled expiry attempt exposed a verifier race: the runtime exited between separate liveness and child-identity checks at the deadline. Its last loaded sample was 299.032 seconds and the daemon reported normal unloading. The verifier now uses one process snapshot per tick; the complete five-minute rerun passed. This changed the checker, without changing or reinstalling Nemo.

Coordination with **Add trailing period setting** confirmed that its settings and startup checks use isolated bundles and data directories. Its source changes were preserved; no installed-app replacement occurred during this verification. The live installed daemon's Accessibility and Microphone grants were confirmed again after the controlled test.

The reusable project skill is [verify-nemo](../.agents/skills/verify-nemo/SKILL.md). It routes to `scripts/verify-installed.py` for the installed app and the existing isolated lifecycle helper for cancellation. Skill validation uses `uv run --no-project --with pyyaml "${CODEX_HOME:-$HOME/.codex}/skills/.system/skill-creator/scripts/quick_validate.py" .agents/skills/verify-nemo` when the selected Python does not already have PyYAML. This only supplies the validator's temporary dependency; the acoustic verifier itself uses the Python 3.11+ standard library.

## Local telemetry

Each transcription emits one JSON event to stderr. Finder-launched Nemo redirects stderr to `~/Library/Application Support/Nemo/daemon.log`; CLI stdout remains only the transcript. Fields include `audio_seconds`, `model_load_ms`, `request_ms`, `total_ms`, `reused_model`, `real_time_factor`, and `success`. A separate `model_load` event measures startup, including configured runtime warmup. Failure events retain available measurements and omit unknown spans with JSON null. Timing events contain no audio, transcript, authorization key, or error text. Nothing is sent to a telemetry service.

`real_time_factor` is request seconds divided by recording seconds: smaller is faster. `total_ms` begins when the backend receives the WAV, so it excludes capture/finalization and paste. Request time includes transfer, response reading, parsing, and any runtime queue/setup cost. Model loading includes process startup and readiness polling; a reused live model records zero model-loading time.

## Repeat the benchmark

Generate the existing verification fixture with `scripts/verify.sh`, or supply a mono WAV and known transcript. Use the exact runtime/model paths printed by `target/release/nemo config`:

```sh
python3 scripts/benchmark.py artifacts/sample.wav \
  --expected 'The quick brown fox jumps over the lazy dog. This is a local speech recognition test on my laptop.' \
  --runtime "$HOME/Applications/Nemo.app/Contents/Resources/runtime/nemo-speech" \
  --model "$(target/release/nemo model path)" \
  --candidate baseline:8:512:1:0 \
  --candidate prepared:8:512:1:1 \
  --daemon target/release/nemo \
  --output artifacts/performance/new-comparison
```

Candidate fields are `name:inference_threads:decoder_batch[:encoder_batch[:startup_warmup]]`; warmup is 0 or 1. Default candidates compare inference CPU threads 8, 4, and 6. Five alternating rounds are the default. Output directories must be new. Failed/mismatching/aborted requests are retained in JSON and cause a nonzero exit; SIGINT and SIGTERM clean up the owned server. Omit `--daemon` when Nemo is stopped. Use a long fixture when changing encoder batching; short recordings do not exercise several 30-second encoder windows.

## Profile separately

Run the same command with one candidate, `--profile`, and a new output directory. This enables `NEMO_SPEECH_TIMING=1` and takes a five-second CPU sample of its owned runtime. Profiling results are deliberately excluded from comparison summaries. CPU samples may include idle time when the two requests complete before sampling ends.

The runtime graph log reports input, allocation, submission/compute, output, and total milliseconds. Graph submission is asynchronous: synchronization can appear in output copying, and some device-only graphs return without synchronizing. Those columns cannot be interpreted as isolated GPU execution time or a complete decoder/encoder split. The HTTP API does not expose SALM prefill/decode stage timers. `verbose_json` requests alignment work and does not add performance measurements.

The separate CPU profile found the decoder worker waiting in `llama_context::synchronize → ggml_metal_synchronize → MTLCommandBuffer waitUntilCompleted` for 2,633 of its 3,891 sampled stack observations. This identifies GPU completion on the decoder’s critical path and explains why more host threads had little effect; it does not distinguish GPU bandwidth from compute limits. The sample also includes idle time and profiler overhead. One earlier profile was rejected because the user began recording after readiness; it performed no inference and remains recorded as a failed visit.

For a deeper GPU investigation, use a separate Instruments capture with the owned runtime PID:

```sh
xcrun xctrace record --template 'Metal System Trace' \
  --attach PID --time-limit 15s \
  --output artifacts/performance/metal.trace
```

In Instruments, add Performance Limiters counters to investigate memory bandwidth, execution occupancy, and host submission gaps. Full Xcode and Metal System Trace are available on this laptop. See [Apple's Metal profiling guide](https://developer.apple.com/documentation/xcode/analyzing-the-performance-of-your-metal-app). CPU samples alone cannot establish which GPU resource limits throughput.

## MLX 0.32.5 dependency comparison on the M5 Max

On November 25, 2026, we compared MLX 0.32.4 and mlx-audio `7a098628` with MLX 0.32.5 and mlx-audio `93cfb9ff`. Both used the same NVFP4 weights and Nemo decoder on the 128 GB M5 Max on AC. Across five alternating warm HTTP visits with three requests per clip, median paired gains were 1.5%, 0.5%, 0.6% and 0.5% for 5, 10, 20 and 30 seconds. Three pairs through the signed CLI's 48 kHz recording replay measured 315.5 ms before and 314.2 ms after simulated Stop for the 30-second clip. Every short paired transcript matched.

Raw text matched on 10 of the 12 frozen 16 kHz recordings. Reversing the order reproduced the 300-second regression from 0.40% to 215.53% word error rate. In a separate 48 kHz file replay, the 300-second clip stayed at 0.67% WER and the candidate dropped three punctuation marks. The 200-second clip improved from 101.40% to 0.80% WER at 48 kHz and worsened from 90.98% to 95.59% at 16 kHz. We kept MLX at 0.32.4 to avoid the long-file regression and later moved mlx-audio to `93cfb9ff`. The report, raw runs and candidate patch are in `artifacts/performance/mlx-0325-ZzTysy/`. [MLX release](https://github.com/ml-explore/mlx/releases/tag/v0.32.5) · [mlx-audio revision](https://github.com/Neywa-Labs/mlx-audio/commit/93cfb9ff82c10e610ce65570b1c2efc1f0f9411d)

## Decisions shaped by principles

- **Fix Root Causes:** measured loading separately before changing inference settings; traced the misleading HTTP thread flag to its parser.
- **Explain the Number:** retained five alternating trials, ranges, reference checks, and profile caveats; rejected thread/batch claims inside the observed variability.
- **Build the Lever / Prove It Works:** retained the benchmark and local lifecycle verifier rather than relying on one-off timings or compilation.
- **Experience First:** retained the model for the user’s five-minute reuse window to remove repeated startup waits, then released memory.
- **Laziness Protocol:** used existing JSON/stderr and flat configuration, without another telemetry service or dependency.
- **Foundational Thinking / Model the Domain:** one model worker owns preparation and transcription; a shared cancellation token follows the recording into preparation and transcription, preventing a late-spawned loader from delaying cancellation.
- **Boundary Discipline:** kept tuning bounds in configuration validation and preserved existing configuration defaults.

## Recovering rejected preview suffixes

For 5–15 second captures, the final decoder can reuse part of a rejected
hint after a normal recovery round. Three verified tokens must identify
one nearby location in the old hint. The remainder is offered once as
a draft and goes through the full target verifier. For a shorter rejected
suffix, a 12-token draft can eliminate a round. The decoder returns to
eight drafts after a weak round.

A release-controller replay against `9b2f736` measured 106/158/211 ms
at p50/p95/p99 for 24 typical clips with the baseline and 106/144/181 ms
with this change. All 38 raw and formatted transcripts matched.
Short and long guard request times were comparable. The isolated run is
in `artifacts/performance/goal-60min-wyiNDE/reanchor-full/`.

## Reusing a draft interrupted at Stop

The field-report clip set p95 in both orders of the first punctuation
experiment. Stop interrupted a pause preview after it had emitted 21
tokens. The final model accepted all 21, then spent another 8.6 ms
drafting and 24.4 ms verifying the ending. The comma/period recovery
path was inactive on this clip.

A pause preview now retains the draft IDs it already computed when Stop
interrupts verification. Only the verified prefix can qualify the hint
for that recording. The final model checks the entire hint against the
full audio, and a proposed end token is excluded. A second field-report
trace showed eight pending IDs. The final model accepted 28 of the 29
hint tokens, emitted its own end token and finished in the initial pass.
On the library clip,
the model can reuse the original suffix after a comma/period mismatch
by recasing its first token and verifying the result.

Two silent, real-time AC replays compared the same release controller
against `f8bc645`. Each cell shows baseline → candidate request latency
in milliseconds for 24 clips of 5–15 seconds.

| Replay order | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| Baseline first | 106.4 → 106.3 | 148.0 → 139.2 | 181.3 → 154.1 |
| Candidate first | 105.7 → 105.6 | 142.7 → 139.0 | 180.6 → 154.3 |

Raw and formatted output matched across all four arms on all 38 clips.
The field-report request saved 28.2 and 26.6 ms. The library request
saved 27.2 and 26.3 ms. The eight short guard clips' maxima moved by
−0.3 and +4.1 ms. The six long guard clips' maxima fell in both orders.
At this sample size the typical p99 is the slowest clip. Per-clip
results and paired bootstrap intervals are in
`artifacts/performance/punctuation-p95-5nZP11/`.

## Confirming pauses before Stop

On AC power, a silent release-controller run on the M5 Max compared a fresh
measurement of `13285f8` with the candidate on the same 24 recordings of
5–15 seconds. Previews and Stop ran at recording speed. Each percentile uses
the nearest rank. With 24 clips, p95 is the second-slowest clip and p99 is
the slowest.

| Inference after Stop | Baseline | Candidate | Saved |
| --- | ---: | ---: | ---: |
| p50 | 106.9 ms | 96.4 ms | 10.5 ms |
| p95 | 139.8 ms | 116.8 ms | 23.0 ms |
| p99 | 157.2 ms | 117.2 ms | 40.0 ms |

The candidate waits for 100 ms of quiet when the next preview slot is more
than 450 ms away. Its preview uses the first 70 ms of that quiet. A brief
speech gap on one recipe clip ended after 70 ms, whereas another recipe
stayed quiet through Stop. Simply discarding early pauses raised p99 from
157.2 to 168.3 ms. Extending the model's audio to the confirmation time took
138.6 ms on the second recipe. Preserving its original acoustic cutoff took
93.1 ms in the focused replay.

A scheduled preview can append 160 ms of silence when it lands near the
start of a pause. That duration was selected on a frozen library recording.
The final request always uses the full captured waveform. The decoder also
uses completed hints with a small, locally bounded word-ending correction and
skips cache repair when the final verifier has already predicted EOS.

For single-window audio the helper submits ASR before evaluating the speaker
encoder and retains the padded last speaker frame. The target verifier packs
sorted expert rows and accumulates the six FP32 products in their original
order. Four model-input comparisons matched the stock encoder and target
hidden states bit for bit.

Raw and formatted transcripts matched for all 38 clips. The 24 typical clips
used ordinary real-time replay. The eight short and six long guard clips used
the same inference and formatter with idle gaps capped at 350 ms. Only the
typical clips contribute latency numbers. The paced arm took 3 minutes 44
seconds. The run used one candidate arm against the session's earlier baseline.
The two slowest clips were river restoration (116.8 ms) and design review
(117.2 ms). The result cleared the 25 ms saving at p99 and fell 2.0 ms
short at p95. The later installed-first replay and field dispatch readings
are recorded below.

The per-clip results and paired bootstrap estimates are in
`artifacts/performance/tail-25ms-ZpOr7u/onset-comparison.json`.

The maintainer promoted this candidate as local baseline `6446c11` and
reinstalled Nemo. The installed daemon loaded MLX successfully, and the
installed helper reproduced the raw and formatted recipe transcript exactly.
The [evidence trail](../.agents/skills/benchmark-nemo/references/evidence.md#how-the-pause-confirmation-baseline-was-found)
records the telemetry, source research and failed probes that led to the fix.

## The first verifier pass on a correct preview

On the M5 Max, the installed `6446c11` controller replayed three frozen
recordings on AC. The target accepted every offered token and predicted the
end of the transcript in the same full-audio pass. Stage times below come
from a quiet repeat. Both visits offered identical hint IDs and predicted
the same end token. The projection columns give median elapsed time for
all 23 expert layers together on the same inputs, over six alternating runs.

| Recording | Accepted / offered | Prompt + hint positions | Audio encoding | First verifier | Recovery rounds | FC1 | FC2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| River restoration, 12.36 s | 42 / 42 | 219 + 42 | 16.3 ms | 91.7 ms | 0 | 25.2 ms | 24.4 ms |
| Project update, 13.31 s | 44 / 44 | 231 + 44 | 16.6 ms | 93.3 ms | 0 | 27.5 ms | 27.1 ms |
| Design review, 14.55 s | 43 / 43 | 246 + 43 | 17.5 ms | 95.6 ms | 0 | 28.2 ms | 27.7 ms |

Six routes per position produced 1,566, 1,650 and 1,734 sorted rows per
layer. FC1 projects 2,688 inputs to 1,856 outputs. FC2 projects them back to
2,688. The probe replayed the controller's PCM conversion and recorded hint
IDs, then reproduced every target token prediction before timing either
projection. Reusing a second draft after rejection had no round to save
on these three recordings.

MLX 0.32.4 already loads a shared weight tile for up to 32 rows assigned to
one expert. Widening the tile to 64 rows reduced tile counts by 7.0–8.9%.
It also increased elapsed time on both projections. On twelve selected
expert inputs with 44–63 assigned rows, switching from two weight tiles to
one took 5.8% longer for FC1 and 8.1% longer for FC2 at the median. Narrowing
the tile to 16 rows also slowed both projections. Each tile width reproduced
all 517,334,400 baseline BF16 outputs across the three recordings. The
NAX kernels used the same per-expert NVFP4 scale and accumulation order.
[MLX grouped dispatch](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/quantized.cpp#L1581-L1655) ·
[MLX NAX weight loading and accumulation](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/kernels/fp_quantized_nax.h#L844-L1000)

Reusing the same sorted expert offsets for FC1 and FC2 kept the 32-row
tile and removed one offset calculation per expert layer. A warm screen
cut total request time by 1.45% (95% paired interval 1.08–1.86%). The
bracketed warm run discarded four passes for competing GPU use or clock
capping. After cooling, the installed and candidate controllers each ran
the same 24 typical clips at recording speed on quiet AC.

| Full-audio request | Installed | Shared offsets | Candidate minus installed, paired 95% bootstrap interval |
| --- | ---: | ---: | ---: |
| p50 | 95.0 ms | 94.1 ms | −0.9 ms [−1.9, +3.0] |
| p95 | 115.8 ms | 115.4 ms | −0.4 ms [−2.3, +4.1] |
| p99 | 117.7 ms | 119.8 ms | +2.1 ms [−2.3, +4.1] |

Design review improved from 117.7 to 115.4 ms, while weekend rose from
115.8 to 119.8 ms and became the slowest clip. All 24 raw and formatted
outputs matched. A separate staged replay reproduced both directions.
Weekend's first verifier went from 92.5 to 94.2 ms. Both builds accepted
the same 38-token pause draft and finished immediately. Design review's
first verifier went from 95.6 to 94.4 ms with the same 43-token draft.
The candidate took 224.3 seconds after the fresh installed
arm. Its first 5.23-second recording took 93.6 ms after Stop, compared with
86.3 ms installed. Both had run recording previews before Stop.
Peak sampled helper footprint was 26.48 GB versus 26.25 GB installed.
Device-wide GPU power averaged 11.52 W versus 11.29 W over these two arms.
Each resource reading comes from one complete arm.

The same session confirmed the installed baseline in reverse arm order.
`6446c11` ran first, the shared-offset experiment ran second, and
`13285f8` ran third. Each arm replayed the same 24 clips in their original
order at recording speed, used MLX throughout and passed the quiet-machine
check. The older build measured 106.6 / 140.7 / 156.6 ms at p50/p95/p99.
The installed build measured 95.0 / 115.8 / 117.7 ms. The paired savings
were 11.6 ms [8.0, 22.9], 24.9 ms [6.3, 45.4] and 38.9 ms [6.3, 45.4]
respectively (95% bootstrap intervals). All 24 raw and formatted outputs
matched. A separate installed arm that overlapped live dictation was
excluded from this comparison.

The paced short and long recordings also matched all 14 frozen raw and
formatted transcripts. The last long recording was repeated on quiet AC
after the installed app unloaded its model during the original run.

| Paced inference request | Clips | Installed p50 / p95 / p99 | Shared offsets p50 / p95 / p99 |
| --- | ---: | ---: | ---: |
| Short, 1–5 s | 8 | 101.0 / 119.4 / 119.4 ms | 100.4 / 122.3 / 122.3 ms |
| Long, 15–27 s | 6 | 167.2 / 364.6 / 364.6 ms | 165.8 / 368.0 / 368.0 ms |

Both tail percentiles select the maximum in each group.

The installed daemon reported four delivered 5–15 second dictations on
build `f5c6d3e0b153` during this session. All four had a warm model.
Several coincided with benchmark activity. The time between the end of
the selected preview and Stop was 1.41 seconds on the slowest recording.
That request offered 13 tokens and spent 202.7 ms in inference, with
2.1 ms elsewhere before paste dispatch. Field telemetry does not count
accepted tokens or recovery rounds.

| Field stage, 5–15 s | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| Audio finalization | 0.10 ms | 0.18 ms | 0.18 ms |
| Worker wait | 0.51 ms | 0.65 ms | 0.65 ms |
| Inference request | 131.53 ms | 202.65 ms | 202.65 ms |
| Delivery | 0.66 ms | 0.79 ms | 0.79 ms |
| Remaining coordination | 0.46 ms | 0.54 ms | 0.54 ms |
| **Stop to paste dispatch** | **133.28 ms** | **204.71 ms** | **204.71 ms** |

Each percentile uses the nearest rank. At four samples, both tail
percentiles select the longest wait. The measured time outside inference
was 1.75 ms at p50 and 2.05 ms at p95/p99, leaving about 48 ms for the
request within the 50 ms dispatch target.

A separate 38-clip screen held the audio and draft IDs fixed and waited
250 ms between warm requests. All three experimental helpers matched the
installed helper and the frozen controller's raw and formatted transcripts
on every clip. On the 24 typical clips, the installed request measured
128.0 / 170.7 / 288.7 ms. Widening to 64 rows raised those percentiles to
131.6 / 175.1 / 294.8 ms. Narrowing to 16 raised them to
132.3 / 175.4 / 296.4 ms. These are fixed-draft screens. The paced
controller measurements above include preview scheduling during recording.

The first request also exposed a cost hidden by warm measurements.
In two fresh helper visits, with a new Metal function name each time to
exercise compilation, shared offsets took 597.0 and 521.0 ms for the
first project-update request after model readiness. The installed helper
took 130.2 and 132.3 ms. The second requests in the same processes took
108.4–108.7 ms for shared offsets and 112.3–112.7 ms installed. Both
visits used the same full audio and 44-token draft and returned exact text.

The three experiments were dropped. A structural follow-up is to test
decoding NVFP4 weights directly into registers on tiles with at most
16 live rows. These make up 68–73% of the 32-row weight tiles on the
three traced inputs. One SIMD group per output-column range uses those
rows. A first probe can bypass the shared-memory write, read and barriers
for one captured FC1 and FC2 while retaining the existing BF16 conversion
and NAX accumulation. Compare every output bit before timing. [MLX NAX register layout](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/kernels/steel/gemm/nax.h#L25-L98)

Local evidence is under `artifacts/performance/expert-frontier-DM7cLc/`.
`results.json` holds the installed-first comparison, guard timings and
field budget. `repeat-clean/score-shared.json` holds the paced candidate
decision. `focus-installed/stage-summary.json`, `focus-shared/stage-summary.json`,
`projection-results.json`, `fixed-results.json` and `cold.json` contain
the stage, numerical parity and first-use evidence.

## Sparse expert projections and work before Stop

On the M5 Max, verifying a correct recording preview still read both sets of
expert weights in 23 decoder layers. The three traced final inputs had 261,
275 and 289 positions, with six expert routes per position. Most 32-row
tiles had at most 16 live rows. On those tiles, only one SIMD group per
output-column range used the weights. Decoding them directly into matrix
registers avoids staging a second copy in threadgroup memory. Larger tiles
use MLX's existing loader. The two projections matched stock in all
517,334,400 BF16 outputs on river restoration, project update and design
review. This covers the projection outputs on those three full-audio inputs.
[MLX matrix fragments](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/kernels/steel/gemm/nax.h#L25-L98)

Each arm below replayed 24 paired recordings of 5–15 seconds through the
Rust controller on AC. A custom driver wrote the workload's captured PCM
as the original WAV. Rust applied its capture conversion a second time,
moving each remaining nonzero sample one more PCM step toward zero. These
pairs measure the same perturbed input in both arms. The separate
fixed-schedule helper benchmark used the manifest's captured PCM directly. Times are final inference
requests. The first pair used the prototype and the second used the
packaged helper code with the same projection kernel.

| Order | Helper | p50 | p95 | p99 |
| --- | --- | ---: | ---: | ---: |
| Installed first | Installed `6446c11` | 96.1 ms | 113.8 ms | 117.7 ms |
| Installed first | Register prototype | 90.3 ms | 109.6 ms | 111.8 ms |
| Candidate first | Register candidate | 90.7 ms | 111.3 ms | 113.1 ms |
| Candidate first | Installed `6446c11` | 95.2 ms | 114.5 ms | 115.9 ms |

In the candidate-first pair, the savings were 4.6 ms at p50, 3.2 ms at p95
and 2.8 ms at p99. The paired 95% bootstrap intervals were 4.2–5.7 ms,
1.7–4.2 ms and 2.6–3.2 ms respectively. Both orders matched the frozen raw
and formatted transcripts. Device GPU power averaged 11.2 W for the
candidate and 11.6–11.7 W installed. Median helper physical footprint was
26.03–26.04 GB. Sampled maxima varied from 26.32 to 26.78 GB, with the
candidate higher in both pairs. In the fresh-request check both helpers
held 24.623 GB of active MLX allocations.

A fresh locked Python environment made *either* helper take about 5.1–5.3 s
to become ready. Once the environment had been used, compiling the new
shader during startup still added about 0.2 s in the forced-cold test.
The helper now starts preparation after replying to a recording's first
GPU hold. MLX holds a device-wide lock while compiling a Metal library.
In four alternating visits sharing the same Python environment, both
helpers became ready in about 2.4 s. One second after the wake request,
the first project-update verification took 117.7 ms in each candidate visit
and 121.6–125.3 ms installed. Every visit returned the same transcript.
[MLX Metal library cache](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/device.cpp#L826-L843)

The revised preparation timing then passed all 38 perturbed recorder inputs.
The installed comparison for typical clips came from the preceding
candidate-first pair. The short and long controls came from an earlier
quiet installed replay. Every raw and formatted result matched the controller reference on those inputs. No field dictation overlapped these samples.

| Recording range | Clips | Installed request p50 / p95 / p99 | Revised request p50 / p95 / p99 |
| --- | ---: | --- | --- |
| Under 5 s | 8 | 101.0 / 119.4 / 119.4 ms | 97.6 / 102.3 / 102.3 ms |
| 5–15 s | 24 | 95.2 / 114.5 / 115.9 ms | 91.6 / 111.6 / 112.8 ms |
| Over 15 s | 6 | 167.2 / 364.6 / 364.6 ms | 162.5 / 361.0 / 361.0 ms |

For typical recordings, the paired 95% bootstrap intervals for the
savings were 2.3–5.3 ms at p50, 0.3–3.4 ms at p95 and 2.3–3.4 ms at p99.
At this sample size, p95 selects the second-slowest request and p99 selects
the slowest. See `shipping/audited.json` for each comparison.

The standard Stop benchmark tested the packaged helper twice per side in
opposite orders. It replays the interval from the scheduled preview to Stop,
so its hints differ from the Rust controller's pause-aware schedule. Across
48 requests per side (24 distinct clips), p50 / p95 / p99 went from
112.9 / 164.2 / 245.9 ms to 109.4 / 158.6 / 244.4 ms. The total request
time fell 3.2% (95% interval 2.1–4.3%, repeat spread 0.21%). The p95
interval crossed zero. Both builds took longest on the same field-report
fixture. All 96 samples were accepted, with exact text and no samples
discarded. The benchmark returned `faster` and passed its gate. See
`official-paced/results.json`.

### What can be reused from a recording preview

- Giving a forecast the exact Stop time and filling the final 100 ms with
  silence reproduced all decoder input bits on 9 of 24 typical clips.
  Even with free hits, the earlier installed replay's p95 and p99 stayed
  at 115.8 and 117.7 ms. At 160 ms, only seven typical inputs matched.
- The 56 fixed prompt rows depended on the verifier's dispatch length.
  At their native lengths, design review and project update matched at
  350 of 1,288 position-and-layer inputs. At the same length of 289 or
  320 positions, all 1,288 inputs and outputs matched across all three
  clips. All three produced the same target token decisions after padding.
  Giving each layer the correct cached prefix for free saved 3.6–4.0 ms
  in isolated expert work. A second probe ran all 38 captures with fixed
  drafts at their native lengths. Hashing all 56 inputs and outputs at
  each of the 23 layers produced just six distinct patterns across 37
  lengths. One pattern covered 18 typical clips from 165 to 270 positions.
  Those measurements leave gaps between tested lengths. Keeping every
  pattern's BF16 outputs would take 39.6 MiB before lookup data. The next
  test can retain just the most common pattern (6.6 MiB), verify equality
  across the untested lengths and charge the lookup to each request.
- Rebuilding log-mel features from cached preview frames changed 136 of
  965,760 FP32 values across six recordings. Even the isolated timing
  saved only 0.06–0.32 ms on the typical clips.

Local measurements are in
`artifacts/performance/register-frontier-MsWoEN/`. The two run orders are
in `paced/audited.json` and `reverse/audited.json`. The numerical checks
are in `production-bits.json`, `embeddings.json`, `shape-prefix.json`,
`prefix.json`, `native-prefix.json` and `mel.json`.

## Recovering a rejected preview on 15–30 second recordings

On the custom driver's twice-converted audio, the 24.59 s field report took
361.0 ms on the M5 Max at `8d12dd9`.
Encoding took 23.0 ms and the first full-audio check took 129.9 ms. The
target accepted 31 of 74 preview tokens. Six subsequent rounds took
another 200.2 ms. An additional 19.25 s library excerpt disagreed on
the first word and still shared most of the preview's later words.

After the first ordinary recovery round, the helper searches a rejected
long preview for the last three tokens the target confirmed. It can offer
up to 24 following tokens when that match is unique, falls within four
positions of its original location and exceeds the ordinary draft depth.
The target verifies the proposals against the full recording. The number
of recording previews and the retained model data stay the same.

The Rust controller replayed these 38 perturbed pairs at recording speed.
Every raw and formatted result matched between arms. Formatting kept
trailing periods during these visits. Each row
reports inference time at p50 / p95 / p99. Within a six-clip suite,
both tail percentiles select the slowest recording.

| Recording length | Clips | Merged control | Suffix recovery |
| --- | ---: | ---: | ---: |
| Under 5 s | 8 | 97.6 / 102.3 / 102.3 ms | 97.3 / 99.7 / 99.7 ms |
| 5–15 s | 24 | 91.6 / 111.6 / 112.8 ms | 91.3 / 109.1 / 111.8 ms |
| 15–30 s | 6 | 162.5 / 361.0 / 361.0 ms | 160.4 / 307.5 / 307.5 ms |

The change applies only to long recordings. The shorter ranges measure
ordinary run-to-run variation. Across the 38 clips the GPU averaged
12.02 W on the control and 11.59 W on the candidate. Sampled median
helper footprints were 26.09 and 26.10 GB. Both helpers held 24.62 GB
of active MLX allocations at the end of the separate paced benchmark.
The first measured recording request was 82.1 and 81.5 ms respectively.

Eighteen additional excerpts, chosen before testing the change, spanned
15.40–29.85 s. This driver also applied the capture conversion twice. The candidate ran between a traced control and a fresh
uninstrumented control. Their p50 / p95 / p99 were 201.6 / 326.3 / 326.3,
196.4 / 275.1 / 275.1 and 196.8 / 324.8 / 324.8 ms, in that order.
All 18 raw and formatted transcripts matched in both comparisons.
The slowest recording saved 49.6 ms against the final control. The
paired 95% bootstrap interval for the tail change across these 18 clips
was −49.6 to +0.2 ms. Mean GPU power over those three recording replays
was 11.72, 11.60 and 11.25 W respectively. These synthetic excerpts came from
four existing source recordings and shared 39.68 s with the frozen suite.

The fixed-schedule helper comparison ran both orders on the six long
clips. Two pairs put the total 7.5% lower, with a 95% interval crossing
zero. Four fresh pairs put total request time 8.3% lower (95% interval
0.7–13.2%) and p95 15.1% lower (4.2–16.2%). Across 24 requests per
side, p50 / p95 / p99 were 178 / 319 / 320 ms for the control and
178 / 270 / 271 ms for the candidate. The fixed schedule can offer
different drafts from the Rust recorder. Both measurements stop at the
inference response. Field Stop-to-dispatch requires an installed build.

The final signed package repeated the 38 perturbed inputs, including a guard for
previews that exceed the verifier's context. Its short, typical and long
p50 / p95 / p99 were 97.3 / 99.5 / 99.5, 90.9 / 108.8 / 111.7 and
161.1 / 308.9 / 308.9 ms. Every raw and formatted transcript matched.
The long-clip change does not run on shorter recordings. Over a fixed
650 ms window, median GPU energy on the two improved recordings fell
from 20.50 to 18.55 J and from 18.10 to 16.01 J. The control clip used
11.60 J on both versions. Each value covers four requests in two visits.

Local evidence is under `artifacts/performance/overnight-nov30/`.
`long-trace/stage-summary.json` identifies the first rejection and its
recovery rounds. `i040-full/audited.json` contains the Rust comparison,
power, memory and field-overlap check. `i040-paced-four/results.json`
contains the four paired helper visits. The final package results are in
`i040-final-all/audited.json` and the energy visits in `recovery-energy/results.json`.

## A verified correction from an earlier long preview

On the twice-converted 24.59 s recording, the 24 s preview differed from
the full target at token 32. Two earlier completed previews contained the word
selected by the full target. The recorder can send up to four different
earlier offers on recordings longer than 15 s and up to 30 s. After a
rejection, the helper looks for an offer that matches every accepted
token and the correcting token. Three later tokens must identify a
unique nearby return to the primary preview. Conflicting offers use the
ordinary recovery path. The target verifies the resulting draft.

This recording supplied 42 proposals and finished in two recovery rounds. Six paced long recordings on the signed package took 160.7 /
255.9 / 255.9 ms at p50 / p95 / p99, between control measurements of
161.1 / 308.9 / 308.9 and 159.6 / 308.7 / 308.7 ms on `fbf98bb`.
A separate candidate visit measured 161.6 / 258.2 / 258.2 ms. An
additional 18 excerpts measured 196.4 / 275.1 / 275.1 ms on the
control and 195.7 / 276.5 / 276.5 ms on the candidate. The paired 95%
interval for the 1.4 ms tail difference on those excerpts was −4.7 to
+2.0 ms. All 38 and 18 paired raw and formatted results matched on the perturbed input.

The package's 24 typical requests measured 91.3 / 108.2 / 111.7 ms,
and eight short requests measured 96.3 / 99.7 / 99.7 ms. The first
request took 81.4 ms, compared with 81.6 ms on the control. Median
sampled helper footprints were 26.12 and 26.09 GB, and average device
GPU power was 11.60 and 11.76 W. In four fixed 650 ms windows on the
affected long recording, median CPU energy fell from 2.05 to 1.65 J
and GPU energy from 18.62 to 16.41 J. A control recording used
11.73 and 11.72 GPU J. The recorder shares its existing token vectors
through finalization. The request can temporarily carry four additional
arrays of up to 64 token IDs. It schedules the same recording previews.

The Rust recorder selects the earlier offers. Its paced replay exercises
that selection, including the 24 s expiry and publications that finish
after Stop. Local evidence is in
`artifacts/performance/overnight-nov30/older-final-all/audited.json`,
`older-reverse/audited.json`, `older-verified-holdout/audited.json`,
`long-correction-trace/` and `older-energy/results.json`.

## Checking the original recording samples

The earlier custom recorder comparisons in the preceding three sections
fed Rust audio that had already undergone capture conversion. To reproduce
the frozen inputs, the recorder needs the source WAV. Rust then applies
the conversion once. Direct helper measurements use the resulting PCM.
The check below independently repeated the conversion in FP32 and matched
the resulting frame digest to the workload manifest for every clip.

Each signed binary and its packaged helper replayed all 38 recordings
on AC. These are inference requests in milliseconds at p50 / p95 / p99.
The recorder visits ran in the order `8d12dd9`, `0b5ac7f`, `fbf98bb`,
then the installed `6446c11` binary from an isolated configuration.

| Build | Under 5 s (n=8) | 5–15 s (n=24) | 15–30 s (n=6) |
| --- | --- | --- | --- |
| Installed `6446c11` | 97.7 / 103.4 / 103.4 | 96.7 / 134.8 / 135.1 | 197.5 / 330.6 / 330.6 |
| Sparse expert projections `8d12dd9` | 91.8 / 99.6 / 99.6 | 92.7 / 129.0 / 129.5 | 180.2 / 323.9 / 323.9 |
| Verified suffix `fbf98bb` | 92.8 / 100.2 / 100.2 | 92.0 / 128.3 / 129.5 | 180.4 / 273.5 / 273.5 |
| Earlier long previews `0b5ac7f` | 94.6 / 100.0 / 100.0 | 92.8 / 129.4 / 129.5 | 179.7 / 272.0 / 272.0 |

Every raw result matched the manifest text. All four builds produced the
same formatted result with trailing-period removal enabled, and 36 of
38 raw results exercised that setting. On `8d12dd9`, the 5.83 s incident
handoff and 8.95 s design review set the typical tail. The 14.55 s
design review took 111.2 ms.

A separate six-clip visit bracketed both long changes with the starting
build. Its first and last tail requests took 319.5 and 322.7 ms. Suffix
recovery took 273.8 ms and adding earlier drafts took 271.6 ms. Both
the 17.95 s incident handoff and 24.59 s field report benefited from
suffix recovery. On the complete 38-clip visits, the incremental tail
difference from earlier drafts was −1.5 ms (paired 95% interval −2.6 to
+3.4 ms). The earlier roughly 50 ms incremental result applies to the
twice-converted field-report recording.

The four full recorder reports, source identities and formatter checks
are in `artifacts/performance/overnight-nov30/native-all-{installed,start,suffix,earlier}/`.
The four-arm long comparison is in `native-long-order/results.json`.

On a separate traced visit, all nine source recordings had their expected
PCM digest at the helper's HTTP boundary. River restoration, project
update and design review took 15.5, 16.3 and 17.0 ms to encode.
Their first full-audio verification passes took 86.1, 88.4 and 90.2 ms.
All offered tokens matched and there were no recovery rounds. The
5.83 s incident and 8.95 s design excerpts each needed one recovery round,
costing 42.2 and 30.5 ms on the traced starting build.

For the three terminal previews, the two routed-expert projections were
timed on 261, 275 and 289 actual positions, each with six routes. Across
all 23 layers, the first projection took 24.1–24.7 ms with the installed
operator and 22.1–22.9 ms with the sparse register implementation.
The second took 24.0–24.3 ms and 22.1–22.7 ms respectively. Each timing
is the median of seven alternating evaluations on captured inputs.
All 517,334,400 BF16 output values matched bit for bit.
See `native-projections.json` and `native-recovery-long/stages.json`.

## Prepare the tokenizers while the local model loads

The managed Nemotron checkpoint builds two local tokenizers and validates its
audio token after assigning the weights. The helper can run that upstream hook
while MLX evaluates the already assigned parameter arrays. Both must finish
before Rust sees a ready helper.

On an M5 Max with a warm filesystem cache and new helper processes, the
reverse-order control and candidate took 2.59 and 2.05 s from launch to the
first unhinted text. The first stock visit in the other order took 5.32 s.
Eight additional visits included the recording wake and one second of
recording time after readiness. Median time from launch to first text was
3.53 s with serial loading and 2.99 s with both operations in progress.
Both orders used the same launcher, Python environment, lockfile and model.

The native cold-recording probe starts the Rust worker and capture concurrently.
It uses original fixture PCM, simulates the observed 125 ms microphone opening
time and stops the clock at formatted stdout. In the first 500 ms recording
the serial and overlapping loaders took 1.66 and 1.02 s after Stop.
Running the overlapping loader first gave 1.14 s for the candidate and
1.44 s for stock. At 1 s of capture the second visit order gave 0.54 and
0.98 s respectively. The 2 s and 5 s recordings gave both loaders time
to finish before Stop. In the
historical field log, eight of 434 delivered MLX dictations still had a cold
load outstanding after audio finalization. They lasted 1.34–3.15 s. All 196
typical recordings in that history had completed any cold load by then.

All 38 original-source recordings returned their exact frozen transcripts.
Thirty-six exercised final-period removal, with identical formatted output.
The 24 warm 5–15 s requests measured 92.3 / 128.5 / 129.8 ms. Memory after the
first unhinted text was the same 24.62 GB of active MLX buffers. In the
eight recording-wake visits median process lifetime physical peaks were
26.650 GB for stock and 26.647 GB for the candidate. Per-visit device CPU
plus GPU energy through first text and worker completion ranged from 43.2
to 56.1 J for stock and from 42.4 to 46.6 J for the candidate. The
unhinted reverse-order visits used median CPU / GPU energy of 26.3 / 18.9 J
and 24.3 / 18.8 J respectively.

The same-path cold visits, receipt of first text, resource counters and
original-source results are under
`artifacts/performance/overnight-nov30/{cold-load-research/production,cold-stop-research,native-cold-priority}`.

One complete six-clip visit raised the long p99 from 272.0 to 282.9 ms
on the 17.95 s incident handoff. Four more paced visits to that recording
and the 24.59 s field report used candidate, stock, stock and candidate
in order. The incident request took 271.7, 275.3, 271.9 and 273.9 ms.
The field report took 270.8, 268.8, 272.1 and 269.5 ms. Every visit
returned the same two raw and formatted transcripts. See
`native-cold-tail-bracket/results.json`.

A closing original-source register visit confirmed the comparison in the
opposite order. The installed request took 96.7 / 134.8 / 135.1 ms on the
24 typical clips. The first sparse-kernel visit took 92.7 / 129.0 / 129.5
ms and the closing visit took 91.9 / 128.8 / 130.4 ms. Other experiments
ran between these visits. All 24 raw and formatted results matched.
The paired 95% intervals on the closing differences were −4.9 to −3.3 ms
at p50, −6.9 to −4.4 ms at p95 and −6.7 to −4.4 ms at p99.
See `artifacts/performance/overnight-nov30/native-register-reverse.json`.

## Verify a longer recovery draft after the first rejected token

The full verifier already computes one greedy prediction at every offered
position. Predictions after a rejection depend on the old prefix. They can
suggest more tokens to check. Only the next full target pass can emit them
under the corrected prefix.

For a 5–30 second final request at the default draft depth of eight, Nemo
keeps the ordinary MTP proposals. If those proposals match the selected
preview, it can append consecutive IDs that the first target predicted at
those positions. On a long recording, a unique six-token match also lets
the suffix start up to four positions earlier or later. After all 48 tokens
of an older splice verify, one more such extension can use the ordinary
next eight proposals. A missing witness, an ambiguous match or a different
configured draft depth keeps the original recovery schedule.

In controlled replays on original audio, the shifted match reduced the
17.95 s incident and 19.25 s library from four recovery passes to two.
The five passes on the 28.1 s river became four after a verified 48-token
splice. In a deliberately wrong continuation after that splice, an
unconditional rejoin added a sixth pass and about 33 ms. Checking both
the eight ordinary proposals and the first target's scores retained five
passes. Another altered continuation cost 44 ms when the shifted match
was used alone. Requiring the existing target predictions removed that
penalty. All emitted tokens still went through greedy full-audio verification.

Two paired real-time passes of the six-clip long helper suite reduced
total request time 4.5% (paired 95% interval 0.3–8.8%) and p95 and
p99 each fell 5.7% (0.7–12.8%). The median moved less than 0.1%.
The local evidence is in
`artifacts/performance/overnight-nov30/{combined-long-paced,native-combined-positive,native-combined-river}`
and `resume-verified-splice/guard-first/audit.json`.

On 38 original captures through the signed Rust recorder, all raw and
formatted transcripts matched. The 36 inputs ending in a period also
exercised the installed formatter. The six 15–30 s requests moved from
180.7 / 272.3 / 272.3 ms on the preceding memory-saving build to
179.8 / 254.2 / 254.2 ms with longer verified recovery. Incident handoff
fell 36.5 ms and field report fell 15.2 ms. On 24 typical recordings,
92.6 / 129.5 / 132.3 became 93.6 / 129.1 / 130.8 ms. On eight short
recordings, 93.1 / 100.2 / 100.2 became 93.2 / 100.4 / 100.4 ms.

The 7.04 s incident clip moved from 85.9 to 100.1 ms on that visit
despite an identical 17-token preview. It crossed the median rank. In
a recovery, stock, recovery replay it took 85.7, 88.1 and 86.3 ms.
The ordinary median control measured 92.4, 91.8 and 92.2 ms. All six
raw and formatted responses matched. See `native-recovery-median-bracket`.

During the full visits, median process footprint was 25.91 GB in both
arms and device GPU power averaged 11.84 and 11.83 W. A separate
four-visit comparison on the 24.59 s field report used the same signed
Rust controller and recording window. Each order saved 16.6 ms on the
request. The Python process used 0.29 and 0.20 fewer CPU joules. Device
GPU energy fell 0.35 and 2.36 J. Device CPU plus GPU energy moved
−11.49 and +7.15 J, with 11.00 J between stock visits. The inference
and per-process energy results are in `native-combined-all` and
`mtp-compact-gemv/field-pid-combined-product` in the same local directory.

## A rejected comma sets the tail on 18 longer recordings

Eighteen further excerpts span 15.40–29.85 seconds. They contain 413.6
seconds of speech and share 39.7 seconds of audio with the original frozen
suite. The signed Rust recorder replayed each original WAV on AC. Verified
suffix recovery reduced p50 / p95 / p99 from 203.6 / 470.0 / 470.0 ms on
`8d12dd9` to 203.1 / 417.3 / 417.3 ms on `fbf98bb`. Both tail ranks
select the same 28.1-second river recording. All 18 raw and formatted
results matched across builds.

In that recording, the draft predicts a comma after “foot traffic”. The
full-audio target continues with “and”. The starting build accepted six
of the 74 offered tokens, then took nine recovery rounds. Encoding took
24 ms and the first verification took 135 ms. Two earlier previews already
contained the correction. In a traced visit, reusing one of them verified
all 48 proposed tokens in the next round. Local evidence is in
`artifacts/performance/overnight-nov30/native-additional-{start,suffix}`
and `native-extended-tail-trace`.

On another complete visit to these 18 original excerpts, the shipped older
preview splice (`0b5ac7f`) took 203.9 / 374.2 / 374.2 ms. It removed a
further 43 ms on the slowest recording and all 18 transcripts still
matched. The interval for the tail difference across excerpts was −43.0 to
+1.2 ms. The six-clip frozen set and this set measure different recordings.
See `artifacts/performance/overnight-nov30/native-extended-builds.json`.

The longer verified recovery measured 202.1 / 354.2 / 354.2 ms on those
18 excerpts, down from 203.9 / 374.2 / 374.2 ms. Seventeen of the 18
exercised trailing-period removal. Every raw and formatted result matched.

Combining the six original long recordings and the 18 extra excerpts
distinguishes the two tail ranks. Each build used the same signed helper
for both visits. The 24-clip p50 / p95 / p99 was 192.7 / 324.9 / 470.0 ms
on the sparse-register build, 197.3 / 276.4 / 374.2 ms on the first
older-draft build and 192.6 / 254.4 / 354.2 ms with longer recovery.
The 19.25 s library set p95 before this change. Two distinct river excerpts
of 24.15 and 28.10 s now set p95 and p99. Eleven of the 24 excerpts come
from that source. The extended 18 share 10.71 s with the original long
six and 39.68 s with all 38 standard clips. This is a fixed replay of
six source recordings. See `native-combined-extended` and `pooled-long.json`.

A separate probe preserved the original eight-bit codes for dense ASR
and Mamba projections and decoded them during the multiplication.
All 85,693,760 BF16 outputs matched. The 32 ASR projections took 1.600 ms
versus 1.449 ms, and 23 Mamba projections took 8.049 ms versus 7.620 ms.
The extra decoding also raised GPU energy for these groups. Another
recovery experiment reused a selected suffix after a spelling correction.
A wrong first suffix token added a target round and about 35 ms. Both
experiments were dropped. The fixed inputs and counterexamples are in
`structural-research/` and `native-recovery-research/replacement/` in
the same evidence directory.

## Keep the optional timestamp decoder lazy during dictation

The managed checkpoint contains 39 FP32 timestamp decoder weights totaling
201,011,936 bytes. The ordinary HTTP transcription and preview handlers use
the acoustic encoder and language model. The strict loader assigns all the
weights and validates both tokenizers. Evaluating only the dictation
parameters lets the optional head keep its MLX file-backed arrays until a
caller requests alignment.

In eight visits across two orders, ordinary requests held 201,028,100 fewer
active MLX bytes. Measured process footprint after transcription and a preview
was 205–214 MB lower across order-matched visits. A separate run with speculative
decoding disabled confirmed the same lazy state. Eight fresh-process
recording-start visits returned the same text, with median time from launch
to first text of 2.968 s eager and 2.992 s lazy. The CPU and GPU counters
through first text and worker completion summed to 47.3 and 45.8 J.

An instrumented alignment request materialized all 39 tensors and returned
identical words and speaker segments in both orders. After the first
compiler visit, eager first alignment took 899–903 ms and lazy first
alignment took 902–1,026 ms. Repeats took 549–564 ms. Nemo's dictation
interface returns text only. Changing the checkpoint's shape, removing a
required tensor, truncating its file or corrupting the tokenizer still
failed strict startup. Local evidence is in
`artifacts/performance/overnight-nov30/lazy-timestamp-research/`.

On a normal recording-speed visit, all 38 original WAVs matched both
forms of their frozen transcripts. The 24 typical requests measured
92.3 / 128.5 / 129.8 ms eager and 92.6 / 129.5 / 132.3 ms lazy.
In a second four-clip comparison, the visit order was lazy, eager, eager,
lazy. The typical p99 recording took 131.2, 133.0, 130.8 and 129.6 ms.
The typical p95 recording took 129.6, 129.4, 129.0 and 129.6 ms. The long
median recording took 182.5, 179.7, 181.6 and 179.6 ms. All 16 responses
matched. The higher p99 from the full visit reversed in both pairs.

In that four-clip comparison the lazy helper's median physical footprint
was 206 and 209 MB lower in the two orders. Device GPU power was
11.60, 11.46, 11.35 and 11.28 W across the four visits. This change is
kept for ordinary dictation memory. See
`artifacts/performance/overnight-nov30/native-timestamp-{all,bracket}`.

## How much of the fixed prompt can the verifier reuse?

On three recordings whose previews already had the complete text, the
encoder took 15.5–17.0 ms and the first full-audio verifier took 86.1–90.2 ms.
The two expert projections account for about 44–45 ms of that pass. Two
other typical recordings set the tail on the merged recovery build.
Incident handoff and design review each rejected 13 draft tokens. Their
original stage traces spent another 42.2 and 30.5 ms on one recovery round.

Saving the fixed prompt state during a pause helped one of 16 final
requests. Nine captures ran across eight recordings. In a comparison
using the same native executable, p50 / p95 / p99 rose from
116.94 / 228.12 / 228.12 to 121.65 / 231.61 / 231.61 ms. Whole-recording
GPU energy rose 58.13 J (3.46%) across the same 153 seconds of recordings.
Every raw and formatted output matched. The recording-scoped bank was dropped.

A static bank contains 129 tensors from the first 56 prompt positions.
Opening and authenticating the 15.65 MB file after Stop saved 12–13 ms
inside the target but took almost as long as it saved. On three paired
recipe requests the complete helper moved +2.73, +0.24 and −1.37 ms.
Prevalidating the file before Stop saved 11.48, 12.18 and 12.54 ms across
three more pairs. Preparation took 121.66 ms. All 955 clean file-backed
pages stayed resident after the OS reclamation hint. That memory cost
and first touch after actual eviction remain open.

The same bank matched every tensor on three further native shapes,
including river restoration and project update. Design review at 289
positions differed in 4,051,696 words across 97 tensors. A matching
preview at 279 positions would have admitted it. The final-length guard
selected the original verifier and all raw, formatted and rollback checks
passed. On the 24 typical recordings, applying a hypothetical 12 ms
saving only to the two canonical inputs certified with this file leaves
all three ranks unchanged. The 5.83 s incident that set p99 has 153
positions and falls outside this bank's eligible geometry. The measurements are in
`artifacts/performance/overnight-nov30/normal-prefix-integration/evidence.md`.

The two-channel state-space scan passed the 38-clip original-audio replay.
The 24 typical requests measured 92.3 / 128.5 / 129.8 ms on the preceding
loader and 90.8 / 127.8 / 129.5 ms with the scan. A separate real-time
helper bracket measured 0.9% less total time on 48 pairs (95% interval
0.3–1.6%), within the benchmark's pass variation. An earlier bracket
measured 1.4% less total time (0.8–2.3%). The matched 26.59 s river
requests held identical active MLX bytes between finals. Their true
request peaks differed by 11–16 KiB. The scan remains an experiment.
See `scan-load-paced` and `mtp-compact-gemv/river-scan-memory` in the same directory.

## The earlier word on the 5.83 second incident recording

The scheduled preview said “checked” and the later pause said “check”.
The next ten tokens matched across both offers. Using the earlier word
with the later ending let the full target accept all 16 tokens on the
first pass. Four alternating requests on the original recording averaged
79.5 ms with this draft and 129.9 ms with the normal selection.

Reversing which offer held the correct word added 46.5 ms. A real
superseded preview on a different recording supplied “catalog” where
the newer draft correctly said “catalogue”. Promoting that earlier
preview cost 55.8 ms. Trying a comma in the design-review hint saved
38.5 ms, but the same rule misplaced a comma on six of seven eligible
original offers. One such request took 35.7 ms longer. All 38 requests
across the six test cases returned the same raw and formatted text,
and all 13 instrumented responses matched the greedy token sequence.
These are fixed-header experiments on the merged helper. They measure
the cost of choosing the wrong branch before the first target pass.
See `artifacts/performance/overnight-nov30/canonical-prepass/`.

On a library recording with a short pause before Stop, an early end-of-text
check seemed to save another recovery pass. The condition never ran on that
recording. Four visits in candidate, stock, stock, candidate order took
211.90, 227.26, 227.20 and 227.78 ms. Time outside the final helper was
2.64, 22.08, 22.09 and 22.30 ms. The first candidate visit spent longer
inside the final helper than the two stock visits. Every visit verified
the same IDs and used 24 draft heads and three recovery rounds. Earlier
traces put Stop inside an in-flight preview layer group. See
`artifacts/performance/overnight-nov30/native-early4-tail-trace/`.

## Complete-recording quality on the merged recovery build

The signed Rust recorders replayed all twelve complete original WAVs,
one build at a time on AC. They span 1–300 seconds and contain 906 seconds
of speech. Installed revision `6446c11` and the product source merged
in `9f205f7` produced identical raw and formatted text on every recording.
Against the synthesis references each made nine substitutions, two
deletions and two insertions over 2,312 words, for 0.562% word error.
The exact-text comparison also covers punctuation, which normalized word
error rate omits. See `artifacts/performance/overnight-nov30/full-source-wer.json`.

Across these full runs, median sampled Python process footprint fell
from 26.352 to 26.142 GB. Average device-wide GPU power was 6.261 W
installed and 6.310 W on the merged build. Each arm ran once. The
two-second footprint sampling caught the installed river final earlier
in that request, so the difference between sampled maxima cannot
establish a peak-memory saving. See `mtp-compact-gemv/full-source-resources.md`
in the same local directory.

## Waiting for the target to confirm the earlier word

On the 5.83 s incident, the first full-audio pass supplies “checked”
before recovery begins. The two completed previews agree on the next
ten IDs. The selected ending and its period complete an ordinary 12-ID
proposal. A scratch helper also required the existing first-pass
predictions to support all 12. The normal target then verified every ID
in the same width as stock. This saved 12 MTP predictions and 11 recurrent
updates. In 36 fixed requests, all target IDs, cache offsets, raw text
and formatted text matched. Checking only the two previews added a
round and about 20 ms on each of two wrong later words. The stricter
rule retained ordinary recovery for both.

In a normal paced recording with the saved merged reference, the incident
request fell from 130.81 to 120.65 ms. The 8.95 s design control moved
from 129.10 to 129.54 ms. Both source recordings and both transcript
forms matched. One of 37 captured offer pairs admitted the rule. The
full 24-clip percentile comparison and resource checks remain open.
See `artifacts/performance/overnight-nov30/canonical-post-rejection/`
and `native-target-correction/`.

## Direct comparison with the installed build on all 24 long clips

Across 24 recordings lasting 15–30 seconds, the original-source replay
measured 200.9 / 330.6 / 486.2 ms at p50 / p95 / p99 on installed
revision `6446c11` and 192.6 / 254.4 / 354.2 ms on the merged recovery
build. Each result pools the six standard clips and 18 additional
excerpts. The recorder inputs, raw text and formatted text matched on
all 24. The clips come from six source recordings. The 24.15 s and
28.10 s river excerpts set the merged p95 and p99. See
`artifacts/performance/overnight-nov30/pooled-long-installed.json`.

## Reuse the pause suffix after verifying its correction

On the 5.83 s incident recording, the full-audio model emits “checked.”
The scheduled draft already contains that word, and the completed pause
draft contains the continuation. Nemo can skip the ordinary 12-token
MTP rollout when the two drafts corroborate the suffix and the first
target scores support every proposed token. It verifies the same width
with the full target. The score check kept ordinary recovery in both
deliberate wrong-word controls.

Two paced visits in opposite orders replayed the same 24 original
5–15 s clips. The request percentiles were:

| Order | Stock p50 / p95 / p99 | Candidate p50 / p95 / p99 |
| --- | --- | --- |
| Stock first | 93.24 / 130.85 / 132.41 ms | 93.31 / 118.21 / 129.12 ms |
| Candidate first | 92.34 / 130.63 / 131.18 ms | 92.22 / 118.73 / 128.95 ms |

Pooling the two visits lowered p50 / p95 / p99 by 0.18 / 12.13 / 3.30 ms.
The paired clip-resampling intervals were [−1.45, +0.42],
[−12.43, +0.52] and [−12.13, −0.34] ms. All 38 standard recordings
matched in raw and formatted text. Across the same typical clips,
whole-recording device GPU power moved by +0.02 W with stock first and
−0.63 W with the candidate first. Sampled median helper footprint moved
by −5.4 and +3.4 MB. Both cold candidate visits reached first text in
2.46–2.48 s. The comparable stock visit took 2.47 s, and the opening stock
visit took 5.00 s. All four returned the same text.

With the first short request in the same position, short-clip p99 was
111.36 versus 113.92 ms in stock-first order and 116.77 versus 117.03 ms
in candidate-first order. The optimization only runs on 5–15 s audio.
The 24.59 s field-report guard moved from 257.7 to 261.5 ms in
stock-first order and from 257.5 to 254.1 ms in candidate-first order.
The 28.10 s river guard moved from 357.1 to 353.5 ms in the first order.
Every raw and formatted transcript and selected preview length matched.
The measured ranks and resource samples are under
`artifacts/performance/overnight-nov30/`, in `followup-ranks.json`,
`followup-085550`, `followup-short-reverse`, `followup-first-use`,
`followup-long-native` and `followup-field-report-reverse`.

## Keep the Nemotron 3.5 Transcribe checkpoint

I-067 and its dependent overlap experiment, I-072, were dropped before
benchmarking because both require a separate streaming checkpoint. I-019
remains open for reducing verification work within the Transcribe path.

## Draft selection versus preview coalescing

The I-069 and I-071 screen used 63 saved recording replays with 61 distinct
input WAVs. The scheduler simulation matched all 709 logged preview
endpoints to reconstructed triggers. It predicted one extra launch less
than 1 ms before Stop. No busy-worker skip could supply a fresher completed
draft at Stop, including when each simulated request cost an extra 15 or
35 ms. Adding 200 ms caused one deferral and still produced zero fresher
completed drafts. The logs have helper durations and audio cutoffs. They do not have
timestamps for the native preview request and reply, so the screen estimates
the scheduler's opportunity on these recordings.

Selecting a whole draft that was already available had more upside. On
incident handoff, the scheduled draft matched 14 initial target tokens and
the chosen pause draft matched three. A tagged pause on an extended river
clip improved the prefix by three tokens. The scratch I-069 selector offered
the existing scheduled draft when its seed corroborated the disputed
inflection and the following three tokens. The model still verified the
full recording. See `artifacts/performance/preview-choice-coalescing/`.

The reverse-order paced comparison with installed build `a156f01c8146`
reduced incident handoff from 117.95 to 111.42 ms. The two unchanged
controls moved from 128.30 to 129.66 ms and from 94.48 to 93.95 ms. The
full candidate visit preserved raw and formatted text on all 38 frozen
clips and selected the alternative once. Its 24 typical clips measured
93.33 / 113.88 / 130.68 ms at p50 / p95 / p99. Two live dictations
overlapped three typical replay windows, so these percentiles are
descriptive. The two saved visits with the same stock helper and a different
recorder binary measured 92.22 / 118.73 / 128.95 ms and
93.31 / 118.21 / 129.12 ms. The three-clip reverse comparison measured
10.43 W stock and 10.73 W candidate on the device GPU, 25.86 GB and
25.84 GB median helper footprint, and 1.99 s and 1.89 s cold loads.

On an archived capture-derived variant of incident handoff, the same
selector increased request time from 82.50 to 129.14 ms. Reversing the
visit order with stage logging reproduced the regression, 81.3 to 130.2 ms.
The first verifier went from accepting all 16 hint IDs to accepting three
and requiring one recovery round. Both arms kept the exact raw and
formatted text. Drop this selector. Revisit draft selection
if a signal available before Stop distinguishes the two cases. Revisit
coalescing when native or field traces record busy preview skips with time
for the missed draft to complete before Stop.

## Wider verified recovery and faster late previews

With the installed helper and the recorded earlier offers, I-066 reduced
the 28.1-second river request from 350.02 to 335.50 ms in six fixed final
replays per arm. The target went from four recovery rounds to three. Both
controls held their round count and moved by less than 0.7 ms. Without
the earlier offers, the rule never ran. All distinct raw and formatted
results matched their archived references. The previous paced 24-clip
comparison lowered p99 from 354.17 to 347.47 ms and raised p95 from
254.39 to 261.23 ms. The earlier p95 guard, field report, was within 0.5 ms
in a new two-clip native comparison whose candidate arm overlapped live
dictation. This does not establish the full long-suite effect on the
current build. Evidence is in `transcribe-frontier-nov30/wider-eligible`.

Widening the first recovery rollout after only one rejected draft token
cost 4.12 ms on the 24.15-second river guard. All runs still needed three
target rounds. All text matched. This separate rule was dropped as I-073.

In the new paced I-042 bracket, 48 paired requests across 24 typical
clips measured 109 / 165 / 254 ms for stock and 107 / 164 / 237 ms for
the paired scan. Total time fell 2.1% with a paired interval of 1.0–3.0%
faster. Stock and candidate pass variation was as large as the measured
gain, so the benchmark returned `no measurable difference`. All 24
accepted raw transcripts matched. The initial warm run was interrupted
by GPU frequency capping. Evidence is in `transcribe-frontier-nov30/scan-paced`.

The four-round warm I-042 check used 96 matched requests on 12 clips.
Total time fell 0.8% against 2.4% pass variation, while p50 rose 0.8%.
All raw text matched. This was the third successive comparison below the
benchmark's gate. The paired scan was dropped.

I-043's 24-second-only seed reduced median preview time from 495.9 to
366.8 ms on field report and from 393.6 to 257.0 ms on river restoration.
Field report's 74 preview IDs matched. River's preview changed from 63
to 64 IDs, but raw final text matched on both source clips at every tested
Stop cutoff. When Stop came 325 ms after the river preview launched,
the two helper comparisons cut final response time by 113.3 and 112.7 ms.
At that cutoff the seeded preview was ready and the unseeded one was still
running. These fixed-window tests supplied captured scheduled offers to
the same Transcribe helper. Over 850 ms, field report used about 4.4 J
less device GPU energy with similar CPU energy. River used about 5.1 J
less GPU energy and 7.3 J more CPU energy by the median of two visits.

The original-source recorder changed the decision. At 24.431 s, field
report fell from 318.20 to 186.12 ms after the selected draft grew from
45 to 71 IDs. Its raw and formatted final text changed a word. At
24.325 s, river restoration fell from 239.85 to 162.91 ms with exact
text. Both visits passed the machine guard. Across these two recordings,
device GPU energy fell from 629.5 to 593.2 J and CPU energy rose from
318.3 to 338.2 J. I-043 was dropped because of the field report transcript.
See `transcribe-frontier-nov30/seed24-native-first`.

The current I-066 helper matched both transcript forms on all 24 original
15–30 second inputs. Against the saved combined-recovery recorder visits,
request p50 / p95 / p99 moved from 192.59 / 254.39 / 354.17 ms to
193.28 / 255.03 / 340.72 ms. Paired clip resampling gave intervals of
[−0.38, +3.13], [−13.46, +4.09] and [−13.46, +4.09] ms. One live
dictation overlapped a library clip. Excluding it left all three reported
ranks unchanged. A four-clip run of the current stock build also overlapped
live dictation, including the final river clip. The maintainer accepted
I-066 on the strength of the repeatable single-clip saving and exact text
across the long cohort. The full-cohort latency comparison remains
provisional. The 24-clip candidate visit averaged
11.57 W device GPU power, held a median 26.06 GB physical footprint and
loaded in 2.05 s. These absolute values have no matched stock resource
window in this visit. See `transcribe-frontier-nov30/wider-long-24` and
`transcribe-frontier-nov30/wider-rank-stock`.

## Evict the M5 Max verifier prefix after each eligible final

I-063 reuses the 56 fixed leading prompt positions of the pinned Nemotron 3.5 Transcribe 30B-A4B. On 53 distinct native 5–15 s recording inputs, the most frequent verifier lengths were 154 and 193 (four each), followed by 191, 192 and 265 (three each). These were field-shaped endings and frozen original recordings. Under scheduled-preview pacing, all 24 typical clips had different lengths. Normal field telemetry does not identify the final token offer selected inside the helper.

The experiment compared 129 tensors on each of 77 reconstructible calls. Three static banks passed the full verifier and cache comparisons at 44 of 48 lengths. The 289-position negative control differed in 4,051,696 words across 97 tensors. At lengths 146, 150 and 152, the saved prefix matched but the suffix diverged. All four use the ordinary verifier. The signed implementation also passed 184 comparisons of the downstream hidden states, logits, greedy decisions and repaired caches with actual or altered inputs.

| M5 Max final inference requests | Installed p50 / p95 / p99 | Opt-in p50 / p95 / p99 |
| --- | ---: | ---: |
| 24 typical clips × 4 real-time paired rounds, n=96 per arm | 109.49 / 161.71 / 244.14 ms | 102.29 / 155.10 / 241.26 ms |
| 3 field-shaped native recordings × 2 orders, n=6 per arm | 136.42 / 164.94 / 164.94 ms | 129.27 / 156.78 / 156.78 ms |

Stock/candidate visit order reversed each round. Total time fell 2.74% (95% paired clip-bootstrap interval 1.85–3.67%). The 7.73 s recipe and 10.87 s field-report clips set p95 and p99. All 80/96 scored admissions joined their worker, evicted the file-backed pages and released the temporary buffer. Native capture and formatting matched the stored raw and formatted outputs on 38/38 original recordings. The optimization applied to 15/24 native typical recordings. In the smaller native comparison, the 286-position river request improved by 7.92 and 8.16 ms in opposite orders. Six requests give the same maximum for p95 and p99.

A synchronous copy took 6.99% longer in a paired paced replay. Starting the read after Stop during encoding saved 3.56% and 2.83% in two prototype runs. One native prototype window produced a 195.08 ms river request with 0.01 ms exposed waiting for the bank. The signed candidate took 156.22 and 156.78 ms on that clip.

Explicit preparation generated 46.94 MB of files in 11.7 s from 21.58 GB of authenticated local weights. Four helper loads per arm had medians of 1,586 ms installed and 1,939 ms enabled. Two pairs of whole-recording visits changed mean CPU power by −0.19 and +0.22 W, GPU power by +0.11 and −0.27 W, and the sampled median helper footprint by +6.45 and −10.57 MiB. Each admitted final allocated a temporary 15.65 MB buffer. The feature requires explicit preparation and an opt-in launcher. [Opt-in implementation and reproduction commands](https://github.com/nu-sync/nemo/pull/53)

## Recheck the paired Mamba scan on current main

The corrected paired scan shares B and C input loads across two Mamba channels and prepares the matching BF16 Metal variant when the model loads. Earlier paced runs reported 1.43% and 2.08% savings. A new signed candidate repeated the comparison against the current helper, after the benchmark-rule change in [PR #52](https://github.com/nu-sync/nemo/pull/52).

| Typical 5–15 s final inference, 24 clips | Stock p50 / p95 / p99 | Paired scan p50 / p95 / p99 | Total saving |
| --- | ---: | ---: | ---: |
| Two paced rounds, n=48 per arm | 109.67 / 159.18 / 241.99 ms | 107.79 / 158.60 / 238.92 ms | 0.95% |
| Four independent paced rounds, n=96 per arm | 109.67 / 159.07 / 239.83 ms | 108.05 / 158.08 / 240.01 ms | 0.61% |

The 95% paired interval for the larger run was 0.26–0.95% faster. All 24 raw reference strings matched. The 10.87 s field report set both p99 values in the same visit order, with a 0.18 ms increase. The scan missed the requested total-time and tail gates on current main. Its new code was left out of the runtime.

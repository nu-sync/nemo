# Dictation evidence · December 11, 2026

Apple M5 Max, 128 GB, Cohere Transcribe 2 revision `48365bd792a8`, Clean
transcript enabled. The implementation keeps ordinary paste available in
editors with incomplete Accessibility information. Return now requires
positive evidence of insertion. A stream must produce input before Listening
and the Start cue. Stop, cancellation and error recovery have simulated tests.

## Verification

- `.agents/skills/use-mbx/scripts/xtask check --require-mlx` passed, including
  formatting, Clippy, 244 Rust tests, 166 script tests and 83 locked engine
  tests. The two optional tests also passed separately, one with the cached
  LibriSpeech dependencies and one with a locally synthesized disfluent WAV.
- The capture and offline model verifiers passed with negative controls.
  Capture covered 43 distinct states, 42 without shutdown, and the Lean
  proofs built. These check the protocol under its assumptions.
- Native offscreen previews covered light, dark and reduced motion. Simulated
  workers and sinks covered early Stop, cancellation, silence, loss of focus,
  ambiguous readback, duplicate text and failed clipboard writes. Real speaker
  onset, microphone latency, hotkey delivery and external editor behavior
  require a separate live check.

## Earlier live baseline

The goal is 50 ms or less at p50, p95 and p99 from Stop to automatic paste
dispatch. These historical measurements end at dispatch. Neither insertion
nor the new implementation's live latency has been measured.

| Build | Successful 5–15 s pastes | p50 | p95 | p99 | Over 50 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| `72914903f522` | 121 | 45.6 | 64.0 | 68.1 | 40 |
| `e50e8da3492b` | 4 | 48.3 | 50.9 | 50.9 | 1 |

Times are milliseconds, nearest rank. Different speech and load preclude a
speed comparison between these builds. The smaller sample has no useful tail
estimate. On the larger sample the median engine share was 97.5%. In 31 of
the 40 misses the engine alone exceeded 50 ms. Historical builds could not
separate Setup sessions. New sessions are tagged explicitly.

```sh
uv run --no-project scripts/telemetry-report.py --comparison --by build \\
  --since 2026-12-09T17:04:28 --until 2026-12-11T20:10:00
```

## Changes retained

- The scheduler checks the last fraction of a 20 ms frame before accepting
  a draft or adopting a running preview. Quiet time uses the actual sample
  count. A simulated recognizer previously missed 38 of 44 signal endings
  across shown and hidden drafts. The corrected check missed zero. Unit tests
  cover every remainder from 1 to 319 samples. This probes the audio boundary,
  not speech recognition accuracy.
- During continuous speech, a loud last complete frame rules out a settled
  pause. Until the next scheduled draft, Nemo can skip rescanning the noise
  floor. The quick check applies only to aligned, unsettled drafts.
- Capture reuses validated device metadata, rechecks the default input and
  refreshes a stale device once. Actual microphone opening and audible cue
  timing remain unmeasured. The UI and telemetry distinguish stream opening,
  observation of accepted input and the sound worker's call to the player.

### Input configuration at Start

CPAL 0.17.3 creates a temporary AudioUnit to query buffer limits when reading
the default input format. Nemo requests the system default buffer size, so it
can skip that query. After checking the device UID and input capability, the
capture worker reads the same CoreAudio input property that CPAL uses. It
accepts native packed F32 and I16 with consistent frame and packet sizes.
Failed reads and unfamiliar layouts use CPAL's original lookup. Recheck
this equivalence when upgrading CPAL.

The release build reduced **discovery and configuration** from 24.73 to
12.43 ms at p50, 27.80 to 14.40 ms at p95 and 28.53 to 15.90 ms at p99.
The test used the preparation code from `fd0803e` and the new version in
alternating order during paced speech replay. Each scenario ran 100 pairs
on the same 48 kHz mono F32 input. The scenarios covered a fresh default
lookup, a cached default, a matching explicit selection and an unavailable
selection that needed a refresh. All 400 pairs selected the same device and
stream settings, with the new path faster in every pair. Median paired
savings were 12.25 ms (95% bootstrap interval 12.18–12.30).

A separate test isolated the **input capability check and format lookup**
after discovery. Both paths returned identical stream settings in all 160
pairs. The order alternated between pairs. Timings are in milliseconds.

| Configuration | Pairs | CPAL p50 / p95 / p99 | Direct lookup p50 / p95 / p99 | Faster pairs |
| --- | ---: | --- | --- | ---: |
| Repeated in one process | 120 | 26.90 / 34.02 / 62.91 | 13.51 / 16.54 / 23.71 | 119 |
| First in a new process | 40 | 66.03 / 82.02 / 187.74 | 50.81 / 63.31 / 74.50 | 39 |

The median paired saving was 13.27 ms (95% bootstrap interval 12.93–13.48)
for repeated calls and 14.85 ms (14.13–16.20) for first calls. Percentiles
use nearest rank, so p99 for 40 pairs is the maximum. Both tests ran in a
sandbox that denied microphone and network access. Neither opened a stream.
Measuring Start to first input and cue onset requires a live check.

### CPU scheduling only

The [microbenchmark](../scripts/benchmark-preview-schedule.py) simulates a 12 s
continuous tone and an immediately available preview worker. Each case ran 20
pairs in alternating order against `a4e7f68`. The same drafts ran at the same
sample offsets in every pair. Timings are cumulative milliseconds per recording
for scheduling decisions. They exclude model work, audio ingestion and paste.

| Frames at 48 kHz | Callbacks | Drafts | Before p50 / p95 / p99 | After p50 / p95 / p99 |
| --- | ---: | ---: | --- | --- |
| 480 | 1,200 | 59 | 7.80 / 8.07 / 8.26 | 0.93 / 0.98 / 1.00 |
| 512 | 1,125 | 58 | 7.39 / 7.85 / 7.85 | 0.91 / 0.95 / 0.96 |

### Targeted replay of the retained behavior

A separate check used the new release replay binary with 512-frame callbacks,
2 ms jitter, visible drafts, trailing-period removal and a 50 ms abrupt
ending. The panel contains the three altered abrupt cases below and case 24,
a longer recording. On the first check one comma differed. The scheduler
could overlook a new sentence starting partway through a frame when deciding
whether to reuse a prefix. It now recognizes that onset while counting only
complete preceding frames toward the pause. Regression tests vary the first
resumed buffer across 1, 160, 319, 320 and 321 samples.

On repeat, **4/4 raw and formatted transcripts matched** and both arms had
2 errors in 122 words and all four final words correct. Stop to formatted
text p50 / p95 / p99 was 21.6 / 24.3 / 24.3 ms before and 21.6 / 29.6 /
29.6 ms after. Peak physical memory was 2,872.3 → 2,876.1 MiB and GPU + DRAM
energy was 152.6 → 167.2 J. The control reported moderate thermal pressure.
This small, selected check supports text compatibility on those examples.
It cannot qualify a speed or energy change, and the full panel below tested
a different experiment.

To reproduce, use the [isolated replay setup](benchmarking.md#paired-local-replay)
and the following command with the same paths.

```sh
uv run --no-project "$guard" --pause-live checkpoint --reason qualification --seconds 195 -- \
  uv run --no-project scripts/benchmark-replay.py --baseline-bin "$runner" --candidate-bin "$runner" \
  --baseline-engine "$out/control/engine/run-engine.sh" --candidate-engine "$PWD/engine/run-engine.sh" \
  --suite stop-workload --band typical --clip-id typical-10-river-restoration \
  --clip-id typical-18-field-report --clip-id typical-21-river-restoration \
  --clip-id typical-24-design-review --abrupt-ms 50 --capture-frames 512 --callback-jitter-ms 2 \
  --drafts --remove-trailing-period --order abba --output "$out/retained-default.json"
```

## Experiments left out of the defaults

### Rechecking the entire sentence context

An experimental build let speech after a pause revise earlier punctuated
sentences until the model's 35 s chunk boundary. The complete paired run
against `a4e7f68` was **inconclusive**. The last 512-frame control reported
heavy thermal pressure. The guard invalidates a speed claim. In the abrupt
panel, median latency increased 6.4 ms (paired 95% interval +0.6 to +8.4),
and p99 increased 6.5 ms (−3.1 to +13.1). Word errors were unchanged.
The existing default reuses eligible completed sentences. Later context
therefore cannot revise every earlier word. The alternative remains available
in isolated replay with `NEMO_COHERE_SENTENCE_FREEZE=0`.

Paced measurements below are **Stop to formatted text** in milliseconds,
before clipboard work. The experiment ran on battery with hidden drafts and
periods retained. Each clip ran once per arm, with order reversed for the
second block. The two human panels use the same eight clips. One abrupt clip
shortened to 4.95 s after trimming. All other paced inputs were 5–15 seconds.
For each paced arm p99 is the maximum and every sample was below 50 ms.

| Panel | n per arm | Before p50 / p95 / p99 | Experiment p50 / p95 / p99 | Same raw and formatted | Errors / words in each arm |
| --- | ---: | --- | --- | ---: | ---: |
| Normal pauses | 24 | 0.3 / 25.7 / 31.4 | 0.4 / 28.0 / 34.7 | 22/24 | 3/577 |
| Abrupt, 50 ms | 24 | 23.6 / 35.7 / 37.9 | 30.0 / 34.8 / 44.4 | 21/24 | 3/577 |
| Human, 480 frames | 8 | 23.2 / 31.3 / 31.3 | 17.9 / 29.2 / 29.2 | 7/8 | 1/205 |
| Human, 512 frames | 8 | 22.3 / 29.1 / 29.1 | 21.2 / 29.4 / 29.4 | 7/8 | 1/205 |
| Unpaced LibriSpeech | 150 | Quality only | Quality only | 150/150 | 72/3,539 |

| Panel | Peak physical memory MiB, before → experiment | SoC GPU + DRAM J, before → experiment |
| --- | ---: | ---: |
| Normal pauses | 2,894.7 → 2,942.4 | 613.8 → 533.4 |
| Abrupt | 2,941.0 → 2,981.9 | 585.6 → 573.7 |
| Human, 480 frames | 2,901.9 → 2,925.2 | 289.4 → 339.3 |
| Human, 512 frames | 2,941.7 → 2,926.5 | 329.3 → 311.2 |
| Unpaced | 2,918.2 → 2,929.0 | 222.1 → 212.2 |

The observed differences were punctuation and capitalization. Cases 18 and
21 changed sentence breaks or commas in both Stop panels. Abrupt case 10
capitalized the start of a sentence. The same clean LibriSpeech example
changed punctuation around an interruption under both callback schedules.
Every paced result matched the reference final word. Both unpaced arms
matched 147 of 150 final words. These fixtures cannot establish how often
revising names or numbers helps in ordinary dictation.

### GPU scheduling and partial rows

One synthetic clip at several lengths drove a combined encoder and verification
probe. In 24 pairs per length, earlier feed-forward submissions saved at most
0.23 ms in the paired median. Alternate partial rows ranged from 0.11 ms
faster to 0.10 ms slower and worsened some tails. Tokens matched. The Metal
trace completed at 125 frames only. These probes do not establish kernel
attribution or end-to-end energy savings. Neither variant is enabled.

### Preview frequency and interruption

Two additional diagnostic runs used abrupt cases 18 and 21, with
`NEMO_COHERE_REPLAY_PROFILE=1`, 512-frame callbacks, jitter and drafts.
Each arm had two requests and matched both raw and formatted outputs.
Both arms had 2 errors in 61 words. The samples are too small to qualify
a change. The p95 and p99 in each arm equal the larger observation.

| Comparison | Stop to formatted text p50 / p95 / p99, ms | Total preview work | GPU + DRAM | Peak MiB |
| --- | --- | --- | --- | --- |
| 8 → 4 checkpoint layers | 29.0 / 32.5 / 32.5 → 30.3 / 37.9 / 37.9 | 3.07 → 3.48 s | 46.1 → 39.3 J | 2,861 → 2,860 |
| 200 → 250 ms draft spacing | 25.0 / 32.1 / 32.1 → 18.9 / 27.4 / 27.4 | 3.32 → 2.57 s | 40.9 → 34.0 J | 2,860 → 2,844 |

In the checkpoint comparison neither clip had an active preview at Stop.
In the spacing comparison, uncovered audio increased by 1,706 samples
(106.6 ms each). One finish took 2.4 ms longer and the other 13.1 ms less.
The default remains eight layers and 200 ms. A stronger test needs more
long clips with previews actually running as Stop arrives.

## Next latency experiments

Prioritize the slowest Stops during ordinary desktop use. Keep other apps
running and include slow observations. In a separate historical sample of
81 live 5–15 s pastes, 48 took over 50 ms from Stop to dispatch. The engine
alone exceeded 50 ms in 46 of those. Median delivery took 1.79 ms.

### 1. Bound preview work still running at Stop

Paced LibriSpeech replay used the unchanged engine, visible drafts, 512-frame
callbacks and 2 ms jitter. The last-word panel trimmed the same recordings
to end 0–50 ms after the last sample with absolute PCM16 amplitude ≥260.
Twelve fell below 5 s and were excluded before replay. These timings end at
formatted text, before delivery. The [Start change](#input-configuration-at-start)
is outside this path.

| Ending | Clips | Needed final scoring | p50 / p95 / p99 (ms) | Over 50 ms | Correct final word |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original pauses | 150 | 44 | 0.68 / 33.59 / 36.66 | 0 | 147/150 |
| Last word | 138 | 134 | 21.72 / 35.09 / 57.94 | 2 | 135/138 |

On the matched 138 clips, trimming changed one word inside a transcript.
Reference errors rose from 64 to 65 in 3,362 words. Final-word outcomes
were identical. The two slowest Stops both produced correct text.

- One spent 29.97 ms waiting and 27.58 ms encoding and verifying.
- The other waited 5.05 ms and spent 60.37 ms encoding and verifying.

Subtracting each request's `pending_ms` from `stop_to_text_ms` and recomputing
nearest ranks gives a hypothetical p99 of 48.48 ms and maximum of 60.72 ms.
This assumes all other work stays constant. With 138 clips, p99 is the
second slowest observation.

Trace preview submission and GPU completion across Stop. Separate queued
work that can be canceled from work already submitted to Metal. Test
limiting outstanding preview work based on its recent execution time.
Compare against the current scheduler on the same audio, including cases
with an active preview at Stop. Check draft freshness and preserve the
complete final audio, including partial frames.

### 2. Reduce encoder time per pass

An isolated 10 s, 125-frame encoder pass took 13.71 ms with cold weights.
The [M5 Max hardware estimates](../.agents/skills/optimize-metal-kernels/references/cohere-roofline-and-kernels.md)
give 3.70 ms to stream 1.966 GB at 531 GB/s and 4.10 ms for 492 billion
operations at an estimated 120 TOPS. With perfect overlap, the larger time
sets the ideal minimum. It rises to 5.26 ms if all 829 MB of estimated
intermediate traffic reaches DRAM. Cache behavior and actual compute
throughput remain uncertain.

Profile feed-forward projections first. Separate 48-layer probes took
4.60 ms for gate and up projections, 2.91 ms for down projections and
0.87 ms for flash attention. Check memory traffic and register pressure
before changing tiling or fusion. Verify numerical parity and repeat paced
replay with tracing off. An earlier kernel saved 0.79 ms in isolation but
lost on short replay.

### 3. Measure the remaining microphone setup cost

Across 188 historical Starts, median stream construction took 62.86 ms and
median Start to first input took 115.40 ms. Compare the installed build's
first-input timings by input route and cache hit. Trace repeated capability
checks and temporary AudioUnits during stream construction. Keep the
microphone closed until Start, validate the selected input and test a route
change, cancellation and Stop during opening.

Use 40 ms at p99 to formatted text as a working replay target. Then verify
the product goal on ordinary 5–15 s dictations, **50 ms or less from Stop
to paste dispatch at p50, p95 and p99**. Report sample sizes, misses,
failures, transcript differences, word errors, peak memory and energy.

See [benchmarking](benchmarking.md) for the procedure, [timing
events](delivery-latency.md) for boundaries and the [dictation
spec](dictation-spec.md) for remaining acceptance checks.

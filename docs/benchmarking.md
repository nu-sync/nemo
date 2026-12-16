# Repeatable speech benchmarks

For autonomous work, invoke [$continuous-hill-climbing](../.agents/skills/continuous-hill-climbing/SKILL.md).
Choose a measurement that covers the part of the [dictation experience](dictation-spec.md)
you want to improve.

| Question | Where to start |
| --- | --- |
| How long do people actually wait? | [Live telemetry](#observe-real-usage-separately) measures Stop to paste dispatch. [Installed verification](verification.md) checks visible insertion when authorized. |
| Did a Cohere streaming change help? | Use [paired local replay](#paired-local-replay) and check the [December evaluation](instant-dictation-results.md). |
| Does replay still predict real use? | [Compare a replay with your own dictations](#compare-a-replay-with-real-use). |
| How does a whole-file request behave? | `nemo-replay transcribe` runs any WAV. The [speech corpus](../benchmarks/speech/README.md) has pinned synthetic recordings from 1 to 300 seconds with reference text. |

For the **50 ms** target report live p50, p95 and p99 and the sample size for
5–15 second recordings. Keep failures, cancellations and clipboard-only results
separate. If a build cannot distinguish delivery modes, label the uncertainty.

## Paired local replay

Use two isolated engines, the same release replay binary, pinned local model and
the same closing audio sample. The Stop workloads contain 24 normal and 24
abrupt clips. Unpaced LibriSpeech-150 covers word quality. The separate paced
human panel balances clean and other speech, shorter and longer clips, with
eight fixed endings at 0, 50, 17, 33, 7, 41, 23 and 2 ms after the last PCM16
sample of magnitude at least 260. Each callback schedule receives identical
PCM. A threshold crossing is a reproducible cut point, not a hand annotation.

```sh
export NEMO_PYTHON="$(uv python find --offline --script engine/nemo-engine.py)"
out="$(mktemp -d)"
export NEMO_DATA_DIR="$out/data" NEMO_APP_PATH="$out/Nemo.app"
mbx build --release --locked -p nemo-replay
runner="$PWD/target/release/nemo-replay"
mkdir "$out/control"
git archive a4e7f68 engine | tar -xC "$out/control"
guard=.agents/skills/continuous-hill-climbing/scripts/while_idle.py
uv run --no-project "$guard" --pause-live checkpoint --reason qualification --seconds 1800 -- \
  uv run --no-project scripts/qualify-candidate.py --mode full --allow-battery \
  --control-bin "$runner" --candidate-bin "$runner" --candidate-dir "$PWD" \
  --control-engine "$out/control/engine/run-engine.sh" --candidate-engine "$PWD/engine/run-engine.sh" \
  --target-metric abrupt_p95 --output "$out/results.json" --markdown-out "$out/results.md"
```

The guard waits for an idle pause lease and releases it after the run. Use
`--drafts --remove-trailing-period` for user-default visibility and formatting.
Historical comparisons keep periods and hide drafts. The paced human panel
runs at 480 and 512 frames per callback with deterministic jitter up to 2 ms.
Use `scripts/benchmark-replay.py --suite librispeech-paced --capture-frames 512 --callback-jitter-ms 2`
to isolate that schedule with the same paired bin and engine arguments.
To target a measured outlier, pass `--suite stop-workload --clip-id typical-21-river-restoration`.
Repeat `--clip-id` for a panel. The harness retains manifest order and checks
each ID. Subsets cannot establish a full qualification result.

For a CPU-only comparison of preview scheduling, run
`"$NEMO_PYTHON" -B scripts/benchmark-preview-schedule.py --control-engine "$out/control/engine"`.
The synthetic 12-second signal uses an immediately available preview worker.
The test compares exact scheduled sample offsets before reporting costs.

Set `NEMO_COHERE_ROOM=0` on one arm to compare the room detector with the
earlier level rules. `stop_workload.py` picks its pauses with a fixed -48 dBFS
level, so its clips favor those rules.

For diagnosis only, set `NEMO_COHERE_REPLAY_PROFILE=1` to record coverage,
trailing quiet samples, preview state and verified or rewound tokens in replay
rows. Turn it off for qualification. Record over-budget counts and p50, p95
and p99 for each paced panel. Report energy, peak physical memory and every
raw or formatted change. Keep the field dispatch check separate.

### How the engine is started

On a quiet M5 Max, macOS runs an engine that a background app started at about
2.0–2.3 GHz, and one started from a shell near 4 GHz. Nemo is a background app.
Paced suites therefore start the replay and its engine from
`NemoReplayHost.app`, a background-only app that `scripts/replay_host.py` builds around `nemo-replay-host`. It has no window,
menu or Dock item and needs a logged-in desktop session. When the benchmark
ends, however it ends, the host kills the replay and its engine.

On that Mac the app start added 6.7–8.3 ms at Stop (two measurements, 9 and
13–14 pairs). On a busy Mac it made no consistent difference. Pass `--launch shell`
to reproduce results from before December 15, 2026, and never compare the two
starts with each other. `qualify-candidate.py` takes the same option.

### What the Mac was doing

Every paced row records the engine's clock, its share of time on the fastest
cores, its processor and kernel time, the cores and GPU time other programs
used, the thermal state and the power source. A Stop counts as quiet when others
kept fewer than half of the Performance cores busy and used less than 15% of the
GPU, without thermal pressure. Quiet does not cover the fastest (Super) cores:
an engine started by an app hardly uses them, but one started from a shell does,
and others may be keeping all of them busy. The report prints both loads. It
summarizes quiet and busy Stops separately, prints `NOT A QUIET RUN` when there
were any busy ones, and gives a paired result for the pairs that were quiet in
both arms. Stops over 90 ms are listed on their own with the same readings. They
occur with both starts and their cause is unknown, so read p95 with and without
them. Raw result files name the running apps that used the GPU, so do not
publish them.

### Speech shaped like real use

`--suite real-use` plays 24 public LibriSpeech utterances by 24 speakers with the
lengths of real 5–15 second dictations. 16 stop on the last word and 8 stop
0.4–1.5 s later. Each is played in three rooms: clean, with steady noise that
the engine's silence rule of December 15, 2026 handles (`quiet-room`), and with
noise that hides every pause from it (`noisy-room`). The report says how many
Stops finished instantly for each combination. All 72 plays take about 13 minutes
for one arm. `--limit 24` plays every clip once, and `--skip` continues from there.

```sh
guard=.agents/skills/continuous-hill-climbing/scripts/while_idle.py
uv run --no-project "$guard" checkpoint --reason regression --seconds 360 -- \
  uv run --no-project --with numpy --with scipy --with pyarrow scripts/benchmark-replay.py \
  --suite real-use --limit 24 --capture-frames 512 --callback-jitter-ms 2 \
  --drafts --remove-trailing-period --output "$out/real-use.json"
```

The guard starts when nobody is dictating and stops the run with exit code 75 when
someone does. Discard that run and try again.

## Experiment cycle time for Rust/Metal

**Historical.** This cohort timed a Rust/Metal engine that was removed on December 7, 2026 (`3ba110c`).

Use active experiment cycle time (ECT) to measure the development loop. Start at hypothesis selection, before design or implementation. Stop after cleanup and review of the recorded verdict. Active ECT excludes recorded GPU queue time and closed intervals before a hypothesis reopens. Elapsed ECT includes both. Keep the same ID across retries. Start the 60-second screen supervisor after GPU admission. [Clock and reporting procedure](../.agents/skills/measure-experiment-cycle/SKILL.md)

**December 1, 2026 reference cohort.** Five consecutive hypotheses on one M5 Max used the reusable resident replay. Four used the 11.390 s one-pass affected recording and one used the 6.115 s two-pass recording. All used the 9.310 s guard and both visit orders.

| Cohort | n | Active ECT p50 | Active ECT p95 | Elapsed ECT p50 | Elapsed ECT p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All closed hypotheses | 5 | 76.80 s | 175.33 s | 76.80 s | 175.33 s |
| Decisive outcomes | 2 | 123.87 s | 175.33 s | 123.87 s | 175.33 s |

The cohort met the **under-90 s median active ECT target**. Three outcomes were inconclusive and two were drops. Neither engine changed the stock raw or formatted text on any of the 156 visits per arm, including warmup. GPU wait was 0.64 ms at p50 and 0.95 ms at p95. With five hypotheses, nearest-rank p95 is the slowest observation.

Two decisive outcomes in 744.67 s gave **9.67 decisive experiments per campaign hour**. Implementation took 242.48 candidate-seconds. A further 267.66 s elapsed between a reviewed verdict and the next selection; those gaps count toward throughput and fall outside individual ECTs. The five screens took 69.14 s in total. The machine-local audit and per-candidate receipts are under `artifacts/performance/rust-metal-frontier.8lcCnA/replay-five/audit/`.

For the next comparable cohort, retain consecutive drops, advances and inconclusives. Report active and elapsed p50/p95 with n, decisive outcomes per elapsed campaign hour, GPU wait and time between selections. Use 90 s as a working median target for candidates that fit these replay modes. Accumulate 20 prospectively timed hypotheses for the broader baseline. Evaluate engine speedups separately through [paired local replay](#paired-local-replay).

## Compare two Macs

**Historical.** The tools named here were removed on December 7, 2026 (`3ba110c`). Do not run these commands.

Run the benchmark from the latest public `main` and compare it with the
[latest published reference](#latest-reference-results). Record the commit,
helper identity, model and workload in your run. The revision recorded in a
reference lets you reproduce that measurement later.

Compare the final request p50, p95 and p99, then line up the same clip IDs in
`summary.candidate.clips` in the new `results.json` and `clips` in the
reference JSON. Inspect `visits[].load_ms` for model startup. Look at
`preview_ms`, `preview_ready`, and `hint_tokens` in `samples` to see
whether the slower Mac had the same preview ready at Stop. A missed preview
can increase the final request by changing how much text the helper has to
decode. Resolve transcript mismatches before drawing conclusions from the
speed comparison.

When the helper, model, or workload has changed, call out the differences.
To isolate hardware as a variable, run both Macs with matching software,
weights, and clips. Keep both on AC and record their power modes.

For Macs that cannot run this MLX-Audio profile, use the
[default-engine benchmark](#compare-engines-through-the-app-path) on both Macs.
The November 9 engine comparison (`a2476ed:docs/engine-comparison-2026-11-09.md`)
has historical warm-request results for the default engine on the M5 Max.

After ordinary use, export aggregate field timings from each Mac with the
current checkout:

```sh
uv run --no-project scripts/telemetry-report.py --comparison --by build \
  --since 2026-11-30 --until 2026-12-01 \
  --output artifacts/performance/field-comparison.json
```

Set the dates to the UTC window you observed. Match the build to the first
12 characters of `nemo identity`'s SHA-256, then choose the same engine.
The report covers delivered 5–15 second recordings and gives the count and
p50/p95/p99 for Stop-to-dispatch, finalization, wait before inference, inference
request, and delivery. It includes separate counts and timings for recordings
that started warm and those associated with a model load. The export omits raw
events, per-dictation IDs and timestamps, and error strings.

The field sample shows how much time the app spends in each step during
actual use, where speech and model readiness vary across devices. For a slowdown
inside a matched request, the MLX stage profiler
can distinguish encode, hint verification, and decoding on frozen recordings.

### Latest reference results

| Reference device | Measured | Report | Per-clip data |
| --- | --- | --- | --- |
| Apple M5 Max, 128 GB | November 30, 2026 | `a2476ed:docs/performance-baseline-m5-max-2026-11-30.md` | `a2476ed:benchmarks/baselines/m5-max-2026-11-30.json` |

Update this row when a newer reference run is published. Keep dated results
available for reproducing earlier comparisons.

### Copy-paste handoff for another Mac

```text
Run Nemo's latest cross-device benchmark locally and compare this Mac with the
latest published reference. Do the setup, benchmark, and analysis yourself.
Return measured results and the paths to the artifacts you saved.

Repository: https://github.com/nu-sync/nemo
Latest reference report and per-clip JSON:
https://github.com/nu-sync/nemo/blob/main/docs/benchmarking.md#latest-reference-results
Runner: https://github.com/nu-sync/nemo/blob/9e1327c6ecf80bb6fa412fffd037c1e605a854a3/scripts/benchmark-stop.py
MLX setup: https://github.com/nu-sync/nemo/blob/9e1327c6ecf80bb6fa412fffd037c1e605a854a3/docs/mlx-audio-setup.md
Model manifest: https://github.com/nu-sync/nemo/blob/main/models/manifest.json

1. Fetch current main and use a clean clone or worktree at that revision. Read
   the latest reference report and JSON. Record your checkout commit, chip,
   CPU and GPU core counts, unified memory, macOS build, power mode, uv and
   Python versions. Run on AC on Apple Silicon with macOS 26+ and wait for
   dictation and other heavy workloads to finish.

2. Create an absolute run_dir for evidence. Reuse the managed MLX weights when
   they match the current manifest. Otherwise use Nemo's documented
   'backend setup mlx-audio' command to provision and verify them. Allow disk
   space for the weights and use the setup guide to check memory requirements.
   If a separate bundle is needed, package it into the run directory with
   'cargo xtask package --output "$run_dir/Nemo.app"' and use absolute
   NEMO_APP_PATH and NEMO_DATA_DIR overrides for that setup. Preserve the
   existing app, settings and data. Check the live app for activity separately
   if using an isolated data directory. Record any setup or memory blocker.

3. Prepare the locked helper and validate the corpus, then run the paced
   reference workload from the current checkout:

   uv sync --offline --locked --script scripts/mlx-serve.py
   uv run --no-project scripts/speech_corpus.py
   shasum -a 256 benchmarks/speech/stop-workload.json
   uv run --no-project scripts/benchmark-stop.py \
     --candidate scripts/mlx-runner.sh --suite typical --real-time \
     --rounds 2 --passes 1 --output "$run_dir/stop" \
     --cache "$run_dir/cache" --ledger "$run_dir/ledger.jsonl"

   If the offline sync lacks dependencies, run the same sync without
   --offline before timing. Preserve transcript failures and retries.
   Keep the workload's accepted transcripts and the machine guards in place.
   Retry a disturbed run when the Mac is quiet, using a fresh output path.

4. Report final-request p50/p95/p99, sample counts, exact transcript matches,
   and the change versus the latest reference in milliseconds and percent.
   Match identical clips using the workload hash and clip IDs. For the largest
   per-clip differences, inspect preview readiness at Stop, offered hint
   tokens, and preview time. Report helper load times separately. Record any
   differences in the helper, model, or workload and limit conclusions
   accordingly. If the benchmark inputs differ, mark the comparison as
   contextual and omit unmatched clip deltas. Use matching software, weights,
   and inputs on both Macs if a hardware-only result is needed.

5. If Nemo field logs already exist, export aggregate timings for the observed
   UTC window with 'uv run --no-project scripts/telemetry-report.py --comparison
   --by build --output "$run_dir/field.json"' and the appropriate --since and
   --until dates. Compare the same engine and similar model readiness. Keep
   field timings separate from paced replay and report the build digest and
   sample counts. Keep raw logs local. Skip this step if no suitable logs exist.

Return the timing comparison, transcript results, preview and startup
findings, hardware and software differences, and paths to results.json,
summary.md, and any aggregate field export. Leave the evidence on disk.
```

## Hill-climb the request after Stop

**Historical.** The tools named here were removed on December 7, 2026 (`3ba110c`). Do not run these commands.

`scripts/benchmark-stop.py` times the legacy MLX Audio helper's final request on 24 clips sized
like real dictations, and fails when a transcript differs from the accepted one.
It uses no microphone, speaker, clipboard or keystroke. The helper under test
runs in the app's local-only sandbox and is stopped afterwards; the installed
app keeps running.

| Step | Command | Time | Use it to |
| --- | --- | ---: | --- |
| Save a reference | `uv run scripts/benchmark-stop.py --candidate installed --save-reference` | 15 s | Record the helper you are trying to beat, once per session |
| Screen a change | `uv run scripts/benchmark-stop.py --reference` | 15 s | Reject a change, or mark it as promising |
| Confirm a difference | `uv run scripts/benchmark-stop.py --baseline installed` | 50 s | Load both helpers, the baseline before and after the candidate |
| Keep a change | `uv run scripts/benchmark-stop.py --baseline installed --real-time` | 5 min | Measure the request with previews at speaking pace |

`--candidate` defaults to the checkout's `scripts/mlx-runner.sh`. `--env NAME=VALUE`
sets the candidate helper's environment. Each run writes `results.json` and
`summary.md` to a new directory under `artifacts/performance/` and appends one
line to `artifacts/performance/stop-ledger.jsonl`.

### Benchmark the opt-in prompt prefix

The final verifier can reuse the fixed prompt for 44 certified input lengths
in hinted 5–15 second recordings. To compare the same packaged helper with
and without reuse, prepare the files once and enable them for the candidate:

```sh
runner="$PWD/dist/Nemo.app/Contents/Resources/runtime/mlx-runner.sh"
model_dir="$HOME/Library/Application Support/Nemo/models/main"
bank_dir="$PWD/artifacts/performance/m5-max-prompt-banks"
"$runner" --asr-model "$model_dir" --prepare-prefix-bank "$bank_dir"
uv run --no-project scripts/benchmark-stop.py --real-time \
  --baseline "$runner" --candidate "$runner" --env "NEMO_MLX_PREFIX_BANK_DIR=$bank_dir"
```

The tested profile is the pinned Nemotron 3.5 Transcribe 30B-A4B checkpoint,
the 40-core M5 Max GPU with 128 GiB, macOS build `25F84`, MLX and MLX Metal
0.32.4, and MLX Audio 0.6.8 at commit `93cfb9ff82c10e610ce65570b1c2efc1f0f9411d`.
Preparation took 10.70 seconds on this Mac, including verification of 16
checkpoint files (21.58 GB) and generation of three files totaling 46,940,160
bytes, plus a layout and a receipt. The receipt binds the files to the model
and numerical helper sources. Repeat preparation after changing either. The
ordinary verifier remains the default and handles unsupported configurations
and input lengths.

On an eligible final, a worker copies one 15,646,720-byte file into temporary
memory during audio processing. The helper checks file-page eviction and
releases the temporary buffer before returning. For a diagnostic run, append
`--env NEMO_MLX_PREFIX_TRACE=1`. The candidate helper log records `applied`,
`resident_pages`, `worker_alive` and `buffer_released` for each final.

### The two paces

- **Warm**, the default, sends each request as the last one returns. A pass over
  the clips takes about 4 seconds instead of 52. Its request times are within a
  few percent of real time (2% slower at the median, 9% faster to 11% slower by
  clip), with the same hints and transcripts, so warm runs compare helpers and
  are not scored against the goal. A warm run cannot see a change that depends
  on what the helper did before the request, such as the GPU hold.
- **`--real-time`** replays what the helper sees from the last recording preview
  to Stop: the preview request, the idle wait, then the final request with
  whichever hint was ready. Against `nemo transcribe --replay-recording` on 12
  clips it gave the same hint and transcript on every clip, and request times
  1.2% higher at the median (`--calibrate` repeats that check).

### Reading a result

The comparison reports total request time, p50, p95 and p99 with 95%
intervals from resampling clips. It also reports the median per-clip ratio.
A completed paced comparison against a live baseline in both visit orders
qualifies on total request time when its measured saving exceeds 1%, its
paired 95% interval excludes zero, and p50, p95 and p99 each hold or
improve. `--minimum-gain` sets the required saving. For example, a 2%
saving with a 95% interval of 0.4–3.6% can qualify when all three percentiles
hold. Repeat spread remains visible alongside the interval.

Warm and saved-reference screens use a 1% floor and twice the repeat
spread for each measure. An increase at a goal percentile can also count
as a slowdown when it exceeds those thresholds on every complete paired
pass. This catches a rare slow clip that can disappear when resampling the
corpus. Use `--baseline installed --real-time --rounds 4` to confirm a
small gain. Longer warm loads heat the machine and can cap GPU frequency.
Clips slower or faster in every pair by more than 20% count on their own.

Use `uv run --no-project scripts/benchmark-stop.py --reevaluate RUN` to
show a completed comparison's original and current verdicts. Add
`--output NEW_DIRECTORY` to save the reevaluated report for `frontier.py attach`.
The new report records the source path, its SHA-256 and the original verdict.

- **Go by the verdict line**, not the headline percentage.
- **Any changed transcript fails the run.** `--accept-transcripts` records new
  ones, which is a quality decision for the maintainer.
- **A screen is provisional.** `--reference` compares with a measurement taken
  earlier, so a machine that changed speed looks like a changed helper. Confirm
  with `--baseline`.
- **"Not judged" means the run could not be trusted**: the machine-speed probe
  moved, no two passes agreed, or the candidate is the reference helper itself.
  Run it again.

### What keeps a run honest

Other work on the machine is the main source of error, and it only ever makes a
request slower.

- A run refuses to start on battery power, and waits while Nemo dictates or
  another process uses the processors or the GPU.
- A warm pass is set aside when the GPU left its fastest frequency state for
  more than 10% of its working time, or when other processes used the GPU for
  more than 3% of the pass. The run names the process. Sustained load makes
  macOS cap the GPU's frequency, so after a capped pass the load rests 15, 30
  and then 60 seconds, and warm loads are spaced by the time the last one's
  passes took. `scripts/gpu_state.py` reads the states, without root.
- A run waits while macOS reports thermal pressure. That reading lags: the GPU
  was capped for minutes while it still read 0.
- A warm load keeps the passes within 3% of its fastest and needs two.
- A fixed GPU job is timed before and after each load. Nothing is judged when
  those probes differ by more than 25%.
- A real-time sample taken while other work ran is set aside and replayed.
- With `--baseline`, each helper is loaded twice, alternating, so a machine that
  changes speed shows up as noise instead of as a difference.

These guards do not catch everything. Before the benchmark read the GPU's
states, a reference saved while the machine ran about 8% slow made identical
code look 8% faster, and neither the probe nor the agreeing passes noticed. The
cause was the cap described above. With the state check, two rounds of one
helper against a copy of itself gave +0.2% on total time (−0.1% to +0.5%). A
pass that keeps the fastest state can still run about 1% slow on a warm
machine, so a screen still needs confirming.

### Limits

It times the helper's request. Building the recording and pasting are outside
it; `--outside-request-ms` is their measured share of the goal (3 ms; it was
21 ms while the daemon closed the microphone before it sent the recording). It
sends the GPU hold the daemon asks for at the start of a recording and after
each preview, but not the one at a pause in speech. Running several
replays at once was measured and rejected: two warm streams made every request
about six times slower, and parallel real-time replays kept the median but
corrupted hints and the slow tail.

The clips come from `scripts/stop_workload.py`, which cuts them from the frozen
corpus at pauses. Their lengths are quantiles of real recording lengths:
24 of 5–15 seconds, and 8 shorter and 6 longer as guards (`--suite all`).

### The slow tail of 15–30 second recordings

The six long clips in the standard suite give p95 and p99 the same recording.
For a long-recording change, replay the extended workload after the six-clip
screen. It includes the original six and 18 more excerpts selected before
testing from four frozen recordings. At 24 clips, p95 selects the second
slowest request and p99 the slowest on each pass. The additional excerpts
contain 413.6 seconds of audio. They share 39.7 seconds with the standard
38 clips. The excerpts come from six source recordings in total.

```sh
uv run --no-project scripts/benchmark-stop.py --suite long \
  --workload benchmarks/speech/long-stop-workload.json \
  --baseline installed --real-time
```

The alternate manifest uses its own saved reference and previews. The
new excerpts' expected text matched three signed builds on original audio.
For changes to recording-time preview selection, use original-source Rust
replay and compare the raw and formatted results.

## What is stored

```text
benchmarks/speech/
  sources.json       # Topics, voices, target lengths, reference paths
  text/*.txt         # Original synthesis input and scoring references
  audio/*.flac       # Frozen lossless audio, suitable for ordinary Git
  manifest.json      # Actual durations, PCM/file hashes, generation provenance
  reference-check.json  # Frozen independent Whisper check, raw text and WER
  nemo-check.json    # Historical smoke evidence from a removed native runtime
  README.md          # Corpus scope, attribution, and reference limitations
scripts/
  generate-speech-corpus.py       # Local Kokoro TTS; uv inline dependencies
  generate-speech-corpus.py.lock  # Locked generation environment
  verify-speech-references.py     # Optional independent, text-unprompted ASR check
  verify-speech-references.py.lock
  speech_corpus.py               # Integrity checks, decoding, WER
  benchmark-replay.py            # Paced and whole-file replay through the engine
  latency-report.py              # Actual daemon telemetry, reported separately
```

TTS weights are cached in ignored `artifacts/tts/`. Raw benchmark reports go
in ignored `artifacts/performance/`. The runner streams model hashes without
loading the model files into Python memory or duplicating Nemo's weights.

## Validate or regenerate the corpus

Run all Python commands through **uv**. This Rust repository has no root Python
project: use `uv run --no-project` for standard-library scripts/tests, and
`uv run --locked` for the TTS/independent-ASR scripts with adjacent locks.

Normal benchmarking requires uv, Python 3.11+, macOS `afconvert`, the locked engine
environment, and downloaded transcription weights. It does **not** need TTS packages,
network access (with Python already available), microphone permission, or
Accessibility permission.

Validate the frozen files, including lossless decoding and exact frame counts:

```sh
uv run --no-project scripts/speech_corpus.py
```

Only generation additionally needs `espeak-ng` (`brew install espeak-ng`). The Kokoro
ONNX model and voice archive are downloaded once from explicit release URLs and
verified against pinned SHA-256 digests. Python dependencies use the adjacent
script lock. The TTS inference session uses CPU, not Nemo's Metal backend.

```sh
uv run --locked scripts/generate-speech-corpus.py
```

An existing manifest is checked and reused, never silently replaced. To create a
new version, copy and edit `sources.json` and its text files in a separate source
directory, then use a new destination:

```sh
uv run --locked scripts/generate-speech-corpus.py \
  --source /absolute/path/to/new-sources \
  --output artifacts/performance/corpus-v2
uv run --no-project scripts/speech_corpus.py --corpus artifacts/performance/corpus-v2
```

The generator calibrates synthesis speed to fit the complete text within 97–100%
of the requested duration, then adds at most 3% silence at the end. It never cuts
speech, repeats paragraphs to fill time, or time-stretches a finished waveform.
It saves the chosen speed and all fitting attempts. Regeneration is **not promised
bit-for-bit deterministic**: TTS inference, dependency platforms, and resampling
can vary. Compare candidates using the checked-in audio, not freshly generated
clips. Keep the corpus and scoring version fixed throughout an experiment.

## Independently check speech against the reference text

The checked-in `reference-check.json` contains actual independent Whisper base.en
responses for all twelve files: every clip passed a 5% WER gate, with 0–3.03% WER
per clip. This is an automated consistency check, not human certification that
every spoken word is correct. Spelling variants and recognizer errors count.
Neither Nemo nor Whisper receives the reference text as a prompt.

Rerun this check after generating a new corpus, before using it to judge Nemo:

```sh
uv run --locked scripts/verify-speech-references.py \
  --output artifacts/performance/corpus-reference-check
```

This optional script downloads a commit-pinned Whisper base.en model once into
ignored `artifacts/reference-asr/`. It uses CPU inference with locked Python
packages and no VAD or reference prompting. `av` is pinned to a tested compatible
version because newer PyAV releases removed an interface used by this
faster-whisper version. The report saves model-file hashes, options, every
hypothesis, and word edits. Use `--durations 200 300` to narrow an investigation.
A failed check requires review; do not automatically replace source references
with either recognizer's output.

The checked-in `nemo-check.json` also records a smoke test of a native runtime that Nemo no longer ships.
All clips through 100 seconds passed the same 5% WER gate. **The 200- and
300-second clips failed badly, repeatedly, even with a fresh server**, despite
independent Whisper WER of 0.20% and 0.40% on those files. The cause in the native
runtime/model is unresolved; the fixtures are retained as stress cases.

## Quick baseline and candidate comparison

**Historical.** The tools named here were removed on December 7, 2026 (`3ba110c`). Do not run these commands.

Choose the installed runtime and model explicitly:

```sh
RUNTIME="$HOME/Applications/Nemo.app/Contents/Resources/runtime/nemo-speech"
MODEL="$("$HOME/Applications/Nemo.app/Contents/MacOS/nemo" model path)"
DAEMON="$HOME/Applications/Nemo.app/Contents/MacOS/nemo"

# One first request and one warm request for every duration; functional smoke test.
uv run --no-project scripts/benchmark-corpus.py \
  --runtime "$RUNTIME" --model "$MODEL" --daemon "$DAEMON" \
  --suite all --rounds 1 --repeats 1 \
  --output artifacts/performance/corpus-smoke

# Default typical suite: 1–60 seconds, 15 warm samples per fixture per candidate.
uv run --no-project scripts/benchmark-corpus.py \
  --runtime "$RUNTIME" --model "$MODEL" --daemon "$DAEMON" \
  --candidate baseline:8:512:1:0 --candidate experiment:8:512:1:0 \
  --candidate-runtime experiment=/absolute/path/to/experimental/nemo-speech \
  --output artifacts/performance/corpus-comparison
```

Candidate syntax is `NAME:THREADS:BATCH[:ENCODER_BATCH[:STARTUP_WARMUP_0_OR_1]]`.
Use `--candidate-model experiment=/absolute/path/to/model.gguf` for a model
comparison. Place the corresponding encoder beside that decoder as required by
the runtime. Model overrides and runtime overrides are recorded with hashes;
encoder files matching `*Encoder*.gguf` beside the model are fingerprinted too.
The first candidate is the comparison baseline. Native libraries accompanying a
runtime are not fully fingerprinted, so retain the candidate's build revision
and build flags with the experiment as well.

Use `--durations 5 20 30` to narrow an experiment, `--suite stress` for 90–300
seconds, or `--suite all` for every fixture. Stress cases measure the file-based
runtime, not the live app's current 120-second capture limit.

The runner uses a fresh server for each candidate visit, alternating forward and
reverse candidate order across rounds. After measuring load-to-health separately,
it sends one first request and records but excludes it from warm percentiles.
All selected fixtures then share a seeded, shuffled warm-request schedule,
identical for candidates within each paired round. The server stays loaded for
that schedule. First-request and warm-response text are both scored.

Avoid dictation during a benchmark. `--daemon` checks for busy states at visit and
request boundaries but cannot detect activity starting midway through a request.
It never stops or reconfigures the user's daemon. Other apps, an idle resident
model, thermal state, and GPU contention remain uncontrolled. Do not run TTS,
profilers, builds, or competing inference during comparisons. Keep AC power and
power mode constant; the runner records the observed settings without changing
them.

## Reading and gating results

**Historical.** The tools named here were removed on December 7, 2026 (`3ba110c`). Do not run these commands.

Each new output directory contains raw response text, per-request timings and
word errors, per-duration p50/p95/p99, paired latency changes, runtime logs, corpus
identity, configuration, and hardware/power metadata. Results are saved after
every request, including failed ones. Owned servers are terminated on completion,
failure, or interruption; system-wide processes are never killed.

- **Request timing:** HTTP upload, inference, response reading, and JSON decoding
  on the same host. WAV decoding and multipart construction occur before timing.
  Model load, recording finalization, paste, and visible insertion are excluded.
- **Percentiles:** nearest rank. The default 15 warm samples per fixture are for
  screening, not a reliable p95 estimate. Even 100 repeated requests assess timing
  variability on one passage, not accuracy diversity or a statistical guarantee.
- **Accuracy:** word-level Levenshtein distance, divided by reference word count.
  Case and punctuation are ignored; apostrophes are preserved within words.
  Spelling variants, contractions, and written versus spoken numbers are not
  automatically treated as equivalent. Insertions can make WER exceed 100%.
- **No selection bias:** an inaccurate response retains its latency in the
  summary and fails the accuracy gate. A transport failure is counted separately,
  marks the run failed, and is never treated as a successful fast response.
- **No synthetic usage p95:** the equal-duration corpus is not the user's workload
  distribution. There is deliberately no pooled percentile labelled production
  or end-to-end latency, and no guessed constant added to HTTP percentiles.

The default accuracy gate is WER at most 5% on **each** first or warm response.
For short fixtures, a single wrong word will usually fail. `--max-wer 0` requires
exact normalized words. Nonzero exit means a failed accuracy/latency gate,
transport failure, or incomplete run; `results.json` distinguishes these cases.
A passed threshold is not proof of no accuracy regression: inspect baseline and
candidate response differences even when both pass.

For confirmation rather than screening, increase independent visits and sample
count; for example, 10 visits with 10 requests per fixture yields 100 warm
samples per duration. Test the stress suite separately instead of diluting the
short-clip latency metric with a five-minute recording.

```sh
uv run --no-project scripts/benchmark-corpus.py \
  --runtime "$RUNTIME" --model "$MODEL" --daemon "$DAEMON" \
  --rounds 10 --repeats 10 --durations 5 10 20 30 \
  --request-budget-ms 1000 \
  --output artifacts/performance/corpus-confirmation
```

Here `1000` is an **HTTP p95 budget for each selected duration**, not proof of a
one-second stop-to-visible-text SLO. A sensible hill-climbing gate is a repeatable
improvement of at least 5% on the important durations, no accuracy regression,
no serious stress-case regression, and a final installed-path check. Do not call
a candidate faster merely because a single warm request beat the baseline.

## Compare engines through the app path

**Historical.** The tools named here were removed on December 7, 2026 (`3ba110c`). Do not run these commands.

`benchmark-corpus.py` drives an engine's HTTP contract. To compare engines the way the
app runs them (engine chosen by `config.toml`, launched by the app under its sandbox,
timed by the app's own `request_ms`), package the checkout and use `benchmark-app.py`:

```sh
cargo xtask package --output "$PWD/artifacts/performance/run/Nemo.app"
uv run --no-project scripts/benchmark-app.py \
  --nemo artifacts/performance/run/Nemo.app/Contents/MacOS/nemo \
  --models "$HOME/Library/Application Support/Nemo/models" --model "$MODEL" \
  --daemon "$DAEMON" --output artifacts/performance/run/gated
```

Each engine gets an isolated data directory linked to the model store. It reports
process-cold requests (a fresh process per file, load included) apart from warm ones,
the engine's memory footprint, and per-clip word errors. A process that overlapped a
live dictation, or a workload named with `--competitor`, is discarded and repeated; an
engine failure is recorded and the process repeated; and no verdict is given when one
engine's warm repeats on a clip spread more than 1.25x. The
November 9 comparison is its first result.

## Observe real usage separately

Use the [telemetry guide](../.agents/skills/read-nemo-telemetry/SKILL.md) to
match the installed build and inspect individual slow dictations. Start with
`uv run --no-project scripts/telemetry-report.py --comparison --by build`.
For an aggregate report that also reads older logs, run the following command.

```sh
uv run --no-project scripts/latency-report.py \
  --output artifacts/performance/live-latency.json
```

This reads only JSON timing events from the live daemon log. It reports audio
length and request-time distributions, model reuse groups, request timings by
audio-duration bucket, failure counts, and any measured `stop_to_dispatch_ms`.
Dispatch means the insertion action was dispatched, **not that the target
application visibly inserted the text**. The older events lack request IDs, so
the report does not join transcription and delivery records or pretend their
populations are identical. It does not add a fixed delivery estimate.

Use [installed verification](verification.md) and the delivery scratch-target
checks in [delivery latency](delivery-latency.md) for final application-path
validation. Those checks have separate permission and possible acoustic-playback
requirements; they are not invoked by this harness.

### Compare a replay with real use

```sh
uv run --no-project scripts/compare-real-use.py "$out/real-use.json"
```

This matches your own warm 5–15 second dictations of the last seven days with
replayed clips of similar length. It prints medians, the gap with a 95%
interval, sample sizes, and the shares of instant finishes and of Stops over 90 ms.
It never prints a single dictation. Both sides end at formatted text, before
the paste. `--since`, `--build` and `--mac quiet` narrow either side.

Only the newest build in the log counts. Replay the engine that build contains, or
the gap also measures the difference between two engines. `--all-builds` pools every
build and has that flaw.

On December 15, 2026, the installed app and the replay ran the same engine files. The
gap, real minus replay, was:

| Median | Real | Replay | Gap (95% interval) |
| --- | ---: | ---: | ---: |
| Stop to text | 37.1 ms | 32.2 ms | +5.5 ms (-0.5 to 11.4) |
| Encoding | 24.2 ms | 20.4 ms | +3.7 ms (-0.5 to 7.2) |

This covers 60 dictations and 25 replayed Stops that ran the model. The Mac was busy
for 33 of the 36 plays. Replay probably still reads low, but the interval includes
zero and reaches 11 ms, so treat the size of the gap as unknown. Pooling all 19
builds of those seven days gives +10.6 ms (3.2 to 14.4, 513 dictations), which
includes older engines. What remains after matching length, start and engine has no
tested explanation. Measure the current gap before holding a replay result against
the 50 ms target.

None of the 60 dictations finished instantly, against 11 of the 36 plays. Today's
real recordings therefore resemble `noisy-room` more than the other two rooms.

## Checks without transcription weights

```sh
uv run --no-project python -m unittest discover -s scripts/tests -v
uv run --no-project scripts/speech_corpus.py
cargo xtask check
```

Tests exercise checksum drift,
scoring, duration fitting, and telemetry scope. The hosted check workflow
also runs the Python tests and corpus integrity check, without TTS or ASR weights.
Full latency runs remain explicit local experiments, not hosted CI jobs.

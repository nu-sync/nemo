# Nemo Fast

Nemo Fast is the preferred engine for a new installation. The Rust app
handles the shortcut, microphone, permissions and delivery. The packaged
[Python engine](../scripts/nemo_fast) owns the model and decides when to
compute each preview. The app contains its source, launcher and locked
dependencies manifest. Setup fetches the interpreter, dependencies and
model assets. A separate application or source checkout is unnecessary.

![Nemo Fast selected in Dictation settings](nemo-fast-settings.png)

[Watch a live dictation](images/live-dictation.mp4) or read about [the draft, timer and recording limits](live-preview.md).

See [quiet previews](quiet-previews.md) for the experimental pause scheduler and its measured tradeoffs.

[Why we deferred Silero and lower preview thresholds](preview-detection.md) covers the speech, noise and latency comparisons.

## Switch an existing installation

Update Nemo first. Existing MLX Audio, Rust/Metal and built-in selections
survive an upgrade. To try Fast, install uv and run these commands with
the updated launcher. For a prebuilt app, substitute its executable at
`~/Applications/Nemo.app/Contents/MacOS/nemo` for `nemo`.

```sh
brew install uv
nemo backend setup nemo-fast
nemo backend use nemo-fast
nemo backend list
```

Quit and reopen Nemo. Settings also lets you select the engine. Setup &
Repair can resume the model download and prepare a cached runtime offline.
If the dependencies are missing, run the setup command online once and retry.
Use `nemo model path` and `nemo model verify` to inspect the selected model.

If you previously registered a development helper, the explicit paths still
take precedence. Run `nemo backend unregister-nemo-fast` to clear those two
settings, then select the bundled engine and reopen Nemo. This leaves the
external files intact.

To roll back, select a deprecated engine and reopen Nemo. The CLI equivalents
are `nemo backend use mlx-audio`, `nemo backend use rust-metal` (requires a
registered launcher), and `nemo backend use nemo-speech`. Keep the
corresponding weights if you want to switch back. For a binary downgrade,
restore your previous config too. Older versions reject unfamiliar keys.

A failed preview can still use the full recording inside Fast. If the helper
itself fails, Nemo can retry with a provisioned MLX Audio profile, or the
previously selected Rust/Metal launcher when configured. The fallback lasts
until restart. Cancellation and silence do not trigger it. A fresh install
only needs Fast. No other model downloads automatically as a fallback.
If the registered Rust/Metal launcher is missing on startup, Nemo checks for
standard MLX Audio instead. The alternate engine must already have its files.
Its maximum input is 300 seconds and 64 MiB.

### When Stop waits too long

Live dictation and paced replay start the same clock at Stop. A warm helper
gets eight seconds for up to 15 seconds of audio, including time spent waiting
behind a preview. Longer recordings add one second per three extra seconds
of audio, up to a five-minute request limit. These are provisional recovery
limits, independent of the 50 ms latency goal.

A load still underway at Stop gets up to 90 seconds from Stop, subject to
the existing 120-second total load limit. Once ready, only the request budget
remains. Health polling may take another poll interval to notice expiry.
Retirement and UI delivery take additional time. On failure, a provisioned
alternate gets one fresh attempt after retirement. Cancel vetoes retry.
Standalone whole-file transcription retains its existing limits.

Release this change together with confirmed helper retirement. A worker
return or closed connection alone cannot authorize a replacement. If exit
cannot be confirmed, leave the process slot unavailable and report the error.

## What happens during a recording

| Time | Work |
| --- | --- |
| During capture | Send new mono frames locally about every 50 ms. Keep the original recording for Stop. |
| 500 ms | Convert the first samples and retain filter state. |
| 1 second | Start the first provisional transcript. |
| From 1 to 10 seconds | Revisit the draft every 250 ms when idle. Reuse earlier speech and matching text computations. Skip busy slots. |
| Between 10 and 12 seconds | While speech continues, try updates at 10.25, 10.75, 11.25 and 11.75 seconds. This keeps the draft current before the next full refresh. |
| From 12 seconds | Update every 500 ms and periodically refresh from the instructions. |
| Stop | Finish the audio, interrupt speculative work where possible, check the ending and return one final transcript. |

A preview stays internal. Stop sends the complete WAV. A gap, changed prefix
or missing state can force whole-recording inference. For stable text with
little new speech, or a distinctive ending confirmed by the timestamp head,
the engine can accept the draft quickly. Otherwise it scores the proposal.
For uncertain phrases under three seconds it checks all speech rows and
corrects from the first disagreeing token. This recovered a name and verb
that an earlier version kept getting wrong. Ending agreement alone can
still miss an earlier mistake. Check names, numbers and late words.

In [paced replay on the M5 Max](preview-timing/README.md), the four extra
preview slots reduced p95 from 109.6 to 30.2 ms across 24 typical recordings.
All 38 public clips kept identical raw and formatted text. The extra previews
cost energy during speech. Replay ends at formatted text, before delivery.

The helper stays resident under the existing idle policy. The first request
can include model loading. Use `preload_model = true` to start loading when
Nemo opens.

## How Fast selects expert projections

Fast can score a draft using MLX's native expert layers on every supported
Mac. This preserves rolling previews, three- and six-expert routing, prefix
reuse and ending checks. A matching ending can skip the final score entirely.

Keep **Nemo Fast** selected on an M4 Pro. Native MLX here is a computation
inside Fast. The separate MLX Audio entry in Settings selects the older engine.

```mermaid
flowchart TD
    A[Audio arrives] --> B[Update the draft using cached speech and text]
    B --> C{How should Fast score expert layers?}
    C -->|M5 Max with passing checks| D[Packed Metal]
    C -->|Other Macs or failed checks| E[Native MLX]
    D --> F[Save the latest completed draft]
    E --> F
    F -->|More audio| B
    F -->|Stop| G{Does the ending match?}
    G -->|Yes| I[Return text]
    G -->|No| H[Score and correct using the same expert implementation]
    H --> I
```

The [rolling runtime](../scripts/nemo_fast/rolling.py) owns the draft and
decides when to reuse it. Only the two expert matrix multiplications change
inside [expert scoring](../scripts/nemo_fast/projection.py). An empty
weight bank keeps streaming active and delegates those multiplications to
MLX. The runtime reserves `None` for unavailable streaming. Preserve this
distinction when adding accelerators or handling failures.

On the qualified M5 Max, Fast also considers its own Metal expert kernels.
For three-bit experts it reads a second copy of the same weights arranged by
GPU lane. The previous three-bit checkpoint needs 11.02 GB for this copy.
Ordinary decoding uses the original rows. Four-bit experts need no copy. Each lane's four codes are one aligned halfword
of the original row, so a four-bit kernel uses the packed kernel's lane
coordinates and reads the rows in place. With four-bit experts, `auto`,
`packed` and `direct` all select this reader after the same layout and parity
checks, and `fast_projection` records `bits: 4` and `packed_bytes: 0`.
Metal assigns cooperative tensor elements to lanes according to the operation
and GPU. A kernel can compile successfully and still read the wrong elements.
[Apple's cooperative tensor layout](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf#page=104)

Before packing, Fast checks all three tensor layouts and tests both projection
directions against independently expanded weights. It requires normal macOS
memory pressure and enough estimated headroom for the actual bank plus 4 GiB.
The estimate adds free pages to the smaller of inactive and file-backed pages.
This is a startup snapshot. If a check fails, Fast uses native MLX. A failed
custom warmup or later score also retries with native MLX.

Look for `fast_projection` in the helper's `inference.log`. It records the GPU,
selected implementation, memory decision, parity result and reason. On an
M4 Pro with automatic selection, expect `selected` to be `mlx` and
`packed_bytes` to be zero. For an individual dictation, `nemo_fast_mode`
in `daemon.log` records whether Fast streamed or processed the whole recording.
`nemo_fast_decision` records how it finished. A very short recording can
finish before the first draft is ready.

The bundled launcher accepts these optional process environment settings at load.

| Setting | Behavior |
| --- | --- |
| `NEMO_FAST_PROJECTION=auto` | Default. Consider packing on the qualified M5 Max and use native MLX elsewhere. |
| `NEMO_FAST_PROJECTION=mlx` | Use the original weights through MLX. |
| `NEMO_FAST_PROJECTION=direct` | Test the Metal reader that derives coordinates from each tensor and reads original weights. Requires numerical parity. |
| `NEMO_FAST_PROJECTION=packed` | Request the packed implementation on any GPU. All layout, parity and memory checks apply. |
| `NEMO_MLX_WIRED` | Optional byte ceiling for MLX residency after model initialization. Zero or unset uses the GPU recommendation. Larger values are clamped to it. |

The wired limit bounds how much allocated memory MLX can keep resident.
The extra weight allocation depends on projection selection. The pinned
Transcriber sets the recommended limit during its own initialization.
[MLX wired memory](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_wired_limit.html)

### What the extra 11 GB bought on the M5 Max

On December 4, 2026, four packaged visits completed on a 128 GB M5 Max
on AC power. Each row times Stop through formatted text on the same 24
public recordings of 5–15 seconds. Memory, load and sampled process energy
cover the larger visit with 38 public and ten retained clips plus a warmup.

| Visit | p50 ms | p95 ms | p99 ms | Peak GB | Load s | Replay J | Exact raw and formatted vs packed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Packed | 20.1 | 103.0 | 112.8 | 29.14 | 3.44 | 229 | 48/48 |
| Direct | 27.7 | 120.2 | 160.6 | 18.11 | 4.59 | 189 | 47/48 |
| Native MLX | 32.9 | 128.2 | 151.5 | 18.02 | 3.33 | 184 | 46/48 |
| Native MLX repeat | 25.7 | 131.1 | 147.7 | 18.18 | 3.33 | 163 | 46/48 |

All 192 scored requests streamed, including all 96 native MLX requests.
Every visit accepted 20 of the 24 typical previews at Stop. The same four
clips needed scoring and produced the slowest results. Each waited under
1 ms for earlier work. Across the typical clips, median preview work was
2.80 s packed, 4.55 s direct and 3.29 s across the two native visits.

All 38 public transcripts matched exactly in every visit, with five errors
in 962 reference words (0.52%). One retained transcript differed from
packed on both lower-memory paths while preserving the normalized words.
Native MLX also changed words on a second retained clip. Its two visits
matched each other on all 48 recordings. The retained clips lack reference
transcripts. Different preview schedules can change the final proposal.

**Qualification stopped early.** Direct added 17.2 ms at p95 versus packed
(paired recording bootstrap 95% interval +9.7 to +47.7 ms). The first
native visit added 25.2 ms (+11.4 to +38.6 ms). These intervals reflect
clip sampling within one visit order. Some replay overlapped ordinary
dictation, the native median moved 7.2 ms between repeats, and p99 is the
maximum of just 24 requests. The reverse direct and packed visits and the
production-shape kernel comparison remain outstanding.

Keep the established packed preference on the qualified M5 Max when the
checks pass. Native MLX supplies the lower-memory compatibility path.
Direct reads remain experimental. These measurements cover the first
packaged implementation. Later edits added retry for a custom score that
fails after warmup and stricter input validation.

### Reproduce the projection comparison

Use a packaged candidate and the prepared model store. Each visit runs a
fresh helper, warms it, and replays the same 24 typical, eight short and six
long clips at recording speed. Add `--retained DIRECTORY` for finalized
local WAVs. The report hashes raw and formatted text and computes word
errors on the public clips with references. A failed override invalidates
the visit. The two adjacent MLX visits measure repeatability.

```sh
models="${NEMO_DATA_DIR:-$HOME/Library/Application Support/Nemo}/models"
uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 4200 -- \
  uv run --no-project scripts/benchmark-nemo-fast.py dist/Nemo.app "$models" projections.json \
  --projections packed direct mlx mlx direct packed

uv sync --offline --locked --script scripts/nemo-fast.py
py=$(uv python find --offline --script scripts/nemo-fast.py)
uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 180 -- \
  "$py" -B scripts/benchmark-fast-projections.py \
  "$models/40d4c323933d0a324ed9ab3f2112942903c7c1d5" kernels.json
```

The second command captures real routes from frozen speech and compares
both projections across all 23 layers before timing. Its process holds the
packed comparator throughout. Use the separate packaged visits for memory
and energy comparisons. Energy covers sampled helper activity from readiness
through replay, including the warmup. The paired intervals resample recordings
together across visits.

## Managed files and privacy

The [manifest](../models/manifest.json) pins Nemo's 4-bit expert package of
Nemotron 3.5 Transcribe 30B-A4B and NVIDIA's timestamp head. The two sources
have separate revisions. The package is the Divergent Labs conversion with
its three-bit experts replaced by four-bit experts decoded from NVIDIA's
NVFP4 release. [convert-nemo-fast-4bit.py](../scripts/convert-nemo-fast-4bit.py)
rebuilds it from both pinned sources and compares the result with the
manifest. On 150 LibriSpeech dev clips of 5–15 seconds it made 90 word errors
in each of two streamed runs, against 95 and 96 for the three-bit experts.
The engine peaked at 19 GB instead of 26 GB. [Expert precision](expert-precision.md) records
what was ruled out and the precision experiments that remain open. Setup checks each size and SHA-256. Setup, readiness checks and cold launch
verify the checkpoint Python sources, including same-size changes. The timestamp
head lives under `ending/` so MLX cannot load it as a main model shard.

The [launcher](../scripts/nemo-fast.sh) uses the locked Python 3.12
environment and runs the helper as a supervised child. Inference has the
same local network restrictions as the other engines. The authenticated
loopback protocol uses recording IDs and frame offsets. Capture and Stop
can proceed while earlier audio is in flight. Recording retention stays
opt-in. No personal recordings are needed to run the tests below.

## Measure the right interval

Use whole-file inference for recognition and recovery checks. For quick
schedule experiments, reveal only the audio available at each simulated
instant and charge work still running at Stop. Qualify promising changes
with paced replay. Inspect `runtime_profile`, `nemo_fast_mode`,
`preview_updates`, `preview_work_ms` and `pending_ms`. Preview work overlaps
speech. Adding it to release latency counts that time twice.

The packaged comparison below starts a new process per arm, warms once,
and runs five scored requests per arm. It uses the repository's synthetic
1, 5, 10 and 20 second clips plus a second copy of the one-second clip with
1.5 seconds of trailing silence. That pair tests release timing on the same
words. It contributes twice to the reported word count. The script rejects
fallback and records raw and formatted text for these public fixtures only.
Keep reports under ignored `artifacts/`. Choose a new output name per run.

```sh
cargo xtask check
cargo xtask runtime
cargo xtask package
export NEMO_APP_PATH="$PWD/dist/Nemo.app"
export NEMO_DATA_DIR="$PWD/artifacts/fast-comparison"
mkdir -p "$NEMO_DATA_DIR"
n="$NEMO_APP_PATH/Contents/MacOS/nemo"
"$n" backend setup nemo-fast
"$n" backend setup mlx-audio
uv run --no-project scripts/frontier_budget.py checkpoint --reason promotion --seconds 180 -- \
  uv run --no-project python scripts/benchmark-nemo-fast.py \
  "$NEMO_APP_PATH" "$NEMO_DATA_DIR/models" "$NEMO_DATA_DIR/replay.json"
```

The legacy control also requires Python 3.12 or 3.13 on PATH for setup.
For full Python engine tests, run from the checkout after syncing its lock.

```sh
uv sync --locked --script scripts/nemo-fast.py
"$(uv python find --offline --script scripts/nemo-fast.py)" -B -m unittest discover -s scripts/tests -p test_nemo_fast.py
```

Replay measures simulated Stop through formatted text. For actual paste
dispatch, inspect ordinary dictations with `scripts/latency-report.py`
and the daemon's `stop_to_dispatch_ms`. Visible insertion requires observing
the target field. Report cold loads, failures and fallback separately.

## Evidence and limits

On December 4, 2026 the [packaged replay](nemo-fast-replay.json) ran on
an M5 Max with 128 GB, macOS 26.5.2. The Mac reported battery power at
both ends of the run. Times below are milliseconds from simulated Stop to
formatted text. The old default ran first. Each row is one request per
engine after warm-up. The engines use different conversions of the same
model, so these numbers measure the complete switch.

| Recording | MLX Audio | Nemo Fast | Fast preview updates |
| --- | ---: | ---: | ---: |
| 1 s | 97.4 | 163.1 | 0 |
| Same speech, 1.5 s more silence | 64.6 | 16.4 | 6 |
| 5 s | 101.1 | 15.1 | 16 |
| 10 s | 96.2 | 25.4 | 36 |
| 20 s | 188.0 | 51.2 | 53 |
| Median | 97.4 | 25.4 | |
| p95 and p99 | 188.0 | 163.1 | |

Fast saved 72.0 ms at the median. The one-second release arrived before
a draft was ready, so whole-recording inference cost an extra 65.7 ms.
The other four requests streamed. The engines matched on all five raw and
formatted transcripts. Both made zero errors on 102 reference words.
These are four distinct, clean synthetic utterances. With five requests
both upper percentiles equal the maximum. This check cannot establish
general accuracy, tail latency or time to visible paste.

An [earlier packaged run](nemo-fast-replay-earlier.json) before the final
model path cleanup measured medians of 97.4 and 35.5 ms respectively,
again with five exact matches. Keep the runs separate. The first integration
attempt had fallen back to MLX Audio because the loader treated the timestamp
head as a main shard. We excluded that attempt, separated the files and
verified which engine served each request.

The [review build](nemo-fast-rechecked.json) repeated the five-case check
on battery after the upgrade, WAV and checkpoint repair fixes. Median
wait was 96.0 ms for MLX Audio and 36.1 ms for Fast. Sample p95 and p99
were 188.6 and 171.5 ms respectively. Again the slow Fast case was the
one-second whole recording. The four streamed requests took 21.3–42.2 ms.
All five transcripts matched exactly and both engines made zero word errors.

A separate development study compared two Python schedules on 48 public
LibriSpeech utterances. Moving the first draft from three seconds to one
and tightening short corrections reduced modeled median wait from 141.9
to 11.7 ms on 32 clips under three seconds. P95 fell from 180.8 to 96.6 ms.
On the other 16, median wait moved from 14.1 to 14.0 ms. Both produced the
same normalized text and 13 word errors in 437 reference words. The panels
informed development. They cannot establish independent accuracy parity.

The tradeoff was higher macOS process energy on AC power. Totals rose from
9.4 to 25.6 J on the short group and 44.5 to 63.9 J on the longer group.
Unplugged battery life, live paste tails and recognition on harder speech
remain open. Keep the deprecated engines available during this transition.

## Why the short check and long p95 differ

The five-request check above intentionally includes an immediate one-second
release. Replay stops before a draft can finish on that input. With five
measurements, nearest-rank p95 selects rank 5. The 163.1 ms value describes
that one whole-recording request. The four streamed results ranged from
15.1 to 51.2 ms. Keep the slow request in the suite because it tests a
real boundary. Report the two modes separately too.

The earlier **102.69 ms** figure came from an older Python schedule on AC
power. It measured modeled remaining engine work on 96 long development
recordings. On the full 256-recording panel, that policy made 161 errors
in 11,373 words (1.416%) against 150 (1.319%) for periodic updates. On the
harder split the increase was 0.212 percentage points, slightly above the
study's 0.20 point allowance. Faster endings can trade accuracy for time.

### Paced long recordings

We fixed the first 20 long cases from that panel in their original order
before measuring. Ten come from each LibriSpeech development split. Each
combines consecutive utterances from one chapter, lasts 22–36 seconds and
runs once per engine. The [case list](nemo-fast-long-cases.json) includes
utterance IDs, resampled PCM hashes and the historical modeled timings.
The earlier sample p95 for these 20 happens to be 102.69 ms too.

Fast ran first, then the previous MLX Audio default, on an M5 Max
with 128 GB. The Mac reported battery power at the start and end of each
pass. Each engine warmed up on the same five-second synthetic recording.
The [per-request results](nemo-fast-long-replay.json) measure paced Stop
through formatted text. Each row below covers 20 requests per engine.

| Metric | MLX Audio | Nemo Fast |
| --- | ---: | ---: |
| Sample p50 | 323.3 ms | 53.6 ms |
| Sample p95 | 736.3 ms | 119.3 ms |
| Sample p99 and maximum | 769.9 ms | 174.3 ms |
| Word errors, Nemo scorer | 1.64% | 2.21% |
| Word errors, historical scorer | 20/1,596 (1.25%) | 28/1,596 (1.75%) |

Fast finished sooner on 20/20 requests. All 20 streamed. The two engines
matched exactly on 5/20 raw and 5/20 formatted transcripts.
Nearest rank selects the tenth, nineteenth and twentieth observations for
p50, p95 and p99. The slowest Fast release took 174.3 ms, including 7.4 ms
waiting for earlier work. The timing sample is small and the laptop was in
ordinary use. This run preceded a change to setup and cold-load checks.
The streaming and scoring code stayed the same.

The report uses Nemo's ordinary word scorer. For comparison with historical
work, we also used the [Open ASR English normalizer](https://github.com/huggingface/open_asr_leaderboard/tree/d1e99b25524814332d6868a5645e568670834cfb)
and kaldialign 0.12.0 with compound merging. The [normalized counts](nemo-fast-long-normalized.json)
show eight errors per engine on clean speech. On harder speech, Fast made
20 errors against 12 for MLX Audio. One final word was substituted. Only
13 of 20 normalized transcripts matched across engines. The combined
increase of 0.50 percentage points exceeds the earlier study’s 0.20 point
tolerance. No settings were tuned on these results.

The older schedule on this subset made 22/1,596 (1.38%). Fast matched 17 of its 20 normalized transcripts.
The six extra errors were substitutions on three recordings. The earlier
study simulated arrival and used a different schedule. Nemo replay also
converts input through the recorder's sample format. These measurements
cannot isolate the cause of the difference or establish a population p95.

### Reproduce the long check

Use the app and both prepared profiles from the commands above. The optional
dependencies below only reconstruct public fixtures. The benchmark verifies
the audio hashes and leaves transcripts out of the long report. Allow about
20 minutes for two passes. The five-case check remains the quick integration
test. [LibriSpeech](https://www.openslr.org/12) by Panayotov et al. is
available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```sh
data="$NEMO_DATA_DIR/librispeech"
mkdir -p "$data"
rev=71cacbfb7e2354c4226d01e70d77d5fca3d04ba1
for split in clean other; do
  curl -fLsS "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/$rev/$split/validation/0000.parquet" \
    -o "$data/dev-$split.parquet" || exit 1
done
uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 1380 -- \
  uv run --no-project --python 3.12 --with numpy==2.5.5 --with miniaudio==1.73 \
  --with scipy==1.18.1 --with pyarrow==21.0.0 python -B scripts/benchmark-nemo-fast.py \
  "$NEMO_APP_PATH" "$NEMO_DATA_DIR/models" "$NEMO_DATA_DIR/long.json" --long-corpus "$data"
```

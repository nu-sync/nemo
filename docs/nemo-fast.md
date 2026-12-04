# Nemo Fast

Nemo Fast is the preferred engine for a new installation. The Rust app
handles the shortcut, microphone, permissions and delivery. The packaged
[Python engine](../scripts/nemo_fast) owns the model and decides when to
compute each preview. The app contains its source, launcher and locked
dependencies manifest. Setup fetches the interpreter, dependencies and
model assets. A separate application or source checkout is unnecessary.

![Nemo Fast selected in Dictation settings](nemo-fast-settings.png)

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

## What happens during a recording

| Time | Work |
| --- | --- |
| During capture | Send new mono frames locally about every 50 ms. Keep the original recording for Stop. |
| 500 ms | Convert the first samples and retain filter state. |
| 1 second | Start the first provisional transcript. |
| Through 10 seconds | Revisit the draft every 250 ms when idle. Reuse earlier speech and matching text computations. Skip busy slots. |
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

The helper stays resident under the existing idle policy. The first request
can include model loading. Use `preload_model = true` to start loading when
Nemo opens. The packed expert matrices cost about 11 GB in addition to the
model and working buffers. The target machine was an M5 Max with 128 GB.
Battery impact and behavior on smaller machines need further measurement.

## Managed files and privacy

The [manifest](../models/manifest.json) pins a Divergent conversion of
Nemotron 3.5 Transcribe 30B-A4B and NVIDIA's timestamp head. The two sources
have separate revisions. Setup checks each size and SHA-256. On cold launch
Nemo also checks the checkpoint Python sources before import. The timestamp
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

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
uv run --no-project scripts/telemetry-report.py --comparison --by build \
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
the default input format. The CPAL path requests the system default buffer size, so it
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

### December 20 follow-up · input capability check

CPAL 0.17.3 creates a temporary AudioUnit in `supports_input()` and repeats
that check inside `build_input_stream`. With `NEMO_EXPERIMENT_HAL_INPUT=1`,
Nemo can skip the first check for a built-in microphone with zero output
streams, a nonempty list of nominal rates and a supported current PCM
format. Device identity, input streams and taps are still checked on every
Start. External devices and ambiguous inputs keep the original CPAL check.
No stream or AudioUnit is kept between recordings.

The debug test alternated the two configurations on one built-in default
input after device discovery. All 100 pairs matched in channel count,
sample rate, sample type and requested buffer size. Times in milliseconds
cover only the capability and format checks, with concurrent development
activity on the Mac. No input stream was opened.

| Configuration | n | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| CPAL preflight and HAL format | 100 | 27.932 | 144.918 | 154.860 |
| Direct HAL checks and format | 100 | 0.272 | 0.461 | 0.808 |

Run from the repository root with a built-in input-only default microphone.
The test calls both paths directly under a sandbox that denies microphone access.

```sh
test_bin=$(mbx test --locked -p nemo-daemon --lib --no-run --message-format=json |
  jq -r 'select(.executable and .target.name == "nemo_daemon") | .executable')
uv run --no-project scripts/frontier_budget.py screen -- \
  /usr/bin/sandbox-exec -f sandbox/engine-local-only.sb \
  "$test_bin" capture::tests::profile_metadata --ignored --exact --nocapture
```

This experiment stays off by default. It does not prove faster first input
or safe behavior on a route change during construction. CPAL can still
attempt loopback if its internal check fails. Before promotion, test that
case, first-word capture, idle microphone release, cancellation and actual
Start latency with separate authorization. Compare `input_capability_ms`,
`input_format_ms` and `stream_build_ms` by `input_fast_path` alongside
`start_to_first_input_ms`. Capability and format times include metadata retries.

### Direct CoreAudio input experiment · December 20

The installed build with fast preflight measured 102.59 ms to first input
on the first Start and 75.97 ms median on nine subsequent Starts
(74.47–81.00 ms). Median configuration took 0.22 ms, stream construction
64.43 ms and the wait after opening 11.29 ms on subsequent Starts.
CPAL starts the AudioUnit inside construction, so that time includes
device activation. The later call to `play` cannot isolate activation.

The [native backend](../crates/nemo-daemon/src/audio_devices/native.rs)
registers one CoreAudio IOProc per recording and feeds the existing mono
ring directly. The experiment only accepts the built-in input-only device
with mono float PCM. It leaves device settings alone and retains no
registration between trials. No change to the installed app.

The silent screen measured two **different pieces of setup** after
discovery, in milliseconds on the M5 Max. CPAL still has to create and
start the recording AudioUnit after its probe. Direct HAL still has to
start the device. These numbers cannot establish a startup speedup.

| Setup step | Repeated median / p95 (30 each) | First in process median / p95 (12 each) |
| --- | ---: | ---: |
| CPAL internal input probe | 13.96 / 14.80 | 60.86 / 79.18 |
| HAL validation and IOProc registration | 6.33 / 6.85 | 7.94 / 8.68 |

Alternating order, one warmup pair for the repeated case, nearest-rank
p95 (the maximum for 12). Microphone access was denied. No callback fired
and the device reported inactive before, during and after registration.
Use the test binary built above. For first calls, set `NEMO_FIRST_SETUP`
to `native` or `cpal` and run each in a fresh process.

```sh
uv run --no-project scripts/frontier_budget.py screen -- \
  /usr/bin/sandbox-exec -f sandbox/engine-local-only.sb \
  "$test_bin" audio_devices::native::registration_only --ignored --exact --nocapture
```

At 48 kHz, 512 frames span 10.67 ms. If a full fresh buffer must
accumulate after registration, 30 − 6.33 − 10.67 leaves 13 ms for all
other work, including wakeup, discovery and observing the first buffer.
This is a budget, not a prediction. The first callback may be partial,
contain zeros or overlap the start call.

The [live comparison](../crates/nemo-daemon/src/capture/timing.rs)
requires explicit microphone permission and `NEMO_TEST_MICROPHONE=1`.
Run `capture::timing::compare_startup` alone with `--ignored --exact
--nocapture` in isolated app and data paths. It alternates order and
reports request to first drained frames and first nonzero sample separately.
It checks device activity and callback release across closure. It excludes
UI scheduling and cannot establish first-word quality. Verify speech onset,
route changes, cancellation and long-idle starts before considering rollout.

#### Live built-in microphone comparison · December 20

The authorized debug harness alternated the order of CPAL with fast preflight
and direct HAL on the same 48 kHz mono input. All first drains had 512 frames.
Times are milliseconds from recording request to first drained frames, with
median and nearest-rank p95. Each row used a new process. The initial
two-pair pilot is excluded from the table (native 68.50–68.60 ms, CPAL
132.12–152.11 ms).

| Observation | Idle gap | Pairs | CPAL median / p95 | Direct HAL median / p95 |
| --- | ---: | ---: | ---: | ---: |
| Stop at first nonzero sample | 100 ms | 20 | 88.60 / 106.02 | 60.32 / 62.11 |
| Stop at first nonzero sample | 2 s | 10 | 91.00 / 104.99 | 61.70 / 63.73 |
| Observe for 300 ms after open | 500 ms | 6 | 91.16 / 105.64 | 61.39 / 68.78 |

In the 20-pair run, direct registration took 8.72 ms median,
`AudioDeviceStart` took 39.06 ms (minimum 37.90 ms) and the first
drain followed opening by 12.48 ms median. The fastest native first
drain was 58.08 ms. Even eliminating registration and polling would
leave the measured start call over the 30 ms target. This constrains
this synchronous implementation, not all possible hardware paths.

Every second trial in both stop-at-first-signal runs produced about
127 ms of digital zeros before the first nonzero buffer, evenly split
between backends. All 12 longer observations had nonzero input in the
first buffer and no zero runs. An immediate close may affect the next
start. These runs cannot establish speech preservation or the frequency
of this behavior during ordinary dictation. Test short cancels followed
by restarts before promotion.

All 76 starts including the pilot passed the activity, release, ring
ownership and dropped-frame checks. No audio was saved. For reproduction
with explicit permission, set `NEMO_TEST_PAIRS` and `NEMO_TEST_IDLE_MS`
to the row values. Set `NEMO_TEST_OBSERVE=1` only for the last row.

#### Inside AudioDeviceStart · December 20

The [test-only trace](../crates/nemo-daemon/src/audio_devices/native/trace.rs)
times the device call, caller CPU, first HAL input timestamp, callback
arrival and first ring drain on a common host clock. The worker polls
at 1 ms in both arms. Each trial runs 300 ms after open and verifies
release, callback destruction and inactivity again after 200 ms.
These measurements exclude UI, engine and cue scheduling.

**Where the call waits.** In 32 alternating native starts with 512 frames,
the device call took 41.40 ms median and used 0.30 ms of caller CPU.
In a separate 1 ms stack profile, 245 of 260 samples inside
`AudioDeviceStart` were in `HALB_IOThread::StartAndWaitForState`.
The main run's CoreAudio log intervals had these medians.

| From | To | ms |
| --- | --- | ---: |
| Last preceding coreaudiod TCC access request | Digital Mic Starting IO | 9.36 |
| Digital Mic Starting IO | Digital Mic Start of IO result 0 | 12.39 |
| Digital Mic Start of IO result 0 | Sensor start reported Allowed | 18.71 |

These are event intervals, not exclusive function timings. The first
interval includes other work. The logs do not explain the internal cause
of the 18.71 ms gap. Use deltas within the unified log and match starts
by order and time. Avoid subtracting wall clock readings across sources.

**Prepare the callback while stopped.** Across 16 alternating pairs,
the first drain fell from 63.93 to 53.44 ms median. Median paired
saving was 8.37 ms. The setup moved before the request took 9.68 ms
median. The slowest on-demand start took 307.79 ms, including 225.08 ms
before calling start. Each prepared trial registers a fresh stopped
callback, checks inactivity for 100 ms before Start, then revalidates
the route and closes the stream after use. No hardware prewarming.
A repeat gave 59.30 vs 51.95 ms on seven complete pairs. The test
aborted when the installed app started recording during pair eight.
Logs confirmed the test client stopped and Nemo retained its own session.
The incomplete pair is excluded.

**Change only the device buffer with both callbacks prepared.**
Two runs of ten alternating pairs each, first with workspace checks
running, then after completion. Time in ms from request to first drain.
The first drain contained nonzero samples on every trial.

| Frames at 48 kHz | n | Best | Median | p95 (nearest rank) | Median first sample timestamp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 20 | 51.51 | 54.82 | 60.23 | 42.71 |
| 32 | 20 | 40.83 | 44.34 | 47.30 | 41.81 |

The median paired saving of 10.70 ms closely tracks the 10 ms reduction
in buffer duration. First sample to callback dropped from about 12 to
1.87 ms. At 32 frames the earliest first sample was timestamped at
38.30 ms. Even instantaneous delivery of that sample would miss 30 ms.
The timestamp estimates the capture time, not acoustic onset. The
physical minimum remains unknown. Going from 32 to the advertised 15
frame minimum could remove only 0.35 ms of buffer duration.

Registration and buffer selection happened before the timer. Registration
cost 11.29 ms median at 32 frames. The device-wide buffer was restored
and checked at 512 after every trial, including a two-pair 64-frame
pilot. No audio saved. Smaller buffers increase nominal callback rate
from 94 to 1,500 per second. Long captures, energy, coexistence and word onset still need broader testing.

For reproduction, obtain permission for brief microphone starts first.
Use the test binary above, check the installed app is idle and set isolated
paths. The default comparison leaves the device buffer unchanged.

```sh
out=$(mktemp -d)
ulimit -c 0
NEMO_APP_PATH="$out/Nemo.app" NEMO_DATA_DIR="$out/data" \
  NEMO_TEST_MICROPHONE=1 NEMO_TEST_PAIRS=16 \
  uv run --no-project scripts/frontier_budget.py screen -- \
  "$test_bin" audio_devices::native::trace::device_start --ignored --exact --nocapture
```

Only with separate permission for device changes, add
`NEMO_TEST_CHANGE_BUFFER=32` and use ten pairs. Confirm the original
size afterwards with the ignored `audio_devices::native::trace::buffer_limits`
test. A forced process kill can bypass cleanup.

#### What happens in the 18.7 ms gap

The first frame of the built-in input lands near the end of the gap.
Across 50 starts, the median interval from the digital microphone driver
reporting successful I/O startup to the sensor reporting Allowed was
18.69 ms (18.50–19.31 ms). The last line describes a status event.
Calling all 18.69 ms a permission check would misidentify the delay.

| Milestone relative to driver startup success | Median ms |
| --- | ---: |
| First input frame, by HAL host timestamp | 17.78 |
| Digital Mic thread context start in the system log | 18.42 |
| Sensor status reported Allowed | 18.69 |

The thread-context entry to Allowed took 0.27 ms median. These clocks
describe different events. The first-frame timestamp is an estimate on
the device timeline. It does not mean Nemo obtained audio before access
was granted. Delivery came later. In 43 of 50 starts the first frame
had sample index zero. The other seven began 8–44 frames into the
timeline. There is no evidence of a complete earlier 18 ms buffer
waiting for Nemo to read.

Apple's [AudioDeviceIOBlock documentation](https://developer.apple.com/documentation/coreaudio/audiodeviceioblock)
distinguishes the first input frame from the time the callback runs.
[Audio Server in Instruments](https://developer.apple.com/documentation/audiotoolbox/analyzing-audio-performance-with-instruments)
provided a separate check. On all seven captured built-in microphone
starts, the server's zero timestamp plus the input sample index at 48 kHz
agreed with the callback's input timestamp to within 0.01 frame.
The full Audio System Trace exports missed the microphone starts.
Adding just Audio Server and Audio Client to Time Profiler yielded the
seven usable starts. No audio was saved.

**Repeat with both callbacks prepared.** Six alternating pairs without
Instruments. Time in ms from request, except the final column. All first
drains contained nonzero samples. Each trial checked inactive input
before Start and after close. The original setting was verified after
each trial and independently after the run.

| Frames | Best drain | Median drain | Median first frame | Median frame to callback |
| --- | ---: | ---: | ---: | ---: |
| 512 | 50.92 | 51.58 | 39.13 | 11.89 |
| 32 | 41.01 | 42.31 | 40.21 | 1.85 |

The 32-frame arm moved 8.89 ms of registration and a device-wide
buffer change before Start. The fastest 32-frame drain in the earlier
20-pair comparison remains 40.83 ms. The new run confirms the delivery
gain. It provides no evidence of earlier acquisition. Requesting the
current input time with
[AudioDeviceStartAtTime](https://developer.apple.com/documentation/coreaudio/audiodevicestartattime%28_%3A_%3A_%3A%29)
returned kAudioHardwareNotRunningError (0x73746f70) from idle on this
device. The scheduled experiment stopped after that error and contributed
no timing to the table.

**Installed app cross-check.** Of 30 recording-client reports for the
installed process, 29 had matching fresh device startup events. One
overlapped an existing capture. The last coreaudiod TCC request to
digital mic startup took 3.86 ms median in these 29, versus 9.19 ms
in the six 32-frame tests. The app and test differ in signing, launch
context and workload. This comparison cannot identify the cause.
The installed app's driver-success to Allowed interval was 18.65 ms.
The full last-request to Allowed interval was 35.16 ms median and
34.07 ms minimum. These exclude work before the privacy request and
delivery afterwards. A high-30s first drain in a packaged prepared
build is a hypothesis. No packaged build was changed or measured with
the new path. Neither a fixed hardware delay nor an absolute lower
bound follows from these observations. The cause inside the driver,
DSP or OS before the first timestamp remains unknown.

**How to verify.** Use the test above and keep the timing JSON. For
the buffer comparison use six pairs and the separate device-change
permission. For the scheduled probe use NEMO_TEST_SCHEDULE=1 without
a buffer override. For an independent clock check attach Instruments
to the isolated test process with the Time Profiler template plus
Audio Server and Audio Client. In the audio-hal-zero-timestamp table
select BuiltInMicrophoneDevice and sample time 0. Compare the server
host tick with request_ticks plus (sample_ms − first_index / 48)
divided by ms_per_tick. For the log comparison, filter coreaudiod by
Digital Mic and com.apple.sensors.mic. Anchor each trial to the host
tick in the upwm transition's finished-at field. Apply relative
machTimestamp deltas within the log to that anchor. Reject ambiguous
matches and missing starts. Keep wall time out of this calculation.

#### Signed native capture through the audio worker

On December 20 the Apple Development signed release reached **39.32 ms
median request to Ready** with the built-in 48 kHz mono float input and
32-frame packets. 13 of 20 trials were under 40 ms. The previous high-30s
estimate holds for the median. The slow tail remains a problem.

| Signed path | Starts | Best ms | Median ms | p95 ms | Max ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPAL with fast input preflight | 10 | 78.81 | 84.38 | 944.38 | 944.38 |
| Prepared HAL, 512 frames | 10 | 49.22 | 50.94 | 305.48 | 305.48 |
| Prepared HAL, 32 frames | 20 | 38.13 | 39.32 | 60.61 | 135.87 |

These are six independent LaunchServices launches of one release binary
(SHA-256 prefix `13a696b521cf`). The order was 32, 512, CPAL, CPAL, 512,
32. Ten starts per 32-frame launch, five per other launch. All trials,
including first starts, count. Median is the middle pair's mean. Nearest
rank p95 for ten observations is the maximum. The 32-frame launch-first
results were 48.87 and 60.61 ms. The other 18 had a 39.24 ms median.
Disk space fell below 500 MiB during this comparison. The outliers remain
in the results. The data cannot establish whether disk pressure caused them.

The [packaged probe](../crates/nemo-daemon/src/capture/probe.rs) times
the recording request through the real AudioWorker's first accepted frames.
It uses the same [capture backend](../crates/nemo-daemon/src/capture/prepared.rs)
as the feature-enabled daemon. It validates ordered, finite, nonzero
resampled chunks in memory and cancels 300 ms after Ready. It exercises
neither the UI/hotkey, cue, speech model, paste nor first-word quality.
It writes timing metadata only. Every native first drain contained nonzero
samples. No audio was saved.

Each native start used a distinct stopped registration created before the
request, without a producer or permission to start. Preparation runs once
on entry to idle. The probe waits 200 ms between trials. A request arriving
during preparation may wait on the worker. The timed path includes route
revalidation, binding the single-use producer, setting the buffer if needed,
starting the device and draining. After the immediate drain, the worker
checks every 250 µs for at most the first 2 ms of the small-buffer path.
It then uses normal waits. The pilot with a 2 ms wait took 39.55 ms median
across ten starts. These small separate runs do not isolate the polling
effect. Launching the executable from a shell gave different timings.
One exploratory CPAL comparison halted when a different recording client
became active. It was outside the six-launch comparison.

For all 40 final trials the worker closed the gate, stopped and destroyed
the registration or CPAL stream, and checked the device was inactive at
512 frames. CoreAudio logs independently showed matching client starts,
stops and returns to idle. The 32-frame path took 13.49 ms median from
Cancel to closure. Its median last access request to hardware start was
6.19 ms, hardware startup took 12.48 ms, and the subsequent status gap
was 18.70 ms. The slowest case spent 102.34 ms in that first interval.
These event differences do not identify an exclusive permission-check cost.

**Current default.** Nemo requests 32 frames for an idle built-in input-only
48 kHz mono float microphone starting at 512 frames. Start checks the saved
device UID first and uses the current default when that device is absent.
A stopped callback registration between dictations keeps the mic inactive.
Busy, external or unsupported inputs and failures before binding the audio
producer use CPAL. A failed device start after binding ends that attempt.

The buffer is shared while recording. Stop and Cancel restore 512 frames
unless the device identity or buffer has changed. A forced kill can leave
the device at 32 frames. Set `NEMO_EXPERIMENT_NATIVE_INPUT=cpal` to disable
the native path or `512` to compare without resizing. Omit that variable to
test the shipping default.

To reproduce the isolated build on a Mac with the existing signing
identity, run from the repository root. The release flags match xtask's
home-directory remapping.

```sh
out=$(mktemp -d /tmp/nemo-signed-hal.XXXXXX)
mkdir "$out/data"
app="$out/Nemo.app"
identity=$(codesign -dv --verbose=2 "$HOME/Applications/Nemo.app" 2>&1 |
  sed -n 's/^Authority=//p' | head -1)
test -n "$identity" || exit 1
mbx build --locked --release -p nemo-packager
CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$HOME=~" \
  mbx build --locked --release -p nemo-daemon --bin nemo-daemon
target/release/nemo-packager --binary "$PWD/target/release/nemo-daemon" \
  --output "$app" --sign-identity "$identity"
codesign --verify --deep --strict "$app"
```

Only run with explicit microphone approval and both Nemo and the built-in
device idle. Use 32 only with permission to temporarily change the shared
device buffer. Select `cpal` for the fast CPAL baseline. Check the rows
and stderr for failures because `open` does not propagate app exit status.

```sh
mode=512
touch "$out/rows" "$out/log"
uv run --no-project scripts/frontier_budget.py screen -- \
  /usr/bin/open -n -g -W --stdout "$out/rows" --stderr "$out/log" \
  --env "NEMO_APP_PATH=$app" --env "NEMO_DATA_DIR=$out/data" \
  --env NEMO_EXPERIMENT_HAL_INPUT=1 --env "NEMO_EXPERIMENT_NATIVE_INPUT=$mode" \
  --env NEMO_TEST_MICROPHONE=1 --env NEMO_TEST_PAIRS=5 "$app" --args probe-capture
cat "$out/rows"
```

For the native 32-frame route regression, set `mode=32` and run once with
`--env NEMO_TEST_INPUT_SELECTION=default` and once with
`--env NEMO_TEST_INPUT_SELECTION=disconnected` before `"$app"`. The second
case supplies an unavailable UID without changing preferences. Both should
report 32 frames on the idle built-in default and restore 512 after each stop.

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

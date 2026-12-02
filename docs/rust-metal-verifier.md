# Experimental Rust/Metal verifier on M5 Max

Nemo can send final audio/prompt embeddings and a recording preview to a resident Rust process. Rust dispatches all 52 decoder blocks, final normalization, vocabulary projection and greedy token selection through Metal. In the recommended optional profile, the Rust acoustic bridge prepares the final audio and prompt for admitted shapes. The MLX helper generates recording previews, embeds draft tokens, and renders text. It also handles inputs outside the profiled shapes and requests without a usable preview. The qualified one-pass profile returns nonterminal drafts to MLX. The optional continuation profile can retain accepted tokens, correct a divergent token and verify subsequent proposals through the end token. The verifier uses a separate resident copy of the decoder weights.

## Use the optional Rust profile

Rust/Metal is opt-in on M5 Max. The combined mapped FC1 and fused ASR
Q/K profile was qualified on the 128 GiB M5 Max. Across 24 clips and 48
requests per arm, paced Stop to formatted text was 76.797 ms at p50,
89.713 ms at p95, and 95.069 ms at p99. All 48 raw and formatted
transcripts matched pinned MLX 0.32.4. The combined replay and its
qualified launcher are stored with the local performance artifacts.
[Performance and experiment archive](rust-metal-experiments.md)

With a Nemo build that supports Rust/Metal registration installed, prepare
the launcher from the sealed evidence directory containing `identities.json`
and `runner.sh`. Run from the checkout and choose a new output directory
whose parent exists.

```sh
evidence="/absolute/path/to/sealed-rust-replay"
launcher_dir="$HOME/Library/Application Support/Nemo/rust-metal-profile"
nemo="$HOME/Applications/Nemo.app/Contents/MacOS/nemo"
launcher="$(uv run --no-project python scripts/prepare-rust-profile.py --launcher-only "$evidence" "$launcher_dir")"
"$nemo" backend register-rust-metal "$launcher"
```

Reopen **Dictation settings** and choose **Rust/Metal (Experimental)**
under **Speech engine**. Quit and reopen Nemo to use the selected profile.
Choose **MLX Audio (Preferred)** and restart to switch back. The launcher
references the verified worker, MLX helper, and prepared banks by absolute
path. Keep those assets and the sealed replay files at their recorded
locations. The verifier weights require about 20 GiB alongside the
provisioned MLX model.

### Register the experimental continuation baseline

On a provisioned M5 Max, prepare the pinned continuation worker and its
numerical banks from a local asset inventory. The profile uses the same
Nemotron checkpoint as the MLX reference. The inventory identifies the
precomputed model assets required by the native verifier. Keep those assets
local. The profile is a separate install from the application.

The JSON inventory contains eight absolute paths. The directories are
`weights`, `packed`, `prefix_bank` and `acoustic_bank`. The files are
`worker`, `fixed_prefix`, `audio_lib` and `mlx_c`. The importer verifies
their bytes against `scripts/rust-continuation/profile.json` and uses
APFS clones when available. Preparing this exact profile requires an
existing asset export, a locally cached Python 3.12 interpreter and
the packages for its locked offline Python environment. Keep the base
interpreter available after installation. The native bank export is
separate from the model download.

```sh
nemo="$HOME/Applications/Nemo.app/Contents/MacOS/nemo"
data="$HOME/Library/Application Support/Nemo"
inventory="/absolute/path/to/continuation-assets.json"
profile="$data/profiles/continuation-6eb01770"
launcher="$(uv run --no-project scripts/prepare-rust-continuation.py \
  --assets "$inventory" --model "$data/models/main" --output "$profile")"
"$nemo" backend register-rust-metal "$launcher" --continuation
```

Use **Rust/Metal (Experimental)** in Dictation settings and restart Nemo.
Registration enables the controller to send recording-scoped scheduled
preview identifiers for this profile. To return to one-pass Rust, register
its launcher without `--continuation` and restart. New installations
start with MLX Audio. The [performance comparison](performance.md#december-2-continuation-baseline)
covers the public suite, the earlier Rust control and microphone recordings.

To build a research worker from source, point the isolated crate at the
MLX libraries from the prepared profile. This produces a new worker
identity for qualification. The pinned importer verifies the archived
worker's SHA-256.

```sh
NEMO_MLX_ROOT="$profile/.venv/lib/python3.12/site-packages/mlx" cargo build \
  --release --locked --offline --manifest-path crates/nemo-metal-continuation/Cargo.toml
```

### Replay with an isolated configuration

Generate an isolated profile from a sealed Rust replay receipt. The earlier
five-clip receipt is in `static-tile-integration/paced-pinned-five` under
the Rust Stop session in the main checkout's `artifacts/performance`
directory. Run from the Rust worktree with an existing parent directory
for the new profile and a Nemo build that supports the Settings choice.

```sh
evidence="/absolute/path/to/sealed-rust-replay"
profile="/absolute/path/to/rust-fast"
controller="/absolute/path/to/current/nemo"
uv run --no-project python scripts/prepare-rust-profile.py "$evidence" "$profile"
NEMO_DATA_DIR="$profile" "$controller" transcribe --replay-recording --json recording.wav
```

The generator verifies the standard MLX launcher, archived Rust launcher,
benchmark controller, verifier, and model index. It creates a
`config.toml`, a Rust helper launcher, and a model symlink. The isolated
configuration selects **Rust/Metal (Experimental)** with paste disabled.
Start the isolated instance with `NEMO_DATA_DIR="$profile" "$controller" run`.
In its **Dictation settings**, use **Speech engine** to switch to
**MLX Audio (Preferred)**. Quit and reopen Nemo with the same `NEMO_DATA_DIR`
to apply the choice. Each choice has its own launcher. Preserve the sealed
helper and bank artifacts while using the profile.

For the measured profile, keep the warmed Rust audio graph, packed
projections, fixed-prefix admission, and the pruned terminal verifier.
Parallel routing and FP32 scale lookup apply to admitted fixed-prefix
requests. The three qualified tail shapes also use the static tile
descriptors. MLX owns nonterminal recovery and the ordinary final path
when Rust declines a request. Draft-token lookup and detokenization through
the Rust library remain available for separate experiments.

## Build and prepare the model

Use Nemo’s provisioned MLX-Audio model on an M5 Max. Run these commands from the checkout. The output directory must be new. The prepared bank needs about 20 GiB in addition to the original model.

```sh
cargo build --release --locked -p nemo-metal-verifier -p nemo-dictate
uv sync --locked --script scripts/mlx-serve.py
mkdir -p artifacts/performance
bank="$PWD/artifacts/performance/rust-verifier-weights"
uv run --no-project --python "$(uv python find --script scripts/mlx-serve.py)" \
  python scripts/prepare-rust-verifier.py "$bank"
```

Preparation uses the same sanitized tensors as MLX. Routed expert weights and group scales stay packed in NVFP4. The exporter unpacks the quantized attention and shared-expert matrices to FP32 once. The Rust executable checks tensor sizes and the expected block layout at startup.

## Replay through Nemo

The generated `run-helper.sh` pins the checkout, release binary and bank using absolute paths. Set `rust_metal_runtime` to that launcher and opt in with `rust_metal = true` in a temporary profile. With a multi-second clip, a completed preview gives the native verifier a draft to check.

```sh
profile="$(mktemp -d)"
ln -s "$HOME/Library/Application Support/Nemo/models" "$profile/models"
cat > "$profile/config.toml" <<CONFIG
backend = "mlx-audio"
mlx_runtime = "$PWD/scripts/mlx-runner.sh"
rust_metal = true
rust_metal_runtime = "$bank/run-helper.sh"
paste = false
CONFIG
NEMO_DATA_DIR="$profile" target/release/nemo transcribe --replay-recording --json recording.wav
```

## Compare final-request latency

Both arms below run the checkout helper with the same model, preview schedule and corpus. Only the candidate loads the Rust worker. The candidate helper log reports native completions and MLX recoveries. To benchmark the native recovery mode, append the candidate option `--env NEMO_RUST_VERIFIER_NATIVE_RECOVERY=1`. The measured interval starts with the final transcription request and ends with the text response. Visible insertion and paste dispatch require separate measurement.

```sh
uv run --no-project scripts/benchmark-stop.py \
  --baseline scripts/mlx-runner.sh --candidate scripts/mlx-runner.sh \
  --env "NEMO_RUST_VERIFIER=$PWD/target/release/nemo-metal-verifier" \
  --env "NEMO_RUST_VERIFIER_WEIGHTS=$bank" \
  --suite all --real-time --rounds 1 --passes 1 \
  --output artifacts/performance/rust-verifier-comparison
```

## M5 Max results on November 30, 2026

With native recovery enabled, one paced pass on the 128 GiB M5 Max produced 38/38 exact raw transcripts against both checkout MLX and the accepted corpus. Applying Nemo’s trailing-period setting also gave 38/38 formatted matches between arms. The Rust worker handled the 36 finals with a preview. The two shortest clips used ordinary MLX decoding in both arms. All 16 source profile files matched the SHA-256 values in the model manifest.

| Final request on 24 recordings of 5–15 s, one sample per clip per arm | MLX | Rust/Metal |
| --- | ---: | ---: |
| p50 | 109 ms | 586 ms |
| p95 | 166 ms | 1,767 ms |
| p99 | 242 ms | 7,163 ms |

The 10.87 s field-report clip took 7.16 s on Rust and 242 ms on MLX. The native decoder reruns the full prefix after each draft correction and synchronizes once per block. One longer control took 21.8 s. The p99 above is the maximum of 24 samples. The bench retried four disturbed baseline samples and one candidate sample. Setup took 1.89 s for MLX and 4.69 s with the additional Rust worker in this run. These results support keeping the verifier opt-in.

A separate Rust controller replay supplied a different draft on the 8.95 s design-review recording. Native recovery returned “attention, the” where MLX returned “attention. The”. This motivated retaining MLX recovery on nonterminal drafts in the integrated mode.

### Dictation controller replay with MLX recovery

The release Nemo controller replayed the same 38 original WAVs in each arm. All 38 raw transcripts and all 38 formatted transcripts matched MLX exactly. Rust completed 27 terminal drafts directly. On nine recordings the Rust pass returned a nonterminal prediction and MLX completed verification and recovery. Two short recordings had no preview.

| Recording replay, 24 typical clips per arm | MLX p50 / p95 / p99 | Rust verifier with MLX recovery p50 / p95 / p99 |
| --- | ---: | ---: |
| Final request | 93 / 108 / 110 ms | 483 / 583 / 1,015 ms |
| Stop to formatted text | 93 / 109 / 111 ms | 483 / 584 / 1,015 ms |

Each recording ran once per arm. Preview selection comes from the controller's recording triggers and can differ from the scheduled-preview benchmark above. The controller replay exercises audio finalization and text formatting with paste disabled.

## Capture and replay target passes

Point `NEMO_RUST_VERIFIER_CAPTURE_DIR` at an existing absolute directory in a
test launcher that runs `scripts/mlx-runner.sh`. Run the recording controller
with that launcher and the ordinary MLX model. The diagnostic requires the
Rust worker and the optional MLX prompt bank to be disabled. It writes one
directory per eligible final and skips previews. Capture has additional
synchronization and disk writes, so use a separate visit for product timings.

Each `.nvr1` file contains a complete request header and its row-major BF16
embeddings. The matching JSON records the audio/prompt length, draft,
MLX greedy IDs, first rejected draft position (zero-based), and target
time through argmax. For a corrected pass, the payload reconstructs the full
committed history for NVR1. The JSON also records how many new rows MLX
scored against its live rolled-back cache. Keep both timings and references
when checking corrected-history parity.

Copy release builds to separate paths before rebuilding. The replay warms
each fixture per arm, keeps the workers resident and rotates the arm order.
Use the same bank directory for both native builds.

```sh
uv run --no-project scripts/replay-native-verifier.py \
  --worker "$control" --worker "$candidate" --weights "$bank" \
  --repeats 6 --output "$evidence/replay.json" "$terminal" "$rejection" "$correction"
```

Use `--mlx "$model"` in the locked helper's Python environment for an
additional fresh-cache MLX pass on each identical tensor, with or without the
native workers. Compare its IDs with the captured cached oracle separately
on corrected inputs. The native trace can log per-command timing to stderr
with `NEMO_RUST_VERIFIER_PROFILE=1`.

## Replay individual expert projections

Use a frozen NVR1 file with its pinned MLX sidecar and the qualified worker
settings receipt. Build the release verifier and choose a zero-based expert
layer. For the 289-row design-review fixture, layer 1 exercises a full
suffix and layer 51 exercises the pruned final expert.

```sh
cargo build --release --locked -p nemo-metal-verifier
uv run --no-project python scripts/replay-expert-projections.py \
  --worker target/release/nemo-metal-verifier --receipt "$receipt" \
  --layer 1 --warmups 2 --samples 6 --weight-sets 3 \
  --output "$evidence/layer-1" "$capture"
```

The tool records the live packed operands and the routed schedule for that
layer. It reuses the selected FC1 and FC2 pipelines and grids. The isolated
dispatches compare BF16 outputs with the original native pass. The full
pass also checks exact greedy IDs and acceptance against pinned MLX. The
report contains GPU command times, active experts, live and padded rows,
and empty launch slots. The tile counts are along the routed row dimension.
Multiply them by the output-column tile count to get threadgroup counts.
Each projection compares reuse with rotation across preallocated
bit-identical weight sets. Treat the timing difference as locality evidence.
Use measured memory traffic to test DRAM saturation.

## Measure same-device Metal references

Run the streaming and dense TensorOps references before or after projection
replay. Use the same device and run one timed GPU session at a time.

```sh
uv run --no-project scripts/benchmark-metal.py all --compile-only
uv run --no-project scripts/benchmark-metal.py all --warmups 3 --repeats 9 \
  > "$evidence/metal-reference.json"
```

The streaming reference reports logical read plus write bytes per GPU
second and compares the entire destination with its input. Use `stream
--size-mib N` to check how the result changes with buffer size. The dense
reference reports `2*M*N*K` operations per dispatch with BF16 operands and
FP32 accumulation. It checks sampled results against exact CPU dot products.
These references describe the measured kernels and working sets. The
projection workload may have additional data movement or arithmetic costs.

## Check Metal trace coverage

To capture the labels, use an executable launcher with the receipt's
worker settings and a single frozen request. Its final command should be
the worker's `--expert-replay` mode. The four arguments select the layer,
warmup pairs, retained pairs, and weight sets.

```sh
exec "$worker" "$bank" --expert-replay 1 1 2 2 \
  < "$capture" > "$evidence/reply.bin" 2> "$evidence/worker.log"
```

Record the launcher and export the TOC, intervals, and object labels. Use the
TOC to locate the counter tables available in that recording. Keep these
exports and `worker.log` from the same run.

```sh
xcrun xctrace record --template 'Metal System Trace' --output "$trace" \
  --time-limit 30s --launch -- "$launcher"
xcrun xctrace export --input "$trace" --toc > "$evidence/toc.xml"
for schema in metal-gpu-intervals metal-object-label; do
  xcrun xctrace export --input "$trace" \
    --xpath "/trace-toc/run[@number='1']/data/table[@schema='$schema']" \
    > "$evidence/$schema.xml"
done
uv run --no-project python scripts/check-metal-trace.py "$evidence" \
  --markers "$evidence/worker.log" > "$evidence/trace-check.json"
```

The checker uses verifier process and Metal object identity to match a
layer and projection to its trace interval. Marker-only measurements are
reported separately. Counter metadata and samples are checked independently,
so empty exports stay visible even when the trace recorder reports success.
Use `--require-projections` or `--require-counters` when the respective
coverage is a condition of the experiment. With a marker log, the projection
check requires a match for the selected worker. The counter check requires
read or combined memory bandwidth, neural accelerator utilization, ALU
utilization, and occupancy in each matched retained projection window.
Overlapping counters describe device activity in that window.

## Select the pinned BF16 Metal pipelines

An experimental launcher can pass `NEMO_RUST_VERIFIER_MLX_METALLIB` to the
worker in addition to its existing executable and weight-bank settings. Point
it at `mlx/lib/mlx.metallib` in the locked helper environment. The worker
uses those MLX 0.32.4 pipelines for multi-row BF16 Mamba projections and
the vocabulary head. The prepared bank and NVR1 protocol are the same.
Use distinct worker paths and record the library digest alongside captures
when comparing builds.

The worker encodes groups of four decoder blocks, commits each group to
the same Metal queue, and waits for the head's command buffer before
reading greedy IDs. Groups keep their buffer dependencies through Metal's
tracked resources. The optional stderr profile reports submission time,
GPU command time, Metal allocations sampled at submission, and the final
host wait.

## Repeated controller replay after the submission and BF16 ports

On November 30, 2026, the 128 GiB M5 Max replayed the 24 typical original
WAVs twice per arm with reversed arm and clip order. This used the same
NVFP4 checkpoint and ordinary cached MLX fallback. All 48 raw and all
48 formatted outputs matched. Rust completed 46 finals directly, and both
visits fell back to MLX on the 8.95 s design-review clip.

| Boundary, 48 requests per arm | MLX p50 / p95 / p99 | Hybrid p50 / p95 / p99 |
| --- | ---: | ---: |
| Final request | 92 / 110 / 111 ms | 185 / 237 / 256 ms |
| Stop to formatted text | 92 / 110 / 112 ms | 185 / 238 / 256 ms |

Each percentile gap exceeded the 5 ms tolerance in both visits. The
design-review regression still differs at draft position 10 in native
scoring. MLX recovery preserves exact text in the hybrid path. Corrected
history fixtures exercise the scored IDs, while native cache rollback remains
open. These measurements end before delivery.


## Replay cached target state

Pass `--chain` and `--cached-worker PATH` to replay complete capture
directories. Pair that worker with `--worker PATH` for a resident full-history
control or `--mlx "$model"` for pinned MLX rollback and scoring. The replay
checks that the committed BF16 prefix agrees across consecutive captures.

The replay-only NVR2 worker takes three little-endian unsigned integers per
request: new rows, scored rows and committed prefix rows. A zero prefix starts
a new request. Later calls commit an initial segment of the preceding batch,
discard its rejected suffix and score only the new embeddings. Attention
overwrites discarded K/V positions. Mamba retains the convolution history and
replays its recurrent scan only to the selected commit boundary. Timing the
next request includes this rollback work.

Cached replay currently exercises the native recurrent formulation on short
batches. Upstream MLX chooses its SSD formulation for a multi-row cached
batch. The regular helper continues to use NVR1 and MLX recovery.

## Opt into packed NVFP4 projections

Use the locked helper Python environment and the same model profile as the
base bank. Run `scripts/prepare-rust-verifier.py --packed-projections-only PATH`
to export packed shared-expert and attention projections. A shared-expert
only sidecar is still available with `--shared-projections-only`. Set
`NEMO_RUST_VERIFIER_PACKED_SHARED=PATH` in the experimental launcher alongside
the base bank and pinned MLX metallib. The worker checks that the sidecar and
base bank identify the same checkpoint.

Inputs of 2–24 rows use the pinned wide-vector kernel. Inputs above 128 rows
use the pinned NAX matrix kernel or its split-K and FP32 accumulation
kernels, following MLX's partition rule. The other sizes use the expanded
weights. The full sidecar occupies about 322 MiB, including 75 MiB for
attention projections. The worker still loads the expanded fallback weights.

In two paced visits over eight typical recordings on the M5 Max, the resident
hybrid with the full sidecar measured 103/125/125 ms p50/p95/p99
Stop-to-formatted-text. Pinned MLX measured 93/111/111 ms on the same clips.
All 16 raw and formatted transcripts matched, and all 16 hybrid finals
completed through Rust. The hybrid still exceeded the 5 ms parity tolerance.

## Opt into Metal weight residency

Set `NEMO_RUST_VERIFIER_RESIDENCY=1` alongside the native verifier in a
temporary profile. The worker requests residency for its weights and refreshes
the request once per second while idle, as pinned MLX does. With the packed
sidecar it requests residency for about 18.5 GiB in four sets. That figure
describes existing weight allocations covered by the request. The driver can
keep those allocations GPU-resident while the worker waits for input.

In two paced visits over three recordings, this brought Stop-to-formatted-text
p50/p95/p99 from 297/1,020/1,020 ms to 117/131/131 ms. All six raw and formatted
outputs matched between native arms. The first unpinned final spent about
1,000 ms in Metal command wait with 177 ms summed command GPU time. The
setting is disabled by default.

## Reuse a fixed target prefix

An experimental NVR1 launcher can set
`NEMO_RUST_VERIFIER_PREFIX_EMBEDDINGS` to the first 56 rows of a captured
target input. The file contains 301,056 bytes of row-major BF16 with no
capture header. Set `NEMO_RUST_VERIFIER_PREFIX_ROWS` to comma-separated
original pass lengths and use the packed attention sidecar. The worker
precomputes immutable Mamba boundaries and attention K/V for the configured
shapes. Shapes with the same packed projection plan share a boundary. The
worker resumes only when all 56 input rows match byte for byte
and every scored row lies in the remaining suffix. Shape or byte mismatches
take the ordinary full pass.

Set `NEMO_RUST_VERIFIER_REQUIRE_PREFIX=1` for terminal-only hybrid scoring
when the fixed-prefix bank is configured. The helper checks the full scoring
length and all 56 prefix rows before sending the request to Rust. A miss goes
straight to pinned MLX. A native pass that reaches neither EOS nor the
request's token limit uses MLX recovery. The explicit native-recovery mode
keeps its existing admission behavior.

On the pinned checkpoint, the expanded bank qualified all lengths from 129
through 336 except those where the full length or its 56-row-shorter suffix
is a multiple of 64. The 202 qualified lengths share four packed plans.
With native preview FFT reuse and terminal vector scans, the two-order
24-clip replay measured 83.673/98.370/100.657 ms at p50/p95/p99 from Stop to
formatted text, versus 89.105/100.920/113.384 ms for pinned MLX with its
prefix bank enabled. All 48 raw and formatted outputs matched. Rust completed
all 48 requests natively. Rust startup took 7.54–8.11 s, including 59–60 ms
of acoustic priming, versus 2.92 s for pinned MLX. The 5% latency goal
remains open at p95.

The bank evaluates the prefix using each original geometry, and the resumed
pass keeps that geometry's packed projection and split-K choices. Use shapes
qualified on the same checkpoint and metallib. Each distinct plan retains about 50 MiB and
takes one padded forward pass during worker startup. The ten measured shapes
use three plans, for about 150 MiB of additional worker allocations. Omit the settings to use the ordinary verifier.

The eight-clip paced replay qualified original lengths
`160,176,196,199,222,229,261,289`. The final-normalized suffix matched the
full native pass bit for bit on all eight controller inputs. On two paced
visits, the prefix worker measured 92.6/117.9/117.9 ms at p50/p95/p99 from
Stop to formatted text, versus 94.3/113.3/113.3 ms for pinned MLX with its
optional prompt bank off. All 16 transcripts matched raw and formatted,
and Rust completed all 16 finals. The 5 ms latency tolerance applies to
this cohort. Native cached recovery has a separate correctness gate.

## Overlap independent expert work

For an NVR1 experiment with packed projections, set
`NEMO_RUST_VERIFIER_CONCURRENT=1` and `NEMO_RUST_VERIFIER_EXPERT_WAVES=1`.
The encoder schedules independent stages of the routed and shared expert
branches together. It retains Metal's tracked resources and inserts buffer
barriers for accesses with write dependencies. Prefix preparation and NVR2
requests use serial encoding.

With both optional prefix banks enabled, two paced visits over five
mutually admitted clips measured 86.8/102.6/102.6 ms for Rust and
86.4/97.2/97.2 ms for pinned MLX from Stop to formatted text. All ten raw
and formatted transcripts matched and Rust completed all ten finals.
The tail remained 0.4 ms outside the 5 ms tolerance. A focused paired
native replay of the 12.36 s tail saved 2.4 ms and 1.8 ms in the two orders.

## Score fewer rows in the final expert block

Set `NEMO_RUST_VERIFIER_PRUNE_LAST_EXPERT=1` to try this optimization on a
fixed-prefix bank hit. The final expert block operates independently on
each position. When at least 25 positions are scored, the worker takes
only those trailing rows into that block and the final normalization. The
shared projections keep the packed dispatch and split-K plan selected
for the original request. Check the `[nvr1] pruned last expert` line for
admission. Cached scoring and prefix preparation use the full layer.

On the captured 12.36 s river-restoration request, p50/p95/p99 target
scoring went from 78.465/78.647/78.647 ms to 77.482/77.640/77.640 ms
with ten requests per arm and exact greedy IDs. Two paced visits over the
five mutually admitted clips scored 85.923/103.927/103.927 ms from Stop to
formatted text versus 85.213/99.349/99.349 ms for pinned MLX. Pruning
applied to four of ten requests. Both banks applied to every request,
all ten raw and formatted transcripts matched, and all ten Rust finals
completed natively.

## Run the Rust acoustic and prompt path

The opt-in bridge uses Rust and mlx-c for PCM parsing, overlap-save
resampling, log-mel, acoustic encoding, speaker fusion, and BF16 prompt
assembly. The Python helper still handles previews and owns decoding and
detokenization. Decoder settings, including the pruned Rust verifier, can
be selected independently.

Prepare a bank from mono 48 kHz PCM16 WAVs using the locked helper. Pass
`--wav PATH` or `--samples N` repeatedly to add lengths. Sample counts
refer to the 16 kHz input to the model. The exporter verifies the pinned
checkpoint and compares imported graph output with the Python path
before it publishes the bank.

```sh
py="$(uv python find --script scripts/mlx-serve.py)"
uv run --no-project --python "$py" python scripts/prepare-rust-mlx-audio.py \
  "$bank" --corpus "$corpus" --controller-rerender
```

The bank uses one graph per admitted waveform or mel-frame shape and shares
checkpoint constants across shapes. It covers a single acoustic window and
admitted final lengths. The helper uses ordinary Python preparation for
other lengths and unsupported WAVs.

Build mlx-c v0.8.0 at `a26f2d584a14ec619ae8db9a09be03becd47598a` against
the pinned MLX 0.32.4 shared library from the same helper environment.
Use the absolute path to that mlx-c build when compiling the standalone
Rust library.

```sh
RUSTFLAGS="-L native=$mlx_c_build -C link-arg=-Wl,-rpath,$mlx_c_build" \
  cargo build --release --locked --manifest-path crates/nemo-mlx-audio/Cargo.toml \
  --target-dir "$runtime"
```

Set `NEMO_MLX_AUDIO_BANK=$bank` and
`NEMO_MLX_AUDIO_LIB=$runtime/release/libnemo_mlx_audio.dylib` inside the
experimental helper launcher. The selected bank is authenticated against
its manifest at startup. The `[rust-audio] applied` log records each
admitted final and the time through the returned BF16 embeddings.

Set `NEMO_MLX_AUDIO_WARMUP=1` to prime one provisioned geometry before the
helper serves requests. It logs the sample count and startup cost separately
from first-final latency.

The bank matched every BF16 embedding and every final greedy ID on the
38 frozen WAVs. A separate 160,123-sample waveform also matched after
provisioning its length. Two controller visits over five mutually
admitted clips gave 85.109/100.442/100.442 ms p50/p95/p99 with Rust
acoustics and startup priming, versus 86.866/96.495/96.495 ms for pinned
MLX. All ten raw and formatted transcripts matched, and Rust handled
all ten embeddings and final target passes. Priming took about 51 ms
during startup.

## Load Mamba B and C rows with BF16 vectors

Set `NEMO_RUST_VERIFIER_TERMINAL_SCAN=vector` to load each lane's four
adjacent BF16 B and C values together in output-only Mamba scoring. The
FP32 scan and reduction order are preserved. Cached replay and prefix
preparation continue to use the stateful scan.

On the warmed 12.36 s river-restoration WAV, Stop to formatted text
fell from 101.333 to 97.248 ms and from 101.228 to 98.470 ms in two
opposite orders against the prior Rust control. Both raw and formatted
transcripts matched. The five-clip paired replay with both prefix banks
measured 83.763/100.218/100.218 ms p50/p95/p99 for warmed Rust versus
86.590/100.332/100.332 ms on pinned MLX, with ten exact transcripts and
no Rust fallbacks. The difference at the tail was within the reference
visit spread.

## Reuse finished preview resampling windows

Set `NEMO_MLX_AUDIO_PREVIEW_FFT=1` with the Rust acoustic bridge to memoize
complete 48 kHz overlap-save FFT windows during a preview. The final compares
the exact PCM prefix before reuse and computes the remaining windows at
their original phase. Unsupported and changed inputs use ordinary
resampling. Cancellation is checked on both sides of the optional preview
work.

With the warmed vector-scan control, two paced visits of the 6.21 s and
12.36 s clips matched all four raw and formatted transcripts. Rust reused
36 and 73 windows respectively, with no embedding or target fallbacks.
On the 12.36 s clip, Stop to formatted text fell from 98.349 to 95.447 ms
and from 97.899 to 95.585 ms in opposite orders. The tail memo retains
about 2 MB of PCM and waveform data during the recording.

## Opt into activation lookups and scratch reuse

Add `--gelu-table` to the acoustic bank exporter to replace eligible BF16
GELUs with a lookup. Before publishing the bank, the exporter compares all
65,536 input bit patterns and checks the exported embeddings against the
pinned helper.

For concurrent NVR1 requests admitted to the fixed-prefix bank, the
following experimental runtime flags can be combined.

- `NEMO_RUST_VERIFIER_SILU_TABLE=1` uses device-built tables for Mamba
  convolution and gate normalization. Convolution retains its BF16 output
  and gate normalization retains its FP32 multiplier.
- `NEMO_RUST_VERIFIER_FUSE_ROUTED_ACTIVATION=1` applies ReLU² in the routed
  expert's first projection after the existing BF16 round.
- `NEMO_RUST_VERIFIER_SCRATCH_ARENA=1` retains up to 2 GiB of completed
  Metal scratch. Requests use ordinary allocations for roles beyond that
  limit.
- `NEMO_RUST_VERIFIER_SCRATCH_ARENA_PRIME=1` seeds the enabled arena with a
  synthetic pass at the largest configured bank length before the worker
  becomes ready. Startup logs include elapsed time and retained bytes.

The rebuilt release replayed 24 typical WAVs in both arm and WAV orders
on an M5 Max, for 48 requests per arm. Stop to formatted text measured
80.883/95.560/97.408 ms at p50/p95/p99 versus
89.835/102.047/111.435 ms for pinned Python/MLX. All three
percentiles were at least 5% faster in each order. All 48 raw and
formatted transcripts matched. Rust admitted and completed all 48
requests natively, and pinned MLX admitted 30 to its prefix bank.

Rust model startup took 6.26–6.32 s versus 1.85–2.07 s for pinned MLX.
The arena prime took 67.8–68.9 ms and peak retained scratch was
1.53 GiB. The independently exported bank matched BF16 audio and prompt
embeddings and final greedy IDs for all 38 frozen clips.

## Opt into faster routed expert dispatch

For concurrent fixed-prefix NVR1 requests, enable the routed expert changes
with these settings.

- `NEMO_RUST_VERIFIER_PARALLEL_ROUTING=1` runs stable top-six selection and
  expert grouping in parallel.
- `NEMO_RUST_VERIFIER_ROUTED_SCALE_LUT=1` builds 5.75 MiB of FP32 scale
  factor tables for the pinned projection shaders. Other prepared shaders
  use their original projections.
- `NEMO_RUST_VERIFIER_STATIC_TILE_DESCRIPTORS=1` uses the previous two
  settings to prepare the projection tile schedules during expert grouping.
  It applies to requests with 261, 275, or 289 total rows, including the
  respective 43-, 45-, and 44-scored-row final expert blocks.

## Opt into Rust token lookup and detokenization

Set `NEMO_MLX_TOKEN_LIB=$runtime/release/libnemo_mlx_audio.dylib` in the
experimental launcher alongside the native verifier. Use a bridge build
with token support. The bridge checks the pinned tokenizer files and the
BF16 input embedding tensor at startup. It reads proposed token rows
directly from the checkpoint shard and appends their bytes to the regular
NVR1 request.

The final renderer stops at the model's EOS token, keeps other special
tokens, and follows the pinned ByteLevel decoder's UTF-8 buffering and
whitespace trimming. If the bridge declines a lookup or rendering request,
the helper runs its existing MLX path. Preview generation continues to
use Python/MLX.

The bridge matched 2,497 BF16 rows from frozen final IDs, draft offers,
saved recovery proposals, and targeted fixtures. It matched the pinned
renderer on all 38 frozen final transcripts and 13 targeted cases,
including split UTF-8 and special tokens.

Two paced orders on five clips gave 80.011/93.573/93.573 ms at
p50/p95/p99 with Rust token operations and 79.883/93.765/93.765 ms
with the same native verifier and Python token operations. All ten
raw and formatted pairs matched and completed natively. Authenticating
the token tables added 300–305 ms to helper startup.

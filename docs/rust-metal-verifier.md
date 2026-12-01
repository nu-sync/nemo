# Experimental Rust/Metal verifier on M5 Max

Nemo can send final audio/prompt embeddings and a recording preview to a resident Rust process. Rust dispatches all 52 decoder blocks, final normalization, vocabulary projection and greedy token selection through Metal. The MLX helper still runs the acoustic encoder, token embeddings, recording previews, and text decoding. It also handles requests without a preview and requests beyond the 512-position native context. When the native pass predicts end-of-sequence, its verified tokens go directly to the decoder. On nonterminal results, the default launcher uses MLX’s regular verification and cached recovery. An explicit native recovery mode runs every correction through Rust by replaying the full prefix. The worker uses a separate, resident copy of the decoder weights.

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

The generated `run-helper.sh` pins the checkout, release binary and bank using absolute paths. Set `mlx_runtime` to that launcher in a temporary profile to exercise the controller on a recording. With a multi-second clip, a completed preview gives the native verifier a draft to check.

```sh
profile="$(mktemp -d)"
ln -s "$HOME/Library/Application Support/Nemo/models" "$profile/models"
cat > "$profile/config.toml" <<CONFIG
backend = "mlx-audio"
mlx_runtime = "$bank/run-helper.sh"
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

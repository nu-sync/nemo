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

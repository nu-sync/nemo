# Cached Rust target continuation

This opt-in research arm uses Nemo's ordinary file and paced recording replay paths. It retains the qualified fixed-prefix check for the first pass. It needs a completed draft and a qualified BF16 audio/prompt prefix and row count. Each request starts fresh Rust target state, then rolls back the uncommitted suffix before scoring each new draft. The bound is 512 context rows, eight target passes including the first pass, and a three-second native I/O deadline. Failed or bounded requests restart on MLX before returning text. The same helper can run the qualified terminal-only worker through its original launcher.

| Variant | Target decisions | Hidden states for the MLX draft head |
| --- | --- | --- |
| NVR3 cached hidden | Rust | Rust scorer returns BF16 normalized hidden rows |
| NVR2 pinned draft | Rust | Pinned MLX replays the target backbone only on a nonterminal round |

Both variants run the MLX MTP draft and detokenization. The pinned producer omits the MLX vocabulary projection. Its extra backbone reconstruction, rollback, and draft-state preparation are recorded as `target_hidden_recompute_ms`. `native_score_ipc_ms` covers native target scoring, its input, and its reply. The first candidate score initializes ordinary full cached prefill instead of the terminal worker's immutable-prefix fast path. Report terminal speed separately from recovery coverage.

The native worker source here is the archived first-expert-precise revision. Its NVR3 mode previously matched final transcripts but diverged from pinned MLX at intermediate proposal boundaries. The archived inputs and performance results remain benchmark evidence. Requalification requires exact greedy IDs and accepted lengths at each scoring round, exact raw and formatted text, and both orders of paced replay.

## Build and stage a replay

```sh
CARGO_TARGET_DIR="$PWD/target/cached-continuation" \
  cargo build --release --locked --manifest-path experiments/native-continuation/Cargo.toml
shasum -a 256 target/cached-continuation/release/nemo-metal-verifier
```

The locked standalone worker rebuilt as SHA-256 `cc888d0f976b316b5ea8f0e57cadffa34e7e6bbac8a8dfa8fed675ca6ed7c3ca` on the reference Mac. The retained archival source can be compared directly to the prior experiment.

```sh
uv run --no-project python experiments/native-continuation/stage_profile.py \
  "$candidate_runtime_dir" \
  --profile-receipt "$qualified_receipt_directory" \
  --control-launcher "$qualified_outer_launcher" \
  --controller "$nemo_release_binary" \
  --worker "$PWD/target/cached-continuation/release/nemo-metal-verifier" \
  --pinned-draft
```

Use a fresh absolute `NEMO_DATA_DIR` and `NEMO_APP_PATH`. Configure the data directory with `backend = "mlx-audio"`, `paste = false`, `rust_metal = true`, and `rust_metal_runtime` set to the candidate's `run-helper.sh`. Use `terminal-control.sh` in the separate terminal arm. Both share the pinned checkpoint and qualified bank payloads. Pass frozen public WAVs to `nemo transcribe --replay-recording --json`. Omitting `--pinned-draft` stages NVR3. `--trace-dir` enables sensitive per-pass debug captures, so reserve it for dedicated public fixtures.

# Cohere Transcribe 2 (2B) Prototype

Nemo Twin now includes an opt-in prototype profile for **Cohere Transcribe 2** (`CohereLabs/cohere-transcribe-2.0`, 2.15B parameters, Apache 2.0) alongside the default **Nemotron 3.5 Transcribe 30B-A4B** (`nemo-fast`) engine.

- **Default preserved:** Existing and new installations stay on `nemo-fast` (`speech_model: "nemo_fast"`, `clean_transcript: false`) unless you explicitly switch to `cohere-transcribe-2` in Settings or via the CLI.
- **Zero new Python dependencies:** Runs inside Nemo Twin's existing locked offline Python 3.12 + `mlx==0.32.4` + `mlx-audio[stt]==0.6.3` environment under the fail-closed `twin/local-only.sb` Seatbelt sandbox.
- **Measured M5 Max outcome:** On LibriSpeech-150 (`n=150`, 3,539 words), Cohere Transcribe 2 reduces word errors from **2.402% (85)** to **2.034% (72)** while cutting peak RAM by **74.5%** (`19.20 -> 4.89 GiB`), preview GPU work by **53.5%**, and SoC GPU+DRAM energy by **40.6%**. On typical 5–15 s dictation with normal pauses (`n=24`), paced rolling Stop-to-text clears Nemo's 50 ms target across p50/p95/p99 (**35.0 / 48.2 / 48.8 ms**).

---

## Architecture

### Model & Hybrid Precision (`twin/engine/twin_engine/cohere_v2.py`)

`cohere_v2.py` provides a self-contained Apache-2.0 MLX implementation of `cohere_asr_v2`:

- **Encoder:** 48-layer FastConformer kept in **BF16** (compute-bound on Apple M5 Max) with exact in-place fusions: fused QKV projections, fused Gate+Up SwiGLU, 1x1 GEMM pointwise convolutions, and FP32 eval BatchNorm folding. Runs as a single MLX graph at Stop finalization, and inserts cooperative 12-layer preemption checkpoints during background rolling previews so Stop/Cancel interrupts quickly.
- **Decoder:** 8-layer GQA Transformer decoder quantized in memory to **8-bit (`group_size=64`)** at load (~10 ms) when `NEMO_COHERE_DECODER_Q8=1` (the default; set `NEMO_COHERE_DECODER_Q8=0` for pure BF16). Decoding is bandwidth-bound at batch size 1, so Q8 speeds up token steps with exact WER parity.
- **Loading & memory bounds:** Loads pinned `model.safetensors` with `strict=True` (ignoring `fp8_scales.safetensors`), sets a 512 MB MLX buffer cache limit, and warms 3 s / 6 s / 11 s tile buckets (`warm_ms ~131 ms`).
- **Language:** Defaults to `en` via `NEMO_COHERE_LANGUAGE` (accepts `auto` or any of the 14 supported languages: `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`). Explicit `en` is the default because Cohere documents higher WER under `language="auto"` on clips shorter than 4 s.

### Rolling Drafts & 1-Pass Parallel Verification (`twin/engine/twin_engine/cohere_scheduler.py`)

`twin/engine/twin_engine/server.py` inspects `config.json` in the active model directory and dispatches `model_type == "cohere_asr_v2"` to `CohereTwinRuntime` (leaving Nemotron `TwinRuntime` untouched). `CohereTwinRuntime` implements the exact `TwinRuntime` UDS interface (`warm`, `push_audio`, `finish_tail`, `finish_full`, `cancel`), preserving the `NTM2` framing, 48-byte `FinalMetrics`, incremental IEEE CRC-32 checks (`NEED_FULL` fallback on mismatch), single-active-session isolation, and `>35 s` quiet-boundary chunk freezing.

```mermaid
flowchart LR
    A["16 kHz audio chunks<br/>(NTM2 UDS + CRC-32)"] --> B["Background rolling drafts<br/>(~850 ms start, ~400 ms step / 220 ms pause)"]
    B --> C{"Stop received"}
    C -->|"Whole clip silent"| D["Return '' (<1 ms)"]
    C -->|"Draft settled >=180 ms silence<br/>+ silent tail (>=200 ms total)<br/>+ clean_mode matches"| E["Fast-accept draft<br/>Decision.SPEAKER (<1 ms)"]
    C -->|"Active tail or mode changed"| F["48L BF16 encode (~20-38 ms)<br/>+ 1-pass 8L verify_and_continue (~2 ms)<br/>+ tail tokens (~1-6 ms)<br/>Decision.SCORE"]
```

- **Why not Layer-8 CTC greedy pulses?** Benchmarking Cohere Transcribe 2's built-in Layer-8 CTC head (`word_timestamp_head[8]`) confirmed it is trained with Bayes-risk CTC for forced alignment against a known transcript rather than standalone greedy ASR; its raw argmax text is noisy.
- **1-pass `verify_and_continue`:** Instead, Stop finalization uses the small 8-layer decoder directly. One parallel teacher-forced forward pass (~2 ms) verifies all draft tokens against the final encoder memory, keeps the longest exact-matching prefix KV cache, and greedily decodes only from the first mismatch or trailing position—mathematically identical to decoding from scratch.

### Clean Mode (`FLAG_CLEAN_MODE`)

- **Wire protocol:** `FLAG_CLEAN_MODE = 1 << 1` is added alongside `FLAG_WANT_DRAFT = 1 << 0` in `twin/crates/twin-protocol/src/lib.rs` and `twin/engine/twin_engine/protocol.py` without changing `MAGIC`, `HEADER_LEN`, `Decision`, or `FinalMetrics`.
- **Zero-restart switching:** Passed on `AUDIO_16K`, `STOP_TAIL`, and `FULL_AUDIO` (ignored by Nemotron `TwinRuntime`). If a rolling draft was generated in the opposite mode, `STOP_TAIL` discards the draft and decodes in the requested mode immediately.
- **Verification (`bcn_weather.wav`, 11.04 s):**
  - Verbatim (30 tokens): `"Yesterday it was, uh, 35 degrees in Barcelona, but today the temperature will go go down to minus, uh, 20 degrees."`
  - Clean (23 tokens): `"Yesterday it was 35 degrees in Barcelona, but today the temperature will go down to minus 20 degrees."`
  - Verified in both whole-file (`--profile cohere-transcribe-2 --clean`, 72.5 ms) and paced streaming (`--replay-recording --drafts --clean`, 0.68 ms, `Decision.SPEAKER`), as well as isolated `nemo-twin-daemon --clean transcribe --json` (`sandbox: true`, 65.2 ms).

---

## Benchmarks (Apple M5 Max)

**Hardware:** Apple M5 Max, 128 GB unified memory, macOS 26.x.  
**Measurement boundaries:**
- **Paced streaming (`nemo-twin replay`):** 48 kHz WAVs streamed at 1x real time and resampled to 16 kHz through the Rust supervisor and Seatbelt `local-only.sb` sandbox (`Stop` to formatted text, prior to clipboard/paste dispatch).
- **Nemotron 30B Twin v2 control:** Recorded ABBA baseline (`artifacts/twin-ab-librispeech-150-abba-1c2.json`) using bit-exact 48 kHz paced replay through the same Twin supervisor.
- **`cohere_transcribe_rs` v2.0.0 reference:** Prebuilt ARM64 release (`5667929`, `mlx-c` `a1290d2` / MLX `v0.30.6`) running warm whole-file raw 16 kHz inference (`transcribe-server -vv` in-process stage sum, `n=7` warm median on fixtures, `n=150` on LibriSpeech-150).
- **Delta convention:** `Delta = Candidate (Cohere 2B Prototype) - Control (Nemotron 30B Twin v2)`.

### 1. LibriSpeech-150 Paced Streaming vs. Nemotron 30B Twin v2 (`n=150`, 3,539 words)

| Workload and sample size | Metric | Before (Nemotron 30B Twin v2) | After (Cohere 2B Prototype) | Delta |
| --- | --- | ---: | ---: | ---: |
| LibriSpeech-150 paced 48->16 kHz (`n=150`, 3,539 words) | Stop to formatted text p50 | 15.3 ms | 34.4 ms | +19.1 ms |
| Same | Stop to formatted text p95 | 68.3 ms | 80.2 ms* | +11.9 ms* |
| Same | Stop to formatted text p99 | 99.2 ms | 227.6 ms* | +128.4 ms* |
| Same | Overall WER (word errors) | 2.402% (85) | 2.034% (72) | -0.368 pp (-13) |
| Same | `dev-clean` / `dev-other` WER | 1.819% / 3.054% | 1.498% / 2.635% | -0.321 / -0.419 pp |
| Same | Decisions (`ctc_span` / `speaker` / `score`) | 120 / 12 / 18 | 0 / 71 / 79 | — |
| Same | Preview GPU compute (total) | 301.36 s | 140.12 s | -161.24 s (-53.5%) |
| Same | SoC GPU+DRAM energy (`libIOReport`) | 22,976 J | 13,643 J | -9,333 J (-40.6%) |
| Same | Peak physical footprint (`phys_footprint`) | 19.20 GiB | 4.89 GiB | -14.31 GiB (-74.5%) |

*\*Contention & exactness forensics on LibriSpeech-150:*
- **GPU contention outliers:** During the 20.3-minute 1x real-time LS-150 run, the daily `Nemo.app` 30B helper executed 14.7 s of overlapping GPU work, causing spikes on individual clips (e.g., `1993-147149-0003`: 597.3 ms, `8254-84205-0019`: 80.2 ms). Clean uncontended re-replay of the 9 slowest clips dropped 6 of 9 immediately to **0.58–41.27 ms** (`1993-147149-0003`: `597.3 -> 0.58 ms`, `8254-84205-0019`: `80.2 -> 0.62 ms`).
- **Genuine uncontended tail (~52–98 ms):** Occurs when Stop revises an early mid-sentence punctuation token (for example `, that` -> `. That` on `2277-149896-0030`; 3x warm repeat spread = `51.7 / 54.9 / 58.1 ms`), requiring `verify_and_continue` to rewind the KV cache and re-decode the sentence suffix for exact parity.
- **Rolling-draft exactness:** Across all 79 `SCORE` clips, paced streaming matched `nemo-twin` 48->16 kHz whole-file **79/79 (100.0%) character-for-character**. Across 71 `SPEAKER` clips, 66/71 were exact character matches, 3 differed only in punctuation, 1 regressed +2 (`"worthwhile"` vs `"worth while"`), and 1 improved -1 (`"see 'em"` vs `"see him"`), yielding **+1 net word error** over 48->16 kHz whole-file (72 vs 71; 2.034% vs 2.006%). On raw 16 kHz whole-file WAVs, `nemo-twin` Cohere 2B scores **1.950% (69/3,539)** (`1.391%` clean / `2.575%` other).

### 2. Synthetic `stop-workload` Typical 5–15 s (`n=24`, 577 words)

| Suite (Cohere 2B Prototype, `nemo-twin` paced) | n | Stop p50 / p95 / p99 | WER (Err / Words) | Decisions | Preview GPU | SoC GPU+DRAM | Peak RAM |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `stop-workload` typical, normal pauses | 24 | **35.0 / 48.2 / 48.8 ms** | 0.52% (3/577) | `speaker:11, score:13` | 23.71 s | 2,194 J | 4.91 GiB |
| `stop-workload` typical, abrupt 50 ms endings (uncontended) | 24 | **44.0 / 76.6 / 89.3 ms** | 0.52% (3/577) | `score:24` | 24.61 s | 2,718 J | 4.90 GiB |

### 3. Runtime Evaluation: Python MLX (`twin/engine`) vs. `second-state/cohere_transcribe_rs` v2.0.0

To evaluate whether a native Rust + `mlx-c` binary could immediately replace Nemo's Python MLX worker, `second-state/cohere_transcribe_rs` `v2.0.0` (`5667929`, `mlx-c` `a1290d2`, MLX `v0.30.6`) was benchmarked standalone against the exact same cached checkpoints on this M5 Max (warm whole-file raw 16 kHz, zero GPU contention):

| Engine & Model (Warm Whole-File) | LS-150 p50 / p95 / p99 (`n=150`) | LS-150 WER (Err / 3,539) | Fixtures `001s / 005s / 010s / 020s` (`n=7` median) | Resident / Peak `phys_footprint` | Cold Start | Unpacked Runtime Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Python MLX 2B BF16** (`mlx 0.32.4`) | **75.9 / 109.2 / 127.4 ms** | 1.978% (70) | **30.0 / 45.1 / 77.9 / 129.6 ms** | **4,899 / 5,307 MiB** | ~0.9–1.2 s | ~463–474 MiB (`uv` + MLX) |
| **Python MLX 2B Q8** (`mlx 0.32.4`) | **75.3 / 110.8 / 142.1 ms** | 1.978% (70) | **31.0 / 55.7 / 78.8 / 122.3 ms** | **3,247 / 6,339 MiB** | ~1.0–1.3 s | ~463–474 MiB (`uv` + MLX) |
| **Rust `cohere_transcribe_rs` 2B** (prebuilt `v2.0.0`, MLX `0.30.6`) | 129.7 / 191.0 / 229.6 ms | 1.950% (69) | 63.0 / 90.5 / 137.8 / 242.1 ms | 8,763 / 9,441 MiB | **0.68–0.75 s** | **~123–125 MiB** (1 bin + metallib) |
| **Python MLX Nano BF16** (`mlx 0.32.4`) | **35.6 / 65.1 / 73.2 ms** | 2.261% (80) | **14.8 / 27.5 / 56.0 / 68.6 ms** | **1,633 / 1,930 MiB** | ~0.7–0.9 s | ~463–474 MiB (`uv` + MLX) |
| **Rust `cohere_transcribe_rs` Nano** (prebuilt `v2.0.0`, MLX `0.30.6`) | 61.8 / 91.1 / 109.9 ms | 2.261% (80) | 24.7 / 42.4 / 67.2 / 112.0 ms | 1,772 / 3,036 MiB | **0.23 s** | **~123–125 MiB** |

*(Note: Python MLX numbers in Table 3 reflect stock un-fused whole-file BF16/Q8 on the same raw 16 kHz WAVs; with the in-place encoder fusions added in `cohere_v2.py`, whole-file `nemo-twin` Cohere 2B also achieves 1.950% / 69 errors on raw 16 kHz LS-150 with encoder p50 = 31.1 ms.)*

**Why we ship Python MLX now and defer Rust `mlx-c`:**
1. **Performance & memory:** `cohere_transcribe_rs` v2.0.0 is currently **1.7x–2.1x slower** and uses **1.8x–2.0x more RAM** because it upcasts all 48 encoder layers to FP32, pins older MLX `v0.30.6`, primes prompt tokens sequentially with per-token syncs, runs synchronous `argmax().to_vec_u32()` per decode step (no `mlx_async_eval`), recomputes RoPE on CPU, and reallocates KV cache via `ops::cat`.
2. **Offline build blocker:** Local source builds (`cargo build --release --no-default-features --features mlx`) fail on hosts without Xcode's downloadable `MetalToolchain` component (`xcodebuild -downloadComponent MetalToolchain`), and `mlx-c`'s CMake uses network `FetchContent`, breaking Nemo's `--offline` build invariant unless vendored.
3. **Path forward:** Revisit native Rust `mlx-c` only if Cohere 2 later replaces Nemotron 30B completely and removing the ~460 MiB Python/`uv` runtime justifies maintaining a BF16/MLX-0.32+/async/Q8/verify-capable Rust worker with vendored offline Metal assets.

---

## Offline Confinement, Manifest & Licensing

- **Pinned manifest (`models/manifest.json`):** Adds the `"cohere-transcribe-2"` profile (`CohereLabs/cohere-transcribe-2.0`, revision `48365bd792a8542f8a833ee468c261106a9dc80d`) with exact byte sizes and SHA-256 digests for its 5 files (`config.json`, `processor_config.json`, `generation_config.json`, `tokenizer.json`, `model.safetensors`; 4,296,643,625 B total). Existing `"nemo-fast"`, `"mlx-audio"`, and top-level GGUF entries are untouched.
- **Confinement:** `twin/local-only.sb` is untouched and enforced (`sandbox: true`) for all inference workers; `downloader.rs` only downloads pinned manifest profiles inside its confined `Offline.tla` download helper and reaps it on exit.
- **Single-helper invariant (`Fast.tla`):** Switching `speech_model` while a helper is warm cleanly unloads and reaps the previous engine worker (`reason: "model_change"`) before spawning the new model directory.
- **Apache-2.0 attribution:** `twin/engine/twin_engine/cohere_v2.py` includes an Apache-2.0 attribution header referencing Hugging Face Transformers and `mlx-audio`, and `twin-packager` bundles `models/Cohere-Transcribe-2-Apache-2.0.txt` into `Contents/Resources/licenses/Cohere-Transcribe-2-Apache-2.0.txt` alongside `Nemo-MIT.txt`, `Handy-MIT.txt`, and `Model-OpenMDW-1.1.txt`.

---

## Usage & Reproduction

### Switch models & toggle Clean Mode in `Nemo.app`

In **Settings** (or via the CLI):

```sh
# Persist and switch the running daemon to Cohere Transcribe 2 (2B)
~/Applications/Nemo.app/Contents/MacOS/nemo model use cohere-transcribe-2

# Download (if not already provisioned) and verify all 5 SHA-256 digests
~/Applications/Nemo.app/Contents/MacOS/nemo model download
~/Applications/Nemo.app/Contents/MacOS/nemo model verify

# Warm the engine and inspect daemon status / effective config
~/Applications/Nemo.app/Contents/MacOS/nemo warm
~/Applications/Nemo.app/Contents/MacOS/nemo status --json
~/Applications/Nemo.app/Contents/MacOS/nemo config

# Switch back to Nemotron 3.5 Transcribe 30B at any time
~/Applications/Nemo.app/Contents/MacOS/nemo model use nemo-fast
```

Clean Mode (`clean_transcript`) can be toggled live in **Settings -> Clean transcript** (no engine restart) or per invocation with `--clean` on `nemo transcribe` / `nemo-twin`.

### Run tests & workspace checks

```sh
# Full Rust + Python workspace verification
cargo xtask check

# Offline locked twin-engine Python tests (Nemotron + Cohere)
uv sync --quiet --offline --locked --script twin/engine/twin-engine.py
"$(uv python find --script twin/engine/twin-engine.py)" -m unittest discover -s twin/tests -v

# Benchmark harness unit tests
uv run --no-project -m unittest twin/bench/test_compare_twins.py
```

### Run Seatbelt-confined `nemo-twin` benchmarks

```sh
# Build release twin CLI
(cd twin && cargo build --release --workspace --offline)

# Decode a public fixture to 48 kHz mono PCM16 WAV for paced replay
/usr/bin/afconvert -f WAVE -d LEI16@48000 -c 1 benchmarks/speech/audio/005s-lunch.flac /tmp/005s-lunch-48k.wav

# Whole-file and paced rolling replay with Cohere Transcribe 2
twin/target/release/nemo-twin transcribe --profile cohere-transcribe-2 --json /tmp/005s-lunch-48k.wav
twin/target/release/nemo-twin replay --profile cohere-transcribe-2 --drafts --json /tmp/005s-lunch-48k.wav

# Verify Clean Mode (--clean)
twin/target/release/nemo-twin replay --profile cohere-transcribe-2 --drafts --clean --json <disfluent-clip.wav>
```

---

## Limits & Future Work

- **Abrupt-stop slow tail:** Normal-pause 5–15 s dictation clears `<50 ms` across p50/p95/p99 (`35.0 / 48.2 / 48.8 ms`), while abrupt 50 ms endings with mid-sentence punctuation rewinds hit `p95=76.6 / p99=89.3 ms` (~20–41 ms full 48L encode + ~15–47 ms suffix re-decode). Prefix encoder caching or speculative decode verification can be explored if sub-50 ms abrupt-stop tails are needed.
- **Hardware coverage:** All measurements above are from Apple M5 Max (128 GB); M1–M4 Macs (including 16–24 GB unified memory machines where Cohere 2's 4.9 GiB footprint opens Nemo to hardware that cannot fit Nemotron 30B) have not yet been benchmarked.
- **Live acoustic QA:** Automated live speaker-to-microphone + auto-paste verification (`verify-nemo`) was not run during this prototype build; the installed prototype is ready for live interactive testing.
- **Optional Nano (`450M`) profile:** Standalone whole-file measurements on `CohereLabs/cohere-transcribe-2.0-nano` (`35.6 / 65.1 / 73.2 ms` BF16, `30.0 / 45.4 / 58.7 ms` Q8, `1.3–1.6 GiB` RAM, `2.26%` LS-150 WER) are promising for ultra-low-memory or zero-preview setups, but Nano is not wired into `models/manifest.json` in this prototype.

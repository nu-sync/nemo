# Cohere Transcribe 2 (2B) Engine & Benchmarks

Nemo uses **Cohere Transcribe 2** (`CohereLabs/cohere-transcribe-2.0`, 2.15B parameters, Apache 2.0) as its sole built-in speech recognition engine, with **Clean transcript** enabled by default (`clean_transcript = true`) to remove filler words (`"uh"`, `"um"`) and stutters while preserving a live toggle to verbatim mode.

- **Lighter footprint for 16 GB+ Macs:** Cuts download size from ~19.5 GB to **4.30 GB** (`4,296,643,625` B across 5 pinned files) and peak physical memory from **19.20 GiB -> 4.89 GiB** (`-74.5%`) with the prototype's BF16 encoder. Today's W8A8 encoder peaks at about 2.9 GB in replay on M5 Max.
- **Higher accuracy & lower energy:** On LibriSpeech-150 (`n=150`, 3,539 words), Cohere Transcribe 2 reduces word errors from **2.402% (85)** to **2.034% (72)** (`1.950%` / 69 raw 16 kHz whole-file) while cutting preview GPU work by **53.5%** and SoC GPU+DRAM energy by **40.6%**.
- **Zero new Python dependencies:** Runs inside Nemo's locked offline Python 3.12 + `mlx==0.32.4` + `mlx-audio[stt]==0.6.3` environment under the fail-closed `sandbox/engine-local-only.sb` Seatbelt sandbox.
- See [current timing and quality evidence](instant-dictation-results.md). The [encoder-windowing experiment](next-optimization-encoder-windowing.md) regressed word errors and was rejected. The Architecture section describes the current engine. The measurements below are from the original prototype (BF16 encoder, Q8 decoder).

---

## Architecture

### Model & Hybrid Precision (`engine/nemo_engine/cohere_v2.py`)

`cohere_v2.py` provides a self-contained Apache-2.0 MLX implementation of `cohere_asr_v2`:

- **Encoder:** 48-layer FastConformer. `NEMO_COHERE_ENCODER_QUANT=auto` (the default) picks **W8A8** on M5-class GPUs with neural accelerators and **BF16** elsewhere. The quantized weights are cached on disk unless `NEMO_COHERE_W8A8_DISK_CACHE=0`. Both use in-place fusions: fused QKV projections, fused Gate+Up SwiGLU, 1x1 GEMM pointwise convolutions, and FP32 eval BatchNorm folding. Runs as a single MLX graph at Stop finalization, and inserts cooperative checkpoints every eight layers by default during background rolling previews so Stop/Cancel interrupts promptly.
- **Decoder:** 8-layer GQA Transformer decoder quantized to 8 bits at load. `NEMO_COHERE_DECODER_MODE=auto` (the default) picks `nax_i8` on M5-class GPUs and `q8` (`group_size=64`) elsewhere. It also accepts `nax_i8`, `q8` and `bf16`. With `auto`, `NEMO_COHERE_DECODER_Q8=0` picks `bf16`. Decoding is bandwidth-bound at batch size 1, so 8-bit weights speed up token steps.
- **Loading & memory bounds:** Loads pinned `model.safetensors` with `strict=True` (ignoring `fp8_scales.safetensors`), sets a 512 MB MLX buffer cache limit, and warms the 3 s tile bucket before `READY`. The 11 s, 6 s and 1.5 s buckets warm in the background and yield to a recording.
- **Language:** Defaults to `en` via `NEMO_COHERE_LANGUAGE` (accepts `auto` or any of the 14 supported languages: `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`). Explicit `en` is the default because Cohere documents higher WER under `language="auto"` on clips shorter than 4 s.

### Rolling Drafts & 1-Pass Parallel Verification (`engine/nemo_engine/cohere_scheduler.py`)

`engine/nemo_engine/server.py` validates `config.json` (`model_type == "cohere_asr_v2"`) and runs the Cohere streaming runtime over the `NTM2` Unix-domain-socket protocol (`48-byte FinalMetrics`, incremental IEEE CRC-32 validation with `NEED_FULL` recovery, single-active-session isolation, and `>35 s` quiet-boundary chunk freezing).

```mermaid
flowchart LR
    A["16 kHz audio chunks<br/>(NTM2 UDS + CRC-32)"] --> B["Background rolling drafts<br/>(350 ms first, 200 ms active / 150 ms pause)"]
    B --> C{"Stop received"}
    C -->|"Whole clip silent"| D["Return '' (<1 ms)"]
    C -->|"Draft ended in a pause >=180 ms<br/>+ no sound since (>=200 ms total)<br/>+ clean_mode matches"| E["Fast-accept draft<br/>Decision.SPEAKER (<1 ms)"]
    C -->|"Active tail or mode changed"| F["48L full-clip encode<br/>+ 1-pass 8L verify_and_continue<br/>+ tail tokens<br/>Decision.SCORE"]
```

- **Why not Layer-8 CTC greedy pulses?** Benchmarking Cohere Transcribe 2's built-in Layer-8 CTC head (`word_timestamp_head[8]`) confirmed it is trained with Bayes-risk CTC for forced alignment against a known transcript rather than standalone greedy ASR; its raw argmax text is noisy.
- **1-pass `verify_and_continue`:** Stop finalization runs one parallel teacher-forced pass (~2 ms) through the 8-layer decoder to verify all draft tokens against the final encoder memory, keeps the longest exact-matching prefix KV cache, and greedily decodes only from the first mismatch or trailing position—mathematically identical to decoding from scratch.

**What counts as a pause.** [`room.py`](../engine/nemo_engine/room.py) measures
eight pitch bands every 10 ms and learns the room from the quietest 200 ms of
the last 10 seconds. A sound is what stands out from the room in any band and
is not too far under the voice. So a pause is noticed next to a fan, and a soft
"s" is heard over it.

```text
level in one band
  voice  ───────────────  the loudest level that lasted 60 ms
    │
  -43 dB ── ── ── ── ──   at Stop: a louder sound after the draft runs the model
  -53 dB ── ── ── ── ──   in a pause: a louder sound starts a new draft
    │
  room + 4.5 to 10.5 dB   for both. The higher line counts
  room   ───────────────  the quietest 200 ms of the last 10 s
```

- A stretch that the model heard without writing a new word becomes the room,
  so a fan that starts is learned.
- A draft can be reused for 2 seconds. In a longer pause it is renewed every
  1.5 seconds, until nobody has said a word for 10 seconds. After that, small
  noises start a draft at most every 1.5 seconds. Sound within 20 dB of the
  loudest speech does not have to wait.
- The model sometimes leaves out a soft phrase after a louder sentence, and
  writes it once it has heard more of the pause. So after 500 ms of sounds
  without a new word, Stop runs the model until a second draft has the same words.
  A phrase that the model leaves out of the whole recording too stays lost.
- Until the first pause the room is unknown, and Stop runs the model.
- `NEMO_COHERE_ROOM=0` restores the earlier level rules in replay and tests.
  The installed app does not pass it on.

A punctuated sentence of at least 4.5 seconds followed by 600 ms of quiet can
be reused as a fixed prefix once the next word is written. A click alone does
not fix it. This bounds work, but later speech cannot revise that prefix. In isolated replay, set
`NEMO_COHERE_SENTENCE_FREEZE=0` to retain context across those pauses.
Both modes split at quiet boundaries once the active chunk exceeds 35 seconds.

### Clean Mode (`FLAG_CLEAN_MODE`)

- **Wire protocol:** `FLAG_CLEAN_MODE = 1 << 1` sits alongside `FLAG_WANT_DRAFT = 1 << 0` in `crates/nemo-protocol/src/lib.rs` and `engine/nemo_engine/protocol.py` without changing `MAGIC`, `HEADER_LEN`, `Decision`, or `FinalMetrics`.
- **Default ON, zero-restart toggle:** `clean_transcript` defaults to `true` in `settings.json` and **Settings -> Text & paste -> Clean transcript**. Toggling it via Settings or `control.sock` (`set-clean on` / `set-clean off`) takes effect on the next dictation without restarting the engine; if a rolling draft was generated in the opposite mode, `STOP_TAIL` discards the draft and decodes in the requested mode immediately.
- **Verification (`bcn_weather.wav`, 11.04 s):**
  - Verbatim (30 tokens): `"Yesterday it was, uh, 35 degrees in Barcelona, but today the temperature will go go down to minus, uh, 20 degrees."`
  - Clean (23 tokens): `"Yesterday it was 35 degrees in Barcelona, but today the temperature will go down to minus 20 degrees."`
  - Verified in both whole-file (`--clean`, 72.5 ms) and paced streaming (`--replay-recording --drafts --clean`, 0.68 ms, `Decision.SPEAKER`), as well as isolated `nemo-daemon transcribe --json` (`sandbox: true`, 65.2 ms).

---

## Prototype measurements, December 2026 (Apple M5 Max, BF16 encoder, Q8 decoder)

**Hardware:** Apple M5 Max, 128 GB unified memory, macOS 26.x.  
**Measurement boundaries:**
- **Paced streaming (`nemo-replay replay`):** 48 kHz WAVs streamed at 1x real time and resampled to 16 kHz through the Rust supervisor and Seatbelt `engine-local-only.sb` sandbox (`Stop` to formatted text, prior to clipboard/paste dispatch).
- **Retired Nemotron 30B Twin v2 control:** Recorded ABBA baseline (`artifacts/twin-ab-librispeech-150-abba-1c2.json`) using bit-exact 48 kHz paced replay through the same Twin supervisor.
- **Live dictation telemetry (`daemon.log`):** End-to-end `stop_to_dispatch_ms` (audio finalization + engine IPC + inference + formatting + clipboard + Cmd+V dispatch) recorded on the installed `Nemo.app`.
- **`cohere_transcribe_rs` v2.0.0 reference:** Prebuilt ARM64 release (`5667929`, `mlx-c` `a1290d2` / MLX `v0.30.6`) running warm whole-file raw 16 kHz inference (`transcribe-server -vv` in-process stage sum, `n=7` warm median on fixtures, `n=150` on LibriSpeech-150).
- **Delta convention:** `Delta = Candidate (Cohere 2B) - Control (Nemotron 30B Twin v2)`.

### 1. Live Interactive Dictation Telemetry (`Nemo.app`, `n=11`, Apple M5 Max)

Live human dictation checks on the installed `Nemo.app` confirmed 11/11 successful deliveries, 0 dropped frames, rock-steady **4.76–4.80 GB** (`4,758.7–4,803.8 MB`) physical footprint, and live zero-restart switching from verbatim (#1–#4) to Clean Mode (#5–#11):

- Representative live Stop-to-dispatch sequence across mode switch (#3–#6): **34.20 ms** (1.88 s, verbatim), **52.81 ms** (14.45 s, verbatim), **51.80 ms** (4.04 s, clean, `pending_ms=10.46`), **41.54 ms** (4.58 s, clean).
- Fast-accept `speaker` stops on longer utterances: **3.72 ms** (28.82 s, #7) and **1.95 ms** (21.69 s, #8).
- Across typical `score` stops, `encode_ms` (`26.95–45.18 ms`) accounted for **76–86%** of Stop-to-dispatch while `verify_and_continue` + tail decode (`score_ms`) took **3.55–6.86 ms**. That motivated the [encoder-windowing experiment](next-optimization-encoder-windowing.md), which was rejected for word errors.

### 2. LibriSpeech-150 Paced Streaming vs. Retired Nemotron 30B Twin v2 (`n=150`, 3,539 words)

| Workload and sample size | Metric | Before (Nemotron 30B Twin v2) | After (Cohere 2B) | Delta |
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
- **GPU contention outliers:** During the 20.3-minute 1x real-time LS-150 run, the prior daily `Nemo.app` 30B helper executed 14.7 s of overlapping GPU work, spiking several clips (e.g., `1993-147149-0003`: 597.3 ms, `8254-84205-0019`: 80.2 ms). Clean uncontended re-replay of the 9 slowest clips dropped 6 of 9 immediately to **0.58–41.27 ms** (`1993-147149-0003`: `597.3 -> 0.58 ms`, `8254-84205-0019`: `80.2 -> 0.62 ms`).
- **Genuine uncontended tail (~52–98 ms):** Occurs when Stop revises an early mid-sentence punctuation token (for example `, that` -> `. That` on `2277-149896-0030`; 3x warm repeat spread = `51.7 / 54.9 / 58.1 ms`), requiring `verify_and_continue` to rewind the KV cache and re-decode the sentence suffix for exact parity.
- **Rolling-draft exactness:** Across all 79 `SCORE` clips, paced streaming matched `nemo-replay` 48->16 kHz whole-file **79/79 (100.0%) character-for-character**. Across 71 `SPEAKER` clips, 66/71 were exact character matches, 3 differed only in punctuation, 1 regressed +2 (`"worthwhile"` vs `"worth while"`), and 1 improved -1 (`"see 'em"` vs `"see him"`), yielding **+1 net word error** over 48->16 kHz whole-file (72 vs 71; 2.034% vs 2.006%). On raw 16 kHz whole-file WAVs, `nemo-replay` Cohere 2B scores **1.950% (69/3,539)** (`1.391%` clean / `2.575%` other).

### 3. Synthetic `stop-workload` Typical 5–15 s (`n=24`, 577 words)

| Suite (Cohere 2B, `nemo-replay` paced) | n | Stop p50 / p95 / p99 | WER (Err / Words) | Decisions | Preview GPU | SoC GPU+DRAM | Peak RAM |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `stop-workload` typical, normal pauses | 24 | **35.0 / 48.2 / 48.8 ms** | 0.52% (3/577) | `speaker:11, score:13` | 23.71 s | 2,194 J | 4.91 GiB |
| `stop-workload` typical, abrupt 50 ms endings (uncontended) | 24 | **44.0 / 76.6 / 89.3 ms** | 0.52% (3/577) | `score:24` | 24.61 s | 2,718 J | 4.90 GiB |

### 4. Runtime Evaluation: Python MLX (`engine/`) vs. `second-state/cohere_transcribe_rs` v2.0.0

Standalone comparison on this M5 Max (warm whole-file raw 16 kHz, zero GPU contention) against `second-state/cohere_transcribe_rs` `v2.0.0` (`5667929`, `mlx-c` `a1290d2`, MLX `v0.30.6`):

| Engine & Model (Warm Whole-File) | LS-150 p50 / p95 / p99 (`n=150`) | LS-150 WER (Err / 3,539) | Fixtures `001s / 005s / 010s / 020s` (`n=7` median) | Resident / Peak `phys_footprint` | Cold Start | Unpacked Runtime Size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Python MLX 2B BF16** (`mlx 0.32.4`) | **75.9 / 109.2 / 127.4 ms** | 1.978% (70) | **30.0 / 45.1 / 77.9 / 129.6 ms** | **4,899 / 5,307 MiB** | ~0.9–1.2 s | ~463–474 MiB (`uv` + MLX) |
| **Python MLX 2B Q8** (`mlx 0.32.4`) | **75.3 / 110.8 / 142.1 ms** | 1.978% (70) | **31.0 / 55.7 / 78.8 / 122.3 ms** | **3,247 / 6,339 MiB** | ~1.0–1.3 s | ~463–474 MiB (`uv` + MLX) |
| **Rust `cohere_transcribe_rs` 2B** (prebuilt `v2.0.0`, MLX `0.30.6`) | 129.7 / 191.0 / 229.6 ms | 1.950% (69) | 63.0 / 90.5 / 137.8 / 242.1 ms | 8,763 / 9,441 MiB | **0.68–0.75 s** | **~123–125 MiB** (1 bin + metallib) |
| **Python MLX Nano BF16** (`mlx 0.32.4`) | **35.6 / 65.1 / 73.2 ms** | 2.261% (80) | **14.8 / 27.5 / 56.0 / 68.6 ms** | **1,633 / 1,930 MiB** | ~0.7–0.9 s | ~463–474 MiB (`uv` + MLX) |
| **Rust `cohere_transcribe_rs` Nano** (prebuilt `v2.0.0`, MLX `0.30.6`) | 61.8 / 91.1 / 109.9 ms | 2.261% (80) | 24.7 / 42.4 / 67.2 / 112.0 ms | 1,772 / 3,036 MiB | **0.23 s** | **~123–125 MiB** |

*(Python MLX rows in Table 4 reflect un-fused stock whole-file BF16/Q8 on raw 16 kHz WAVs; with the in-place encoder fusions in `cohere_v2.py`, whole-file `nemo-replay` Cohere 2B also achieves 1.950% / 69 errors on raw 16 kHz LS-150 with encoder p50 = 31.1 ms.)*

**Why we keep Python MLX now and defer Rust `mlx-c`:**
1. **Performance & memory:** `cohere_transcribe_rs` v2.0.0 is **1.7x–2.1x slower** and uses **1.8x–2.0x more RAM** (FP32 encoder, older MLX `v0.30.6`, sequential prompt priming, synchronous per-token `argmax`, CPU RoPE, `ops::cat` KV cache).
2. **Offline build blocker:** Local source builds fail without Xcode's downloadable `MetalToolchain` component, and `mlx-c`'s CMake uses network `FetchContent`, breaking Nemo's `--offline` build invariant unless vendored.
3. **Future option:** Now that Nemotron 30B is retired, a dedicated BF16/MLX-0.32+/async/Q8/verify-capable Rust `mlx-c` worker remains an attractive future packaging optimization to replace the ~460 MiB Python/`uv` runtime once offline Metal build plumbing is vendored.

---

## Offline Confinement, Manifest & Licensing

- **Pinned manifest (`models/manifest.json`):** Pins `"cohere-transcribe-2"` (`CohereLabs/cohere-transcribe-2.0`, revision `48365bd792a8542f8a833ee468c261106a9dc80d`) with exact byte sizes and SHA-256 digests for its 5 files (`config.json`, `processor_config.json`, `generation_config.json`, `tokenizer.json`, `model.safetensors`; 4,296,643,625 B total).
- **Confinement:** `sandbox/local-only.sb` and `sandbox/engine-local-only.sb` are enforced (`sandbox: true`) for the daemon and inference workers; `downloader.rs` only downloads the pinned profile inside its confined `Offline.tla` download helper and reaps it on exit.
- **Apache-2.0 attribution:** `engine/nemo_engine/cohere_v2.py` includes an Apache-2.0 attribution header referencing Hugging Face Transformers and `mlx-audio`, and `nemo-packager` bundles `models/Cohere-Transcribe-2-Apache-2.0.txt` into `Contents/Resources/licenses/Cohere-Transcribe-2-Apache-2.0.txt` alongside `Nemo-MIT.txt` and `Handy-MIT.txt`.

---

## Usage & Reproduction

### Verify & operate `Nemo.app`

```sh
# Download (if not already provisioned) and verify all 5 SHA-256 digests
~/Applications/Nemo.app/Contents/MacOS/nemo model download
~/Applications/Nemo.app/Contents/MacOS/nemo model verify

# Warm the engine and inspect daemon status / effective config
~/Applications/Nemo.app/Contents/MacOS/nemo warm
~/Applications/Nemo.app/Contents/MacOS/nemo readiness
~/Applications/Nemo.app/Contents/MacOS/nemo config
```

Clean Mode (`clean_transcript = true` by default) can be toggled live in **Settings -> Text & paste -> Clean transcript** (no engine restart) or per invocation with `--clean` / `--verbatim` on `nemo transcribe` and `nemo-replay`.

### Run tests & workspace checks

```sh
# Full Rust + Python workspace verification
cargo xtask check

# Offline locked engine Python tests
uv sync --quiet --offline --locked --script engine/nemo-engine.py
"$(uv python find --script engine/nemo-engine.py)" -m unittest discover -s engine/tests -v

# Benchmark harness unit tests
uv run --no-project -m unittest scripts/tests/test_benchmark_replay.py
```

### Run Seatbelt-confined `nemo-replay` benchmarks

```sh
# Build release replay CLI
cargo build --release --workspace --offline

# Decode a public fixture to 48 kHz mono PCM16 WAV for paced replay
/usr/bin/afconvert -f WAVE -d LEI16@48000 -c 1 benchmarks/speech/audio/005s-lunch.flac /tmp/005s-lunch-48k.wav

# Whole-file and paced rolling replay (default or explicit --clean / --verbatim)
target/release/nemo-replay transcribe --json /tmp/005s-lunch-48k.wav
target/release/nemo-replay replay --drafts --json /tmp/005s-lunch-48k.wav
target/release/nemo-replay replay --drafts --clean --json <disfluent-clip.wav>
```

---

## Limits & Next Steps

- **Abrupt-stop slow tail:** The prototype ran `p95=76.6 / p99=89.3 ms` on abrupt 50 ms endings. The W8A8 encoder and `nax_i8` decoder cut the same suite to `33.4 / 36.2 ms`. Live dictation is slower than replay. See [current evidence and next experiments](instant-dictation-results.md#next-latency-experiments). [Encoder windowing](next-optimization-encoder-windowing.md) was tried and rejected.
- **Hardware coverage:** All measurements above are from Apple M5 Max (128 GB); M1–M4 Macs (including 16–24 GB unified memory machines enabled by Cohere 2's 4.9 GiB footprint) have not yet been benchmarked.
- **Optional Nano (`450M`) profile:** Standalone M5 Max whole-file measurements (`30.0 / 45.4 / 58.7 ms` Q8, `1.3–1.6 GiB` RAM, `2.26%` LS-150 WER) remain available as a future ultra-low-memory profile.

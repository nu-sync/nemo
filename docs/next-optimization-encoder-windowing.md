# Next Optimization: Cached Left-Prefix + Trailing Overlap Encoder Windowing

> **Status: Proposed next optimization (not implemented in this PR).**  
> This document specifies the next performance step after cutting Nemo over to **Cohere Transcribe 2 (2B)** (`CohereLabs/cohere-transcribe-2.0`). Target: shave **15–25 ms** off `Decision.SCORE` Stop latency on Apple Silicon so both normal-pause and abrupt-stop 5–15 s dictations stay comfortably under Nemo's **50 ms** Stop-to-dispatch budget at p50, p95, and p99.

---

## 1. Evidence: Where Stop Time Goes Today

With Cohere Transcribe 2 (2B) running fused 48-layer BF16 FastConformer + 8-bit (`group_size=64`) 8-layer GQA decoder + 1-pass parallel `verify_and_continue`, **the full-utterance encoder now dominates ~76–86% of Stop latency** whenever Stop cannot fast-accept a settled silence draft (`Decision.SPEAKER`).

### Live M5 Max Dictation Telemetry (`n=11`, `cohere-transcribe-2`, 4.76–4.80 GB RAM)

From live human dictations on the installed prototype (11/11 pasted, 0 dropped frames, live zero-restart verbatim -> Clean Mode toggle between dictations #4 and #5):

| Dictation | Duration | Mode | Decision | Stop -> Dispatch | `encode_ms` | `score_ms` (verify + tail) | `pending_ms` | `delivery_ms` | Encoder Share |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| #3 | 1.88 s | verbatim | `score` | **34.20 ms** | 29.38 ms | 3.55 ms | 0.08 ms | 0.41 ms | **85.9%** |
| #4 | 14.45 s | verbatim | `score` | **52.81 ms** | 45.18 ms | 5.32 ms | 0.24 ms | 0.67 ms | **85.6%** |
| #5 | 4.04 s | clean | `score` | **51.80 ms** | 36.08 ms | 3.77 ms | 10.46 ms | 0.63 ms | 69.7% |
| #6 | 4.58 s | clean | `score` | **41.54 ms** | 33.30 ms | 6.86 ms | 0.10 ms | 0.46 ms | **80.2%** |
| #7 | 28.82 s | clean | `speaker` | **3.72 ms** | 0.00 ms | 0.00 ms | 0.13 ms | 0.80 ms | — (fast-accept) |
| #8 | 21.69 s | clean | `speaker` | **1.95 ms** | 0.00 ms | 0.00 ms | 0.08 ms | 0.79 ms | — (fast-accept) |
| #10 | 3.64 s | clean | `score` | **33.53 ms** | 26.95 ms | 5.36 ms | 0.06 ms | 0.57 ms | **80.4%** |
| #11 | 7.39 s | clean | `score` | **52.74 ms** | 44.73 ms | 6.26 ms | 0.18 ms | 0.68 ms | **84.8%** |

*(Two additional clips in the 11-clip session—#1 at 71.62 ms with `encode_ms=54.49 / score_ms=13.80` on cold tile bucket and #9 at 77.30 ms with `encode_ms=47.72 / score_ms=27.86` on a mid-sentence revision—also spent 62–76% of Stop in full-utterance re-encoding.)*

### Paced Benchmark Context (Apple M5 Max)

- **`stop-workload` typical 5–15 s, normal pauses (`n=24`):** `35.0 / 48.2 / 48.8 ms` p50/p95/p99 (`speaker:11, score:13`) — clears `<50 ms`, with `score` clips spending ~20–38 ms re-encoding audio already encoded 200–400 ms earlier.
- **`stop-workload` typical 5–15 s, abrupt 50 ms endings (`n=24`):** `44.0 / 76.6 / 89.3 ms` p50/p95/p99 (`score:24`) — every abrupt clip runs full 48L encode (`~35–41 ms`) before `verify_and_continue` (`~4–47 ms`).
- **LibriSpeech-150 paced (`n=150`):** `34.4 ms` p50, with uncontended mid-sentence punctuation rewinds at ~52–98 ms (`~35–40 ms` encode + `~15–55 ms` suffix decode).

**Takeaway:** 1-pass parallel 8-layer `verify_and_continue` + tail decode is already **3.5–6.9 ms** on typical stops. The remaining bottleneck is unconditionally re-running all 48 FastConformer layers across the entire recording `[0, T_final)` at Stop even when a rolling preview already encoded `[0, T_prev)` moments earlier.

---

## 2. Architecture Constraints in `cohere_v2.py`

From `models/manifest.json` (`CohereLabs/cohere-transcribe-2.0`, rev `48365bd792a8542f8a833ee468c261106a9dc80d`) `config.json` and `twin/engine/twin_engine/cohere_v2.py`:

| Parameter | Value | Windowing implication |
| --- | --- | --- |
| Audio frontend | 16 kHz -> 128-bin log-mel, 10 ms hop (100 Hz) | 160 samples per mel frame |
| Subsampler | 3x stride-2 Conv2d (`k=3`, `s=2`, `subsampling_factor=8`) | **80 ms per encoder frame** (12.5 Hz; 1,280 audio samples/frame). Needs a small left mel halo (>=8 mel frames) when slicing at `T_win` so subsampled features align identically with full-clip features. |
| Encoder depth & width | 48 FastConformer layers, `hidden_size=1280`, 8 heads (`head_dim=160`) | Compute scales roughly linearly with window length `T_run` for 5–15 s clips (63–188 frames). |
| Depthwise conv | `conv_kernel_size=9` (`padding=4`, symmetric) | Each layer sees ±4 frames (±320 ms); practical effective local receptive field decays rapidly past ~24–32 frames, while bidirectional self-attention spans the active window. |
| Positional encoding | Rotary (`nn.RoPE`, `rope_theta=10000.0`, `traditional=False`) | `Attention.__call__` currently calls `self.rope(q)` / `self.rope(k)` with implicit `offset=0`. A trailing window starting at global encoder frame `T_win` **must** pass `offset=T_win` so rotary phases match the cached prefix `[0, T_commit)` without discontinuity. |

---

## 3. Proposed Design: Cached Left-Prefix + Trailing Overlap Window

```mermaid
flowchart LR
    subgraph Preview["Last Completed Rolling Preview [0, T_prev)"]
        P1["Cached prefix memory<br/>[0, T_commit)<br/>(frozen, right margin R_right = 16-20 frames)"]
        P2["Unfrozen right edge<br/>[T_commit, T_prev)"]
    end

    subgraph Stop["At Stop [0, T_final)"]
        S1["Reuse cached memory<br/>[0, T_commit)"]
        S2["Run 48L FastConformer ONLY on<br/>[T_win, T_final) with RoPE offset = T_win<br/>where T_win = T_commit - L_overlap (32-40 frames)"]
        S3["Discard left overlap [T_win, T_commit)<br/>Stitch: concat(cached[0:T_commit], tail[T_commit-T_win:])"]
        S1 --> S3
        S2 --> S3
        S3 --> S4["1-pass 8L verify_and_continue (~2-6 ms)"]
    end
```

### Concrete Mechanics

1. **Prefix cache in `DraftState` (`cohere_scheduler.py`):**
   - Retain the last completed preview's final encoder memory tensor `memory` (`[1, T_prev, 1280]`, BF16 — only ~0.48 MB for 15 s of audio!) together with `T_prev` and the exact audio sample boundary.
   - Define a safe committed prefix boundary `T_commit = max(0, T_prev - R_right)`, where `R_right` (`16–20` encoder frames = **1.28–1.60 s**) protects the right edge of the previous preview from right-boundary padding/attention drift as new speech arrives.
2. **Trailing overlap slice at Stop (`cohere_v2.py`):**
   - Choose left overlap `L_overlap` (`32–40` encoder frames = **2.56–3.20 s**), giving `T_win = max(0, T_commit - L_overlap)` aligned on an exact 80 ms (1,280-sample) encoder-frame boundary.
   - Slice mel features with a small left halo for the 3-layer stride-2 subsampler (`k=3`), trim the subsampled output back to exact global frame `T_win`, and run the 48 FastConformer layers with **`rope_offset = T_win`** (`self.rope(q, offset=rope_offset)`, `self.rope(k, offset=rope_offset)`).
   - Drop the overlap warm-up prefix `[:(T_commit - T_win)]` from the newly encoded tail and concatenate:
     ```python
     memory = mx.concatenate(
         [cached_memory[:, :T_commit, :], tail_memory[:, (T_commit - T_win) :, :]],
         axis=1,
     )
     ```
   - Feed the stitched `memory` directly into existing `verify_and_continue` (unchanged!).
3. **Strict Full-Reencode Fallbacks (Correctness First):**
   Fall back unconditionally to unwindowed full encode `[0, T_final)` whenever:
   - Recording is short (`T_final <= L_overlap + R_right + 16` ≈ 5.5–6.0 s, where full encode is already ~20–26 ms and windowing cannot save meaningful compute),
   - No valid preview `cached_memory` exists for the active chunk,
   - `T_final - T_prev` exceeds a freshness cap (e.g. >3 s of uncovered speech after a stalled preview),
   - `finish_full` / `NEED_FULL` CRC recovery runs, or
   - A `>35 s` quiet-boundary chunk split occurred since the cached preview.
4. **Optional Reuse During Rolling Previews:**
   - Once Stop windowing passes qualification, the same prefix stitch can also cut preview GPU work during long 10–35 s utterances (re-encoding only the sliding trailing window on previews while keeping a periodic full refresh or conservative `R_right` if needed). Qualify Stop-only windowing first to isolate accuracy risk.

---

## 4. Expected Impact

For a typical 10–15 s recording (`125–188` encoder frames) where Stop arrives `0.2–0.5 s` (`3–7` frames) after the last preview:

- **Frames encoded at Stop:** drops from `125–188` frames down to `L_overlap + R_right + ΔT ≈ 52–64` frames (~4.2–5.1 s equivalent).
- **Expected `encode_ms`:** drops from **32–45 ms → ~14–20 ms** (**-15 to -25 ms**).
- **Expected `Decision.SCORE` Stop-to-dispatch:**
  - Normal 5–15 s `score` stops: **34–53 ms → ~18–26 ms** (while `speaker` fast-accepts remain `<4 ms`).
  - Abrupt 50 ms `stop-workload` (`n=24`): p50 **44.0 ms → ~22–28 ms**, pulling p95/p99 (`76.6 / 89.3 ms`) down toward **<50 ms** on non-rewound endings and shrinking rewound tails by ~20 ms.
- **Additional memory cost:** negligible (**<1 MB** for cached BF16 `[1, T, 1280]` encoder output).

---

## 5. Qualification Gates (Required Before Adoption)

Run paired A/B comparisons (`unwindowed control` vs `windowed candidate`, sweeping `L_overlap ∈ {24, 32, 40}` and `R_right ∈ {12, 16, 20}`) on Apple M5 Max:

1. **LibriSpeech-150 accuracy parity (`n=150`, 3,539 words, paced 48->16 kHz):**
   - Overall WER must stay within **≤ +0.05 pp** (≤ +1–2 word errors) of the unwindowed baseline (`2.034%` / 72 errors paced, `1.950%` / 69 errors raw 16 kHz), with zero systematic boundary deletions, duplicated words, or punctuation regressions at `T_commit`.
   - Report exact raw and formatted match counts against unwindowed paced output, inspecting every differing clip manually.
2. **Latency target (`stop-workload` typical 5–15 s, `n=24`):**
   - Normal pauses: maintain `<50 ms` across p50/p95/p99 while reducing p50/p95 by ≥10 ms.
   - Abrupt 50 ms endings: target **<50 ms** at p50 and p95 (and report p99 + outlier breakdown for mid-sentence punctuation rewinds).
3. **Long-audio & edge-case regressions:**
   - Verify 20–35 s clips, `>35 s` multi-chunk splits, rapid-fire short clips (<5 s fallback), Clean vs Verbatim mode switching at Stop, and 5 s silence (`""`).
4. **Unit tests (`twin/tests/test_cohere_engine.py`):**
   - Add deterministic numerical tests verifying RoPE `offset=T_win` alignment, subsampler left-halo alignment against full-clip subsampling, and fallback triggers on short/stale/CRC-mismatched sessions.

---

## 6. Secondary Follow-Up Optimizations (After Encoder Windowing)

Ordered by expected return on complexity:

1. **Whole-layer / tile-bucketed `mx.compile` on `EncoderLayer`:** Compiling the fused 48-layer Conformer body over fixed tile buckets (e.g., 32 / 48 / 64 / 96 frames) eliminates Python dispatch overhead across 48 layers × ~18 ops/layer and can shave another **3–8 ms** from every encode with exact mathematical parity.
2. **Incremental cross-attention KV cache append:** `Decoder` currently re-projects `k_proj(memory)` and `v_proj(memory)` across all 8 layers and all `T_final` frames at Stop. Caching cross-KV for `[0, T_commit)` and projecting only `[T_commit, T_final)` removes redundant work when `verify_and_continue` matches a long prefix.
3. **Optional `Cohere Transcribe 2 Nano (450M)` compact profile:** Standalone M5 Max evaluation measured Nano at **30.0 / 45.4 / 58.7 ms** whole-file Q8 (`1.3–1.6 GiB` RAM, `2.26%` LS-150 WER) with zero preview GPU work. Worth revisiting later as an optional ultra-low-memory or battery-saver profile for 8–16 GB Macs.
4. **Native Rust + `mlx-c` worker (long-term footprint):** Revisit only if removing the ~460 MiB Python/`uv` environment justifies maintaining a BF16/MLX-0.32+/async/Q8/verify-capable Rust worker with vendored offline Metal shader compilation (see `docs/cohere-transcribe-2-prototype.md`).

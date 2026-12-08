# Next Optimization: Cached Left-Prefix + Trailing Overlap Encoder Windowing

> **Status: Evaluated and REJECTED on `d16fbbc` (not merged).**  
> After Wave 1 (`d16fbbc`, PR #79) brought `w8a8` encoder + `nax_i8` decoder Stop latency down to **26.6 / 33.4 / 36.2 ms** even on abrupt 50 ms endings, full-prefix + trailing-overlap encoder windowing was implemented and evaluated on Apple M5 Max against Section 5's gates. Every config failed LibriSpeech-150 accuracy by **12×–588×** (`+0.59 to +29.39 pp` WER) while delivering statistically insignificant Stop latency savings (**-1.13 ms** p50, **+0.03 ms** p95). See [Section 6](#6-qualification-result-rejected-on-d16fbbc).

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

From `models/manifest.json` (`CohereLabs/cohere-transcribe-2.0`, rev `48365bd792a8542f8a833ee468c261106a9dc80d`) `config.json` and `engine/nemo_engine/cohere_v2.py`:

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
4. **Unit tests (`engine/tests/test_cohere_engine.py`):**
   - Add deterministic numerical tests verifying RoPE `offset=T_win` alignment, subsampler left-halo alignment against full-clip subsampling, and fallback triggers on short/stale/CRC-mismatched sessions.

---

## 6. Qualification Result (Rejected on `d16fbbc`)

Evaluated on Apple M5 Max (128 GB, AC power, single-GPU serialized, `w8a8` encoder + `nax_i8` decoder) with exact full-audio `per_feature` mel normalization before slicing, bit-exact 3× stride-2 subsampler left-halo alignment (`mel_start = 8*(T_win - 1)`, `trim_left_frames = 1`), `rope_offset = T_win` across fused Metal and fallback paths, and exact incremental cross-KV caching.

### LibriSpeech-150 Paced Sweep (`n=150`, 3,539 words, 48->16 kHz `StreamingResampler`, Clean Mode)

Every Stop-only (`PREVIEW=0`) configuration failed the Section 5 accuracy gate (**≤ +0.05 pp** / ≤ +1–2 errors) by **12×–588×**:

| Config (`PREVIEW=0`) | WER (Errors / 3,539) | Delta vs Control | `dev-clean` / `dev-other` WER | Exact Raw / Fmt | Window Hits | Hits Differing | Mean `encode_ms` / `score_ms` on Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Control (`WINDOW_ENABLE=0`)** | **1.921% (68)** | — | 1.605% (30) / 2.275% (38) | 150 / 150 | 0 / 150 (`score:46, speaker:104`) | — | 19.34 / 3.46 ms |
| `L40_R20_B0` (most conservative) | **4.719% (167)** | **+2.797 pp (+99)** | 5.297% (99) / 4.072% (68) | 136 / 136 | 34 / 150 | 14/34 (**41.2%**) | 16.72 (-3.30) / 7.57 (+4.11) ms |
| `L32_R16_B0` (default) | **3.673% (130)** | **+1.752 pp (+62)** | 2.247% (42) / 5.269% (88) | 135 / 135 | 45 / 150 | 15/45 (**33.3%**) | 16.28 (-3.15) / 4.38 (+0.92) ms |
| `L40_R16_B8` (cross-fade `blend=8`) | **2.769% (98)** | **+0.848 pp (+30)** | 2.515% (47) / 3.054% (51) | 140 / 140 | 38 / 150 | 10/38 (**26.3%**) | 16.51 (-3.23) / 3.49 (-0.08) ms |
| `L40_R16_B16` (best of failed lot) | **2.515% (89)** | **+0.593 pp (+21)** | 2.301% (43) / 2.754% (46) | 143 / 143 | 38 / 150 | 7/38 (**18.4%**) | 16.28 (-3.47) / 2.84 (-0.72) ms |
| `L24_R12_B0` (tighter) | **31.308% (1,108)** | **+29.387 pp (+1,040)** | 1.980% (37) / 64.132% (1,071) | 140 / 140 | 45 / 150 | 10/45 (**22.2%**) | 16.15 (-3.27) / 20.61 (+17.15) ms |

**Root cause — 48-layer full-bidirectional self-attention seam shift:** Stitching frozen `[0, T_commit)` with re-encoded `[T_win, T_final)` produced three systematic failure modes even when subsampling and RoPE phases matched identically:
1. **Seam word/phrase duplications and runaway decoder loops** (dominant at `BLEND=0`; e.g., `+48` errors on `dev-clean-2078-142845-0034` in `L40_R20_B0`, `+1,009` errors on `dev-other-7697-105815-0008` in `L24_R12_B0`).
2. **Premature EOS / entire final-clause deletion at `T_commit`** (persisted even with `BLEND=16`; e.g., dropped final 7–8 word clauses on `dev-clean-5895-34629-0030` and `dev-clean-6345-93306-0017`).
3. **Frozen-prefix retro-drift and punctuation/hyphen shifts** (persisted in every config, including all 7/7 differing hits of `L40_R16_B16`, where an early preview error frozen inside `[0, T_commit)` could no longer be revised by full-utterance Stop context).

### Paired ABBA `stop-workload` Abrupt 50 ms (`n=24`, typical 5–15 s, 577 words, real 1× paced `nemo-replay`)

Control (`WINDOW_ENABLE=0`) vs best Stage 1 config (`L40_R16_B16`, `PREVIEW=0`, `window_used=14/24` scored clips, mean `102.6 -> 58.9` frames):

| Metric (`n=24`, 100% `score`) | Control (`WINDOW_ENABLE=0`) | Candidate (`L40_R16_B16`) | Paired Delta (`cand - base`) + 95% CI |
| --- | ---: | ---: | ---: |
| `stop_to_text_ms` **p50** | **26.6 ms** | **25.5 ms** | **-1.13 ms** `[-5.08, +1.59]` (n.s.) |
| `stop_to_text_ms` **p95** | **33.4 ms** | **33.4 ms** | **+0.03 ms** `[-5.95, +3.94]` (n.s.) |
| `stop_to_text_ms` **p99** | **36.2 ms** | **36.4 ms** | **+0.14 ms** `[-5.95, +3.18]` (n.s.) |
| `encode_ms` mean / p50 / p95 | 23.10 / 22.88 / 30.29 ms | 21.68 / 21.57 / 27.26 ms | -1.42 / -1.31 / -3.03 ms |
| `score_ms` mean / p50 / p95 | 3.65 / 2.80 / 8.85 ms | 3.07 / 2.76 / 4.92 ms | -0.58 / -0.04 / -3.93 ms |
| SoC `gpu+dram` Joules / Peak RAM | 1,708.1 J / 3.08 GiB | 1,637.2 J / 3.04 GiB | -70.9 J (-4.15%) / -0.04 GiB |

**Takeaway:** Wave 1's `w8a8` encoder (`d16fbbc`) already brought unwindowed abrupt-50 ms Stop latency from `44.0 / 76.6 / 89.3 ms` down to **`26.6 / 33.4 / 36.2 ms`** (clearing `<50 ms` across p50/p95/p99 with ~14 ms headroom). At `w8a8` speeds, per-layer Metal dispatch and weight reads dominate over sequence length (`59` vs `103` frames), so approximate encoder windowing yields only `~1.1–1.4 ms` median savings (not statistically significant) at an unacceptable `+0.59 to +29.39 pp` WER cost. Future Stop-latency work should stick to **mathematically exact** optimizations (Section 7).

---

## 7. Secondary Follow-Up Optimizations (Mathematically Exact)

Ordered by expected return on complexity:

1. **Whole-layer / tile-bucketed `mx.compile` on `EncoderLayer`:** Compiling the fused 48-layer Conformer body over fixed tile buckets (e.g., 32 / 48 / 64 / 96 frames) eliminates Python dispatch overhead across 48 layers × ~18 ops/layer and can shave another **3–8 ms** from every encode with exact mathematical parity.
2. **Incremental cross-attention KV cache append:** `Decoder` currently re-projects `k_proj(memory)` and `v_proj(memory)` across all 8 layers and all `T_final` frames at Stop. Caching cross-KV for `[0, T_commit)` and projecting only `[T_commit, T_final)` removes redundant work when `verify_and_continue` matches a long prefix.
3. **Optional `Cohere Transcribe 2 Nano (450M)` compact profile:** Standalone M5 Max evaluation measured Nano at **30.0 / 45.4 / 58.7 ms** whole-file Q8 (`1.3–1.6 GiB` RAM, `2.26%` LS-150 WER) with zero preview GPU work. Worth revisiting later as an optional ultra-low-memory or battery-saver profile for 8–16 GB Macs.
4. **Native Rust + `mlx-c` worker (long-term footprint):** Revisit only if removing the ~460 MiB Python/`uv` environment justifies maintaining a BF16/MLX-0.32+/async/Q8/verify-capable Rust worker with vendored offline Metal shader compilation (see `docs/cohere-transcribe-2-prototype.md`).

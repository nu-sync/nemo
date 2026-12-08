# Cohere Transcribe 2 Roofline & Audited Kernel Targets (Apple M5 Max)

## Reference hardware constants (`Mac17,6`, Apple M5 Max)

| Spec | Value | Source |
| --- | ---: | --- |
| GPU architecture & cores | `applegpu_g17s`, **40 GPU cores**, 32 threads/simdgroup | `mx.device_info()` |
| Unified memory capacity | 128 GB (`max_recommended_working_set_size` ~107.5 GiB) | `mx.device_info()` |
| Measured DRAM read bandwidth | **531 GB/s** (1 GiB sum with model resident) | `docs/performance.md` |
| Measured dense BF16 compute | **~57–61 TFLOPs** (use **60 TF** for bounds) | `docs/performance.md` |
| Estimated INT8 NAX compute | **~120 TOPS** (~2× BF16; verify with `.gputrace`) | Hardware estimate |
| Threadgroup SRAM cap | **32 KB** per threadgroup | Apple Silicon Metal |
| SLC behavior | Holds 1 encoder layer (`41 MB`), never 48 layers (`1.97 GB`) | Cold-DRAM streaming |

## Speed-of-Light table (`CohereLabs/cohere-transcribe-2.0`)

Dimensions: 48L FastConformer encoder (`H=1280, I=3840, nH=8, Dh=160, 12.5 Hz`),
8L GQA decoder (`H=1024, I=3072, nH=8, nKV=4, Dh=128, V=16384`).

| Stage & Workload | Weights Read | Est. Act. Traffic | FLOPs | AI (OP/B) | `t_mem` (531 GB/s) | `t_comp` (60 TF / 120 TOPS) | Speed-of-Light Floor | Measured (`d16fbbc`/`iter1`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Encoder `w8a8` — 3 s (`T=37`) | 1.966 GB | 218 MB | 146 G | 66.6 | 4.11 ms | 2.42 / 1.21 ms | **4.11 ms** | ~15–19 ms |
| Encoder `w8a8` — 5 s (`T=62`) | 1.966 GB | 366 MB | 244 G | 104.6 | 4.39 ms | 4.06 / 2.03 ms | **4.39 ms** | ~16–20 ms |
| Encoder `w8a8` — 10 s (`T=125`) | 1.966 GB | 829 MB | 492 G | 175.8 | 5.26 ms | 8.19 / 4.10 ms | **5.26 ms** | ~19–23 ms |
| Encoder `w8a8` — 15 s (`T=187`) | 1.966 GB | 1,241 MB | 735 G | 229.3 | 6.04 ms | 12.26 / 6.13 ms | **6.13 ms** | ~22–25 ms |
| Encoder `w8a8` — 30 s (`T=375`) | 1.966 GB | 2,488 MB | 1,475 G | 331.0 | 8.39 ms | 24.58 / 12.29 ms | **12.29 ms** | ~35+ ms |
| Decoder `cross_kv_mega` (once) | 16.8 MB | ~4 MB | 4.2 G | ~200 | **0.039 ms** | 0.070 ms | **0.07 ms** | ~0.2–0.4 ms |
| Decoder `nax_i8` (1 verify or `M=1` step) | 134.2 MB | <2 MB | 0.27–11 G | 2–80 | **0.253 ms** | 0.004–0.18 ms | **0.25 ms** | ~2.8–3.6 ms total (`score_ms`) |

**Weight-byte sensitivity (encoder 48L):** BF16 = `3.932 GB` (`7.40 ms`), W8 = `1.966 GB` (`3.70 ms`), Mixed W4-FFN/W8-Attn+Conv = `1.258 GB` (`2.37 ms`), W4-all = `0.983 GB` (`1.85 ms`).

## Audited high-leverage targets (`engine/nemo_engine/`)

1. **Silent 48-layer `head_dim=160` SDPA fallback (`cohere_v2.py:604`):**
   - Verified via `mx.export_to_dot` and `force_fused=True`: `mlx==0.32.4` only
     fuses `head_dim ∈ {64, 72, 80, 96, 128, 192, 256, 512}`. Encoder
     `head_dim=160` silently expands into 4 unfused kernels (`Multiply` +
     `Matmul` + `Softmax` + `Matmul` = **192 launches** + **48 `[1,8,T,T]` DRAM
     score buffers** per Stop, pushing total encoder launches to ~960).
   - **Exact candidate A (zero-copy `dh=192` + `force_fused=True`):** Emit
     stride-192 Q/K/V with 32 trailing zeros in `fused_qkv_norm_rope`
     (`cohere_kernels.py`), run `sdpa(..., scale=160**-0.5, force_fused=True)`,
     and read the first 160 cols with `stride=192` in
     `nax_quant_o_proj_from_heads` (zero extra pad/slice kernels).
   - **Exact candidate B:** Custom M5 NAX `head_dim=160` bidirectional
     FlashAttention kernel (avoids 20% `192`-dim padding overhead; folds scale).
   - Always sweep `T ∈ {37, 62, 125, 187, 375}`—short `T` may prefer unfused.

2. **96 extra `quantize_activations_row_i8` launches on `down_proj` (`cohere_v2.py:405`):**
   - `FeedForward.forward_residual` sets `act_i8=self._q_act_i8 and (h.shape[1] >= 64)`
     (contradicting the comment at `cohere_v2.py:363`). For every clip >5.1 s,
     `nax_quant_swiglu` writes `[T, 3840]` BF16, then `quantize_activations_row_i8`
     reads it back and writes `[T, 3840]` INT8 across 48 × 2 = **96 extra
     launches**. Sweep the `M` threshold (`64` vs `128` vs `off`/W8A16) under
     cold-SLC benches before building fused SwiGLU→INT8.

3. **Occupancy, dual-accumulator pressure & `m_off` tile overlap (`cohere_kernels.py`):**
   - `_get_hw_dynk_swiglu_kernel` holds `Dgate` + `Dup` (`64×32` `int32_t` each)
     simultaneously and streams `tA` twice across `K=1280`; check register
     pressure & occupancy via `.gputrace` / `MTLComputePipelineState`.
   - `m_off = M - TSM` clamping recomputes & double-writes up to ~32% of rows
     at `M=97` (`TSM=64`), and `dynk 64×32` on `N=1280` launches only 80 TGs
     across 40 cores (2 TGs/core) at `M=97..128`. Test Split-K or `TSM=32` up
     to `M=128` under cold-SLC eviction.

4. **Decoder `M=1` SRAM & conversion bandwidth (`cohere_decoder.py`, lower priority):**
   - `threadgroup bfloat4 x_tg[768]` allocates 6 KB SRAM on all `M=1` GEMV
     kernels even though 5/6 projections have `K=1024` (`K4=256`, 2 KB).
   - Verify achieved DRAM GB/s of the `char4`/`bfloat4` → `float4` FMA loop via
     `.gputrace` (analog of Nabil's FP8 conversion-throttled bandwidth case).

## Low-ceiling & roofline-rejected traps (do not spend iterations here)

- **Incremental cross-attention KV cache append:** `cross_kv_mega` is already
  one `16.8 MB` GEMM (`0.032 ms` floor, `< 0.3 ms` real). Complexity exceeds
  possible gain.
- **Bidirectional encoder windowing under `w8a8`:** Rejected on `d16fbbc`
  (`docs/next-optimization-encoder-windowing.md`); cannot reduce the `1.966 GB`
  weight stream (`3.70 ms` floor) and breaks 48L bidirectional accuracy.
- **Micro-optimizing decoder `M >= 2` transposes/SwiGLU before encoder:**
  `score_ms` is already `~2.8–3.6 ms` (~13% of Stop); finish closing the
  encoder's ~13–17 ms gap to roofline first.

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

| Stage & Workload | Weights Read | Est. Act. Traffic | FLOPs | AI (OP/B) | `t_mem` (531 GB/s) | `t_comp` (60 TF / 120 TOPS) | Speed-of-Light Floor | Measured at `d16fbbc`, before PR #83 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Encoder `w8a8` — 3 s (`T=37`) | 1.966 GB | 218 MB | 146 G | 66.6 | 4.11 ms | 2.42 / 1.21 ms | **4.11 ms** | ~15–19 ms |
| Encoder `w8a8` — 5 s (`T=62`) | 1.966 GB | 366 MB | 244 G | 104.6 | 4.39 ms | 4.06 / 2.03 ms | **4.39 ms** | ~16–20 ms |
| Encoder `w8a8` — 10 s (`T=125`) | 1.966 GB | 829 MB | 492 G | 175.8 | 5.26 ms | 8.19 / 4.10 ms | **5.26 ms** | ~19–23 ms |
| Encoder `w8a8` — 15 s (`T=187`) | 1.966 GB | 1,241 MB | 735 G | 229.3 | 6.04 ms | 12.26 / 6.13 ms | **6.13 ms** | ~22–25 ms |
| Encoder `w8a8` — 30 s (`T=375`) | 1.966 GB | 2,488 MB | 1,475 G | 331.0 | 8.39 ms | 24.58 / 12.29 ms | **12.29 ms** | ~35+ ms |
| Decoder `cross_kv_mega` (once) | 16.8 MB | ~4 MB | 4.2 G | ~200 | **0.039 ms** | 0.070 ms | **0.07 ms** | ~0.2–0.4 ms |
| Decoder `nax_i8` (1 verify or `M=1` step) | 134.2 MB | <2 MB | 0.27–11 G | 2–80 | **0.253 ms** | 0.004–0.18 ms | **0.25 ms** | ~2.8–3.6 ms total (`score_ms`) |

The measured column predates PR #83, which added the attention kernel and the fused
SwiGLU step below. Measure again before ranking work from it.

**Weight-byte sensitivity (encoder 48L):** BF16 = `3.932 GB` (`7.40 ms`), W8 = `1.966 GB` (`3.70 ms`), Mixed W4-FFN/W8-Attn+Conv = `1.258 GB` (`2.37 ms`), W4-all = `0.983 GB` (`1.85 ms`).

## Audited kernel targets (`engine/nemo_engine/`)

1. **Done: `head_dim=160` attention.** `mlx==0.32.4` fuses only
   `head_dim ∈ {64, 72, 80, 96, 128, 192, 256, 512}` and silently splits 160 into 4
   kernels per layer. PR #83 added `nax_flash_attention_dh160` in `cohere_kernels.py`.
   `cohere_v2.py` uses it when there is no mask. Check new attention shapes with
   `mx.export_to_dot` and `force_fused=True`.

2. **Mostly done: the extra quantize step before `down_proj`.** In
   `FeedForward.forward_residual`, `nax_quant_swiglu_to_i8` writes INT8 directly at 97
   frames and above. A separate `quantize_activations_row_i8` launch remains only at
   64–96 frames. Extending the fused path to 32–96 frames was 0.60–1.77 ms slower.

3. **Occupancy, dual-accumulator pressure & `m_off` tile overlap (`cohere_kernels.py`):**
   - `_get_hw_dynk_swiglu_kernel` holds `Dgate` + `Dup` (`64×32` `int32_t` each)
     simultaneously and streams `tA` twice across `K=1280`; check register
     pressure & occupancy via `.gputrace` / `MTLComputePipelineState`.
   - `m_off = M - TSM` clamping recomputes & double-writes up to ~32% of rows
     at `M=97` (`TSM=64`), and `dynk 64×32` on `N=1280` launches only 80 TGs
     across 40 cores (2 TGs/core) at `M=97..128`. Test Split-K or `TSM=32` up
     to `M=128` under cold-SLC eviction.

4. **Decoder `M=1` SRAM & conversion bandwidth (`cohere_decoder.py`, lower priority):**
   - The kernels that fix `threadgroup bfloat4 x_tg[768]` allocate 6 KB SRAM even though 5/6 projections have `K=1024` (`K4=256`, 2 KB).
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

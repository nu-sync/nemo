---
name: optimize-metal-kernels
description: >-
  Derive Apple Silicon Speed-of-Light rooflines, inspect MLX/Metal IR and GPU
  counters, run cold-SLC kernel microbenchmarks, and tune Metal 4 NAX kernels or
  hidden MLX runtime flags for Nemo's Cohere Transcribe 2 engine. Use before
  writing or modifying GPU kernels, diagnosing slow encode/decode stages, or
  ranking GPU optimization hypotheses. Don't use for end-to-end qualification,
  PR shipping, or installs (use continuous-hill-climbing) or daemon.log analysis
  (use read-nemo-telemetry).
---

# Optimize Metal & MLX kernels for Nemo

Apply a physics-first GPU optimization loop—adapted from Nabil Omi's
*kernel-primer* to Apple Silicon unified memory, Metal 4 NAX
(`mpp::tensor_ops::matmul2d`), and Nemo's locked `mlx==0.32.4` Cohere Transcribe
2 (2B) engine (`engine/nemo_engine/`). Run commands from the repository root
using Nemo's locked engine Python (`uv python find --offline --script
engine/nemo-engine.py`).

## The 5-step kernel discipline

```mermaid
flowchart LR
    S0["1. Speed-of-Light roofline bound"] --> S1["2. Inspect IR and library dispatch"]
    S1 --> S2["3. Profile timeline and GPU counters"]
    S2 --> S3["4. Isolated cold-SLC microbench"]
    S3 --> S4["5. End-to-end judge (continuous-hill-climbing)"]
```

### 1. Derive the Speed-of-Light bound before touching code
Estimate the optimistic runtime floor from device specs and exact tensor shapes:

`t_opt = max(DRAM_bytes / BW, FLOPs / C_peak)`

On the reference Apple M5 Max (`applegpu_g17s`, 40 GPU cores, 128 GB unified
memory), use Nemo's measured **531 GB/s** read bandwidth, **~60 TFLOPs** BF16,
and **~120 TOPS** est. INT8 NAX.

- **Reject low-ceiling ideas upfront.** If making a stage infinitely fast saves
  `< 1 ms` end-to-end (for example, `cross_kv_mega` reads `16.8 MB` → `0.032 ms`
  floor, `< 0.3 ms` ceiling), skip it and focus on the dominant bottleneck
  (the 48-layer encoder: `~18–23 ms` before PR #83, against a `~4.4–5.3 ms` floor).
- **Check whether sequence length actually moves the bound.** Under `w8a8`, 48
  encoder layers stream **1.966 GB** of cold weights (`3.70 ms` weight-read
  floor regardless of clip length), so shrinking `T` below ~125 frames cannot
  yield large speedups.

See [Cohere roofline & audited kernel targets](references/cohere-roofline-and-kernels.md)
for the full per-stage roofline table and current high-leverage kernel targets.

### 2. Inspect the code behind your code (IR, symbols, pipeline stats)
Libraries silently fall back to unfused paths and compilers emit unexpected
instruction chains. Check before guessing:

- **MLX primitive graph (zero GPU):** Use `mx.export_to_dot` and
  `force_fused=True` probes to verify whether ops actually fuse. (For example,
  in `mlx==0.32.4`, `mx.fast.scaled_dot_product_attention` silently expands
  `head_dim=160` into 4 unfused kernels. Nemo's encoder avoids this with its own
  `nax_flash_attention_dh160` kernel.)
- **Compiled shader & dispatch inspection:** Check `mlx.metallib` symbols,
  `libmlx.dylib` env flags, Metal AIR (`xcrun metal -S -emit-llvm`), and
  `MTLComputePipelineState` (`maxTotalThreadsPerThreadgroup`,
  `staticThreadgroupMemoryLength`) to catch register/SRAM occupancy limiters.
- **Watch for broken fusion:** Custom `mx.fast.metal_kernel` ops are opaque to
  `mx.compile`. Verify with `mx.export_to_dot` that a custom kernel or
  `mx.compile` wrapper reduces total dispatches instead of fragmenting graphs.

### 3. Profile macro timeline first, then micro GPU counters
Stage timers (`encode_ms`, `score_ms`) hide *why* time is spent. Use two tiers:

1. **Timeline (`nsys` analog):** `Metal System Trace` (`xcrun xctrace`) reveals
   CPU command-buffer submission bubbles, kernel launch counts, and overlap.
2. **Per-kernel counters (`ncu` analog):** `MTL_CAPTURE_ENABLED=1` +
   `mx.metal.start_capture("trace.gputrace")` in Xcode Metal Debugger reports
   achieved DRAM GB/s vs 531 GB/s, NAX/ALU utilization, occupancy, and register
   spills.
3. **Never trust profiled timings for speedup claims:** Profiling adds overhead
   and can alter command-buffer batching. Always re-measure uninstrumented.

### 4. Benchmark isolated kernels honestly (read-only SLC eviction)
A single Cohere encoder layer (`41 MB`) or decoder layer (`15 MB`) fits inside
Apple Silicon's System Level Cache (SLC), whereas a real 48-layer Stop streams
`1.97 GB` cold from DRAM. Repeating a single layer in a hot loop measures SLC
speed instead of DRAM speed and picks the wrong tile/split-K parameters.

- **Evict SLC with a read-only reduction** (`mx.eval(mx.sum(scratch))`) over a
  pre-allocated `> 128 MB` buffer before each timed sample.
- **Never evict by writing/zero-filling** a scratch buffer: dirty cache lines
  write back during the timed kernel and corrupt DRAM traffic and latency.
- Warm up and compile first, synchronize explicitly with `mx.eval(...)`, and
  interleave control/candidate samples (`ABAB` / `ABBA`).

### 5. Pull the highest-leverage GPU lever—and prune dead complexity
Prioritize levers in this order when closing a measured gap to roofline:

1. **Hidden runtime & command-buffer flags:** Check `MLX_*` knobs in the locked
   `libmlx.dylib` (`MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER`,
   `MLX_METAL_FAST_SYNCH=1`, `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS`,
   `MLX_RESIDENCY_SET_MAX_PCT`). Zero-code wins beat custom shaders.
2. **Eliminate redundant launches & DRAM round-trips:** Fix silent
   fallbacks, fuse adjacent elementwise/quant ops, and align
   command-buffer flushes (`mx.async_eval`) to hide CPU build latency.
3. **Saturate all 40 cores & protect occupancy:** Keep enough threadgroups per
   core to hide cold DRAM latency (use split-K for small `M`/`N`), avoid
   oversized `threadgroup` arrays (`x_tg[768]` when `K4=256`), watch dual-tile
   register pressure (`Dgate`+`Dup`), avoid redundant overlapping `m_off` tile
   recomputation, and check conversion loops (`char4`/`bfloat4` → `float4`) for
   ALU-throttled bandwidth.
4. **Verify correctness first, then promote or delete:** Test edge lengths,
   non-tile-aligned `M`, and numerical parity before timing. Any candidate that
   fails end-to-end qualification in [continuous-hill-climbing](../continuous-hill-climbing/SKILL.md)
   must be deleted and recorded as one line in `experiments.md`—never leave
   unverified kernel complexity in the codebase.

## References

- Read [Cohere roofline & audited kernel targets](references/cohere-roofline-and-kernels.md)
  when computing Speed-of-Light ceilings, rejecting low-impact ideas, or picking
  the next encoder/decoder kernel experiment.
- Read [Metal profiling, IR inspection & hidden MLX flags](references/metal-profiling-and-mlx-flags.md)
  for exact zero-GPU IR commands, `xctrace` / `.gputrace` capture recipes, the
  read-only SLC eviction harness snippet, and the audited `mlx==0.32.4` flag
  table.

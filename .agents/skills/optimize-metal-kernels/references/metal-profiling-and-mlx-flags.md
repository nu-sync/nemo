# Metal Profiling, IR Inspection & Hidden MLX 0.32.4 Flags

Run all Python commands with Nemo's locked offline engine environment:

```sh
PY="$(uv python find --offline --script engine/nemo-engine.py)"
MLX_DIR="$(dirname "$("$PY" -c 'import mlx.core as mx; print(mx.__file__)')")"
```

## 1. Zero-GPU IR & compiled-kernel checks

Check whether an MLX expression actually fuses (never executes on GPU). This example
uses a head size that MLX does not fuse. Nemo's encoder has its own kernel for it.

```sh
"$PY" -c '
import io, mlx.core as mx
q = mx.zeros((1, 8, 125, 160), dtype=mx.bfloat16)
k = mx.zeros((1, 8, 125, 160), dtype=mx.bfloat16)
v = mx.zeros((1, 8, 125, 160), dtype=mx.bfloat16)
y = mx.fast.scaled_dot_product_attention(q, k, v, scale=160**-0.5)
buf = io.StringIO(); mx.export_to_dot(buf, y)
print([l.split("label =")[1].split(",")[0].strip("\" ") for l in buf.getvalue().splitlines() if "label =" in l])
'
```

Probe exact SDPA fusion rejection reasons without GPU execution:

```sh
"$PY" -c '
import mlx.core as mx
x = mx.zeros((1, 8, 125, 160), dtype=mx.bfloat16)
mx.fast.scaled_dot_product_attention(x, x, x, scale=160**-0.5, force_fused=True)
'
```

Inspect compiled kernels in `mlx.metallib` or env flags in `libmlx.dylib`
(re-run whenever `mlx` is bumped in `engine/nemo-engine.py.lock`):

```sh
strings "$MLX_DIR/lib/mlx.metallib" | grep -oE 'steel_attention[^ ]+' | grep -oE 'bd[0-9]+_bv[0-9]+' | sort -u
strings "$MLX_DIR/lib/libmlx.dylib" "$MLX_DIR"/core*.so | grep -oE 'MLX_[A-Z0-9_]{3,}' | sort -u
```

## 2. Macro timeline (`nsys` analog) & per-kernel GPU counters (`ncu` analog)

Wrap GPU captures with `while_idle.py` when the live app may be active, and
never quote profiled timings as final speedups.

- **Metal System Trace (CPU bubbles, command buffers, kernel durations):**
  ```sh
  xcrun xctrace record --template 'Metal System Trace' \
    --output /tmp/nemo-metal.trace --launch -- "$PY" <bench_script.py>
  xcrun xctrace export --input /tmp/nemo-metal.trace --toc
  ```
- **Xcode Metal GPU Capture (DRAM GB/s, NAX utilization, occupancy, spills):**
  Run with `MTL_CAPTURE_ENABLED=1` and bracket **one warmed** Stop pass:
  ```python
  mx.eval(warmup_out)
  mx.metal.start_capture("/tmp/nemo-stop.gputrace")
  out = run_once()
  mx.eval(out)
  mx.metal.stop_capture()
  ```
  Open `/tmp/nemo-stop.gputrace` in Xcode Metal Debugger → Counters to compare
  each kernel's achieved DRAM bandwidth against M5 Max's **531 GB/s** ceiling
  and inspect occupancy/register spills.

- **Command-line counter export may be empty:** On macOS 26.5.2 with Xcode 26.6,
  `xctrace --instrument 'Metal GPU Counters'` reported an unsupported profile and
  exported empty counter tables. A trace can still hold a good timeline. Check that
  counter tables have rows before using them. Otherwise rely on the timeline and one
  controlled change at a time. Apple's background reading:
  [counter samples](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers),
  [Metal 4 counter heaps](https://developer.apple.com/documentation/metal/mtl4counterheaptype),
  [capture tools](https://developer.apple.com/videos/play/wwdc2026/357/) and
  [`metalperftrace`](https://developer.apple.com/videos/play/wwdc2026/388/).

### Which resource limits a kernel?

| Suspect | What you would see | Change one thing to check |
| --- | --- | --- |
| Memory bandwidth | Read throughput near 531 GB/s | Keep the math fixed. Read separate copies of the weights instead of reusing one. |
| Neural accelerators | High accelerator use while memory has headroom | Keep the weights fixed. Vary the number of full row tiles. |
| Conversion or synchronization | Busy ALUs, idle accelerators, cost at unpack, cast or barriers | Change one operation and keep operands and traffic the same. |
| Too little work in flight | Low occupancy, partial tiles, idle units | Keep the arithmetic fixed. Change the grid order or tile placement. |

Confirm a suspect with two independent observations. Call the result mixed when several
factors moved together.

## 3. Isolated kernel microbenchmarking with read-only SLC eviction

Always evict Apple Silicon's SLC **before** each timed sample using a
**read-only** reduction over a pre-allocated buffer larger than SLC (`>= 192 MB`
on M5 Max). Never write to the scratch buffer during eviction.

```python
import time, mlx.core as mx

# Allocate once outside timing (~256 MB float32, read-only during bench)
_SLC_SCRATCH = mx.ones((64 * 1024 * 1024,), dtype=mx.float32)
mx.eval(_SLC_SCRATCH)

def evict_slc_readonly() -> None:
    mx.eval(mx.sum(_SLC_SCRATCH))

def bench_interleaved(fn_a, fn_b, *, warmup=3, iters=20):
    for _ in range(warmup):
        mx.eval(fn_a()); mx.eval(fn_b())
    ta, tb = [], []
    for i in range(iters):
        order = ((fn_a, ta), (fn_b, tb)) if (i % 2 == 0) else ((fn_b, tb), (fn_a, ta))
        for fn, bucket in order:
            evict_slc_readonly()
            t0 = time.perf_counter()
            out = fn()
            mx.eval(out)
            bucket.append((time.perf_counter() - t0) * 1e3)
    return ta, tb
```

## 4. Audited `mlx==0.32.4` Metal runtime flags

Verify each flag via isolated A/B and full `qualify-candidate.py` before
adopting in `engine/run-engine.sh` or `crates/nemo-daemon/src/engine_worker.rs`:

| Flag | Default | Header / Meaning | Nemo hypothesis |
| --- | --- | --- | --- |
| `MLX_MAX_OPS_PER_BUFFER` | Backend default | `mlx/utils.h`: max ops queued before committing a Metal command buffer | Interacts with encoder command-buffer latency & `mx.async_eval` pipelining. Count the current ops first, because PR #83 removed many; sweep `64 / 128 / 256 / 512`. |
| `MLX_MAX_MB_PER_BUFFER` | Backend default | `mlx/utils.h`: MB threshold for command-buffer commits | Pair with `MLX_MAX_OPS_PER_BUFFER` sweep. |
| `MLX_METAL_FAST_SYNCH` | `0` | `mlx/fence.h`: Metal 3.2+ (macOS 15+) fast fence synchronization | Nemo targets macOS 26+; zero-code A/B on Stop sync and preview checkpoints (`PREVIEW_SYNC_STRIDE`, default 8). |
| `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS` | Off | Already `1000` in `engine/run-engine.sh` and `engine_worker.rs` | Keep `1000` (250 ms caused residency-set lock contention). |
| `MLX_RESIDENCY_SET_MAX_PCT` | `5` | `mlx/backend/metal/resident.h`: per-`MTLResidencySet` size cap (% of max working set; `<=0` or `>=100` uses 1 set) | Audit with `MLX_RESIDENCY_DEBUG=1` on 16–24 GB Macs where 5% splits weights across 6–8 sets. |
| `MLX_MTL_PRAGMA_UNROLL` | Default | Controls shader pragma unrolling in MLX Metal JIT kernels | Low priority; test only if profiling shows loop overhead in MLX stock kernels. |
| `MLX_CONV_WINOGRAD` | Default | Controls Winograd Conv2d selection | Check only if the 3-layer Conv2d Subsampler shows up in `Metal System Trace`. |

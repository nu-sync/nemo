# M5 Max benchmark baseline, November 30, 2026

The reference Mac is a MacBook Pro (Mac17,6) with an Apple M5 Max, 18 CPU
cores, 40 GPU cores and 128 GB of unified memory. It ran macOS 26.5.2
(25F84) on AC power with `pmset powermode=2`.

## Paced replay results

| Timing | Clips | Requests | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final inference request after Stop | 24 | 48 | 109.44 ms | 160.66 ms | 243.33 ms |

All 48 raw transcripts matched the frozen references. The final preview was
ready at Stop on 42 of the 48 requests. The helper became ready 3.03 s and
2.00 s after launch on the two loads. The fixed GPU probe took 0.91–0.99 ms,
and the harness discarded zero requests.

An initial run on the same device and helper, before preparing the locked
environment separately, measured 110.52 / 192.39 / 260.92 ms. It matched
48 of 48 transcripts and retried ten requests after detecting other work.
The GPU probe was unavailable on that run. The p99 is the slowest of the
48 requests in each run. Use repeat runs to judge tail differences between
devices.

## Reproduce this historical run

For a new benchmark, start with the
[current cross-device guide](benchmarking.md#compare-two-macs).
The revision below identifies the code that produced this snapshot.

Use a Mac with the [MLX-Audio prerequisites and provisioned weights](mlx-audio-setup.md).
Use the NVFP4 weights pinned in the [model manifest](https://github.com/nu-sync/nemo/blob/e638dafaafd2a04d4ff27d273f29e98c7ee686f0/models/manifest.json).
All 16 model files matched the manifest's SHA-256 digests on the reference
Mac. The benchmark launches the helper from the checkout, independently of
the installed app's selected backend. Record the Mac's chip, CPU and GPU
core counts, memory, macOS version, and power mode with the result.

From the repository root, run:

```sh
mkdir -p artifacts/performance
run_dir="$(mktemp -d "$PWD/artifacts/performance/device-benchmark.XXXXXX")"
{
  sysctl hw.model machdep.cpu.brand_string hw.ncpu hw.memsize
  system_profiler SPDisplaysDataType | awk '/Total Number of Cores/'
  sw_vers
  pmset -g ps | head -n 1
  pmset -g | awk '/powermode/'
  uv --version
} > "$run_dir/device.txt"
git worktree add --detach "$run_dir/source" e638dafaafd2a04d4ff27d273f29e98c7ee686f0
(
  cd "$run_dir/source" &&
    uv sync --offline --locked --script scripts/mlx-serve.py &&
    uv run --no-project scripts/benchmark-stop.py \
      --candidate scripts/mlx-runner.sh --suite typical --real-time \
      --rounds 2 --passes 1 --output "$run_dir/stop" \
      --cache "$run_dir/cache" --ledger "$run_dir/ledger.jsonl"
)
```

The command replays 24 fixed 5–15 second clips once in each of two helper
loads. It replays the gap from the last preview to Stop, then times the
final inference request through the helper's response. The benchmark checks
exact raw text against the accepted workload transcripts.
The results are in `$run_dir/stop`. When finished, remove the source worktree
with `git worktree remove "$run_dir/source"` and keep the results.
If the offline sync reports a missing dependency, run
`uv sync --locked --script scripts/mlx-serve.py` from the pinned worktree
to populate the cache before timing.

The reference run used Python 3.12.12, uv 0.13.5, MLX 0.32.4, and MLX-Audio
0.6.8 at the revision in [the helper lockfile](https://github.com/nu-sync/nemo/blob/e638dafaafd2a04d4ff27d273f29e98c7ee686f0/scripts/mlx-serve.py.lock).
The [Stop workload](https://github.com/nu-sync/nemo/blob/e638dafaafd2a04d4ff27d273f29e98c7ee686f0/benchmarks/speech/stop-workload.json)
has SHA-256 `2839e5afdf2c2fcaff024b845be54db5872f87df9f5f37eba30ed349dfb47301`.

## Compare per-clip timings

Use the [reference JSON](../benchmarks/baselines/m5-max-2026-11-30.json) and
the new run's `results.json` from the same workload. From the current
checkout, this prints the clip ID, reference median, new median, and their
difference in milliseconds:

```sh
jq -r --slurpfile ref benchmarks/baselines/m5-max-2026-11-30.json '
  .summary.candidate.clips | to_entries[] |
  $ref[0].clips[.key].request_ms as $baseline |
  [.key, $baseline, .value.request_ms, (.value.request_ms - $baseline)] | @tsv
' "$run_dir/stop/results.json"
```

## Installed-app telemetry

Ordinary dictation on the installed MLX-Audio build `a156f01c8146` produced
21 delivered recordings lasting 5–15 seconds in the November 30 UTC log
through 11:13 a.m. CST. All 21 were warm. The field build is identified by
its executable digest. The synthetic replay uses the source revision above.

| Timing | n | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| Stop to paste dispatch | 21 | 129.24 ms | 202.36 ms | 333.55 ms |
| Audio finalization | 21 | 0.10 ms | 0.20 ms | 0.22 ms |
| Wait from finalization to inference | 21 | 0.45 ms | 0.57 ms | 0.67 ms |
| Inference request | 21 | 127.58 ms | 200.65 ms | 332.04 ms |
| Delivery | 21 | 0.69 ms | 3.19 ms | 5.14 ms |

Most of the wait was inside the inference request. At this sample size p99
is the slowest dictation, and the step percentiles can come from different
dictations. Stop-to-dispatch ends when Nemo sends the paste keystroke.
See [the cross-device guide](benchmarking.md#compare-two-macs) to export the
same timing breakdown from another device using the current checkout.

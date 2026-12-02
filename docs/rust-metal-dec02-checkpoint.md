# December 2 Rust/Metal campaign checkpoint

The M5 Max campaign began at 2:07 p.m. Chicago time. The maintainer closed hypothesis selection at 4:56 p.m. and requested a release checkpoint. All results use the pinned NVIDIA Nemotron 3.5 Transcribe 30B-A4B. The active product target is 50 ms from Stop to paste dispatch at p50, p95 and p99 for 5–15 s dictations.

Daily opt-in source `e7694fe` landed on `main`. The signed app was reinstalled on the maintainer’s M5 Max and reopened with worker `80e343958bd9` registered in its persistent profile folder. New installations use stock MLX Audio. The installer preserved the other preferences and the ten-recording window.

The repository’s `cargo xtask check` passed on the published source. The full suite used signed controller `46832bdc`. A separate silent check of the freshly installed executable `d62a8b06` verified both native routes with the published worker. The 6.115 s recording finished the 13/13 then 4/4 continuation schedule in 108.40 ms, and the 9.310 s one-pass guard took 74.29 ms. Both matched pinned stock raw and formatted text, with zero decoder fallbacks. Each timing covers one paced Stop to formatted text. [Installed replay receipt](../artifacts/performance/five-hour-dec02/production-install/installed-smoke-n8-daily/verified.json)

## What changed on the target

The worker groups eight output columns together in the physical layout of its routed expert weights. Long and short kernels share the resulting bank. Its 92 buffers contain 16.52 GB in the same 773-handle worker inventory. On the 14.165 s microphone recording, the ordinary first Rust score fell from 75.78 to 63.29 ms at p50 in one order and from 73.07 to 63.19 ms in the reverse order, four requests per arm per order. This timer starts at the materialized BF16 request write and ends after all greedy IDs and normalized BF16 rows arrive. The affected scores and guards all preserved the required outputs on 64 requests, with 48 continuation and 16 terminal completions.

The two visits spent 0.98 s arranging weights at startup. Observed whole-worker readiness increased by 1.90 s and 0.11 s. The recorded resident GPU bytes were equal. A separately measured four-thread packer saved 0.75 s and 0.41 s at readiness and reproduced all 16.52 GB byte for byte. Its source is `843fa29`.

For comparison, the earlier FC1+FC2 prototype averaged 58.060 ms across 104 prepared BF16 submissions on 13 frozen one-pass clips. Its p50 / p95 / p99 were 58.709 / 65.132 / 66.255 ms. That timer begins after input preparation and ends at the native reply. A recording needing repairs makes multiple native requests. Adding that microbenchmark saving to a three-reply repair saving would double-count any shared work. The controller measurements below cover the complete sequence on each clip. [Earlier timing boundaries](../artifacts/performance/rust-metal-frontier.8lcCnA/field-blend-dec02/field-comparison.md)

## Paired controller replay

Each timing cell gives mean / p50 / p95 / p99 in milliseconds. A signed controller replays the recording at microphone speed. Its timer begins after the last captured frame and ends at formatted text, including preview contention, audio preparation, the worker request and formatting. The hardware Stop event and paste dispatch occur outside this benchmark. Each clip ran once per arm in each order. Both tails select the same maximum on the smaller cohorts. Holdout and regression subsets overlap their parent suites.

| Workload | Requests per arm | Comparator | Comparator timing | Daily N8 timing | Paired median saving AB / BA | Exact raw / formatted | Native / direct MLX / MLX after native |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 7 public speech endings | 14 | stock MLX | 108.62 / 107.86 / 140.59 / 140.59 | 88.99 / 92.16 / 103.75 / 103.75 | 17.61 / 16.72 | 14 / 14 | 14 / 0 / 0 |
| 8 public holdouts | 16 | stock MLX | 115.53 / 114.95 / 162.15 / 162.15 | 100.89 / 98.43 / 143.66 / 143.66 | 16.21 / 14.42 | 16 / 16 | 16 / 0 / 0 |
| 4 independent cases within the holdouts | 8 | stock MLX | 138.10 / 132.20 / 162.15 / 162.15 | 126.63 / 126.39 / 143.66 / 143.66 | 14.15 / 10.79 | 8 / 8 | 8 / 0 / 0 |
| 3 short direct-MLX guards | 6 | stock MLX | 122.50 / 102.05 / 173.99 / 173.99 | 127.67 / 108.92 / 185.40 / 185.40 | -10.88 / -2.86 | 6 / 6 | 0 / 6 / 0 |
| 24 frozen clips | 48 | qualified one-pass Rust | 79.13 / 79.29 / 93.52 / 99.78 | 72.86 / 72.14 / 85.05 / 87.94 | 5.57 / 6.54 | 48 / 48 | 48 / 0 / 0 |
| 2 regression guards within the frozen 24 | 4 | qualified one-pass Rust | 83.28 / 83.55 / 88.26 / 88.26 | 75.71 / 74.44 / 82.88 / 82.88 | 9.67 / 5.48 | 4 / 4 | 4 / 0 / 0 |
| 4 retained microphone recordings, 5–15 s | 8 | stock MLX | 137.96 / 140.77 / 170.93 / 170.93 | 122.97 / 124.29 / 155.75 / 155.75 | 17.41 / 13.89 | 8 / 8 | 8 / 0 / 0 |

The public speech endings, holdouts and personal microphones passed both orders. On the supplemental 2–4 s recordings, all six finals went directly to MLX as configured. The 2.069 s case was 11.40 ms slower in one order and 3.83 ms slower in reverse. The maintainer accepted that measured short-recording tradeoff for this laptop. The frozen 24 and both per-recording regression guards also passed in each order. The short-clip exception applies only to the personal rollout.

On the preceding installed worker, 14 genuine 5–15 s dictations took 126.61 ms mean and 127.81 / 173.44 / 173.44 ms p50 / p95 / p99 from Stop to paste dispatch. Seven final routes were attributed to native completion, and seven were unobserved. No field sample for a successor can be inferred from the controller numbers.

On the same four microphones, the separately packaged single-owner prototype reached 113.57 ms mean and 117.30 / 143.56 / 143.56 ms p50 / p95 / p99, eight requests. It finished all eight in Rust with exact raw and formatted text. Its paired median advantage over the daily N8 was 6.06 and 9.79 ms. Its public and frozen release checks were still open at handoff.

## What to carry forward

- A causal pause triggered on three of the four available typical microphones. The candidate finished 24 speculative scores by Stop. Subsequent speech changed the final input in every case. All eight final replays used ordinary full-audio Rust scoring and matched stock. The observed reuse rate was 0/8.
- On the 6.115 s trace a first-use Mamba store shader took 5.714 ms to compile in a fresh worker. The matched repeated repair created zero libraries and zero pipelines. A 2.069 s first-use trace attributed a much larger delay to acoustic preparation extending past Stop and a 389.9 ms first MTP seed. Target-side shader creation accounted for 32.0 ms on that visit. The helper-side observer is staged for resumption.
- On the 16.570 s recording, four visits across two fresh workers preserved the same draft schedule. MLX input materialization before repair took 0.16–0.19 ms and the Rust repair round trip took 33.10–46.31 ms. The earlier 66.80 ms spread did not recur. The [four-visit split](../artifacts/performance/repair-split-dec02/handoff.md) includes the timing of each visit.
- The experimental single-owner profile completed a 300 s recording with 98 native passes in each order and exact text. On the 128 GiB test Mac, the target process alone reached 37.54–37.66 GiB at peak. That establishes duration coverage on this machine.
- The unseeded short CTC proposer saved 32.11 and 31.95 ms by paired median over four 1.38–2.07 s inputs at the resident WAV-to-raw boundary. It used an additional 201 MB of active memory and took 346 ms to load. All 48 measured native replies matched stock. Its signed product port `7843dca` awaits qualification.
- The actual-fit long router `a2f188a` is staged and passed the repository checks. Its signed N8 long-workload comparison and exhaustive prefix validation are pending. The expanded single-owner candidate is `4406618` with worker `deb6e635`. Its release binary comes from a separate empty Cargo target directory. The initial cross-worktree cache reuse was rejected before measuring that package.

## Resume and timing

Run the signed single-owner candidate with the already exact unseeded CTC proposer on seven short clips and the 8.950 s regression guard in both orders. Compare to the installed continuation and stock, include startup and peak memory, and only then repeat the typical public cohorts and frozen suite. This tests whether the faster profile on four microphones can also cover the short recordings that slowed down.

The machine-local [campaign index](../artifacts/performance/five-hour-dec02/index.json), [paired public results](../artifacts/performance/five-hour-dec02/production-install/n8-daily/public/progress.json), [microphone comparison](../artifacts/performance/five-hour-dec02/n8-private-transfer/decision.json) and [experiment ledger](../artifacts/performance/five-hour-dec02/closeout-metrics.json) retain the detailed receipts. The app's opt-in recording folder is a ten-file sliding window. Personal benchmark receipts contain hashes, timing, and route metadata. The temporary recording leases were released after the paired microphone replay. Re-enroll the current rolling files on resumption. The pinned daily candidate is `e7694fe75e4efb63ad138dd8987c4b638b6f241d` with worker SHA-256 `80e343958bd98d80429890c977c796a2dd2c5e55d5ad6b50e7b14eaa0fc1762b`. The qualified frozen control uses the mapped-FC1 one-pass worker and its original controller.

Use the [continuous hill-climbing skill](../.agents/skills/continuous-hill-climbing/SKILL.md) and its shared GPU scheduler. On the campaign Mac, the short CTC product source is preserved in `artifacts/performance/five-hour-dec02/production-short-ctc-unseeded/source.bundle`. Inspect it with `git bundle list-heads` before resuming. The corrected replay harness in `4ed218b` retains just the accepted rows after a rejected draft.

The ordinary experiment ledger records 48 advance, 82 drop, 15 inconclusive. Qualification records include 11 advance, 9 drop, 5 inconclusive. For decisive ordinary experiments, active ECT p50 / p95 was 228.2 / 915.0 s and elapsed ECT was 662.4 / 1939.5 s. Across 283 completed GPU waits, queue time was 407.5 / 696.2 s at p50 / p95. Queue depth was zero at closure. The gap between ordinary hypothesis selections was 53.3 / 181.2 s at p50 / p95. Through the final qualification decision the campaign produced 40.19 decisive ordinary experiments per elapsed hour.

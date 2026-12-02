# Rust/Metal screen cutoff trial on the M5 Max

**Use 15 seconds as the decision target for these resident screens, with the 60 s hard backstop.** 2 candidates advanced, 8 dropped, and 10 stayed inconclusive across 20 consecutive built changes. The actual screens occupied **273.32 s**. The whole queue took 303.13 s from the first supervisor start to the last cleanup, including transitions and builds. Nemo used NVIDIA Nemotron 3.5 Transcribe 30B-A4B on the 128 GiB M5 Max with pinned MLX 0.32.4.

## What a shorter screen would have changed

| Ceiling | Full decisions matched | False drops of advances | Screen time | Time saved under trial policy | Possible full follow-ups | Net time saved with those follow-ups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 15 s | 20/20 | 0 | 272.39 s | 0.93 s | 3 (45.93 s) | -45.00 s |
| 20 s | 20/20 | 0 | 273.32 s | 0.00 s | 0 (0.00 s) | +0.00 s |
| 30 s | 20/20 | 0 | 273.32 s | 0.00 s | 0 (0.00 s) | +0.00 s |
| 60 s | 20/20 | 0 | 273.32 s | 0.00 s | 0 (0.00 s) | +0.00 s |

Each screen ran once to its planned stopping point under the 60 s supervisor. The shorter cutoffs use only comparisons available at the time, reserving two seconds to shut down an unfinished run. A screen that finished sooner contributes its actual elapsed time. The trial accepts an inconclusive result with no automatic rerun. The last two columns price rerunning every truncated, inconclusive screen at its measured full-run cost.

Only candidates 07, 13 and 14 exceeded 15 s. All 20 finished within 20 s.

All three truncated screens stayed inconclusive in the full run. Under the trial policy the projected saving is 0.34%. A single full follow-up would cost more than the entire saving.

17/20 screens actually finished by 15 s. A literal 15 s setting on the current hard supervisor begins shutdown at 13 s. 15/20 full runs continued past that point. All 20 full decisions also reproduce using only evidence available by 13.000 s for every candidate. A cooperative stop can act on those observations and retire the workers. Changing the raw hard deadline alone would interrupt the unfinished runs and return timeout.

## Candidate decisions

Each built candidate ran against the last worker that advanced. Each screen loaded both workers, performed one warmup per recording and arm order, then took up to eight measured pairs per recording and order. Three consecutive matching decisive verdicts ended a screen early, starting at five measured pairs per recording and order. All pairs were timestamped after both replies and their quality checks. The shortest cutoff needed to agree with at least 19 of 20 full decisions, drop zero full advances, and save time including follow-ups.

After three pairs per recording and order, advance required an affected median gain strictly above 0.50 ms in both orders with at least two-thirds positive pairs in each. Each guard median could slow by at most 0.50 ms. A median regression greater than 0.50 ms with at least two-thirds negative pairs in both orders of either recording triggered a drop. A verified candidate-only mismatch in target IDs, hidden state or text also triggered a drop. Other outcomes stayed inconclusive.

Latencies below are paired median savings in milliseconds, shown as control-first / candidate-first. Positive values favor the candidate. Each measured pair compared both Rust workers on the same pinned first-score input. The affected recording was 11.390 s (237 rows, 31 heads). The guard was 9.310 s (214 rows, 34 heads).

| Candidate | Affected saving | Guard saving | Actual time | 15 s | 20 s | 30 s | Full (60 s) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| 01 · Mapped input to routed FC1 | +2.36 / +2.12 | +2.31 / +1.94 | 12.17 s | advance | advance | advance | advance |
| 02 · Stable SIMD expert bucket | +0.95 / +1.39 | +1.10 / +1.08 | 13.41 s | advance | advance | advance | advance |
| 03 · Share normalized router and shared-projection input | -0.00 / +0.20 | -0.08 / -0.09 | 14.39 s | inconclusive | inconclusive | inconclusive | inconclusive |
| 04 · Fuse shared-up scale and squared ReLU | +0.21 / +0.06 | -0.40 / -0.50 | 14.98 s | inconclusive | inconclusive | inconclusive | inconclusive |
| 05 · Fuse shared-down scale into precise combine | +0.13 / +0.07 | -0.03 / +0.03 | 14.24 s | inconclusive | inconclusive | inconclusive | inconclusive |
| 06 · Launch shared-down with routed preparation | -1.15 / -0.96 | -0.61 / -1.10 | 12.38 s | drop | drop | drop | drop |
| 07 · Select top-six router experts in four SIMD subgroups | +1.44 / +1.23 | +2.01 / -1.03 | 15.77 s | inconclusive | inconclusive | inconclusive | inconclusive |
| 08 · Launch layer zero early, then encode eight-block groups | -1.15 / -0.88 | -1.17 / -1.02 | 12.18 s | drop | drop | drop | drop |
| 09 · Remove the redundant barrier in each full-row RMS norm | -0.94 / -0.14 | -0.46 / -0.04 | 14.22 s | inconclusive | inconclusive | inconclusive | inconclusive |
| 10 · Share Mamba scan coefficients across adjacent channels | +0.15 / +0.98 | +0.43 / +0.62 | 14.14 s | inconclusive | inconclusive | inconclusive | inconclusive |
| 11 · Keep transient Mamba activation buffers GPU-private | -0.52 / +0.09 | -0.58 / +0.30 | 14.11 s | inconclusive | inconclusive | inconclusive | inconclusive |
| 12 · Vectorize aligned BF16 traffic in the Mamba output gate | -0.19 / +0.86 | -0.60 / +0.01 | 14.51 s | inconclusive | inconclusive | inconclusive | inconclusive |
| 13 · Share overlapping Mamba convolution taps across two time positions | -0.22 / -0.29 | -0.52 / +0.44 | 15.07 s | inconclusive | inconclusive | inconclusive | inconclusive |
| 14 · Reuse one tracked full-row norm workspace across layers | -0.34 / +0.37 | -0.73 / +0.26 | 15.09 s | inconclusive | inconclusive | inconclusive | inconclusive |
| 15 · Share duplicate FP8 scale decodes within a SIMD group | -13.59 / -14.02 | -14.09 / -16.59 | 14.60 s | drop | drop | drop | drop |
| 16 · Assign all four FC2 SIMD groups across output columns | — / — | — / — | 9.14 s | drop | drop | drop | drop |
| 17 · Vectorize FP4 fragment unpack and BF16 conversion | -1.52 / -1.72 | -2.20 / -1.45 | 13.31 s | drop | drop | drop | drop |
| 18 · Share 32-bit FC1 packed-weight loads across paired lanes | -2.67 / -2.58 | -2.81 / -2.56 | 12.74 s | drop | drop | drop | drop |
| 19 · Widen prepared FC2 output tiles to 128 columns | -17.53 / -18.08 | -18.92 / -19.65 | 13.84 s | drop | drop | drop | drop |
| 20 · Interleave expert projection groups across four row tiles | -0.95 / -1.18 | -0.83 / -0.91 | 13.03 s | drop | drop | drop | drop |

## Exactness and scope

Across 576 complete warm or measured pairs, both arms returned the expected target IDs through EOS, normalized BF16 state, raw text and formatted text. The token sequences decode to the separately recorded ordinary stock MLX transcripts in both archived visit orders.
Candidate 16 also returned the expected target IDs, raw text and formatted text on its affected warmup. Its normalized BF16 hidden state differed, which triggered the early drop before timed comparisons.
All 20 supervisors exited successfully and recorded retirement of both resident workers.
Both transcripts were checked repeatedly on two distinct frozen recordings. All candidates changed worker implementation or execution settings and have pinned binary identities. The timed interval here is one resident native target score and its reply. Paced controller replay measures Stop to formatted text. The live app also includes paste dispatch.

## Seed and combined qualification

The controller replayed 18 public recordings under each arm in both orders. The 5–15 s summary includes seven speech endings and eight separate holdouts. Three shorter recordings per arm and order contribute to the exactness and route counts. Each cohort had to save more than 0.50 ms in paired median Stop-to-formatted-text latency in each order and hold or improve p95 and p99. With these sample sizes p95 and p99 both give the slowest observed request.

The mapped-FC1 seed alone saved +4.89 / +4.78 ms in the two speech-ending orders and +6.41 / +2.53 ms on holdouts. It missed the forward speech-ending tail gate. Its stock comparison applies to the seed only.

The combined worker applies stable SIMD expert grouping to the mapped FC1 seed. The two winning revisions and their pinned worker digests support bisection. [Mapped FC1 revision](https://github.com/nu-sync/nemo/commit/d6f52790c5171e257c90f5b62bbef850e6f24220) · [Stable SIMD revision](https://github.com/nu-sync/nemo/commit/7f59fd9d1482b7fcf425809b330e1970423682e1) · [Build and bisection instructions](README.md#bisect-the-resident-full-decode-screen).

It matched stock raw and formatted text on all 36 comparisons. Across 36 Rust requests, 30 reached native EOS.

| 5–15 s cohort | Requests per arm | Stock p50 / p95 / p99 | Combined Rust p50 / p95 / p99 | Paired saving forward / reverse | Both orders pass |
| --- | ---: | ---: | ---: | ---: | --- |
| Speech endings | 14 | 106.30 / 143.80 / 143.80 ms | 102.16 / 156.60 / 156.60 ms | +5.08 / +3.57 ms | No |
| Independent holdouts | 16 | 111.66 / 157.74 / 157.74 ms | 100.24 / 153.07 / 153.07 ms | +1.68 / +1.27 ms | Yes |

The 6.115 s incident recording set the combined forward speech-ending tail. Stock took 136.41 ms and the combined worker took 156.60 ms. In both orders Rust accepted all 13 initial draft tokens and continued because the transcript had not yet ended. It then accepted four more tokens and reached EOS. The first score took 60.17 / 60.35 ms forward / reverse. The second took 64.63 / 22.27 ms. That second score was the first native continuation in the forward process.

Two fresh processes each replayed that same recording twice. All four outputs matched stock. Both processes changed their token schedule between repeats. The 13/13 then 4/4 schedule took 26.46 ms on the second score when it occurred first in a fresh process and 22.60 ms after an earlier request in the other process. The 64.63 ms delay did not recur. These four visits leave its cause unresolved.

Keep the combined worker experimental. The comparison with the qualified Rust engine on 24 frozen recordings and its field guards requires both cohorts to pass in both orders.

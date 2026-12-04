# Keeping the draft current between 10 and 12 seconds

On the original schedule, continuous speech could go from 10 to 12 seconds
without another draft. At 11.4 seconds, for example, the most recent draft
could be missing the last 1.4 seconds of speech. All four slow recordings in the
5–15 second benchmark ended between 10.57 and 12.00 seconds.

Nemo Fast now tries a preview at **10.25, 10.75, 11.25 and 11.75 seconds**.
Busy slots can still be skipped. The quiet gate, the refresh at 12 seconds
and the checks at Stop stay in place. A newer draft can pass the existing
ending checks and save a final scoring pass.

## How long did Stop take?

On an Apple M5 Max on AC power, we replayed the same public recordings at
speaking speed with the packed Nemo Fast engine. Both arms used the same
Nemotron 3.5 Transcribe 30B-A4B model. The control used the schedule in
`d13e81a`. We copied the same packaged app and changed only the preview
schedule in the bundled helper.

Each empirical cumulative distribution function (eCDF) shows the share
finished by the time on the horizontal axis. At 50 ms, read up the dashed
vertical line. The clock ends when formatted text is ready. Clipboard,
paste dispatch and visible insertion take additional time.

![By 50 ms, 20 of 24 typical clips had finished before the change and all 24 had finished afterward.](typical.svg)

| Workload | Requests per arm | Before p50 / p95 / p99 (ms) | After p50 / p95 / p99 (ms) | Above 50 ms |
| --- | ---: | ---: | ---: | ---: |
| 5–15 s | 24 | 23.44 / 109.58 / 121.47 | 24.92 / 30.16 / 31.73 | 4 → 0 |
| Under 5 s | 8 | 19.51 / 30.38 / 30.38 | 18.81 / 28.03 / 28.03 | 0 → 0 |
| Over 15 s | 6 | 31.42 / 74.93 / 74.93 | 31.02 / 78.16 / 78.16 | 1 → 1 |

Each clip counts once. The typical median rose 1.48 ms. With 24 observations,
nearest-rank p95 is the second slowest request and p99 is the slowest.
The full control ran earlier, so small differences can include run-to-run
variation. Sixteen typical clips ended before the first extra slot.

**Accuracy.** All 38 raw transcripts and all 38 formatted transcripts
matched exactly. Both schedules made 5 word errors in 962 reference words
(0.52%). The ending checks are approximate. Unseen speech can still change
which draft is accepted.

## What happened to the four misses?

| Recording | Duration | Before | After | How the new draft finished |
| --- | ---: | ---: | ---: | --- |
| Recipe | 10.57 s | 74.88 ms | 27.29 ms | Matching final words |
| Field report | 10.87 s | 86.66 ms | 30.16 ms | Matching final words |
| Library proposal | 11.39 s | 109.58 ms | 19.28 ms | Stable draft with no further detected speech |
| Customer feedback | 12.00 s | 121.47 ms | 28.76 ms | Matching final words |

All four needed final scoring on the original schedule. We replayed those
same four clips twice more per arm, first after/before and then before/after.
Every original request took at least 78.8 ms. Every new request finished
within 28.7 ms. All eight pairs matched on both forms of text. These selected
repeats stay separate from the 24-clip distribution.

![Eight paired replays of the four slow clips. The two distributions do not overlap.](repeat.svg)

**Cost.** Across the two repeat visits per arm, sampled helper energy rose
from 28.16 to 31.22 J (+10.8%). Preview work on the eight affected requests
rose from 29.87 to 31.98 seconds. Across the full benchmark, sampled helper
energy rose from 104.97 to 109.96 J (+4.7%) and peak footprint stayed near
28.5 GB. Energy includes matched warmups and repeated short clips. These are
process estimates on AC power. Battery impact remains unmeasured.

## Short and long recordings

The short clips end before the schedule changes. Their spread gives some
context for timing variation. The same 26.59-second recording exceeded
50 ms in both arms. Its initial slowdown reversed on a second pair in the
opposite order (82.62 ms before, 81.96 ms after).

![Eight short recordings on each schedule. All finished by 50 ms.](short.svg)

![Six long recordings on each schedule. Five finished by 50 ms.](long.svg)

## Reproduce the figures and replay

[Paired timings](timings.csv) contain the public clip IDs, timings and ending
decisions. The first three workloads use one observation per clip per arm.
For the repeat workload, visit 1 ran the new schedule first and visit 2 ran
the original first. From the repository root, regenerate the charts with

```sh
uv run --no-project docs/preview-timing/plot.py
```

For a fresh comparison, package the parent revision and this change in
separate checkouts with `cargo xtask package`. Use the same prepared model
store on the M5 Max. Set `BEFORE` and `AFTER` to the absolute paths of the
two resulting app bundles. This runs the public workload once per arm,
without retained recordings.

```sh
models="$HOME/Library/Application Support/Nemo/models"
guard=.agents/skills/continuous-hill-climbing/scripts/while_idle.py
for arm in before after; do
  app="$BEFORE"
  if [ "$arm" = after ]; then app="$AFTER"; fi
  uv run --no-project "$guard" checkpoint --reason qualification --seconds 900 -- \
    uv run --no-project scripts/benchmark-nemo-fast.py "$app" "$models" \
    "$arm.json" --projections packed || exit 1
done
```

Compare `visits[0].rows` by audio hash, including both text hashes, errors,
decision and milliseconds. Use fresh output names. Discard interrupted
visits and repeat with the order reversed.

The published runs split the same workload into shorter visits so ordinary
dictation could interrupt them. Each visit used a fresh helper and started
with short-01 as warmup and again as the first measured clip. We counted
only the first measured short-01 per arm. The remaining batches in
[public workload](../../benchmarks/speech/stop-workload.json) order were typical
01–06, 07–11, 12–15, 16–19, 20–22, 23–24, short 02–08 and long 01–02,
03–04, 05–06. The selected repeats used typical 17–20 together. All counted
requests streamed. We discarded visits interrupted by live dictation or
failed startup and reran them. The command above uses fewer warmups,
so its energy total covers a different interval.

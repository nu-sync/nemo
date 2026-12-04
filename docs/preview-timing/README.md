# Keeping the draft current between 10 and 12 seconds

Nemo Fast drafts the transcript while you speak. On the original schedule,
it could go from 10 to 12 seconds of continuous speech without updating
that draft. All four recordings that took over 50 ms in the 5–15 second
benchmark ended between 10.57 and 12.00 seconds. Each needed an extra
scoring pass after Stop.

Nemo Fast now tries to update the draft at **10.25, 10.75, 11.25 and
11.75 seconds**. If the newer draft passes the same ending checks, Nemo
can skip that extra pass. The model, pause handling and 12-second refresh
stay in place. Nemo can still skip a preview when busy.

![Nemo can update the draft every 250 ms before 10 seconds and every 500 ms after the 12-second refresh. The new schedule adds four chances during the old two-second gap.](schedule.svg)

## How long did Stop take?

![Stop latency by recording time for 24 paired replays. The four slow replays improved by 48–93 ms.](latency-by-recording-time.svg)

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

## What changes at 15, 20, 30 and 45 seconds?

**The same five of eight clips finished within 50 ms on both schedules.**
After 12 seconds, both schedules offer a preview every 500 ms during
continuous speech. The four extra previews occur once, between 10
and 12 seconds. By Stop, both schedules made the same decision on each clip.

![Before and after on eight clips. Both schedules accepted five drafts within 35 ms. One 29-second clip and both 45-second clips needed scoring and took 92 to 149 ms.](durations.svg)

- **Around 15 and 20 seconds**, all four drafts passed the final-word check.
  Every wait was under 35 ms.
- **Around 30 seconds**, the ending mattered. On the new schedule the
  29.85-second river clip took 28.36 ms because Nemo accepted the draft.
  The slightly shorter library clip needed scoring and took 91.66 ms.
  Both followed the same paths before the change.
- **Around 45 seconds**, both clips needed scoring. The recipe got 8.62 ms
  faster and the design review got 4.14 ms slower. Both stayed above 50 ms.

We replayed two public clips near each duration, once per schedule on the
same M5 Max. Set A ran before then after. Set B used different clips and
reversed the order. These individual timings cannot establish a change
in p95 or p99 at any of these lengths.

**Accuracy and cost.** Raw and formatted text matched in all eight pairs.
Both schedules made one word error in 577 reference words (0.17%). Each
clip received four extra preview updates. Total preview work rose from
60.85 to 63.43 seconds across the eight clips. Sampled helper energy rose
from 82.70 to 89.73 J (+8.5%) across the two visits per schedule, including
the same warmups and short anchors. Peak footprint was about 29.4 GB on
both schedules. All eight clips streamed on both schedules.

## Reproduce the figures and replay

[Paired timings](timings.csv) contain the public clip IDs, timings and ending
decisions. The first three workloads use one observation per clip per arm.
For the repeat workload, visit 1 ran the new schedule first and visit 2 ran
the original first. Run this command from the repository root to regenerate
the two latency charts and four eCDFs.

```sh
uv run --no-project docs/preview-timing/plot.py
```

For a fresh comparison, package the baseline (`d13e81a`) and this change in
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

### Replay the duration comparison

Use the same two bundles and model store as above. Run each visit separately
so the idle guard can discard a visit if you dictate. Use a fresh output name
when retrying. Only count visits that exit successfully.

```sh
lengths() {
  uv run --no-project "$guard" checkpoint --reason qualification --seconds 180 -- \
    uv run --no-project scripts/benchmark-nemo-fast-lengths.py "$1" "$models" "$2" "$3"
}
lengths "$BEFORE" a a-before.json
lengths "$AFTER"  a a-after.json
lengths "$AFTER"  b b-after.json
lengths "$BEFORE" b b-before.json
```

Each visit starts a fresh helper. Exclude the warmup and the repeated short
anchor. Pair the four remaining `rows` in each set by `audio_sha256`. Compare
`ms`, `decision`, the `text` and `formatted` hashes, and `errors` against the
reference. The [per-clip results](durations.csv) include both timings,
preview counts and time spent on previews during recording.

Six inputs come from the [standard](../../benchmarks/speech/stop-workload.json)
and [extended](../../benchmarks/speech/long-stop-workload.json) workloads.
The two longer excerpts use the same public synthetic speech and existing
pause boundaries. The recipe runs from the start through the end of
`long-02-recipe`. The design review runs from the start of
`typical-13-design-review` to the end of its source. Their references come
from the corresponding portions of the synthesis scripts. The replay
checks the captured audio hash for every clip.

Two clips also appear in the original workload and some excerpts share
source audio. Keep these visits separate from the original distributions.

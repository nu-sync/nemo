# Quiet previews in Nemo Fast

This experimental setting reduces work while you pause to think. The timer
and microphone stay live. Once the draft catches up, the pill says Listening.
Speaking again brings back normal draft updates. Stop always receives the
entire recording, including quiet speech and any audio that arrived too late
for a preview.

[Why we deferred Silero and lower preview thresholds](preview-detection.md) covers the speech, noise and latency comparisons.

To try it in a build containing this change, quit Nemo and set
`quiet_previews = true` at the top level of
`~/Library/Application Support/Nemo/config.toml`, before any table headings.
Reopen Nemo with bundled Fast selected. Remove the line and reopen to return
to the original schedule. Custom helpers and other engines are unaffected.

## How it works

1. The [scheduler](../scripts/nemo_fast/live.py) measures short windows of
   microphone level against the recent noise floor. It favors extra work on
   uncertain loud input. This cheap estimate can miss soft speech or react
   to nearby sounds. It only controls speculative work.
2. After speech, allow a draft with at least 350 ms of trailing context.
   Keep showing the latest draft during the pause. A new burst of speech can
   wake the worker on the next chunk after the initial one-second minimum.
   There is only one worker and no queue of stale previews.
3. During quiet stretches, advance sample conversion every half second.
   After detected speech, refresh the model state roughly every two seconds
   so Stop has less catching up to do. A refresh can revise the displayed draft
   while the pill says Listening.
4. [Finalization](../scripts/nemo_fast/rolling.py) still uses the normal Fast
   ending checks. The last decoded sample position stays separate from the
   conversion position, so conversion alone cannot mark later words as checked.
   Changing when predictions are made can still change the final answer.

![In the synthetic regression test, the draft now shows the soft ending after a quiet refresh and before Stop.](images/quiet-refresh-draft.svg)

## Evidence from December 4, 2026

The [paired measurements and panel observations](quiet-previews-results.json)
keep each revision and power source separate. Each arm used the same model
and clip. The rows below exclude pairs in which the installed app was busy
within a second of replay or another helper overlapped. The file retains those
pairs. The status monitor sampled about once per second and can miss short
interruptions. Sample sizes are small. In every group, nearest-rank p95 and
p99 are simply the slowest observation.

### Final scheduler on AC

**Keep this opt-in.** It met the numerical targets on the small speech set under the original scorer.
There is a repeatable cost on longer input and too little evidence to claim
equal tail latency or general accuracy. The app default remains unchanged.

| Measure | Original | Quiet previews |
| --- | ---: | ---: |
| Worker time across seven pauses | 9.14 s | 2.52 s (72.4% less) |
| Helper energy during those pauses | 9.82 J | 2.07 J (78.9% less) |
| Helper energy across all eight recordings | 44.52 J | 33.30 J |
| Busy samples after the first 1.5 seconds of each pause | 421 | 0 |
| Median helper Stop to text | 27.6 ms | 32.7 ms |
| Slowest helper Stop to text (also sample p95 and p99) | 92.2 ms | 84.0 ms |
| Word errors | 0 / 262 | 0 / 262 |

All eight speech pairs in `ac4`, `ac5` and `ac3c` had identical raw output
hashes. These are variations on a few public recordings, including quieter
speech, added noise, a short phrase after a pause and uninterrupted speech.
One short resumed phrase reached the final text before a changed draft was
visible in either arm. The final run has no paired battery measurement.

The average saving hides variation. In the mid-sentence case the worker saved
31%. On the 30-second project recording followed by a five-second pause it
saved 83%, but Stop rose from 22.3 to 39.7 ms. Encoding alone rose from
17.3 to 33.5 ms. The latest model update was a second further behind the
recording. Soft speech also added 12.9 ms in one pair. A useful next test
would advance just the acoustic state more frequently during pauses. Check
release times across different points in the refresh cycle, real room noise,
held-out word errors and actual paste dispatch before changing the default.

### Earlier rounds

| Paired speech replays | Reference words per arm | Pause worker saving | Median Stop, control → quiet | Slowest Stop, control → quiet |
| --- | ---: | ---: | ---: | ---: |
| Battery, first implementation, 5 clean pairs | 103 | 75.9% | 24.0 → 27.7 ms | 73.8 → 70.0 ms |
| AC, before the timing fix, 9 clean pairs | 260 | 71.8% | 23.6 → 28.8 ms | 38.3 → 36.5 ms |

Both arms returned identical text with zero word errors in those groups.
The battery worker calculation covers four pauses. One continuous clip had
no pause. Including three overlapping battery pairs gives 76.0% savings and
zero errors across 150 reference words per arm. One clean two-second pause
added 13.1 ms at Stop. On AC, the 30-second speech fixture with five seconds
of trailing silence added 13.9 ms. After leading silence the first changed
draft took 400 ms versus 200 ms. A changed draft can still be incomplete.

The first battery runs used the earlier app base. Source hashes identify the
end of that round. The original control's
half-second preparation indicator was restored during development. That
display detail precedes the measured pauses. An AC run on that base stopped
when another verification began. Its completed pairs and unmatched arm remain
under `ac1`. A later launch stopped during loading and yielded no pair.
The newer base includes Nemo's Stop tracing and recovery changes. A separate
verification interrupted the final long-pause repeat. Its unpaired arm is
preserved in `ac4` and excluded from paired results. The remaining time went
to repeating the longer speech fixture, which had the largest earlier delay.

The nine AC pairs exposed a visible delay. Speech that ended at ten seconds
could leave the last draft waiting until the regular twelve-second slot.
The spinner came back for 16 samples during the pause. The final
scheduler takes that trailing update as soon as it has enough context.

### Why keep the occasional refresh?

In an initial diagnostic with concurrent activity, suppressing all pause work
left 24 ms of conversion for Stop. Moving conversion forward helped. In a
separate uncontended five-second pause test, conversion alone cut worker time
from 1,490 to 158 ms, but Stop grew from 16 to 34 ms. The encoder still had
to catch up. The two-second refresh trades some of that saving for fresher
predictions. An earlier interrupted attempt produced no complete pair.

### What the app showed

In the first packaged offscreen replay of the lunch clip followed by five seconds of
silence, both settings returned the reference exactly. With the original schedule
the indicator stayed busy from 0.51 s through Stop. With quiet previews it
was busy from 0.99 to 5.98 s and stayed on Listening for the last four seconds.
Model updates fell from 36 to 20. Stop to returned text was 16.0 and 21.9 ms,
respectively. This single replay checks the UI and helper wiring. It did not
touch the microphone, clipboard or paste target.

The rebuilt app on the newer base showed the same behavior. These are actual
panel frames at the end of the same five-second pause.

| Original schedule | Quiet previews |
| --- | --- |
| ![Updating at Stop](images/quiet-preview-control.png) | ![Listening at Stop](images/quiet-preview-listening.png) |

Both returned the reference. Stop to text took 24.7 and 31.3 ms respectively.
A separate 2.30-second pause placed Stop inside a hidden refresh. The worker
noticed Stop after 19.2 ms. Final work started 19.7 ms after the request and
the app returned the exact text in 40.4 ms. Interrupting a refresh can still
cost time. A quiet indicator means the draft has settled, even when the helper
is maintaining its internal state.

The final packaged mid-sentence check inserted five seconds of silence ten
seconds into the public weekend recording. Across 653 frames, the indicator
settled at 11.08 s, stayed on Listening through the pause and resumed at
15.05 s. The final transcript matched the reference. Stop to text took 27.8 ms.
The corresponding helper pair returned the first changed draft 1.2 seconds
after speech resumed in both arms.

### Silence without speech

The helper was tested directly with two zero-reference inputs. They have no
WER denominator. They are excluded from speech latency too and reported
separately here.

* Digital zeros produced spurious text in both direct helper calls. The quiet
  helper had no prediction to reuse and took 190 ms versus 21 ms. In the
  packaged quiet replay Nemo rejected the silent waveform before final inference
  and returned no text, as intended.
* On five seconds of seeded white noise alone the direct control returned
  invented Russian words. Quiet returned an empty string. Worker time fell
  from 1,446 to 517 ms, but Stop took 207 ms versus 26 ms because the quiet
  helper fell back to whole-recording inference.
* In the **packaged noise-only replay both settings returned invented Russian
  words**. The microphone peak check accepts audible noise. The draft scheduler
  cannot reliably decide whether to discard a recording. Before promotion,
  evaluate a separate final speech check against noise, whispers and short
  utterances. Keep the complete audio available for uncertain cases.

The original English word counter missed the Russian text. Raw hashes and
the empty-reference check caught it. The evidence preserves the original
counts and marks any nonempty output as a false positive on these cases.
The runner now also counts Unicode words and tests this failure explicitly.

## Reproduce

Use a Mac with the managed model installed, ffmpeg, uv and a quiet GPU.
Start from the repository root. Use a fresh output filename for each run.
The screen has a 60-second wall limit. The longer qualification plays PCM
in real time because work that finishes before Stop is what matters here.

```sh
uv sync --locked --script scripts/nemo-fast.py
py=$(uv python find --script scripts/nemo-fast.py)
model="$HOME/Library/Application Support/Nemo/models/40d4c323933d0a324ed9ab3f2112942903c7c1d5"
mkdir -p artifacts
"$py" -B scripts/benchmark-quiet.py "$model" artifacts/quiet-screen.jsonl tail5
uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 405 -- \
  "$py" -B scripts/benchmark-quiet.py "$model" artifacts/quiet-long.jsonl \
  tail0.5 tail2 tail5 tail10 tail30 noise soft late soft-resume continuous silent
uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 365 -- \
  "$py" -B scripts/benchmark-quiet.py "$model" artifacts/quiet-varied.jsonl \
  tail30 tail10 tail5 tail2.5 tail4.55 leading mid-sentence garden project --reverse
uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 150 -- \
  "$py" -B scripts/benchmark-quiet.py "$model" artifacts/quiet-extra.jsonl \
  room late soft-resume continuous noise tail2 soft
uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 205 -- \
  "$py" -B scripts/benchmark-quiet.py "$model" artifacts/quiet-recheck.jsonl \
  mid-sentence tail30 project
```

The [runner](../scripts/benchmark-quiet.py) holds weights in memory, alternates
arm order, and feeds the same 48 kHz PCM in 50 ms chunks. It records input
and raw output hashes. The archived speech WER used lowercased ASCII letters,
digits and apostrophes against the public references. Raw output hashes
independently check parity between the two schedules. Repeated fixtures
count repeatedly. Noise is deterministic white noise. Soft speech is attenuated
by roughly 24 dB. Neither represents every microphone or room.

Pause work counts elapsed preview worker time overlapping the inserted pause,
including resampling. It is a proxy for compute. Process joules come from macOS
`ri_energy_nj` and can be noisy. They exclude the rest of the system. Neither
measure predicts a percentage gain in battery life. The spinner count in the
helper report approximates the display grace period after the first 1.5 seconds
of each pause. Only the packaged frame check observes the actual UI.

The predeclared targets were at least 70% less worker time across pauses of
two seconds or longer, unchanged text and at most 10 ms extra median or 20 ms
extra p95 at Stop. Stop here runs from submitting the final PCM to the helper
returning text. Paste dispatch and visible insertion need separate app tests.

### Check the recording pill without touching the desktop

Use a temporary data directory and a preview-tools build. This reads a public
fixture and writes offscreen frames. Compare `frames.tsv` and the printed final
text. Run again in a fresh directory with the setting disabled for the control.
Use `pad_dur=2.30` to try interrupting the first hidden refresh. Confirm the
overlap in `inference.log` because scheduling varies.

```sh
tmp=$(mktemp -d)
app="$tmp/Nemo.app"
cargo xtask package --preview-tools --output "$app"
mkdir "$tmp/profile"
ln -s "$HOME/Library/Application Support/Nemo/models" "$tmp/profile/models"
printf 'backend = "mlx-audio"\nnemo_fast = true\nquiet_previews = true\n' >"$tmp/profile/config.toml"
ffmpeg -v error -i benchmarks/speech/audio/005s-lunch.flac -af apad=pad_dur=5 \
  -ar 48000 -ac 1 -c:a pcm_s16le "$tmp/pause.wav"
NEMO_APP_PATH="$app" NEMO_DATA_DIR="$tmp/profile" \
  uv run --no-project scripts/frontier_budget.py screen -- \
  "$app/Contents/MacOS/nemo" preview-dictation --wav "$tmp/pause.wav" --frames "$tmp/frames"
```

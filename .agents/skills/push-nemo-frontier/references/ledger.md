# Frontier ledger

What has been tried on the way to 50 ms. Add a row for every idea, kept or
dropped. Numbers are from the M5 Max; `docs/performance.md` has the detail.

## Where things stand (2026-11-29)

| Step, typical 5–15 s recording | Time |
| --- | ---: |
| Build the recording | under 1 ms |
| Wait for the worker, paste | about 2 ms |
| Request, real-time benchmark | 120 ms median, 180 ms p95 |
| Budget for the request | 47 ms |

A request is one verification pass over the audio and the hint (86–126 ms,
growing with positions), about 20 ms of audio encoding, and about 22 ms for
each extra decode round. One pass reads about 18.7 GB of weights, which takes
at least 37 ms at this Mac's memory bandwidth. Reaching 47 ms means doing less
than one full pass at Stop, not doing the pass faster.

## Shipped

| Idea | Result |
| --- | --- |
| Previews every second up to 16 s | Request −14.4% in real time |
| Send the recording before closing the microphone | −19 ms per dictation |
| WAV written in one pass | 0.97 → 0.05 ms for 10 s |
| Recording read from memory in the helper | About 0.5 ms |
| Hold the GPU at top frequency until Stop | Request −9.4%, −16.3% under 2 s |
| Residency refresh at 1 s, one wired limit | Up to −46% after long idle |
| Stay loaded while the person is present; reload on return | Targets 29 of 34 cold starts in a week |
| Discarding a recording keeps the load | Targets 2 of 34 |

## Tried and dropped

| Idea | Why it was dropped |
| --- | --- |
| Cache the state of the 56 opening prompt positions | No measurable gain (+0.7%, −4.5% to +6.1%), and it flipped a tie in one transcript |
| Skip draft state when the hint ends the transcript | Screen showed −1.8%, bracketed run showed no difference |
| Reuse a preview's decoder state | The audio encoder is not causal: every embedding changes as audio grows |
| Two warm streams at once | Each request about six times slower |
| GPU pulses every 100–200 ms, or half and fifth duty | Do not hold the top frequency; only back-to-back work does |
| Unconditional GPU wake at Stop | 10% slower: it queued ahead of the request |
| Pausing previews near Stop | No gain |
| Longer benchmark budgets | Heat the machine until macOS caps the GPU |

## Open leads

| Lead | What is known | What it needs |
| --- | --- | --- |
| A preview at the last pause in speech | −24% when it finishes before Stop; takes about 243 ms | `trailing_quiet_ms` from the field to see how often Stop comes late enough |
| Answer with the transcript made at the pause | Nothing runs at Stop; matched 34 of 38 clips, one wrong word | The maintainer's decision: it changes transcripts |
| Verify less at Stop | The pass re-checks audio a preview already checked | A way around the non-causal encoder, such as a bounded-context or chunked encoder |
| Cancel during transcription stops a load in progress | 2 dictations in a week | A cancel that does not hold the hotkey while the load finishes |
| First input after an absence is the hotkey | Starts cold; frequency unknown | `warm_start_rate` from a week on the new build |
| Field requests run slower than the benchmark's | 193 ms against 157 ms on the same build | An explanation: other apps on the GPU, hint quality, or recording mix |
| Battery cost of the hold and the refresh | About 9 W while recording; a day is unmeasured | A battery-powered series |
| The Rust test binary crashes about 1 run in 15 | SIGSEGV or SIGABRT, not tied to any change | A reproduction |

# Frontier ledger

What has been tried on the way to 50 ms. Numbers are from the M5 Max;
`docs/performance.md` has the detail.

The tables below the budget are rendered from `ideas.jsonl` by
`scripts/frontier.py`. Do not edit them by hand: propose, attach runs and close
ideas with the script, and it rewrites them. Ideas I-001 to I-024 were recorded
before predictions were kept, so they have none.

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

<!-- ideas:start -->

## Shipped

| ID | Idea | Predicted | Result |
| --- | --- | ---: | --- |
| I-001 | Previews every second up to 16 s |  | Request -14.4% in real time (median 157 to 133 ms), no transcript changed |
| I-002 | Send the recording before closing the microphone |  | Finalization 20 ms to under 1 ms: about -19 ms per dictation |
| I-003 | Write the WAV in one pass |  | 0.97 to 0.05 ms for 10 s of audio, bytes identical |
| I-004 | Read the recording from memory in the helper |  | About 0.5 ms, up to 2 ms on a slow write |
| I-005 | Hold the GPU at its top frequency until Stop |  | Request -9.4% in real time (128 to 120 ms), -16.3% under 2 s (cost: about 9 W while a recording is in progress) |
| I-006 | Residency refresh at 1 s and one wired limit |  | Up to -46% on recordings that end more than 2 s after a preview (cost: the helper wakes once a second while loaded) |
| I-007 | Stay loaded while the person is present, and reload on their return |  | Targets 29 of 34 cold starts in a week; reloaded 2.3 s after a simulated return (cost: about 25 GB held while the person is at the Mac) |
| I-008 | Discarding a recording keeps the model load running |  | Targets 2 of 34 cold starts in a week |
| I-017 | A preview at the last pause in speech |  | Controller replay p50/p95/p99 123/210/283 to 106/158/211 ms across 24 typical clips. All 38 raw and formatted transcripts matched the installed controller. Seeded whole-recording prototype used 7.8% less GPU energy on AC. |
| I-025 | Verify pending pause drafts at Stop | 0 ms | On 24 typical clips, baseline-first p95/p99 fell 148.0/181.3 to 139.2/154.1 ms. Candidate-first fell 142.7/180.6 to 139.0/154.3 ms. All 38 raw and formatted transcripts matched in both orders. |

## Tried and dropped

| ID | Idea | Why it was dropped |
| --- | --- | --- |
| I-009 | Cache the state of the 56 opening prompt positions | No measurable gain (+0.7%, -4.5% to +6.1%), and it flipped a tie in one transcript |
| I-010 | Skip draft state when the hint ends the transcript | A screen showed -1.8%; the bracketed run showed no difference |
| I-011 | Reuse a preview's decoder state | The audio encoder is not causal: every embedding changes as the audio grows |
| I-012 | Two warm request streams at once | Each request about six times slower |
| I-013 | GPU pulses every 100-200 ms, or work at half or a fifth of full duty | They do not hold the top frequency; only back-to-back work does |
| I-014 | An unconditional GPU wake at Stop | 10% slower: it queued ahead of the request |
| I-015 | Pausing previews near Stop | No gain |
| I-016 | Longer benchmark budgets for a tighter interval | They heat the machine until macOS caps the GPU; add rounds instead |

## Open

| ID | Idea | Status | What is known | Next |
| --- | --- | --- | --- | --- |
| I-018 | Answer with the transcript made at the pause | proposed | Nothing runs at Stop; it matched 34 of 38 clips, with one wrong word | the maintainer's decision: it changes transcripts |
| I-019 | Verify less at Stop | proposed | The pass re-checks audio a preview already checked | a way around the non-causal encoder, such as a bounded-context or chunked encoder |
| I-020 | Keep a load running through a cancel during transcription | proposed | 2 dictations in a week | a cancel that does not hold the hotkey while the load finishes |
| I-021 | Warm start when the hotkey is the first input after an absence | proposed | It starts cold; how often is unknown | warm_start_rate from a week on the new build |
| I-022 | Explain why field requests run slower than the benchmark's | proposed | 193 ms against 157 ms on the same build | other GPU users, hint quality or the recording mix, told apart |
| I-023 | Measure the battery cost of the hold and the refresh | proposed | About 9 W while recording; a day is unmeasured | a series on battery power |
| I-024 | Reproduce the Rust test binary's intermittent crash | proposed | SIGSEGV or SIGABRT about 1 run in 15, tied to no change | a reproduction |

<!-- ideas:end -->

# Frontier ledger

What has been tried on the way to 50 ms. Numbers are from the M5 Max;
`docs/performance.md` has the detail.

The tables below the budget are rendered from `ideas.jsonl` by
`scripts/frontier.py`. Do not edit them by hand: propose, attach runs and close
ideas with the script, and it rewrites them. Ideas I-001 to I-024 were recorded
before predictions were kept, so they have none.

## Where things stand (2026-11-30)

| Step, typical 5–15 s recording | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| Request, original paced replay on `6446c11` (24 clips) | 96.4 ms | 116.8 ms | 117.2 ms |
| Request, installed-first paced replay (24 clips) | 95.0 ms | 115.8 ms | 117.7 ms |
| Request, installed control for the register kernel (24 clips) | 95.2 ms | 114.5 ms | 115.9 ms |
| Request, register kernel prepared during recording (24 clips) | 91.6 ms | 111.6 ms | 112.8 ms |
| Request, installed field build `f5c6d3e0b153` (4 dictations) | 131.5 ms | 202.7 ms | 202.7 ms |
| Time outside inference in those dictations | 1.75 ms | 2.05 ms | 2.05 ms |
| Stop to paste dispatch in those dictations | 133.3 ms | 204.7 ms | 204.7 ms |

Several field dictations coincided with benchmark activity. At four samples
the tail measures the slowest dictation. The observed overhead leaves about
48 ms for inference within the 50 ms dispatch target.

On design review, river restoration and project update, encoding took
16.3–17.5 ms and the first verifier took 91.7–95.6 ms. All three finished
in that pass. The two routed projections accounted for 49.5–55.9 ms when
timed on the captured inputs. Earlier profiles put each extra decode round
at about 22 ms. One pass reads about 18.7 GB of weights, which takes at
least 37 ms at this Mac's memory bandwidth. [First-pass profiles and guard results](../../../../docs/performance.md#the-first-verifier-pass-on-a-correct-preview)

The [evidence trail for `6446c11`](../../benchmark-nemo/references/evidence.md#how-the-pause-confirmation-baseline-was-found)
records the field and replay telemetry, source research, rejected pause rule,
and final transcript checks.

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
| I-026 | Finish terminal hint verification before preparing decoder caches | 3 ms | End-of-sequence bypass shipped in 6446c11. Combined p50/p95/p99 fell by 10.5/23.0/40.0 ms. |
| I-027 | Use a completed pause hint after a small inflection correction | 0 ms | Incident handoff fell from 139 to 92 ms in the focused replay. Shipped in 6446c11. |
| I-028 | Advance a scheduled preview up to 120 ms before its slot | 0 ms | River restoration fell from 137 to 100 ms in the endpoint screen. Shipped in 6446c11. |
| I-029 | Forecast an endpoint in a scheduled preview at the start of quiet | 0 ms | Library request fell from 154 to 103 ms in the endpoint screen. The 160 ms extension only applies to the preview. Shipped in 6446c11. |
| I-031 | Finish a single acoustic window without advancing speaker state | 3 ms | Encoder outputs matched bit for bit on four model inputs. Shipped in 6446c11. |
| I-032 | Combine sorted expert outputs in their original route order | 2 ms | Target hidden states matched bit for bit on four model inputs. Warming kernels removed the observed 85 ms first-use penalty. Shipped in 6446c11. |
| I-033 | Confirm sustained quiet while preserving the preview audio cutoff | 0 ms | Focused requests fell from 121/139 to 91/93 ms. Combined p95 fell from 139.8 to 116.8 ms and p99 from 157.2 to 117.2 ms. Shipped in 6446c11. |
| I-037 | Decode sparsely used expert weights directly into NAX registers | 4 ms | On original 48 kHz recordings, 24 typical requests measured 96.7 / 134.8 / 135.1 → 92.7 / 129.0 / 129.5 ms. All 38 raw and formatted results matched. The independent paced helper comparison reduced total request time by 3.2% (95% interval 2.1–4.3%). |
| I-040 | Recover a rejected long preview from its verified matching suffix | 0 ms | On six original 15–30 s recordings, request p50/p95/p99 measured 180.2 / 323.9 / 323.9 → 180.4 / 273.5 / 273.5 ms, with exact raw and formatted text on all 38. Four fixed-schedule pairs reduced total request time by 8.3% (95% interval 0.7–13.2%) and p95 by 15.1% (4.2–16.2%). (cost: The same recording previews and model allocations. Fixed-window GPU energy fell by about 2 J on two improved requests.) |
| I-041 | Verify an older completed preview after the final target corrects a long hint | 0 ms | The twice-converted 24.59 s stress input took 255.9 ms between 308.9 and 308.7 ms control visits. On six original long recordings, the tail measured 273.5 → 272.0 ms (paired 95% interval for the difference −2.6 to +3.4 ms). All 38 original raw and formatted results matched. (cost: Existing published token vectors survive through finalization. Up to four bounded earlier token lists travel with an eligible request. No added recording job or resident model allocation.) |
| I-046 | Prepare the local tokenizers while model weights finish loading | 0 ms | Eight process-cold visits with a recording wake took 3.53 s to first text on stock and 2.99 s with the tokenizer hook in parallel. The 500 ms native recording completed 308–635 ms sooner after Stop across both orders. All 38 original raw and formatted transcripts matched. The two warm long tail controls held their timing in four visits. (cost: One short-lived local worker joins during load. Active MLX bytes matched. Median lifetime process peaks were 26.650 GB stock and 26.647 GB overlapped in eight recording-wake visits.) |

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
| I-030 | Reserve advanced preview slots for pauses nearer the scheduled time | Rejecting every pause more than 450 ms before the next slot lost a terminal preview on the 7.73 s recipe. Across 24 paced clips p95 fell 7.5 ms but p99 rose 11.1 ms against 13285f8. All transcripts matched. |
| I-034 | Share expert weights across 64 routed rows in the full verifier | The stock kernel already shares 32 rows. Widening to 64 removed 7.0–8.9% of weight tiles but slowed both projections on all three actual inputs. A fixed-draft 24-clip screen moved p50/p95/p99 from 128.0/170.7/288.7 to 131.6/175.1/294.8 ms. All 38 raw and formatted transcripts matched. |
| I-035 | Use 16-row expert tiles for sparse assignments in the full verifier | Using 16 rows per weight tile slowed FC1 and FC2 on all three traced shapes. The fixed-draft 24-clip screen moved p50/p95/p99 from 128.0/170.7/288.7 to 132.3/175.4/296.4 ms. All 38 raw and formatted transcripts matched. |
| I-036 | Reuse the sorted expert offsets for both verifier projections | A 1.45% total warm-screen gain did not carry through all three paced percentiles. On 24 clean recording-speed clips, shared offsets moved p50/p95/p99 by -0.9/-0.4/+2.1 ms; all paired 95% intervals included zero. Weekend became p99, and a separate trace reproduced its slower first verifier (92.5 to 94.2 ms) with exactly 38 accepted and zero recovery rounds. |
| I-038 | Reuse a predicted final transcript only on identical decoder inputs | With the true Stop time supplied, 100 ms of forecast silence reproduced the full decoder inputs on 9 of 24 typical clips (13 of 38 overall). Free hits moved the prior 95.0 ms median to 87.3 ms, while p95 and p99 stayed at 115.8 and 117.7 ms. At 160 ms only 7 typical clips matched. See register-frontier-MsWoEN/embeddings.json. |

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
| I-039 | Reuse bit-identical fixed-prompt expert rows inside the full verifier | proposed | On river restoration and project update a checked 56-row cache saved 5.7 and 5.6 ms inside the complete verifier. A changed-prompt control produced identical output after a stock retry costing 79.2 ms. The two banks retained 15,073,280 MLX bytes. See overnight-nov30/prefix-probe/first.json. | A checked cache retained 15.07 MB in MLX. All 38 fixed offers matched checked predictions and every routed-layer output bit; 18 eligible lengths used the cache. Qualify the benefit with actual recording-selected offers before a maintainer memory decision. |
| I-042 | Share SSM scan inputs between two independent Mamba channels | proposed | Across 23 Mamba layers, paired channels can share the B and C loads and decay terms while keeping independent FP32 recurrence and reductions. Historical scans cost about 10–11 ms near 275 positions, with larger costs on long input. A one-clip kernel screen saved 1.38 ms; test exact state/output bits and the full request. | screen it: `benchmark-stop.py --reference` |
| I-043 | Seed the existing 18 and 24 second previews | proposed | The 18 s library preview fell from 354–357 ms to 187 ms, with exact draft IDs. On field report the seeded 18 s preview changed the word at index 31 and returned 56 instead of 54 IDs. An existing publication gate rejects both. Only the final transcript decides shipping; verify the 24 s slot and completion boundaries independently. | screen it: `benchmark-stop.py --reference` |
| I-044 | Accept an 18 second draft corroborated by the 16 second draft | proposed | Retain the strict gate elsewhere and the 24 s expiry. Replay the archived 21.87 s and 23.4 s river punctuation cases and both sides of the 24 s boundary. | screen it: `benchmark-stop.py --reference` |
| I-045 | Stop an 18 second preview as soon as it cannot be published | proposed | Keep the ordinary hold, unseeded arithmetic and strict 24 s expiry. When 12 s exists, an observed mismatch permits early termination. Check interruption and the changed phase of the 2.5 s hold. | screen it: `benchmark-stop.py --reference` |
| I-047 | Batch four small GPU hold operations before awaiting completion | proposed | A half-duty hold and long idle pulses lost clock residency in earlier trials. This trial keeps work queued, brackets with the stock hold, and measures the first new GPU command after interruption. | screen it: `benchmark-stop.py --reference` |
| I-048 | Use an older verified correction on typical recordings | proposed | A 12.82 s paired field-shaped clip offered 33 tokens, first disagreed at token 17 and spent 93 ms in three recovery rounds. An older completed draft supplied the corrected word and all 16 subsequent verifiable tokens. Predict one less round and 20–35 ms lower p95/p99 in the 16 field-shaped clips, with zero typical median saving expected. | screen it: `benchmark-stop.py --reference` |
| I-049 | Notice Stop before submitting a group of preview layers | proposed | On 28 earlier forced stops the pre-submit check reduced median listener-to-checkpoint by 3.83 ms but whole-request time by only 0.56 ms. Field-shaped 50–150 ms cutoffs are the new test. | screen it: `benchmark-stop.py --reference` |

<!-- ideas:end -->

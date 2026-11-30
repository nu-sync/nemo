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
| Request, installed `6446c11`, original recordings (24 clips) | 96.7 ms | 134.8 ms | 135.1 ms |
| Request, sparse expert projections `8d12dd9` (24 clips) | 92.7 ms | 129.0 ms | 129.5 ms |
| Request, verified earlier drafts `0b5ac7f` (24 clips) | 92.8 ms | 129.4 ms | 129.5 ms |
| Request, concurrent tokenizer loading `f929bfc` (24 clips) | 92.3 ms | 128.5 ms | 129.8 ms |
| Request, longer verified recovery, 24 original 5–15 s clips | 93.6 ms | 129.1 ms | 130.8 ms |
| Request, installed field build `f5c6d3e0b153` (4 dictations) | 131.5 ms | 202.7 ms | 202.7 ms |
| Time outside inference in those dictations | 1.75 ms | 2.05 ms | 2.05 ms |
| Stop to paste dispatch in those dictations | 133.3 ms | 204.7 ms | 204.7 ms |

Several field dictations coincided with benchmark activity. At four samples
the tail measures the slowest dictation. The observed overhead leaves about
48 ms for inference within the 50 ms dispatch target.

On the 24 original-source long excerpts, the first sparse-register build
took 192.7 / 324.9 / 470.0 ms. Longer verified recovery took
192.6 / 254.4 / 354.2 ms across the same 24 raw and formatted transcripts.
The two tail ranks now select different river excerpts. The six recordings
in the standard long guard took 179.8 / 254.2 / 254.2 ms.

The earlier 96.4 / 116.8 / 117.2 ms installed replay fed the recorder
samples that had already undergone capture conversion. The rows above use
the original recording and independently match the final PCM to the manifest.
On river restoration, project update and design review, encoding took
15.5 / 16.3 / 17.0 ms. The first full verifier took 86.1 / 88.4 / 90.2 ms,
and all three finished in that pass. The installed routed projections each
took about 24 ms across 23 layers. Sparse registers reduced each to about
22–23 ms. All 517,334,400 captured BF16 outputs matched.
[Original recording checks and exact stage timings](../../../../docs/performance.md#checking-the-original-recording-samples)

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
| I-052 | Materialize timestamp-decoder weights on alignment | 0 ms | Ordinary MLX allocations fell 201,028,100 bytes. Opposite-order recording visits saved 206 and 209 MB of measured process footprint. All 38 original recordings matched raw and formatted text. Initial typical 92.3/128.5/129.8 versus 92.6/129.5/132.3 ms did not yield a repeatable p99 regression: the same tail recording finished 1.87 and 1.18 ms sooner in fresh opposite orders. (cost: The internal first timestamp alignment materializes the optional head when used. After the initial compilation, first alignment measured 899–903 ms eager and 902–1,026 ms lazy. The Nemo dictation API returns text.) |
| I-055 | Extend a recovery draft when MTP confirms its first tokens | 0 ms | On 16 original short-ending recordings, retaining the ordinary eight proposals and appending an independently score-supported suffix moved request p50/p95/p99 from 117.6/227.5/227.5 to 117.8/190.0/190.0 ms. All 16 native raw and formatted results matched, and all 38 standard originals matched independently. Its own six-clip helper comparison was neutral. (cost: The already-synchronized first-pass predictions survive only through eligible recovery. The recording schedule and model allocations match.) |
| I-056 | Align the first MTP recovery proposals to a nearby matching preview suffix | 0 ms | A unique nearby six-token match with first-pass score support reduced the 17.95 s incident and 19.25 s library from four verified recovery rounds to two. A deliberately wrong continuation stayed at its original round count. With I-055 and I-058, the two-pass six-clip paced comparison cut total request time 4.5% (95% interval 0.3–8.8%) and p95/p99 5.7% (0.7–12.8%). (cost: All appended IDs undergo the ordinary full-audio target verification. Signed visits had equal median process footprint to 0.01 GB and device GPU power of 11.83 and 11.84 W.) |
| I-058 | Reuse a second suffix after the long target accepts an entire splice | 0 ms | After all 48 older tokens verified, a guarded second splice removed one of five recovery rounds on the original 28.1 s river. Its independent matched screen saved 23.8 ms. The guarded path retained five rounds on both altered continuations. On 18 complete original long excerpts the shipping combination moved p50/p95/p99 from 203.9/374.2/374.2 to 202.1/354.2/354.2 ms. All 18 matched both transcript forms. (cost: Uses one integer between two recovery rounds and an existing list of target predictions. No new model or recording-time job.) |
| I-065 | Use the target correction before proposing a corroborated earlier word suffix | 0 ms | In two opposite-order paced visits on 24 typical clips, pooled p50/p95/p99 moved from 93.24/130.85/132.41 to 93.05/118.73/129.12 ms. Every raw and formatted transcript matched across all 38 standard recordings. (cost: Whole-recording GPU power changed +0.02 and −0.63 W in reversed orders. Sampled median physical footprint moved −5.4 and +3.4 MB. Comparable cold first text was 2.46–2.48 s candidate versus 2.47 s stock.) |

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
| I-047 | Batch four small GPU hold operations before awaiting completion | Four asynchronous hold evaluations reduced processor joules only while the active GPU clock fell from 1,523 to 909 MHz in the reverse trial. Four synchronous evaluations kept the high clock but used 20.60 versus 20.40 J of CPU-plus-GPU energy per two-second hold. The next small GPU command measured 0.393/0.655/0.942 versus 0.346/0.928/1.144 ms at p50/p95/p99 across 24 interruptions. Neither version preserved the desired clock with lower energy. |
| I-048 | Use an older verified correction on typical recordings | Transmitting older offers on 16 typical short-ended recordings yielded 117.4 / 199.7 / 199.7 ms. The same-position recovery that uses scores and IDs already present yielded 117.8 / 190.0 / 190.0 and removed the same observed round. The extra wire inputs supplied no distinct measured gain. |
| I-049 | Notice Stop before submitting a group of preview layers | Checking for Stop before a group of preview layers changed neither the verifier path nor any text on 24 clock-matched arrivals per arm. Stop to final response measured 117.094/228.032/228.047 ms stock and 117.122/228.743/229.409 ms polling. The measured checkpoints arrived earlier in some previews, but the final response did not. |
| I-050 | Keep original FP8 codes for dense BF16 matrix inputs | All 85,693,760 BF16 outputs matched. At full GPU frequency the 32 ASR projections took 1.600 vs 1.449 ms and 23 Mamba projections took 8.049 vs 7.620 ms. A direct bit decoder was also slower. Energy rose for both groups. |
| I-051 | Resample directly into the padded capture buffer | Direct float64 conversion into the padded FFT buffer cut temporary arrays from 13.42 to 8.05 MB on typical recordings and 25.75 to 15.27 MB on long ones. The warm paired request result was +0.06%. On 38 exact original recordings, typical p50/p95/p99 moved 92.8/129.4/129.5 to 92.0/129.7/131.6 ms. The six long tails increased from 272.0 to 274.7 ms. No sustained request-time saving justified changing the resampler. |
| I-054 | Verify a stale suffix after a one-word spelling correction | A spelling-only extension took the original 12.82 s library ending from three recovery rounds to two, but an immediate legitimate disagreement added a fourth round and about 35 ms. Requiring agreement from the existing ordinary proposals kept the same positive result and avoided that extra round. |
| I-059 | Use corroborated punctuation edits from completed long previews | Removing the agreed comma reduced the 28.1 s river request from 385 to 203 ms and five recovery rounds to one. On a 29 s recording whose primary was right, two wrong older offers reduced first-pass agreement from 74 IDs to 14. The request grew from 252 to 471 ms and two rounds to eight. Both final transcripts stayed exact. |
| I-060 | Resume the full verifier from its fixed text prefix | A 15.64 MB factored bank captured the opening prompt during a pause. Two natural positive requests saved 7.73 and 10.30 ms in reversed visits. On 16 short-ending originals the same signed controller made nine captures in eight recordings and consumed only one. Stock p50/p95/p99 116.94/228.12/228.12 became 121.65/231.61/231.61 ms. Over nearly equal 153 s recording windows, GPU energy rose 58.13 J (3.46%). All source hashes, transcripts and preview counts matched. I-063 investigates whether a static file can avoid recording-time capture. |
| I-061 | Verify the continuation of an older 48-token splice in the same target pass | Prepending the next 18 old-score-supported tokens to an older 48-token offer cut the true 28.1 s river from 375.6 to 348.8 ms and four target rounds to three. In two misleading older offers, omitting the same first determiner left all 48 stale positions and the next 17 scores in agreement, yet the corrected target rejected the first ID. First verification grew 23.5 ms and the complete request rose 21.6 ms with ten rounds either way. All 18 guarded responses matched complete IDs, both transcript forms and cache offsets. |
| I-062 | Decode sparse routed weights from per-expert base products | On the 275-position project update, all 172,444,800 FC1 and FC2 BF16 outputs matched. Across 23 layers FC1 rose from 22.55 to 83.30 ms and FC2 from 22.50 to 90.34 ms in eight warm alternating pairs. SIMD factor reconstruction preserved every operand in the exhaustive 23,928,832-word CPU proof but cost more than the existing decoder. |
| I-064 | Try a corroborated interior word correction in the first verification pass | Using the earlier word before verification saved 50.37 ms on the 5.83 s incident but cost 46.51 ms when the newer word was correct and 55.84 ms on a prior real catalog spelling offered against the correct newer catalogue. The pre-pass punctuation variation saved 38.47 ms on design and added 35.71 ms on an ordinary correct period. All 38 fixed requests matched both forms, including 13 exact target-ID traces. Drop unconditional replacement. |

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
| I-042 | Share SSM scan inputs between two independent Mamba channels | real-time | Across 24 original recordings, the signed two-channel scan moved typical request p50/p95/p99 from 92.3/128.5/129.8 to 90.8/127.8/129.5 ms. All 38 raw and formatted outputs matched. In two real-time 48-pair helper brackets, total time fell 1.4% and 0.9%. The second result was within pass variation. Matched long finals held identical MLX active bytes and added 11–16 KiB to the transient peak. | Repeat the four-round screen on the merged recovery helper before adopting the additional kernel. The BF16 packed-input follow-up saved 0.78 and 0.11 ms on two complete first verifiers. Direct strided input slowed both. |
| I-043 | Seed the existing 18 and 24 second previews | proposed | The 18 s library preview fell from 354–357 ms to 187 ms, with exact draft IDs. On field report the seeded 18 s preview changed the word at index 31 and returned 56 instead of 54 IDs. An existing publication gate rejects both. Only the final transcript decides shipping; verify the 24 s slot and completion boundaries independently. | screen it: `benchmark-stop.py --reference` |
| I-044 | Accept an 18 second draft corroborated by the 16 second draft | proposed | The corroborated 18 s library draft reduced one 21.01 s request from 190.2 to 173.2 ms. Across six historical clips all text matched and p50/p95/p99 rose from 160.4/307.5/307.5 to 161.8/308.8/308.8 ms. An earlier unconditional rule inserted a comma in three 23.4 s river pairs. | Test the narrower gate on original audio at the 21.87 and 23.4 s river stops and either side of the 24 s expiry. |
| I-045 | Stop an 18 second preview as soon as it cannot be published | proposed | At a 20.68 s Stop, pruning the 18 s job lowered GPU energy by 15.0 and 20.6 J in reversed orders but request latency rose from 157.0/157.2 to 175.7/175.3 ms. Finishing the preview early also moved the expiry of the recording GPU hold. All observed text matched. | Keep the immediate-wake implementation out of the product. Measure the missing-12 s-only gate, including the request and whole-recording energy at 20.68, 20.84 and 21.00 s. |
| I-053 | End the first recovery rollout after speculative EOS | confirmed | Nine early EOS hits among 16 short-ending recordings saved a paired median 3.58 ms. Only one of 16 ordinary endings had a hit. The 24-clip warm bracket measured 108.66/162.13/241.29 vs 107.85/162.58/242.59 ms. On the excluded library tail, four alternating visits used identical tokens, 24 heads and three recovery rounds. Time outside the final helper was 2.64/22.08/22.09/22.30 ms. The final early-EOS visit reproduced stock latency. | Measure how frequently ordinary field-shaped endings hit the first four draft IDs before enabling the added host check. |
| I-057 | Decode compact single-token draft expert banks inside gather GEMV | proposed | All 681,600 routed outputs matched. Active memory fell 1.277 GB and signed cold visits held about 1.3 GB less. The direct helper matched all 38 frozen outputs. In a second reversed 24.59 s field-report trial, device CPU plus GPU energy rose 10.32 and 18.35 J (0.40 and 0.71 W). The request moved −0.65 and +0.03 ms. The first two comparisons differed by −9.66 and +2.88 J. | Park pending a matched per-process and device energy result or a maintainer decision on the measured power cost. |
| I-063 | Map certified fixed-prompt factors only for an eligible final verifier | proposed | Mapping and authenticating the static bank at Stop changed three complete recipe requests by +2.73/+0.24/−1.37 ms. Prevalidating it saved 11.48/12.18/12.54 ms, with 15,646,720 bytes of resident file pages and 121.66 ms of preparation. The same 129 factors matched three more native shapes. At 289 positions design review differed in 4,051,696 words, and the guard correctly selected the ordinary verifier. The median 9.31 s original matched bit for bit with pinned geometry. Three interleaved full requests saved 6.90/7.39/8.13 ms and held all 15.65 MB of pages resident. | Measure after actual eviction and qualify the full typical suite. Held memory needs a maintainer decision before a default change. |
| I-066 | Widen the next draft after verifying a supported long suffix | proposed | Four fixed visits reduced the river from four rounds to three with 16.9 ms saved and exact text. An altered previously proposed suffix kept five rounds with the original width. Normal recording replay measured 357.1 to 338.5 ms on river, with field report 257.7 to 255.5 ms and exact raw/formatted output on both. | Reverse the paced visits and compare all 24 long clips. One pair used 15.8 J more device GPU energy over two recordings, so check the same observation windows before keeping. |

<!-- ideas:end -->

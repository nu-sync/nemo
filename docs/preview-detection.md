# Why Nemo does not use Silero or lower preview thresholds

**History.** Measured on December 4, 2026 with the removed Nemo Fast engine. The
thresholds and timings belong to that engine. The findings about telling quiet
speech from noise still apply. See [what counts as a pause
now](cohere-transcribe-2-prototype.md#rolling-drafts--1-pass-parallel-verification-enginenemo_enginecohere_schedulerpy).

**Decision.** We kept the scheduler that Nemo Fast had, and deferred both Silero VAD
and the proposed threshold changes. The most promising
alternative matched Silero on our examples using only audio levels, but we
designed it around the same noise clips we used to test it. None of these
experiments adds a setting, dependency or model to Nemo.

## Why a low speech score cannot safely discard a recording

In a separate Silero v6.3 experiment, synthetic room noise that made Nemo
invent text reached a peak speech score of 0.083. A real whisper from which
Nemo recovered words peaked at 0.075. Any single cutoff that rejects that
noise also discards the whisper. Keep the entire recording for Stop.

We then tested Silero solely as an extra signal to wake live previews.
Scheduling still matters for accuracy because Nemo can reuse a draft at Stop.

## What lower thresholds recovered

The scheduler at that time measured audio in 20 ms windows. It used a minimum
RMS level of 16 in PCM16 units. Above that floor, it normally required six times
the recent background power to wake and three times to continue. We tried a floor of 4, then lowered those ratios to 2 and
1.5 as well. The Silero comparison kept the original rules and also woke on
a CPU score of at least 0.05.

| Preview rule | Stop p50 | p95 | p99 | Speech word errors | Noise trials returning text |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scheduler at the time | 71.6 ms | 228.2 ms | 228.2 ms | 8/182 | 0/4 |
| Lower floor | 24.4 ms | 79.7 ms | 79.7 ms | 8/182 | 2/4 |
| Lower floor and ratios | 24.9 ms | 78.0 ms | 78.0 ms | 2/182 | 2/4 |
| Same, plus Silero | 22.7 ms | 69.7 ms | 69.7 ms | 2/182 | 0/4 |

Lowering both thresholds recovered 96% of Silero's median saving on this
selection. The lower floor restored drafts on speech attenuated by 54 dB.
Lowering the ratios also matched Silero's improved wording on one
[Claris whisper](https://huggingface.co/datasets/neilshahnms/Claris-Whispered-English/blob/41f321ad0aadeffb204c707f9d86250b53f8963b/speaker02_english_nonnative_effort1_s2_4_25.txt).
That one utterance accounts for the entire word error improvement. Both
threshold changes repeatedly produced false final text on steady noise.

## A model-free follow-up worth revisiting

We tried the lower settings only when the loudest of the past ten windows
had at least four times the power of the quietest, about a 6 dB change in
200 ms. Otherwise we used the existing thresholds. We ran a fresh control.

| Preview rule | Stop p50 | p95 | p99 | Speech word errors | Noise trials returning text |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scheduler at the time, repeated | 61.8 ms | 195.9 ms | 195.9 ms | 8/182 | 0/4 |
| Lower thresholds when levels vary | 30.8 ms | 70.7 ms | 70.7 ms | 2/182 | 0/4 |

This rule matched Silero's final text on all 14 replays. Both still showed
temporary false drafts on louder hiss. The rule used about 8% more process
energy than its paired control and slowed two clips by roughly 2–6 ms.
The slowest candidate still missed the 50 ms goal after a pause.

Revisit this rule first if quiet speech is a recurring problem. Test unseen
microphone recordings, especially typing, breathing and changing room noise.
Check frozen transcript parity, review every changed transcript, and measure
live Stop-to-dispatch tails and energy under stable power before rollout.
Reconsider Silero if it adds a repeatable benefit over that simpler rule.

## What the measurements cover

The [per-replay results](preview-detection-results.csv) come from local
prototypes based on Nemo `48c9dc4` on an M5 Max. Each comparison kept
Nemotron 3.5 Transcribe 30B-A4B warm, enabled quiet previews, streamed
50 ms chunks at recording speed and reversed the order on the second pass.
Each row above covers five selected 5–15 second speech clips twice, plus
two levels of the same synthetic hiss twice. Word counts include repeats.
Noise trials are excluded from speech latency and word errors.

Timing ends at raw helper text, before formatting and paste dispatch.
With ten speech requests per setting, p95 and p99 both select the maximum.
The original 228 ms outlier spent 197 ms deciding and decoding after a
pause. Its repeat took 66 ms. Compare each candidate with its own control.
The Mac switched power sources during testing, which adds uncertainty to
timing and process energy. These results do not establish battery impact
or real-world error rates.

# Listening experiments

## Plan a fair trial

Write down the intended use, one suspected cause, the candidate change, and the damage that would disqualify it. Keep a bypass and a quiet-room control. Use repeats from different takes or sessions for evaluation. Freeze settings before checking them. If the results drive tuning, reserve a fresh test set. With a single file, label findings exploratory.

| Observation | First experiment | What can go wrong |
| --- | --- | --- |
| Thin, distant or reverberant speech | Move closer, check mic routing and voice-processing modes, reduce reflections | Bass buildup, plosives, breath, changes in gain |
| Steady low line across pauses | Confirm the frequency in several longer pauses. Try a targeted cut, then compare a broad shelf separately | Low fundamentals or useful machinery sounds disappear |
| Broadband room sound | Fit only from representative speech-free room tone. Compare mild and stronger caps | Hiss turns watery, tails pump, quiet consonants vanish |
| Beep near Start, taps or clinks over words | Mark the event. Try a controlled cue-off or mechanically isolated capture | A stationary profile rarely isolates a collision with speech. Trimming can lose the first word |
| Hard peaks or changing level | Compare pre-encode float samples with decoded export and inspect the waveform | Decoded overshoot alone cannot prove the mic clipped |
| Another speaker or music | Decide whose voice or which sounds matter before testing separation | A single mixed channel may lack enough evidence to recover the sources |

For controlled captures, keep the phrase, room and effort similar. Note any changes in position. Include a soft ending, a pause, ordinary background, and a deliberately protected quiet event. Ask for extra takes only when they would change a decision. Independent performances support a comparison of setups, never sample-level subtraction or clean-reference scoring.

## Mark and render

Use a private directory outside the repository. Set `SKILL` to this skill's absolute directory. File names below are example inputs. Use local mono M4A, WAV, FLAC or MP3 at 8–96 kHz, 0.1–121 s each. Inspect multichannel audio before selecting a channel. Cache NumPy 2 with `uv` if needed, then use `--offline` for work with recordings.

```sh
uv run --offline --script "$SKILL/scripts/audio_lab.py" \
  "$PRIVATE/development.m4a" "$PRIVATE/repeat.m4a" \
  --marks "$PRIVATE/marks.json" --match-across --tone-hz 59 \
  --depths 4 10 --out "$PRIVATE/comparison"
```

Example `marks.json` for two clips over four seconds long. Replace every interval and the example frequency with measurements from the actual files. Omit `--tone-hz` when there is no consistent line.

```json
[
  {"fit":[[0.4,1.2]], "voice":[[1.5,3.2]], "event":[[3.3,3.5]], "room":[[3.7,4.0]]},
  {"fit_from":1, "voice":[[1.3,3.0]], "room":[[3.6,4.0]]}
]
```

- Supply one object per file in order. Intervals are disjoint `[start,end)` seconds, at least 40 ms. Use several longer pauses if possible. Keep handling sounds, the recording cue, breaths and decay outside the room estimate.
- `fit` trains a stationary noise profile. Supply at least 0.2 s and 16 complete overlapping frames, ideally much more. Check the region by ear. `fit_from` reuses a one-based clip number with explicit `fit` at the same sample rate. Prefer the same setup. Record cross-session transfer as a separate experiment. A marked `room` is for evaluation only. Omit missing marks and report missing evidence.
- Mark ordinary speech as `voice`. For a clank over a word or a sound to protect, mark the overlap as `event` and split the surrounding speech. Its level includes everything that happened then. `--labels` accepts a JSON list of short names. Labels are retained in the report.
- Original and a diagnostic bass shelf are always available. The shelf attenuates the lowest bins by up to 12 dB, tapering to unity at 100 Hz. `--tone-hz` adds a local sine/cosine projection at 30–100 Hz with 160 ms Hann windows and 40 ms hops. Nearby frequencies can change too.
- A profile adds spectral attenuation at each requested cap, after the optional tone cut. The player starts on the narrow cut when supplied, otherwise the first profiled variant if present. The cap applies only to the spectral stage. It uses 40 ms windows, 10 ms hops, and smoothing across nearby frequencies and past and future frames. These are offline probes. A streaming implementation must account for lookahead, boundary behavior and audio buffered at Stop.
- Use a new `--out` directory for each run. The self-contained `index.html` embeds level-matched PCM16 audio, including the baseline. The original file stays untouched. `metrics.json` stores settings, measurements and intervals. `--wav` also writes level-matched WAVs in input order, starting at `clip-1-v0.wav` for the original. Split reviews over 24 million mono samples including variants. Avoid committing, sharing or archiving private listening files.

## Evaluate the results

1. Match listening levels before judging. Each version uses the same marked 20 ms frames and one gain adjustment toward equal 120 Hz–8 kHz band energy, limited to ±3 dB. Inspect `match_limited`. Without marks the 60th–98th percentile of frame energy is only an estimate. `--match-across` requires marked speech in every file and lowers all takes to a common level with shared headroom per pair. This approximates equal speech level. It is not a loudness standard.
2. Hide the condition with **Blind A/B** before listening. Loop a soft word, then an event, then listen through the whole clip. Judge naturalness, interference and overall preference separately, inspired by [ITU-T P.835](https://www.itu.int/rec/T-REC-P.835/en). This informal check produces no standardized opinion score. Reveal the mapping, record the result privately if needed and repeat with fresh randomization. Votes are not persisted.
3. Check **Difference** at a low volume. This subtracts the matched render from the same original. The optional boost affects this view alone. Recognizable syllables, breathing, displaced attacks, pitch or the protected cue are reasons to investigate. The residual contains any change, including phase or gain errors. It cannot identify a physical noise source.
4. Inspect `metrics.json`. `contrast_db` is the full-band RMS gap between selected speech and pause regions in the original. Speech contains noise. This is a within-take proxy, distinct from true signal-to-noise ratio. Report per-take numbers, duration and sensitivity to alternative pauses. `room_lines_hz` lists strongest 20–100 Hz bins for pauses of at least 250 ms. Check strength, resolution and recurrence before inferring a tone. **Explore frequencies** shows `band_share` for speech, pauses and events using overlapping 100 ms frames. Bands split at 100, 300, 2,000 and 8,000 Hz up to Nyquist. Each column sums to one before rounding. A large share of a quiet pause can still be faint. Use `room_change_db` and `event_change_db` to track level changes at fixed times after matching. Negative means quieter. With a clean target, `reference_event_gain_db` projects each matched interval onto its aligned target after centering. Use it to check a known isolated cue. Overlap, polarity and correlation can bias the estimate. `voice_p95_abs_db` measures movement of speech-band frame levels, including noise and gaps between words. Small values cannot establish intact timbre.
5. For a reference test, mix known dry speech with scaled room noise, a tone, or a transient. Keep rate, time origin, gain, seed and clean target. Vary speaker, noise and level. Include clean-only controls and a shifted tone. If the task includes preserving a cue, mix it into the desired target too. Check raw peaks, DC offset and low-frequency energy. Export lossless, aligned mono files.

```sh
uv run --offline --script "$SKILL/scripts/audio_lab.py" "$PRIVATE/mix.wav" \
  --reference "$PRIVATE/clean.wav" --candidate "Trial 1" "$PRIVATE/render.wav" \
  --out "$PRIVATE/reference-check"
```

`--candidate` is repeatable. It and `--reference` require one input. The reference is also included as a playable version. A silent target, exact match or vanishing error can yield a null SI-SDR. The renderer screens equal rate and length, polarity and zero-lag correlation on one active segment. Verify alignment over the entire file independently. Compensate known delay before scoring and still report it as latency. [SI-SDR](https://arxiv.org/abs/1811.02508) compares the full waveform against the known aligned clean target after removing each mean and allowing a global scale. Check gain and clipping separately. Never infer perceived quality or a guarantee of preservation from one score.

## Iterate within a budget

Keep a small table per trial with hypothesis, inputs and split, exact settings, runtimes, failures, voice rating, pause change, protected-event changes and decision. Start with the least expensive change. Screen a small range with `--depths` or external candidates, reject damaged speech, then compare remaining options on held-out recordings. Keep bypass when the result depends on a particular voice or room. Stop when another change fails to add audible value for its cost. Leave one concrete next experiment.

For Nemo follow the repository's `AGENTS.md`, `docs/benchmarking.md` and `scripts/frontier_budget.py`. Time the actual processing separately from decoding, preview inference, export and rendering the review. Include cold initialization and warm steady state, wall and CPU time per second of audio, peak memory, lookahead, energy when available, and Stop-to-paste p50/p95/p99 with sample counts when testing a build. Preserve text latency, no frame loss, offline operation and silence on cancellation. Use the project's isolated test procedure. A fast offline filter alone says little about Stop latency.

If stationary filtering leaves distracting bursts, compare a lightweight recurrent suppressor such as [RNNoise](https://github.com/xiph/rnnoise) against the conservative baseline. Check model provenance, license, native rate, frame size, CPU and memory. Test short clips, onset, overlap, soft final sounds and device changes. Require an explicit user goal and evidence before changing shipped behavior.

Run the bundled synthetic regression tests after changing the renderer.

```sh
uv run --offline --script "$SKILL/scripts/test_audio_lab.py"
```

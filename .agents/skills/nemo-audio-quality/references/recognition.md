# Does isolating the voice help?

Use one take and a bypass. Decide which outcomes matter before hearing the processed version.

| Goal | Keep constant | Test |
| --- | --- | --- |
| Understand a recording | The entire timeline, including pauses | Words, speaker changes and protected sounds, with time and pitch where relevant |
| Make dictation more accurate | Recognizer, mode, reference text, segmentation and source | Paired word edits and errors on quiet speech |
| Make a recording more pleasant | Timing, speech level and playback device | Blind preferences for voice, background and overall sound |

A codec changes the storage representation. A speech enhancer estimates which sounds to suppress. Test them separately. Run enhancement on PCM before the final encode and check the decoded export again. A quieter pause, a transcript, and a listener's preference each answer different questions. The [OpenAI guide](https://developers.openai.com/api/docs/guides/audio-understanding) illustrates why an interruption can be the answer.

## Local setup

Run from the Nemo repository root. Set `PRIVATE` to a new private directory outside source control and `TAKE` to a local mono file. Use `umask 077`. These optional trials use `uv`, Python 3.12, `ffmpeg` and `ffprobe`. Cache the scripts' pinned dependencies with synthetic inputs before using `--offline` on private files. No ONNX weights or recordings belong in the skill.

Pick one verified local export. `neural_trial.py` checks its SHA-256 and native frame geometry before processing. Verify provenance and redistribution rights separately before any product integration.

- For 48 kHz recordings use [Ceva DPDFNet2 HR](https://huggingface.co/Ceva-IP/DPDFNet/resolve/dd6818d00f50c836fed43a6243ebe49116de5964/onnx/dpdfnet2_48khz_hr.onnx) or [DPDFNet8 HR](https://huggingface.co/Ceva-IP/DPDFNet/resolve/dd6818d00f50c836fed43a6243ebe49116de5964/onnx/dpdfnet8_48khz_hr.onnx). Set `MODEL` to its path.
- For 16 kHz recognition trials use [GTCRN](https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx), [DPDFNet2](https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet2.onnx) or [DPDFNet8](https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet8.onnx) from the sherpa-onnx release. Feed the model the same 16 kHz source as the bypass. For other rates, explicitly resample both arms once to the chosen rate. Preserve the native original.
- Never bypass the allowlist for a renamed or newer export. Recheck the release checksum, channel count, impulse or speech alignment, frame shift, delay and final partial frame before adding a new hash.

## One recording, two listening versions

For recognition, first write a human-checked transcript to `$PRIVATE/reference.txt`. Omit `--reference-text` for a listening-only trial. Supply speech and event marks as described in [Listening experiments](experiments.md) or omit `--marks` for an approximate level match.

```sh
SKILL="$PWD/.agents/skills/nemo-audio-quality"
uv run --offline --script "$SKILL/scripts/neural_trial.py" "$TAKE" \
  --model "$MODEL" --reference-text "$PRIVATE/reference.txt" --out "$PRIVATE/full"
uv run --offline --script "$SKILL/scripts/neural_trial.py" "$TAKE" \
  --model "$MODEL" --mix 0.5 --out "$PRIVATE/half"
uv run --offline --script "$SKILL/scripts/audio_lab.py" "$TAKE" \
  --marks "$PRIVATE/marks.json" \
  --candidate "Full" "$PRIVATE/full/processed.wav" \
  --candidate "Half" "$PRIVATE/half/processed.wav" --out "$PRIVATE/listen"
```

Open `listen/index.html` offline. Select a candidate before **Blind A/B**. Focus on the first consonant, soft endings, background during speech, and any protected sound. Reveal only after voting. Listen to **Difference** for missing detail. The 50% blend is a time-aligned waveform average. It can still thin vowels or color the voice. Keep scores from fresh speakers and sessions separate from tuning results.

### When an S sound disappears

On a 48 kHz source, add `--keep-highs` to a fresh full-strength render and include the resulting WAV as another `--candidate`. The experiment retains the original upper band using `original + lowpass(processed − original)`. It uses a centered 97-tap Hann FIR at 2.5 kHz, requiring 48 extra samples (1 ms) of lookahead in a streaming design. It also preserves high-frequency noise.

Compare a 100 ms window on the opening S in “Sam” and the ending of “pens” at 3–10 kHz. Check the neighboring vowel at 100 Hz–3 kHz, the pause level and a competing clank. Compare identical intervals at matched speech level. A close level match only confirms band energy. Reject a version that sounds unnatural or retains a distracting clank. Repeat on unselected words and new speakers. This option was motivated by four matched takes where every word still transcribed correctly despite large changes in the initial S.

## Optional blind listener test with Astra

Use this to test whether a receiving model can hear meaningful differences. A listener can suggest artifacts to inspect. Only a local waveform check or independent listening can confirm a diagnosis. This procedure creates a synthetic file locally. It does not send anything.

```sh
uv run --offline --script "$SKILL/scripts/blind_audio.py" \
  --model "$MODEL" --out "$PRIVATE/blind"
```

Use a 48 kHz HR model. The generator verifies Nemo's synthetic lunch fixture, mixes a hum, colored noise, tones and taps, matches speech levels, randomizes order, and checks the final AAC timeline. Add `--keep-highs` to test the crossover on the same synthetic mix. For an exact order replay use `--order enhanced-first` or `--order original-first`. Keep `key.json` hidden. Never substitute a private take or send a filename, transcript or prompt that reveals the treatment. With authorization to create a message, attach only `Pair.m4a` in a fresh chat. Record the client, selected model, date, file hash and raw answer. Use a fresh chat for a reversed-order repeat.

> Listen to the attached synthetic audio directly. This is a blind A/B test. A is 0–8 seconds. B is 9–17 seconds. What exact words do you hear? For each, describe non-speech events and estimate their times, counts, and pitch direction where audible. Which version would you choose for word dictation? Which would you use to understand what happened around the speaker? Explain what seems to have been lost or distorted and give one low-latency way to preserve wanted signals. Suggest a test that could disprove your recommendation. Separate what you actually hear from guesses. Use native listening, without code, tools or web search. Keep the answer under 220 words.

Score the answer before considering advice.

1. Compare the words to the key. Record omissions, substitutions and guesses separately. If the model cannot hear the attachment, record a delivery failure.
2. Add each half's start time to the key's relative offsets. Match each reported event to at most one target of the same kind. Preselect a tolerance, for example ±250 ms. Report count, pitch order, missed and invented events, and timing error. Score vague time ranges separately. Inspect the decoded file to establish which injected sounds actually survived processing. A click over speech cannot be measured from the entire window's loudness. The key reports signed projections onto the two tone and three tap waveforms in that order. A coefficient near one suggests that the waveform survived. Overlapping speech, phase shifts and distortion can bias that estimate. Confirm by ear.
3. Repeat with positions reversed and with fresh sound patterns or an identical-input control. Separate unavailable audio, order bias and false positives from preference. The included fixture tests preservation of sound in one scene. A model listener's vote alone cannot rank enhancers or establish a word error improvement.

In the initial Astra 6.3 trial the listener reported both descending tones in the original and neither clearly in the isolated half. The words were the same. It favored isolation for dictation and the original for context. The speaker's voice, the recognition result and contextual sounds each need their own acceptance check.

## Score Nemo on paired audio

`--reference-text` also produces a private `case.json` and equal-length mono PCM16 WAVs at 16 kHz. Both arms share the same headroom adjustment. The listening player uses separate level matching and must never supply ASR input. For a set of cases, keep WAV paths relative to the manifest directory, use unique IDs and consistent speaker IDs across repeats. Give each condition the same candidate names in every row. Select clips and freeze references before decoding any hypotheses.

Use the repository's existing verified model directory, locked engine and benchmark guard. Confirm the model file hashes against `models/manifest.json`. Keep the test directory separate from the daily app. The guard below briefly pauses an idle Nemo and refuses to cancel active dictation. A busy app or timeout means the run is incomplete. Retire partial outputs and retry when idle within the agreed budget.

```sh
ENGINE_PY="$(uv python find --offline --script engine/nemo-engine.py)"
REVISION="$(/usr/bin/plutil -extract profiles.cohere-transcribe-2.revision raw models/manifest.json)"
MODEL_DIR="$HOME/Library/Application Support/Nemo/models/$REVISION"
export NEMO_DATA_DIR="$PRIVATE/isolated-data" NEMO_APP_PATH="$PRIVATE/isolated/Nemo.app"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
uv run --offline --no-project .agents/skills/continuous-hill-climbing/scripts/while_idle.py \
  --pause-live screen -- /usr/bin/sandbox-exec -f sandbox/engine-local-only.sb \
  "$ENGINE_PY" -B scripts/benchmark-audio-front-end.py "$PRIVATE/full/case.json" \
  --model-dir "$MODEL_DIR" --output "$PRIVATE/score.json"
```

The scorer calls `finish_full` with default Clean transcript mode and a new session per arm. An identical-input control must agree. `--verbatim` changes both arms together. `--include-text` retains hypotheses and should be used only when appropriate. The input manifest itself contains text. Keep manifests, audio, review pages and results private. Use [benchmarking](../../../../docs/benchmarking.md) for longer supervised runs.

- Compute word error rate as total substitutions, deletions and insertions divided by total reference words. Compare candidate minus original in percentage points. Inspect changed words and important names even on ties. Check every changed phrase. A number such as “10” versus “ten” can change a literal score while conveying the same words. Keep the planned score, then label any additional normalization of numbers, punctuation or fillers as a separate sensitivity check. Apply it identically across all arms and preserve genuine number errors.
- The scorer resamples whole speakers in pairs 10,000 times with a fixed seed and reports a percentile interval. Pool case records before resampling. Never count variants as new speakers or average batch intervals. With one speaker it omits the interval. A range spanning zero leaves improvement unresolved. Follow the [block bootstrap rationale](https://www.isca-archive.org/interspeech_2020/liu20c_interspeech.html) and report limits from few speakers or shared scenes.
- For a known clean waveform, score aligned [SI-SDR](https://arxiv.org/abs/1811.02508) and [STOI](https://github.com/mpariente/pystoi) separately. Retain a clean bypass. A different microphone take is never an aligned clean target. [Research on enhancement artifacts](https://arxiv.org/abs/2404.14860) gives a reason to check the actual recognizer even after quality scores improve.

## Replay the signed app

Nemo’s **Voice cleanup** uses Balanced (B). A 2.5 kHz crossover combines DPDFNet2 HR with the original highs, then a streaming spectral filter reduces hiss and blends back speech detail. In **Settings → Dictation**, choose **Audio clips only** if the listener wants quieter speech and recognition already works. Use **Transcription only** to leave a model’s access to the room intact. Use **Audio clips and transcription** to send both paths through the same cleanup. The default is **Audio clips only** with assets installed and **Off** otherwise. Choose **Off** when background sounds matter. **Clean transcript** is an independent text setting.

Follow [the source build instructions](../../../../docs/development.md#voice-cleanup). For an explicitly supplied mono PCM16 WAV, use a new private output directory per mode. The app’s replay command operates under microphone and network denial. Wrap comparisons with the repository benchmark supervisor.

```sh
APP="$HOME/Applications/Nemo.app/Contents/MacOS/nemo"
for mode in off audio-clips transcription both; do
  uv run --offline --no-project scripts/frontier_budget.py screen -- \
    "$APP" preview-voice-cleanup "$TAKE" --mode "$mode" --output "$PRIVATE/$mode"
done
cmp "$PRIVATE/off/speech.wav" "$PRIVATE/audio-clips/speech.wav"
cmp "$PRIVATE/off/clip.wav" "$PRIVATE/transcription/clip.wav"
cmp "$PRIVATE/both/speech.wav" "$PRIVATE/transcription/speech.wav"
cmp "$PRIVATE/both/clip.wav" "$PRIVATE/audio-clips/clip.wav"
```

Compare `clip.wav` before compression with the decoded `clip.m4a`. Verify the sample count, lag, consonants and noise events. Score `speech.wav` with the same recognizer settings in an isolated data directory with cleanup off to avoid double processing. For the earlier crossover baseline, scale the same 48 kHz PCM input by 0.8 before neural inference, apply `preserve_high_band`, undo the gain and quantize to signed 16-bit. For B use the signed app replay. Its rolling two-second noise estimate differs from the listening prototype’s whole-clip percentile. Check the opening pause independently from later pauses and check high consonants against the reference. Keep any speech-level matching in the listening test. A close waveform match verifies implementation fidelity. It cannot establish a quality preference or better recognition. Treat the four original “Sam” takes as tuning data.

## Integration gate

Protect ordinary audio paste. Try a new processing branch outside the input callback in offline replay first. Feed streaming preview, final inference and retries the same candidate waveform. Keep the full-rate attachment independent. Preserve the complete timeline and report any failure. Avoid silently substituting the original after a user selected voice cleanup. Cancel and drop derived state with the recording.

The pinned DPDFNet exports delay output by four 10 ms hops in addition to framing. GTCRN has a 16 ms hop and no extra sample offset in this wrapper. Reset per take, pad a final partial hop, drain delayed audio, flush, then compensate and trim to the input length. Check single-hop output against batched rendering and verify the very last word. Measure first available aligned audio, frame cost, Stop drain, memory, energy and end-to-end Stop p50/p95/p99 under the app's actual load. Fast batch rendering cannot establish live latency.

Require repeatable benefit on the intended task, preserved quiet and clean speech, no missing wanted events and acceptable resource cost before proposing a default. Keep enhancement optional if these disagree. Run `uv run --offline --script "$SKILL/scripts/test_voice_trials.py"` and the repository's Python tests after changes.

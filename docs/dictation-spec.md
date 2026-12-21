# Dictation product specification

**I want to press Start, speak naturally, press Stop on my last word, and keep
writing.** I should be able to look at my document the entire time. I can
ignore every draft, pause mid-sentence, and stop without leaving a gap for
Nemo to catch up.

This is the intended behavior of interactive dictation on Mac. The streaming
requirements apply to Nemo's streaming MLX engine (`engine/`) running
**Cohere Transcribe 2 (2B)**. The 50 ms goal and quality criteria below are
acceptance targets. Current measurements and known tradeoffs are documented in
[Cohere Transcribe 2 engine & benchmarks](cohere-transcribe-2-prototype.md) and
the [encoder-windowing evaluation](next-optimization-encoder-windowing.md).
See the [performance mapping](performance-mapping.md) to find the code behind
each part of the interaction and decide where to improve it.

## The everyday interaction

Imagine the cursor is in a message. I say “Move the review to Thursday at
three” and press Stop immediately after “three.” The last draft I saw was
“Move the review to Tuesday.” Nemo should paste “Move the review to Thursday
at three” once, with my configured formatting. Both the earlier correction
and the last word matter.

```mermaid
sequenceDiagram
    actor Person
    participant Nemo
    participant Editor
    Person->>Nemo: Start
    Nemo-->>Person: Recording indicator when capture is ready
    loop While speaking or pausing
        Person->>Nemo: Audio
        Nemo->>Nemo: Keep audio, reuse work, revise the draft
    end
    Person->>Nemo: Stop
    Note over Nemo,Editor: The latency clock starts here
    alt Right Option or Stop button
        Nemo->>Nemo: Finalize inference and format the text
        Nemo->>Editor: Paste the text
    else Right Command + Right Option
        Nemo->>Nemo: Encode the complete recording as AAC
        Nemo->>Editor: Paste one M4A attachment
    end
    Note over Nemo,Editor: The measured interval ends here
```

| What I need | Expected behavior |
| --- | --- |
| Know when I can speak | Tap Right Option to start hands-free capture, or hold it for 220 ms or longer to talk and release to stop. Pressing Right Option alone silently warms the engine without opening the microphone or showing the recorder. Any other key, modifier or mouse button before 220 ms cancels the press, so Option chords never record. Escape cancels while held. The red indicator and Start cue follow the first input accepted by the audio worker. Speech from that point counts, even while the model loads. If capture fails, explain how to recover. |
| Spell my words | An optional local `vocabulary.txt` (`NEMO_VOCABULARY_PATH`, else `<data dir>/vocabulary.txt`, one term per line, `#` comments, up to 500 terms) gently favors those spellings in the engine, and edits apply to the next dictation. Terms never leave the engine and are never logged. With no file, decoding is unchanged. Hiding the draft makes mid-speech previews sparser (`NEMO_COHERE_HIDDEN_DRAFT_MS`, 600 ms) and keeps pause settling fast. |
| Think between phrases | Silence leaves the recording open within its configured limit. A pause can give inference time to catch up. It never commits a sentence. |
| Watch or hide the words | A visible draft may change anywhere. Hiding it keeps streaming active. Full-draft panels grow inward from the chosen screen edge and keep every line visible. The panel preserves editor focus and keeps Stop and Escape available as text grows. Drafts stay out of the clipboard and editor. |
| Finish in one action | Right Option again or the Stop button ends capture. Freeze capture even while the microphone opens. Clear the draft immediately and indicate progress for longer waits. Deliver as soon as ready, without a confirmation, animation delay, or minimum spinner duration. |
| Continue in my document | I keep the destination focused through delivery. Nemo formats and copies the text, then sends one paste if the same app remains active and no window or field change is detected. A hidden field alone permits an ordinary paste. Clipboard-only mode ends after copying. An automatic paste restores my previous clipboard about 150 ms after it, unless I copied something newer, or it holds concealed, transient or more than 16 MiB of data. It also fits spacing and the first letter's case to the text next to the cursor, using only content-free hints that are never stored or logged. Clear the busy indicator on completion. |
| Share the sound | Right Command + Right Option stops an active recording and copies the complete audio as an M4A file. Keep streaming the draft until Stop. Paste only the file under the same destination and copy-only rules. Never press Return. Setup remains a text test. |
| Hear completion | Keep Stop and finish cues separate by default. An optional compact setting skips finish for successful deliveries within 120 ms. |
| Dictate again | Once ready, Start creates an independent recording. Repeated controls while busy cannot duplicate delivery. Late results from a previous recording cannot appear in the next one. |

## Audio for a listening model

A model such as Astra can use timing, tone and sounds in the room to answer
questions the words alone cannot resolve. Follow the
[OpenAI audio understanding guide](https://developers.openai.com/api/docs/guides/audio-understanding)
by preserving the timeline from capture through Stop. Keep low-level sounds
during pauses, even with transcript cleanup enabled. Derive the clip from
microphone samples before the speech model's 16 kHz conversion. Never mix in
the draft, a generated voice or an automatic prompt.

M4A (`audio/mp4`) is a [supported audio input](https://developers.openai.com/api/docs/guides/audio-understanding#formats-and-limits).
Nemo only copies or pastes the file locally. The receiving app decides how to
pass it to the model. Check attachment and understanding separately. For
example, put a quiet chime between two spoken phrases, paste the clip, and
ask what happened between the phrases and when. Seeing a file in the composer
alone cannot establish that the model heard it.

### Optional voice cleanup

Start with the original recording. When the speaker chooses **Voice cleanup** in
**Settings → Dictation**, use the [selected signal](development.md#voice-cleanup)
from the next Start through Stop. Preserve the timeline and all pauses. Keep
one enhancement pass on the capture worker, outside the microphone callback.
Route it independently to the clip and to the audio used for recognition.
The live draft, final result and any retry must share the same waveform.
**Clean transcript** only changes how the recognizer handles spoken words.

Reduce low-frequency noise while retaining the original high frequencies.
This can keep sibilants and sharp background sounds alike. For questions about
a chime, music or other sounds, keep the original in the audio clip. Voice
cleanup cannot reliably remove another person’s speech. If the requested
processing fails, explain how to disable it and discard the failed take.
Never substitute an unexpected recording.

## What streaming owes the person speaking

The complete captured audio through Stop is authoritative. When I choose audio,
the recording can stand on its own even if no words were recognized. Nemo ends
the preview and exports the recording without waiting for final text. Ordinary
text dictation follows the requirements below.

The draft is a prediction. Nemo should spend the time available during speech
reducing the work left at Stop, even when the person never sees a word of the draft.

1. **Keep capture independent of inference.** Retain the recording while
   processing incoming audio locally. If inference falls behind, skip obsolete
   preview updates and work toward the latest audio. Preserve every captured
   frame needed for finalization.
2. **Reuse valid work.** Carry forward compatible audio computations and
   matching text prefixes within this recording. New context can invalidate
   earlier words. Recompute affected work when the evidence changes. A loaded
   model may serve successive recordings. Their speech and drafts stay isolated.
3. **Give Stop priority.** Freeze the audio boundary immediately. Supersede
   queued previews and interrupt speculative work where possible. Account for
   audio since the last completed inference, including a partial final chunk.
   Waiting for a running preview counts against latency.
4. **Choose the least work that preserves quality.** A supported draft can
   finish quickly. Resolve uncertain words before delivery. If reusable state
   is missing, inconsistent or too old to trust, use the complete recording.
   Missing the speed target is preferable to silently dropping speech.

Preview frequency, cache layout and verification algorithms can evolve.
See the [current Cohere Transcribe 2 implementation](cohere-transcribe-2-prototype.md#architecture)
and [recording panel behavior](live-preview.md).

## Interruptions and recovery

| Situation | Required outcome |
| --- | --- |
| First use or missing permission | Identify the missing model, microphone access or paste permission and provide a route through Setup & Repair. Verify the optional test in its own focused field, distinguish copying from insertion, and clear test text on exit. Keep ordinary speech out of Setup. |
| Cold model, slow draft or failed preview | Keep captured speech available for finalization. Show progress while waiting and allow cancellation. A recording shorter than the first preview still works. |
| Cancel during capture or finalization | Discard pending delivery, suppress retries and ignore late results. Preserve the previous clipboard if cancellation wins before copying. An already dispatched paste cannot be recalled. |
| Silence or empty result | Return to ready without pasting, clearing the clipboard or presenting an older transcript as this result. |
| Final inference fails | Retry one lost connection before delivery with the same audio in memory, only after confirmed engine exit and within the original 60-second finalization budget. Surface any remaining failure and a recovery action. Never substitute an unchecked draft. |
| Paste fails or text does not appear | Distinguish known errors from dispatch. Even if the clipboard write fails, keep the latest ordinary result available through **Copy Last Dictation** until replaced or Nemo quits. Let me paste manually without risking an automatic duplicate. |

After setup, dictation must work offline. Text dictation and cancellation write
no recording file. Only the audio shortcut creates a [temporary attachment](local-only-audit.md#local-data).
It leaves **Copy Last Dictation** unchanged.
The daemon has no recording history. Use only explicitly selected private recordings for replay. Automatic text pastes ask clipboard managers to skip history. Explicit copies stay ordinary. The marker is advisory and the system clipboard can outlive Nemo. See [privacy](local-only-audit.md#local-data) and [recovery after Stop](../verification/reliability/README.md#recovery-after-stop).

## What counts as fast

For **5–15 seconds of speech recording** (inclusive, measured by
`audio_seconds`), target **50 ms or less at each of p50, p95 and p99** from
Stop to paste dispatch. Include natural pauses in recording duration. People
should get the same experience when they finish abruptly.

| Question | Evidence |
| --- | --- |
| How long did I wait? | Report live `stop_to_dispatch_ms` for successful automatic paste dispatches, with sample size, hardware, engine and settings. Include audio finalization, worker wait, inference, formatting, clipboard and dispatch. Count failures, cancellations and clipboard-only outcomes separately. |
| Did text appear where I expected? | Check actual insertion and duplicate count in a focused test field. Dispatch telemetry ends when Nemo sends the keystroke. The destination app can take additional time to display text. |
| Did streaming help? | Replay identical audio at speaking pace. Compare work outstanding at Stop, worker wait, `request_ms` and Stop-to-formatted-text time. Record draft age, uncovered audio and whether reuse, correction or full inference finished the request where observable. |
| What did it cost? | Compare energy during capture, peak memory and idle behavior. Report cold loads, retries and slow outliers alongside the overall distribution. Break out warm runs and abrupt endings so an easy subset cannot stand in for typical use. |

Report all three percentiles and counts for each timing comparison. Include
distinct clips and requests per arm for repeated trials. A faster median with
a slower p95 or p99 is a regression. Label sparse tail estimates and investigate
the slow recordings individually. Report shorter and longer recordings separately.

## Acceptance checks for streaming changes

Use the same recordings, settings and Stop boundaries for the baseline and
candidate. Exercise the installed app for focus, cancellation and delivery.
For each successful case check the complete final text and exactly one
insertion with automatic paste enabled.

| Exercise | Check |
| --- | --- |
| Stop during the last word’s preview update, just after speaking | The final word survives. Repeat with a trailing pause and compare latency and text. |
| Give a name, number or phrase whose interpretation changes late | An earlier mistake can be revised even if the ending already matches. |
| Stop before the first draft, then repeat with drafts hidden | Both produce a complete result. Hidden mode still performs useful work during speech when time permits. |
| Pause mid-sentence, resume, then dictate beyond several draft refreshes | No premature paste, missing segment or repeated overlap. |
| Change each of color, waveform, shape and edge during a pause, then choose a preset | See each edit immediately on the original display, preserving words, timer and meter history. Presets preserve the edge. The recording row stays pinned as more words arrive. |
| Change the preview during finishing, exit and recovery | Never restore a draft, re-enable Stop, postpone dismissal or interrupt delivery. |
| Switch to Meter only or press Stop during a long draft | Clear the visible words and accessibility value immediately. Keep Cancel available until the result is final. |
| Delay or drop a preview, then Stop | Finalization includes the gap. Record how much work had to be redone. |
| Cancel with work pending, then dictate different words | Only the second recording reaches the editor. |
| Stop with Right Command + Right Option after a pause, then dictate text | One playable file includes both sides of the pause. The next Stop pastes only the new text. Neither Stop presses Return. |
| Record silence, disable paste, then simulate failed delivery in separate trials | Verify clipboard contents, visible outcome and recovery against the rules above. |

Compare **exact raw and formatted transcripts** on the frozen corpus against
the approved baseline. Also score word errors against human references and
inspect changed names, numbers and endings. Any transcript change needs a
maintainer decision, even if aggregate word error rate improves. A faster
engine can still add word errors. Report both.

See [benchmarking](benchmarking.md), [live verification](verification.md)
and [delivery timing](delivery-latency.md).

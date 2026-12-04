# Performance mapping

The [dictation spec](dictation-spec.md) describes what someone should experience.
Use this map to find where Nemo Fast can improve that experience. The Rust app
owns recording and delivery. The local Python and MLX engine uses the time while
you speak to reduce the work left at Stop.

```mermaid
flowchart TD
    A[Microphone] --> B[Keep the complete recording]
    A --> C[Stream new audio to Nemo Fast]
    C --> D[Update reusable work]
    D -. Optional draft .-> E[Recording panel]
    B -->|Stop| F[Resolve the final transcript]
    D -->|Reuse what still holds| F
    F --> G[Format and copy]
    G -->|Automatic paste enabled| H[Send paste to the focused app]
```

The two paths meet at Stop. If a preview falls behind, Nemo still has the
audio. If the draft looks finished, Nemo still needs to account for the last
sound and any earlier words that new context could change.

## Where to look

| What the person needs | Which parts of Nemo are responsible |
| --- | --- |
| Know when to speak and keep the first word | The [shortcut](../src/shortcut.rs) reaches the [app event loop](../src/main.rs). [Audio capture](../src/audio.rs) opens the microphone while the [backend](../src/backend.rs) can prepare the model independently. |
| Pause, resume, or hide the draft | The [audio stream](../src/backend/stream.rs) feeds the [live engine](../scripts/nemo_fast/live.py), which schedules work as speech arrives. The [panel](../src/indicator.rs) controls what the person sees. |
| Stop on the last word | The app ends capture and submits the complete recording. The live engine coordinates Stop with any running preview. The [rolling runtime](../scripts/nemo_fast/rolling.py) decides what to reuse, check, correct or recompute. |
| Keep writing in the same document | [Output](../src/output.rs) formats the final text, writes the clipboard and optionally sends paste. The event loop handles empty results and **Copy Last Dictation**. Only the destination can show whether insertion succeeded. |
| Cancel, recover, and dictate again | The event loop matches results to the active operation. The [backend](../src/backend.rs) manages worker recovery and [deadlines](../src/backend/deadline.rs). Output checks cancellation again before delivery. |
| Set up once and work offline | [Setup & Repair](../src/setup.rs) helps resolve missing assets and permissions. Inference runs locally. [Recording retention](../src/replay_capture.rs) for replay is opt-in. See [privacy](privacy-review.md). |

## How to choose an improvement

Start with a recording where the experience fell short. For a slow Stop, follow
the [timing events](delivery-latency.md) from audio finalization through worker
wait, inference and delivery. Look inside the slow interval before choosing a
change. Some timings overlap.

For example, two people can experience the same delay for different reasons.

- **Stop waited for a preview.** Look at when the live engine starts work and
  where it can yield. Check whether the next run leaves more audio unfinished.
- **Stop started promptly but had to correct the draft.** Look at what the
  rolling runtime could have checked during speech. Replay a phrase where the
  ending matches but an earlier name changes.

If the text was ready quickly but appeared late, follow delivery into a focused
test field. Check for exactly one insertion. Dispatch timing ends at the keystroke.

Use [paced replay](benchmarking.md) to compare the same speech and Stop boundary.
Check exact raw and formatted text, word errors, energy and memory. Bring any
transcript change to the maintainer. Then [verify the installed app](verification.md)
against the relevant [acceptance cases](dictation-spec.md#acceptance-checks-for-streaming-changes).

The goal is **50 ms from Stop to paste dispatch** at p50, p95 and p99 for
5–15 second recordings. Report live `stop_to_dispatch_ms` with sample counts
and separate unsuccessful outcomes. See [Nemo Fast](nemo-fast.md) for current
measurements and tradeoffs.

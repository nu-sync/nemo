# Where dictation spends time

The [dictation spec](dictation-spec.md) defines what the person speaking should
experience. Follow one session through the Rust daemon and Cohere Transcribe 2
to locate a delay. Load, capture, draft work and sound playback overlap.

```mermaid
flowchart TD
    A[Start] --> B[Open input on audio worker]
    A --> C[Prepare model on engine worker]
    B --> D[First samples accepted]
    D --> E[Listening and Start cue]
    D --> F[Keep audio and stream chunks]
    C --> G[Compute a provisional draft]
    F --> G
    H[Stop] --> I[Freeze capture and retire draft]
    I --> J[Drain remaining samples]
    F --> J
    J -->|Text| T[Send StopTail]
    J -->|Audio| U[Encode AAC and copy file URL]
    U --> N
    I --> K[Capture destination]
    G --> L[Resolve final text]
    T --> L
    L --> M[Format and copy]
    K --> N{Same destination?}
    M --> N
    N -->|Eligible| O[Dispatch one paste]
    N -->|Changed| P[Offer manual paste]
    J --> R[Close stream]
    R --> S[Ready for the next session]
    O --> S
    P --> S
```

## Follow the clock

| Interval | Implementation and observable boundary |
| --- | --- |
| Input to request | [Hotkey](../crates/nemo-daemon/src/hotkey.rs) and [event loop](../crates/nemo-daemon/src/main.rs) stamp actions before queueing them. The [coordinator](../crates/nemo-daemon/src/coordinator.rs) preserves the first Stop across a slow open. Enqueue timings include handling and submission. |
| Opening the microphone | [Input discovery](../crates/nemo-daemon/src/audio_devices.rs) can reuse device metadata. [Configuration](instant-dictation-results.md#input-configuration-at-start) reads the current format at every Start. [Capture](../crates/nemo-daemon/src/capture.rs) times discovery, configuration, stream build and play separately. Compare the first observed samples at drain time with the UI's Listening transition and the [sound worker](../crates/nemo-daemon/src/sounds.rs) play call. |
| During speech | [Scheduler](../engine/nemo_engine/cohere_scheduler.py) keeps recording context while [MLX](../engine/nemo_engine/cohere_v2.py) encodes and verifies. [Overlay](../crates/nemo-daemon/src/ui.rs) displays only the current session's optional draft. |
| Voice cleanup | [Routing](../crates/nemo-daemon/src/capture/paths.rs) runs [one enhancer](../crates/nemo-daemon/src/voice_cleanup.rs) on the capture worker when enabled. At 48 kHz, the first aligned output requires six 10 ms input hops. The filter retains 1 ms of context. Measure startup, live draft age and the final partial block separately. Text Stop skips the clip-only flush. |
| Stop to formatted text | [Capture](../crates/nemo-daemon/src/capture.rs) drains the ring, flushes the resampler and forwards the tail. [Engine worker](../crates/nemo-daemon/src/engine_worker.rs) handles queued audio, IPC, retries and the final result. Compare total engine time, pending work, encode and score. Asynchronous GPU work can cross the last two timers. |
| Formatted text to dispatch | [Delivery](../crates/nemo-daemon/src/delivery.rs) records clipboard and paste times. The [destination guard](../crates/nemo-daemon/src/delivery/destination.rs) checks focus and dispatches to the original process. |
| Dispatch to insertion | Setup observes its own field for a bounded interval. Dispatch alone cannot tell when another app rendered text. |
| Audio Stop to dispatch | [Audio clip](../crates/nemo-daemon/src/audio_clip.rs) encodes the native-rate buffer on the delivery worker. The file follows the same destination checks. Preview cleanup follows dispatch. |
| Stop to next Start | [State](../crates/nemo-daemon/src/state.rs) joins worker completion with the microphone closure receipt. [Session](../crates/nemo-daemon/src/session.rs) carries cancellation and delivery intent. Compare Stop to close and Stop to idle separately. |

## Judge the result

For 5–15 second recordings, target **50 ms or less at p50, p95 and p99**
from Stop to successful frontmost paste dispatch. Include the count over 50 ms,
sample size and all other outcomes. Inspect shorter and longer clips separately.
The [December evaluation](instant-dictation-results.md) includes a measured
baseline and [next experiments](instant-dictation-results.md#next-latency-experiments)
for preview scheduling, encoder throughput and microphone startup.

Use [paced replay](benchmarking.md) to hold audio and Stop boundaries constant.
Compare exact raw and formatted text, word errors, final words, energy and peak
memory. A draft's last text change does not measure uncovered audio. Use
replay profiling to inspect coverage. Retest with profiling off before drawing
performance conclusions. [Installed verification](verification.md) of visible
insertion requires authorization and remains a separate check.

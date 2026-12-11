# Live dictation preview

The panel stays out of the way of the active editor. Its controls keep the
same positions as the draft expands away from the chosen edge. Right Option toggles dictation.
Escape cancels pending work.

| What you see | What to do |
| --- | --- |
| Opening mic… | Wait for Listening. Stop works here too. |
| Listening and the red recording indicator | Speak now. The audio worker has accepted input. The model may still be loading. |
| Live draft | Keep speaking naturally. The draft can change, including earlier names and numbers. |
| Time remaining | The last ten seconds count down to automatic completion at two minutes. |
| Stop | Provisional text disappears immediately, including its accessibility value. Short waits leave the controls still. Longer waits show Transcribing. |
| Recovery hint | Read the action in the panel. Use ⌘V for a copy-only fallback or Copy Last Dictation from the menu after a delivery error. |

## Customize the panel

Open **Settings → Dictation**. The example uses the same renderer as the
live panel, with a fixed sentence and simulated levels. It never displays a
previous recording. The buttons inside the example are illustrative.
**Try dictation…** opens the real test field in Setup & repair.

| Setting | Choices | Takes effect |
| --- | --- | --- |
| While speaking | **Live draft** (default) or **Meter only** | Immediately. Hiding words clears the native text value. |
| Preview shape | **Classic** (default) joins the draft and controls. **Split** detaches a narrower bubble. | On the next dictation |
| Preview position | **Bottom center** (default) or **Top center** | On the next dictation |

Classic shows up to nine lines and Split up to four. Longer drafts scroll.
The active panel keeps its shape and position through Stop, even if you
change Settings mid-sentence. Streaming and final verification continue
in Meter only. Drafts stay out of the clipboard and logs. The panel honors
Reduce Motion and stops scheduling updates once hidden and idle.

See the [statechart and shape requirements](../verification/preview/README.md)
for the session rules and the checks every new shape must pass.

## Sounds

The Start cue follows the worker's first accepted input. A Stop or Cancel
before the cue plays can suppress it. Stop and finish are separate by default.
**Settings → Sounds → Compact finish** keeps Stop and skips the separate
completion sound for successful pastes or configured clipboard-only copies
within 120 ms. Sound spacing never delays dispatch. Select Off to disable
recording cues.

## Setup and recovery

When a check is missing, **Setup & Repair** shows the next action and its
consequences. Once ready, the test comes first. Select Start or focus the test
field and press Right Option. The test clears that field, then observes the
actual edit for 500 ms. It credits one exact copy of the expected text.
A missing, duplicated or edited result cannot pass. Focus loss cancels pending
test delivery. Closing the pane clears the field. Clipboard-only mode can test
transcription and copying, without proving insertion.

Ordinary sessions never populate the test field. A test does not replace the
ordinary **Copy Last Dictation** slot. As with other paste operations, the
system clipboard can retain the test text after the window closes.

## Inspect without recording

From the repository root, use the offscreen renderer with isolated paths.

```sh
preview="$(mktemp -d)"
export NEMO_DATA_DIR="$preview/data" NEMO_APP_PATH="$preview/Nemo.app"
mbx build --locked -p nemo-daemon
target/debug/nemo-daemon preview-overlay --output "$preview/overlay"
NEMO_PREVIEW_REDUCE_MOTION=1 target/debug/nemo-daemon preview-overlay --output "$preview/reduced"
for theme in light dark; do
  NEMO_PREVIEW_APPEARANCE="$theme" target/debug/nemo-daemon preview-preferences --output "$preview/$theme"
done
```

These fixtures use synthetic levels and example text. They exercise layout
without a live microphone, keyboard event, paste or sound. See [delivery
timing](delivery-latency.md) and the [acceptance checks](dictation-spec.md).

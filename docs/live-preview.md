# Live dictation preview

The panel stays out of the way of the active editor. Its controls keep the
same positions as the draft expands away from the chosen edge. Right Option toggles dictation.
Escape cancels pending work.

| What you see | What to do |
| --- | --- |
| Three dots or Opening mic… | Wait for the red recording indicator and timer. Stop works here too. |
| Red recording indicator and timer | Speak now. The audio worker has accepted input. The model may still be loading. |
| Words appearing as you speak | Keep speaking naturally. The draft can change, including earlier names and numbers. |
| Time remaining | The last ten seconds count down to automatic completion at two minutes. |
| Stop | Provisional text disappears immediately, including its accessibility value. Short waits leave the controls still. Longer waits show three dots or Transcribing. |
| Recovery hint | Read the action in the panel. Use ⌘V for a copy-only fallback or Copy Last Dictation from the menu after a delivery error. |

## Customize the panel

Open **Settings → Customization** and select a theme to see it in the
example. Choose **Bottom center** or **Top center** under **Preview position**.
Nemo starts with **Classic** at the bottom center. Your choices apply to
the next dictation.

![Customization with Slate selected and the recording preview at the bottom center](images/preview-customization.png)

The example uses the live panel’s renderer with simulated audio levels and
a sample sentence. It never opens the microphone or shows a previous recording.
To try the real controls, open **Settings → Dictation → Try dictation…**.

Under **Settings → Dictation → While speaking**, choose **Live draft**
(the default) to see words or **Meter only** to hide them. Switching to
Meter only clears the words immediately, including their accessibility value.

### Full draft

These ten themes keep the words and recorder together in one panel. At the
bottom center the draft grows upward. At the top center it grows downward.
The red recording indicator, elapsed time, waveform and square Stop icon stay
on one row. Click the square or press Right Option to finish. Press Escape
to cancel, including while Nemo finishes. VoiceOver labels identify the draft,
the recording state and the Stop button.

The waveform follows your voice. Nemo measures energy and positive and
negative peaks every 5 ms. The display draws from this history at up to
120 Hz, so short sounds survive between frames. The preview receives these
measurements without a copy of the recording.

| Theme | Surface and type | Audio visualization |
| --- | --- | --- |
| Slate | Graphite with medium-weight system type | Two fine white and silver waves |
| Linen | Warm ivory with Georgia | Rounded brown bars |
| Tide | Deep teal with system type | Crossing turquoise ripples |
| Ember | Plum with Avenir Next Medium | Mirrored coral bars with peach tips |
| Iris | Lavender with medium-weight system type | Solid violet wave |
| Fern | Evergreen with Avenir Next | Rows of green dots |
| Quartz | Frosted glass with larger system type | Fine blue bars |
| Ink | Light gray with monospaced type | Black oscilloscope trace |
| Halo | Charcoal with rounded type | Moving lilac beads |
| Aurora | Indigo with medium-weight system type | Layered cyan and orchid waves |

There is no line cap. If the draft reaches the height of the available
desktop, the panel widens around the fixed recording row. On a small display
or with very long text, the type gets smaller to keep the whole draft in view.

### Original themes

Classic and Split retain their original controls and scrollable previews.
Classic shows up to nine lines and Split shows up to four in a separate panel.
Scroll back to read an earlier line, then scroll to the end to resume following
the newest words.

The active panel keeps its theme and position through Stop, even if you
change Settings mid-sentence. Streaming and final verification continue
in Meter only. Drafts stay out of the clipboard and logs. The panel honors
Reduce Motion and stops scheduling updates once hidden and idle.

See the [preview statechart](../verification/preview/README.md)
for the session rules and the checks every new theme must pass.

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

## Measure motion

With the same isolated paths, build the release examples. The first renders a
22-second comparison at 60 frames per second. Open the resulting HTML file
to switch themes, edges and desktop colors or scrub through the same words.
The second displays a real nonactivating panel on the screen under
the pointer. Each five-second cycle includes a correction, pause, long
draft and finish. Both use synthetic input.

```sh
mbx build --locked --release -p nemo-daemon --examples
target/release/examples/preview-frames --output "$preview/comparison"
open "$preview/comparison/index.html"
for hz in 60 120; do
  target/release/examples/preview-motion --shape Slate --edge bottom --fps "$hz" --duration 10 --idle-seconds 2
done
```

To replay the same spoken passage in both examples, generate an optional
fixture with macOS's Samantha voice and ffmpeg. The fixture only drives the
meter. The words and correction follow a script. Neither example plays sound.

```sh
uv run --no-project verification/preview/comparison/speech.py "$preview/speech.pcm"
target/release/examples/preview-frames --synthetic-pcm "$preview/speech.pcm" --output "$preview/comparison"
target/release/examples/preview-motion --synthetic-pcm "$preview/speech.pcm" --shape Slate --edge top --fps 120 --duration 22
```

The visible example measures display callbacks, missed target intervals,
process CPU as a percentage of one core, and wakeups during playback and
after dismissal. The display and system power policy determine the actual
refresh rate. Use Instruments to check presented frames separately. For
example, on a ProMotion display, run the following command and inspect the
preview-motion process in the Hitches and Frame Lifetimes tracks.

```sh
xcrun xctrace record --template 'Animation Hitches' --time-limit 18s \
  --output "$preview/slate.trace" --target-stdout "$preview/slate.log" \
  --launch -- "$PWD/target/release/examples/preview-motion" \
  --shape Slate --fps 120 --duration 10 --idle-seconds 2
```

Use frame lifetimes associated with the app's updates. A deliberate pause
on a static status label can leave a gap between updates. Count missed
refreshes during reported hitches separately from late display callbacks.

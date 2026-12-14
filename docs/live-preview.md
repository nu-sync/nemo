# Live dictation preview

The panel stays out of the way of the active editor. Its controls keep the
same positions as the draft expands away from the chosen edge. Right Option toggles dictation.
Escape cancels pending work.

| What you see | What to do |
| --- | --- |
| Three progress dots | Wait for the red recording indicator and timer. Stop works here too. |
| Red recording indicator and timer | Speak now. The audio worker has accepted input. The model may still be loading. |
| Words appearing as you speak | Keep speaking naturally. The draft can change, including earlier names and numbers. |
| Time remaining | The last ten seconds count down to automatic completion at two minutes. |
| Stop | Provisional text disappears immediately, including its accessibility value. Short waits leave the controls still. Longer waits show three progress dots. |
| Recovery hint | Read the action in the panel. Use ⌘V for a copy-only fallback or Copy Last Dictation from the menu after a delivery error. |

## Customize the panel

Open **Settings → Customization**. Choose a **Preset** for a complete look
or adjust **Color**, **Shape** and **Waveform** independently. For example,
choose Aurora, then try Silk under Waveform. This keeps Aurora’s colors and
Capsule shape with the solid wave from Iris. Changing tabs only browses the
choices. A checkmark identifies the current choice and **Custom** marks a mix.

![Nemo Customization showing all 30 presets with Aurora at the top center](images/preview-customization.png)

Every selection updates both the example and a running dictation, even during
silence. The words, elapsed time and audio history carry over. The example
animates silently with simulated speech. Under **Waveform**, the selected
tile moves in sync with the example. The other tiles stay still so you can
scan all 30 choices. Reduce Motion keeps the example still. Opening
Customization never starts the microphone or displays a previous recording.
To experiment without sending anything, cancel the recording with Escape.

Choose **Bottom center** to grow upward or **Top center** to grow downward.
Switching presets keeps the position. Nemo starts with Classic at the bottom.
Existing saved themes become presets. Split moves to the single-panel Classic
and Halo moves to Aurora.

### Reading the draft

All combinations keep the full draft and the recording row together.
The red indicator, timer, waveform and square Stop icon stay pinned while
words wrap. Click the square or press Right Option to finish. Escape also
cancels while Nemo finishes. VoiceOver identifies the draft, recording state
and Stop button. If the draft would exceed the available desktop height,
the panel widens around the recording row, then reduces type size as needed.

Choose **Settings → Dictation → While speaking → Meter only** to clear the
words immediately, including their accessibility value. Streaming and final
verification continue. Choose **Live draft** to show words again. Drafts
stay out of the clipboard and logs. The panel honors Reduce Motion and pauses
animation when hidden.

During dictation, Nemo asks macOS to keep the panel visible when you swipe
between desktops and full-screen apps. The next recording opens on the
current Space. The panel leaves keyboard focus with your editor. While the
panel is up, Nemo confirms with macOS that it is being displayed and
[repairs it](../verification/reliability/README.md#recording-panel-visibility)
within about a fifth of a second if not.

### Colors and presets

The Color tab changes the surface, text and waveform colors together.
Presets also apply the shape and waveform listed here.

| Preset | Colors | Shape | Waveform |
| --- | --- | --- | --- |
| Aurora | Cyan and orchid over a midnight violet gradient. | Capsule | Flow |
| Iris | Deep violet on pale lilac. | Round | Silk |
| Tide | Seafoam and turquoise on deep teal. | Cove | Current |
| Quartz | Sapphire on translucent, frosted white. | Panorama | Fine |
| Slate | White and silver on solid graphite. | Slim | Echo |
| Bluebell | Cobalt and mulberry over powder blue. | Card | Fold |
| Glacier | Glacial blue and snow on a navy gradient. | Cut | Facets |
| Mist | Petrol blue and indigo on sea glass. | Round | Strings |
| Cobalt | Ice blue and apricot over saturated royal blue. | Panorama | Peaks |
| Ink | Carbon black on cool white. | Console | Scope |
| Fern | Fresh lime on forest green. | Leaf | Steps |
| Matcha | Olive green and toasted amber on light sage. | Book | Ridge |
| Lagoon | Mint and sunlight across a dark lagoon. | Cove | Plume |
| Mint | Jade and denim blue on cool mint. | Capsule | Outline |
| Moss | Chartreuse and honey on dark olive. | Cut | Fins |
| Linen | Walnut on warm ivory. | Book | Bars |
| Ember | Coral and gold over smoldering burgundy. | Leaf | Flare |
| Honey | Burnt orange and bronze on pale honey. | Slim | Levels |
| Copper | Copper and turquoise over dark umber. | Console | Fold |
| Peach | Persimmon and plum on soft peach. | Cove | Brush |
| Plum | Pink and marigold over rich aubergine. | Round | Flow |
| Rose | Raspberry and purple on a rose wash. | Leaf | Plume |
| Cherry | Blush and champagne on black cherry. | Card | Outline |
| Orchid | Magenta and indigo on pale orchid. | Panorama | Cascade |
| Dusk | Sunset peach and lavender on dusky purple. | Book | Ridge |
| Sand | Espresso and dark teal on warm stone. | Console | Peaks |
| Neon | Electric lime and aqua on blue black. | Cut | Strings |
| Pearl | Steel and muted violet on pearl gray. | Slim | Fine |
| Eclipse | Pale gold and bright white on near black. | Capsule | Cascade |
| Classic | Cobalt and sky blue on soft black. | Card | Levels |

### Shapes

Widths are in points before fitting long drafts to the screen.

| Shape | Width | Appearance |
| --- | ---: | --- |
| Card | 464 | A balanced rectangle with gently rounded corners. |
| Capsule | 472 | A long pill with a medium-weight system font. |
| Round | 442 | Full curves and generous, rounded lettering. |
| Slim | 386 | A narrow pill with a compact, sturdy face. |
| Panorama | 538 | A broad reading column with larger type. |
| Book | 464 | An inset reading panel set in Georgia. |
| Console | 480 | Tight corners and a monospaced system font. |
| Leaf | 420 | Opposite curved corners with geometric lettering. |
| Cove | 452 | A curved control edge with a flatter draft edge. |
| Cut | 450 | Beveled corners with clean, open lettering. |

### Waveforms

Each visualization uses the same voice history. Nemo measures energy and
both peak magnitudes every 5 ms. AppKit draws from these measurements at
up to 120 Hz. Changing waveforms does not require capturing another word.

Each recording starts with a fresh estimate of the room sound. A steady
fan may move the wave briefly before it settles. Speech well above that
background registers immediately. Sudden sounds can still move the wave,
and a very soft voice close to the background level may look quieter.
This adjustment only affects the drawing. Nemo sends the original audio
to the speech engine.

| Waveform | Movement |
| --- | --- |
| Flow | Two colored traces cross over a translucent ribbon. |
| Silk | A solid silhouette follows both peaks of your voice. |
| Current | Three closely spaced lines follow each syllable. |
| Fine | A dense row of fine, rounded vertical strokes. |
| Echo | A fine trailing line follows a brighter lead. |
| Bars | Wide, softly rounded bars scroll from right to left. |
| Scope | A single fine line follows quick changes in speech. |
| Flare | Two-tone bars spread out from the center. |
| Steps | A segmented meter grows in small rectangular steps. |
| Peaks | Two-tone columns show upper and lower peaks separately. |
| Outline | Two outlines surround the shape of each word. |
| Ridge | A filled landscape with a contrasting crest. |
| Plume | Twin plumes unfold from the newest sound at the center. |
| Strings | Five fine strands fan apart and meet as you speak. |
| Fins | Slanted blades lean into the strongest syllables. |
| Fold | A fine line folds through a translucent voice envelope. |
| Facets | Angular peaks meet along a sharp, faceted edge. |
| Cascade | Three staggered ridges fade behind the front trace. |
| Brush | A fluid brushstroke bends and thickens with each syllable. |
| Veil | Overlapping translucent waves follow the rise and fall of speech. |
| Braid | Two thick strands weave around a fine center line. |
| Canyon | Facing ridges open a winding gap as your voice grows. |
| Swell | A smooth, mirrored wave rolls outward from the center. |
| Delta | A staircase traces the strongest peak of each short interval. |
| Prism | Two-tone diamonds stretch with the peaks of your voice. |
| Harp | Fine vertical strings follow a bending voice contour. |
| Radar | Paired bars fan out from the center above and below a narrow gap. |
| Rails | Short horizontal strokes follow the upper and lower contours. |
| Bloom | Tapered petals spread out on either side of the newest sound. |
| Levels | Equalizer bars with brighter loud passages. |

### Design checks

The palettes use separate roles for the surface, text and two traces,
following [Radix’s guidance on color roles](https://www.radix-ui.com/colors/docs/palette-composition/understanding-the-scale).
We test the base text color at 7:1 and both trace colors and the recording
indicator at 3:1 against each gradient’s endpoints and midpoint. The checks
include black and white desktops behind Quartz. These are design targets
informed by W3C guidance for [text](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum)
and [graphics](https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast).
Faint supporting fills, antialiasing and motion still need visual review.

See the [preview statechart](../verification/preview/README.md)
for the session rules and checks each design must pass.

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
target/release/examples/preview-frames --presets Aurora,Iris,Tide,Glacier,Neon,Orchid --output "$preview/comparison"
open "$preview/comparison/index.html"
for hz in 60 120; do
  target/release/examples/preview-motion --preset Slate --edge bottom --fps "$hz" --duration 10 --idle-seconds 2
done
```

For a silent, interactive test of the real Settings picker and panel, run
the command below. The example keeps changes in memory and has no delivery
target. Close the window or click the square to end the demo. Use
`--cycle` to switch presets automatically every half second. Omit
`--presets` from the comparison export for the full catalog of 79,200 PNGs.

```sh
target/release/examples/preview-motion --picker --preset Aurora --shape Round --waveform Flow --edge top --fps 120 --duration 90
```

To replay the same spoken passage in both examples, generate an optional
fixture with macOS's Samantha voice and ffmpeg. The fixture only drives the
meter. The words and correction follow a script. Neither example plays sound.

```sh
uv run --no-project verification/preview/comparison/speech.py "$preview/speech.pcm"
target/release/examples/preview-frames --presets Aurora,Iris,Tide,Glacier,Neon,Orchid --synthetic-pcm "$preview/speech.pcm" --output "$preview/comparison"
target/release/examples/preview-motion --synthetic-pcm "$preview/speech.pcm" --picker --preset Aurora --edge top --fps 120 --duration 90
```

To check Spaces, swipe to another desktop and a full-screen app during
playback. Watch for a continuous timer, a visible waveform and unchanged
keyboard focus. Stay on the new Space through the next recording and check
that the panel reappears there. The [overlay model](../verification/reliability/Overlay.tla)
checks the order of these events. A physical swipe also tests how macOS
composites the panel during the transition.

The visible example measures display callbacks, missed target intervals,
process CPU as a percentage of one core, and wakeups during playback and
after dismissal. The display and system power policy determine the actual
refresh rate. Use Instruments to check presented frames separately. For
example, on a ProMotion display, run the following command and inspect the
preview-motion process in the Hitches and Frame Lifetimes tracks.

```sh
xcrun xctrace record --template 'Animation Hitches' --time-limit 25s \
  --output "$preview/cycle.trace" --target-stdout "$preview/cycle.log" \
  --launch -- "$PWD/target/release/examples/preview-motion" \
  --synthetic-pcm "$preview/speech.pcm" --cycle --edge top --fps 120 --duration 17 --idle-seconds 2
```

Use frame lifetimes associated with the app's updates. A deliberate pause
on a static status label can leave a gap between updates. Count missed
refreshes during reported hitches separately from late display callbacks.

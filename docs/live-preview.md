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
or mix 150 colors, 10 shapes and 150 waveforms yourself. Presets, colors and
waveforms come in five families of 30. For example, choose Aurora from
**Pink & purple**, then try Silk under **Waveform → Ribbons**. This keeps
Aurora’s colors and Capsule shape with the solid wave from Iris.

Changing tabs or families only browses the choices. Each tab opens at your
current choice, which has a checkmark. After browsing other families, click
the tab again to return to it. **Custom** marks a mix.

![Nemo Customization showing the pink and purple presets with Aurora selected](images/preview-customization.png)

Every selection updates both the example and a running dictation, even during
silence. The words, elapsed time and audio history carry over. The example
animates silently with simulated speech. Under **Waveform**, the selected
tile moves in sync with the example. The other tiles stay still so they are
easy to compare. Reduce Motion keeps the example still. Opening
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
Presets also apply a shape and waveform chosen to suit them. Point at a tile
to read its description.

![All 150 presets in five color families](images/preview-presets.png)

| Family | Light surfaces | Dark surfaces |
| --- | --- | --- |
| Blue | Quartz, Frost, Polar, Mist, Breeze, Aqua, Powder, Sky, Azure, Horizon, Bluebell, Hydrangea | Tide, Peacock, Marine, Fjord, Abyss, Glacier, Denim, Storm, Blueprint, Cobalt, Sapphire, Lapis, Navy, Midnight, Orca, Harbor, Nocturne, Indigo |
| Green | Mint, Aloe, Spearmint, Clover, Sage, Meadow, Matcha, Pistachio, Celery, Lime, Avocado, Melon | Fern, Forest, Ivy, Holly, Malachite, Emerald, Moss, Olive, Kelp, Basil, Jungle, Jade, Lagoon, Spruce, Juniper, Borealis, Venom, Terminal |
| Warm | Linen, Sand, Butter, Lemon, Honey, Marigold, Tangerine, Apricot, Papaya, Sunrise, Peach, Coral | Ember, Rust, Brick, Paprika, Lava, Volcano, Copper, Cinnamon, Sunset, Campfire, Saffron, Amber, Mahogany, Cocoa, Bourbon, Bronze, Espresso, Tiger |
| Pink & purple | Rose, Blush, Sakura, Peony, Flamingo, Taffy, Orchid, Mauve, Lilac, Lavender, Iris, Opal | Aurora, Dusk, Twilight, Nebula, Arcade, Violet, Amethyst, Grape, Raisin, Velvet, Plum, Fuchsia, Mulberry, Sangria, Cherry, Ruby, Garnet, Merlot |
| Neutral | Snow, Paper, Ivory, Porcelain, Pearl, Ink, Chalk, Bone, Dove, Silver, Stone, Fog | Slate, Graphite, Smoke, Steel, Gunmetal, Titanium, Charcoal, Basalt, Carbon, Obsidian, Raven, Neon, Eclipse, Onyx, Noir, Volt, Laser, Classic |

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
background registers immediately. Sudden sounds, such as a click or a
breath, can still move the wave.

**Sensitivity**, beside the example, sets how far a sound must rise above the
room before the wave moves. It applies to all 150 waveforms, and presets
leave it alone.

| Sensitivity | Choose it when |
| --- | --- |
| Low | People talk or a TV plays nearby. Soft words may look small. |
| Medium (recommended) | You want a calm wave in pauses and a full one when you speak. |
| High | You speak softly. More of the room shows. |

This only affects the drawing. Nemo sends the original audio to the speech
engine. See [how it works and what we measured](waveform-sensitivity.md).

![All 150 waveforms in five families, drawn in Aurora’s colors](images/preview-waveforms.png)

| Family | Movement | Waveforms |
| --- | --- | --- |
| Lines | Traces, strands and coils follow your voice. | Flow, Current, Echo, Scope, Outline, Strings, Braid, Cascade, Glow, Twin, Stitch, Contour, Ripple, Zigzag, Helix, Coil, Chorus, Mirage, Circuit, Wake, Staff, Cord, Lane, Comet, Tremor, Bounce, Pluck, Drift, Plait, Saw |
| Ribbons | Filled shapes swell, fold and settle. | Silk, Ridge, Plume, Fold, Facets, Brush, Veil, Canyon, Swell, Delta, Dunes, Lantern, Ocean, Drape, Shadow, Agate, Terrace, Twist, Vapor, Lens, Summit, Flame, Pleat, Louver, Hatch, Ombre, Mirror, Cloud, Banner, Geode |
| Dots | Beads, lamps and pixels grow or light up. | Steps, Rails, Beads, Buoys, Halftone, Matrix, Checkers, Confetti, Bubbles, Morse, Discs, Rings, Chain, Abacus, Braille, Stipple, Runway, Stereo, Necklace, Pebbles, Pianola, Zodiac, Polka, Fizz, Meteors, Dice, Punch, Pixels, Sequins, Cairn |
| Patterns | Small drawings open, turn or grow. | Prism, Bloom, Chevron, Twinkle, Hearts, Plus, Daisy, Vine, Bunting, Sails, Honeycomb, Drops, Sonar, Hourglass, Bolt, Shoal, Pines, Lunar, Sparks, Brackets, Melody, Dials, Rainbow, Feather, Zipper, Trellis, Tulips, Curls, Flutter, Weave |
| Bars | Columns and meters rise and fall. | Fine, Bars, Flare, Peaks, Fins, Harp, Radar, Equalizer, Icicles, Piano, Triad, Barcode, Slats, Stack, Hollow, Tubes, Candles, Gauge, Barbell, Pins, Fade, Seesaw, Reeds, Skyline, Pivot, Faders, Heat, Wedge, Tally, Levels |

### Design checks

The palettes use separate roles for the surface, text and two traces,
following [Radix’s guidance on color roles](https://www.radix-ui.com/colors/docs/palette-composition/understanding-the-scale).
We test the base text color at 7:1 and both trace colors and the recording
indicator at 3:1 against each gradient’s endpoints and midpoint. The checks
include black and white desktops behind Quartz. These are design targets
informed by W3C guidance for [text](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum)
and [graphics](https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast).
Faint supporting fills, antialiasing and motion still need visual review.

Each waveform must react to speech within 120 ms, return to rest in silence
and stay inside its own area at full volume. Unit tests check all 150.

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
`--presets` from the comparison export for the full catalog of 396,000 PNGs.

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

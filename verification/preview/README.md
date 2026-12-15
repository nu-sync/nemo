# Live preview statechart

Appearance is editable throughout a recording. Stop stays pinned as words
wrap. Choosing a different geometry explicitly moves the row. Changing a
color or waveform leaves the geometry alone.

| Region | Rule | Enforcement |
| --- | --- | --- |
| Session | Stop is available during Opening and Listening. Escape also works during Finishing. | `OverlayPhase::controls` and `DaemonState::cancel_hotkey_active` |
| While speaking | Only Listening with Live draft selected may display provisional text. | `OverlaySnapshot::from_state` and `OverlayController::apply_with_appearance` |
| Position | Keep the original display. Grow away from the chosen edge. | `Edge::y` and `screen_anchor` |
| Color | Choose a surface with compatible text, trace colors and recording red. | `Palette::colors` |
| Shape | Fit the whole draft using one outline, typeface and column. | `Shape::geometry` and `fit_draft` |
| Waveform | Reuse the same audio history across edits. | `CanvasState::draw_waveform` |

These regions run together. Any saved combination can be an initial choice.
The default is Live draft at the bottom with Classic, Card and Levels.
One preset can change color, shape and waveform in a single step. The
diagram shows individual edits for two examples of each choice.

```mermaid
---
title: "Nemo draft preview"
---
stateDiagram-v2
  direction LR
  state "At the same time" as all {
    state "Session" as r0 {
      s0: Hidden
      s1: Opening
      s2: Exiting
      s3: Finishing
      s4: Listening
      s5: Recovery
      [*] --> s0
      s0 --> s1: Start
      s1 --> s2: Cancel or finish
      s1 --> s3: Stop
      s1 --> s4: First input
      s1 --> s5: Show hint
      s2 --> s0: Dismiss
      s2 --> s1: Start
      s3 --> s2: Cancel or finish
      s3 --> s5: Show hint
      s4 --> s2: Cancel or finish
      s4 --> s3: Stop
      s4 --> s5: Show hint
      s5 --> s0: Dismiss
      s5 --> s1: Start
    }
    --
    state "While speaking" as r1 {
      s6: Meter only
      s7: Live draft
      [*] --> s6
      [*] --> s7
      s6 --> s7: Change now
      s7 --> s6: Change now
    }
    --
    state "Position" as r2 {
      s8: Bottom
      s9: Top
      [*] --> s8
      [*] --> s9
      s8 --> s9: Move
      s9 --> s8: Move
    }
    --
    state "Color" as r3 {
      s10: Aurora
      s11: Iris
      [*] --> s10
      [*] --> s11
      s10 --> s11: Recolor
      s11 --> s10: Recolor
    }
    --
    state "Shape" as r4 {
      s12: Capsule
      s13: Round
      [*] --> s12
      [*] --> s13
      s12 --> s13: Reshape
      s13 --> s12: Reshape
    }
    --
    state "Waveform" as r5 {
      s14: Flow
      s15: Silk
      [*] --> s14
      [*] --> s15
      s14 --> s15: Switch trace
      s15 --> s14: Switch trace
    }
  }
```

## Implementation boundary

The [daemon](../../crates/nemo-daemon/src/main.rs) owns the coordinator and
rejects stale events upstream. Opening, Listening and Finishing map to
Starting, Recording and Transcribing in [preview.rs](../../crates/nemo-daemon/src/preview.rs).
A queued Stop counts as Finishing. Cancel or idle clears the projection.
[AppKit](../../crates/nemo-daemon/src/ui.rs) owns the final fade and recovery
hint. Both are click-through and a new Start can interrupt either.

The model's `Cancel` means cancellation is available. The
[hotkey monitor](../../crates/nemo-daemon/src/hotkey.rs) dispatches plain Escape
while [the session is active](../../crates/nemo-daemon/src/state.rs).
Every design has one connected panel with a red recording indicator, timer,
waveform and Stop icon. Status and action names have accessibility labels.

[Settings](../../crates/nemo-daemon/src/preferences/pages/picker.rs) sends
an `Edit`. The daemon applies each edit to the latest selection in order.
The visible panel updates immediately. A separate offscreen panel renders
only example words and controls. A display link animates a separate meter
with simulated levels while Customization is visible. Recording, authorization, text delivery and
timers stay independent of style selection.

## Add a shape

1. Register the shape in [the catalog](../../crates/nemo-daemon/src/preview/catalog.rs)
   with a stable serialized name, description, width, inset, line height and
   corner radius. Check the picker layout at its maximum tile count.
2. Define the outline and font in [shapes.rs](../../crates/nemo-daemon/src/ui/shapes.rs).
   Mirror only the background at the top edge. Keep the timer, countdown,
   waveform and Stop target clear. Waveforms are independent in
   [waves.rs](../../crates/nemo-daemon/src/ui/waves.rs).
3. Include each new shape in a preset and in the examples in
   [Preview.tla](Preview.tla), regenerate the diagram and update the bounds
   below. Run the [native checks](../../docs/live-preview.md#inspect-without-recording)
   including long drafts, corrections, live edits, both edges and Reduce Motion.
   See the [live preview skill](../../.agents/skills/nemo-live-preview/SKILL.md).

## Add a color or waveform

1. Add it to a family in [the catalog](../../crates/nemo-daemon/src/preview/catalog.rs)
   with a one-word name and a description. The lowercase name is the saved
   value, so keep every released name. The picker has room for 30 tiles per
   family. Start another family when one is full.
2. For a color, choose a light or dark surface, then text and two trace
   colors that pass the contrast test.
3. For a waveform, draw it in its family’s file under
   [waves](../../crates/nemo-daemon/src/ui/waves) with the
   [pen](../../crates/nemo-daemon/src/ui/waves/pen.rs). Use only the voice
   history. A clock or timer would keep it moving in silence. Unit tests check
   how fast it reacts, how it rests and whether it stays inside its lane.
4. Run the [native checks](../../docs/live-preview.md#inspect-without-recording)
   and look at the new tile in light and dark. The model stays the same.

## Check the model

Run from the repository root with the statechart skill installed.

```sh
spec="$PWD/verification/preview"
report="$(mktemp -d)"
checker="$HOME/.agents/skills/statechart/scripts/statechart"
sh "$checker" "$spec/Preview.tla" --view "$spec/view.mjs" --out "$report/full"
sh "$checker" "$spec/Preview.tla" --config "$spec/Chart.cfg" \
  --view "$spec/view.mjs" --out "$report/diagram"
cat "$report/full/report.md" "$report/diagram/chart.mmd"
```

The full model covers 30 colors × 10 shapes × 30 waveforms, both edges,
both visibility choices and the presence or absence of words. The app has
150 colors and 150 waveforms. No rule depends on which one is chosen, so the
rest would only repeat the same transitions. A Rust test checks that every
example still exists in the app.

Sessions and edits can interleave. The model abstracts time, actual text,
screen geometry and event delivery. It makes no guarantee that a worker
eventually finishes.

Everystate 0.4.2 explored **234,000 states and 23,831,220 transitions**
after 36,000 initial states. WellTyped, LiveAppearance, NoRevival,
PrivateDraft and ReachableControls held. No deadlock was found. As a
negative control, retaining the old panel on an active edit violated
LiveAppearance after Start → ChoosePreset.

The full check exceeds the chart generator's 500-state limit. The second
command uses [Chart.cfg](Chart.cfg) with Aurora and Iris. The chart groups
208 states into 16 labels. It omits 48 steps within a label and 364 preset
changes that can affect several regions at once. Both checks include those
actions.

The model checks the rules. Rust tests cover preference loading,
independent edits and migration. The offscreen AppKit harness separately exercises
control targets, text clearing, layout, click-through exit and idle
scheduling. It does not exercise a live editor or a real microphone.

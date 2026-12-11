# Live preview statechart

A person dictating should be able to click Stop without chasing it as text
wraps. A person sharing a screen should be able to hide words immediately.
These two needs give appearance and visibility different lifetimes.

| Region | Rule | Enforcement |
| --- | --- | --- |
| Session | Stop is available during Opening and Listening. Escape cancels during either phase and during Finishing. Exiting, recovery and hidden states accept no preview actions. | `OverlayPhase::controls` and `DaemonState::cancel_hotkey_active` |
| While speaking | Only Listening with Live draft selected may display provisional text. Hiding it also clears the native field. | `OverlaySnapshot::from_state` and `OverlayController::apply_with_appearance` |
| Next position | Capture the edge on Start. The centered strip stays pinned as the draft grows down from the top or up from the bottom. | `PreviewSession::project`, `Edge::y` and `screen_anchor` |
| Next shape | Capture the shape on Start. Settings can preview a different choice mid-session. | `PreviewSession::project`, `Shape::geometry` and `Shape::outline` |

The four regions run together. Starting arrows on the preferences include
saved settings. The default is Live draft, Bottom, Classic. During a session
a change to either **Next** region affects only the next Start.
The diagram uses two shapes to illustrate switching. You can switch directly
between any two of Classic, Split, Slate, Linen, Tide, Ember, Iris, Fern,
Quartz, Ink, Halo and Aurora.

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
    state "Next position" as r2 {
      s8: Bottom
      s9: Top
      [*] --> s8
      [*] --> s9
      s8 --> s9: Move
      s9 --> s8: Move
    }
    --
    state "Next shape" as r3 {
      s10: Classic
      s11: Other shape
      [*] --> s10
      [*] --> s11
      s10 --> s11: Reshape
      s11 --> s10: Reshape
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
while [the session is active](../../crates/nemo-daemon/src/state.rs). Only
Classic and Split also show a Cancel button. The ten newer designs keep the
recording indicator, timer, waveform and Stop icon together in one row, with
the full draft in the same panel. Their status and action names are available
through accessibility labels.

[Settings](../../crates/nemo-daemon/src/preferences/pages.rs) uses a separate
hidden panel with fixed example words. A change to shape, position or draft
visibility redraws the example. Recording, authorization, text delivery and
timers remain outside the shape API.

## Add a shape

Use the [live preview skill](../../.agents/skills/nemo-live-preview/SKILL.md)
to design a variant and check the behavior it must preserve.

1. Give the new `Shape` variant a stable serialized name, add it to `ALL`,
   and define its label, text inset, corner radius and line height. Keep
   Classic as the fallback for missing or unknown names.
2. Define its style and outline in [shapes.rs](../../crates/nemo-daemon/src/ui/shapes.rs)
   and its meter in [waves.rs](../../crates/nemo-daemon/src/ui/waves.rs)
   using bottom-oriented points. The host mirrors the background for the top
   edge and keeps text and controls upright. Keep the Stop target at a fixed
   screen position as the draft wraps. Fit all the words without a preset
   line cap. Test long drafts and corrections at both edges. Leave room for
   the waveform, timer and countdown. Keep Escape available during finishing.
3. Add the name to `Shapes` in [Preview.tla](Preview.tla). Regenerate the
   diagram and update the checked bounds. Run the [native preview suite](../../docs/live-preview.md#inspect-without-recording)
   at both edges, with and without Reduce Motion. Check clipping and contrast
   in both appearances and compare Classic to its baseline.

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

The finite model covers one current session at a time, all twelve shapes, either
edge, both visibility choices and presence or absence of words. Repeated
sessions and preference changes can interleave. It abstracts away time,
actual text, screen geometry and event delivery. It makes no guarantee that
a worker eventually finishes.

Everystate 0.4.2 explored **7,488 states and 117,504 transitions**. WellTyped,
StableAppearance, PrivateDraft and ReachableControls held. No deadlock was
found. As a negative control, forcing the Draft action to expose words in
Meter only violated PrivateDraft after Start → First input → Draft.

The full check exceeds the chart generator's 500-state limit. The second
command uses [Chart.cfg](Chart.cfg) to draw the same transitions with two shape
choices. It groups 208 states into 12 labels and omits 48 transitions within
a label, including repeated draft updates.

The model checks the rules. Rust tests cover preference loading and the
session projection. The offscreen AppKit harness separately exercises
control targets, text clearing, layout, click-through exit and idle
scheduling. It does not exercise a live editor or a real microphone.

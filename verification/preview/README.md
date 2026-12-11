# Live preview statechart

A person dictating should be able to click Stop without chasing it as text
wraps. A person sharing a screen should be able to hide words immediately.
These two needs give appearance and visibility different lifetimes.

| Region | Rule | Enforcement |
| --- | --- | --- |
| Session | Opening and Listening allow Stop and Cancel. Finishing allows only Cancel. Exiting, recovery and hidden states accept no actions. | `OverlayPhase::controls` and the nonactivating AppKit panel |
| While speaking | Only Listening with Live draft selected may display provisional text. Hiding it also clears the native field. | `OverlaySnapshot::from_state` and `OverlayController::apply_with_appearance` |
| Next position | Capture the edge on Start. The strip stays pinned and the draft grows inward. | `PreviewSession::project`, `Edge::y` and `screen_anchor` |
| Next shape | Capture the shape on Start. Settings can preview a different choice mid-session. | `PreviewSession::project`, `Shape::geometry` and `Shape::outline` |

The four regions run together. Starting arrows on the preferences include
saved settings. The default is Live draft, Bottom, Classic. During a session
a change to either **Next** region affects only the next Start.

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
      s11: Split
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

[Settings](../../crates/nemo-daemon/src/preferences/pages.rs) uses a separate
hidden panel with fixed example words. A change to shape, position or draft
visibility redraws the example. Recording, authorization, text delivery and
timers remain outside the shape API.

## Add a shape

Use the [live preview skill](../../.agents/skills/nemo-live-preview/SKILL.md)
to design a variant and check the behavior it must preserve.

1. Give the new `Shape` variant a stable serialized name, add it to `ALL`,
   and define its label, text inset, gap, corner radius and line cap. Keep
   Classic as the fallback for missing or unknown names.
2. Define its AppKit outline in bottom-oriented points. The host mirrors
   the background for the top edge and repositions upright text and buttons.
   The current host provides a 464 × 46 pt control strip. A design that
   changes it must also adapt the layout and hit target tests. Reserve room
   for the status, countdown, scrollable text, Stop and Cancel.
3. Add the name to `Shapes` in [Preview.tla](Preview.tla). Regenerate the
   diagram and update the checked bounds. Run the [native preview suite](../../docs/live-preview.md#inspect-without-recording)
   at both edges, with and without Reduce Motion. Check clipping and contrast
   in both appearances and compare Classic to its baseline.

## Check the model

Run from the repository root with the statechart skill installed.

```sh
spec="$PWD/verification/preview"
report="$(mktemp -d)"
(cd "$HOME/.agents/skills/statechart" && \
  sh scripts/statechart "$spec/Preview.tla" --view "$spec/view.mjs" --out "$report")
cat "$report/report.md" "$report/chart.mmd"
```

The finite model covers one current session at a time, either shape, either
edge, both visibility choices and presence or absence of words. Repeated
sessions and preference changes can interleave. It abstracts away time,
actual text, screen geometry and event delivery. It makes no guarantee that
a worker eventually finishes.

Everystate 0.4.2 explored **208 states and 1,184 transitions**. WellTyped,
StableAppearance, PrivateDraft and ReachableControls held. No deadlock was
found. The diagram groups those states into 12 labels and omits 48
transitions within a label, including repeated draft updates. As a negative
control, forcing the Draft action to expose words in Meter only violated
PrivateDraft after Start → First input → Draft.

The model checks the rules. Rust tests cover preference loading and the
session projection. The offscreen AppKit harness separately exercises
control targets, text clearing, scrolling, click-through exit and idle
scheduling. It does not exercise a live editor or a real microphone.

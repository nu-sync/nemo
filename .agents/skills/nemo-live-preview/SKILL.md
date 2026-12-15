---
name: nemo-live-preview
description: Design, implement, or review a custom live draft, recording overlay, meter, or preview shape for Nemo. Use for changes to what people see and can do while dictating, including the matching Settings example.
---

# Design a Nemo live preview

Use a single connected panel centered at the top or bottom of the desktop. A top panel grows downward and a bottom panel grows upward. Keep the entire draft readable. Put the red recording indicator, elapsed time, audio visualization and square Stop icon together on one horizontal row. Use Escape to cancel. Keep status text, keyboard hints, button captions and a separate Cancel control out of new recording panels. Keep accessibility labels. Explore variations through the meter, surface, typography and silhouette.

## What every design must do

Use the [dictation spec](../../../docs/dictation-spec.md) and [preview statechart](../../../verification/preview/README.md) to decide what to show. Keep the same behavior across shapes.

| Moment | What the person needs |
| --- | --- |
| Opening | Distinguish microphone startup from recording. Show the red recording indicator only after the worker accepts input. Stop and Escape already work. |
| Listening | Show recording status, responsive audio levels, elapsed time and the final ten-second countdown. Allow pauses. Keep Stop and the recording row in fixed screen positions while words wrap or change. |
| Live draft | Allow corrections anywhere. Keep the full text visible, widening and then scaling to fit the usable screen when necessary. Avoid line caps. |
| Meter only | Retain recording feedback and controls. Immediately clear provisional text, including the native accessibility value. Streaming and final verification continue. |
| Finishing | On Stop, including a queued Stop, clear the draft immediately. Disable Stop, keep Escape available and show progress dots for longer waits. Finish as soon as the result is ready. |
| Exit or recovery | Clear stale words and actions. Make fades and recovery hints click-through. Give an actionable recovery hint when needed. A new Start can interrupt either. Stop animation ticks when hidden. |

- Keep the editor focused. Use a nonactivating panel, accept the first click, and preserve Right Option, Escape and the Right Command + Right Option audio shortcut. Send actions to the coordinator. Keep provisional text out of the editor, clipboard and logs.
- Apply edits to color, waveform, shape, position and visibility immediately, including during a pause. Keep the original display, draft, timer, meter history and session. Never restart a fade or revive retired content. Support both top and bottom placement with upright text, readable contrast, labeled controls, status cues beyond color and Reduce Motion.
- Keep rendering independent of capture, inference and delivery. Never wait for animation before stopping or pasting. Avoid rebuilding text or measuring layout on meter-only ticks.

## Implement a variant

Use the [catalog](../../../crates/nemo-daemon/src/preview/catalog.rs) for independent palettes, shapes and waveforms. A preset applies a recommended combination and retains the edge. Preserve older saved choices in [preview.rs](../../../crates/nemo-daemon/src/preview.rs). Keep Classic as the fallback for missing configurations.

Use [ui.rs](../../../crates/nemo-daemon/src/ui.rs) for the shared AppKit layout and hit targets, and [picker.rs](../../../crates/nemo-daemon/src/preferences/pages/picker.rs) for the Settings grid. Follow the steps to [add a shape](../../../verification/preview/README.md#add-a-shape) or [add a color or waveform](../../../verification/preview/README.md#add-a-color-or-waveform). Keep the 46 pt control row stable as text changes. Draw the example with synthetic words and levels, isolated from the live draft. Check both edges, the selected state, accessible names and the effect of **Dictation → While speaking**.

## Verify the experience

Run the [isolated offscreen checks](../../../docs/live-preview.md#inspect-without-recording) and inspect light and dark examples at both edges. Exercise an early Stop, a long revised draft, switching to Meter only, cancellation during finishing, and edits to each component while recording and a rapid restart after changing shape. Check that controls stay put and the previous draft cannot reappear. Run the project checks for implementation changes. When adding a shape or changing the lifecycle, update and recheck the [bounded model](../../../verification/preview/README.md#check-the-model).

Report which behaviors were tested, which were modeled and what still needs live verification. Use simulated inputs unless a live check is authorized.

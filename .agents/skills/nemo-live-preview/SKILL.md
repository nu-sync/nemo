---
name: nemo-live-preview
description: Design, implement, or review a custom live draft, recording overlay, meter, or preview shape for Nemo. Use for changes to what people see and can do while dictating, including the matching Settings example.
---

# Design a Nemo live preview

Use a single connected panel centered at the top or bottom of the desktop. A top panel grows downward and a bottom panel grows upward. Keep the entire draft readable. Put the red recording indicator, elapsed time, audio visualization and square Stop icon together on one horizontal row. Use Escape to cancel. Keep status text, keyboard hints, button captions and a separate Cancel control out of new recording panels. Keep accessibility labels. Explore variations through the meter, surface, typography and silhouette. Classic and Split retain their original layouts for existing users.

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

- Keep the editor focused. Use a nonactivating panel, accept the first click, and preserve Right Option, Escape and the guarded Return shortcut. Send actions to the coordinator. Keep provisional text out of the editor, clipboard and logs.
- Capture shape and edge at Start. Apply changes to those choices on the next recording. Apply visibility changes immediately. Support both top and bottom placement with upright text, readable contrast, labeled controls, status cues beyond color and Reduce Motion.
- Keep rendering independent of capture, inference and delivery. Never wait for animation before stopping or pasting. Avoid rebuilding text or measuring layout on meter-only ticks.

## Implement a variant

Start with [preview.rs](../../../crates/nemo-daemon/src/preview.rs) for session projection and shape registration, [ui.rs](../../../crates/nemo-daemon/src/ui.rs) for AppKit drawing and hit targets, and [pages.rs](../../../crates/nemo-daemon/src/preferences/pages.rs) for Settings. Use the [shape extension steps](../../../verification/preview/README.md#add-a-shape) for a new silhouette.

Each `Shape` appears as a theme in **Settings → Customization**. Include it in the visual picker and check the selected state and accessibility label. The example should show both preview positions and reflect **Dictation → While speaking** immediately.

The host provides a 46 pt control row with a width chosen by the shape. If a design needs different geometry, extend the host layout and its tests together. The invariant is stable, accessible actions throughout a recording. Keep Classic as the default and fallback for existing configurations unless the user requests a migration. Render the same design in Settings with synthetic words and levels. Keep that example inert and isolated from actual dictation.

## Verify the experience

Run the [isolated offscreen checks](../../../docs/live-preview.md#inspect-without-recording) and inspect light and dark examples at both edges. Exercise an early Stop, a long revised draft, switching to Meter only, cancellation during finishing, and a rapid restart after changing shape. Check that controls stay put and the previous draft cannot reappear. Run the project checks for implementation changes. When adding a shape or changing the lifecycle, update and recheck the [bounded model](../../../verification/preview/README.md#check-the-model).

Report which behaviors were tested, which were modeled and what still needs live verification. Use simulated inputs unless a live check is authorized.

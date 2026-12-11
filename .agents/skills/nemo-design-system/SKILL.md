---
name: nemo-design-system
description: Design and review Nemo’s native Settings and Setup & Repair panes using their shared AppKit layout, typography, SF Symbols, surfaces, and state conventions.
---

# Design Nemo preferences

Start with **Dictation** for the microphone, **While speaking**, shortcuts and a link to **Customization**. Keep the visual theme picker and preview position in **Customization**. Its example should show the selected theme, placement and draft visibility without starting a recording. Keep delivery and formatting in **Text & paste**, cues in **Sounds**, and startup and model behavior in **General**. **Setup & repair** shows the next required action first. Once ready, it puts the optional test first.

## Compose the pane

Use [window_style.rs](../../../crates/nemo-daemon/src/window_style.rs) and [pages.rs](../../../crates/nemo-daemon/src/preferences/pages.rs). AppKit frames use points from the bottom left. A 214 pt sidebar sits beside a centered 648 pt column with 32 pt gutters. Pages scroll from the top in short windows.

- Align the title with the left edge of the cards. Use a trailing control column, semantic system fonts, dynamic foreground colors and native focus indicators.
- Group related controls in a card with inset separators. Use labels that explain consequences. Keep a visible name and an accessibility label for each action.
- Show readiness with a symbol and text. Count microphone permission and input together, shortcut and paste access together, and the speech model as the third check. Leave the optional test out of the count.
- For the overlay itself, use [nemo-live-preview](../nemo-live-preview/SKILL.md). Its design system can differ from Settings. Render its example with synthetic input and keep it separate from the live field.

## Verify a change

Run the [offscreen checks](../../../docs/live-preview.md#inspect-without-recording) for light, dark and Reduce Motion. Inspect the shortest window, missing input, repair and ready states. Verify the intended action and its value. Run `.agents/skills/use-mbx/scripts/xtask check` before review.

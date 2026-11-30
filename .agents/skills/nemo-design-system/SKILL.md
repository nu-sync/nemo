---
name: nemo-design-system
description: Design and review Nemo’s native Settings and Setup & Repair panes using their shared AppKit layout, typography, SF Symbols, surfaces, and state conventions.
---

# Design Nemo preferences

Start with the ready state in Setup & Repair. Its checklist gives each item a recognizable symbol, a name and a short status. The optional test sits in a separate inset panel. Carry that distinction between ordinary rows and grouped actions into Settings.

## Compose the pane

Use the components and geometry in [window_style.rs](../../../src/window_style.rs). AppKit frames use points from the bottom left. Both panes sit below the same segmented control in a centered, top-aligned column. The window supports native minimize, resize, and full screen.

- Use `page_heading` for the waveform and page title. Reserve the line below it for information that changes the next action, such as required setup progress.
- Use `row_heading` and `row_detail` for a preference or requirement. Align labels and detail to `ROW_TEXT_X`. Align pickers in a trailing column. Give device names and restart or recovery messages room below the control.
- Use `card` for related actions someone performs together, such as choosing a sound pack and playing its cues. Use `panel_heading` and `PANEL_TEXT_X` for a titled panel. Keep ordinary preference rows on the window background.
- Choose an existing `Topic` for the subject. Microphone and engine use the same SF Symbol and tint wherever they appear. Add a new subject in the shared module when needed. Use native system fonts, dynamic label colors, the window background and separator. Let native controls draw their focus and selection.
- Keep category color independent of state. Pair a completion mark with a readable status. Use the accent for the next repair action and preserve the labeled green Start and red Stop controls. Only the three required checks contribute to setup progress.

## Verify a change

Open both panes in the same Nemo window and compare them at the same appearance and scale. Check heading and row alignment, focus visibility, and the longest status touched by the change. Exercise the actual control and read back its value. For setup state changes, inspect both a missing requirement and the ready state in an isolated profile. For an appearance change, inspect light and dark mode. Run `cargo xtask check`.

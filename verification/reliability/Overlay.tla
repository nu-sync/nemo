---- MODULE Overlay ----
\* Models Nemo's floating non-activating dictation overlay across
\* display changes, macOS Spaces / full-screen apps, Clean Dissolve exit fades,
\* mid-fade Start interrupts, and the daemon session lifecycle.
\*
\* Toggle any of the five bug-injection constants to TRUE as negative controls
\* to reproduce the concrete failure modes observed in crates/nemo-daemon/src/ui.rs.

CONSTANTS
    SkipRepositionOnSameSize,   \* Bug 1: skip setFrame when width/height unchanged
    UseMainScreenOnly,          \* Bug 2: anchor to primary screen instead of cursor screen
    PinBeforeOrdering,          \* Keep Stationary while hidden and re-ordering
    SkipActivePin,              \* Leave the recorder transient during Mission Control
    HideDuringStarting          \* Bug 3b: leave overlay hidden during Activity::Starting

VARIABLES
    activity,           \* Daemon Activity: idle, starting, recording, transcribing, canceling
    panelVisible,       \* NSPanel currently ordered front (active or Clean Dissolve fade)
    panelPhase,         \* Visual phase: hidden, starting, recording, transcribing, fading
    panelSize,          \* Connected recording row, with or without a draft
    panelClickThrough,  \* NSPanel ignoresMouseEvents = TRUE during Clean Dissolve
    activeScreen,       \* Display containing cursor / focused editor: primary, secondary
    panelScreen,        \* Display where NSPanel's NSWindow frame origin actually sits
    activeSpace,        \* Current macOS Space type: desktop, fullscreen
    panelPinned,        \* Stationary after ordering front, cleared before a fade
    panelSpace,         \* Space associated with the panel
    panelStranded,      \* Panel ordered behind fullscreen window or stuck on prior Space
    redMicVisible       \* Red live-microphone indicator visible (dictation-spec invariant)

vars == <<panelPinned, activity, panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

Screens == {"primary", "secondary"}
Spaces == {"desktop", "fullscreen"}

TargetScreen == IF UseMainScreenOnly THEN "primary" ELSE activeScreen

\* Next physical window screen after a show/resize step.
\* Treat a fresh Start (including interrupting a fading exit) as a visibility entry.
ResolvedScreen(nextSize, wasActivelyVisible) ==
    IF ~wasActivelyVisible /\ SkipRepositionOnSameSize /\ nextSize = panelSize
    THEN panelScreen
    ELSE TargetScreen

\* Model the AppKit policy, not a guarantee about WindowServer rendering.
\* Ordering a panel with Stationary already set can reuse its old Space.
\* A high-level panel left transient can disappear during Mission Control.
Active == activity \in {"starting", "recording", "transcribing"}

Init ==
    /\ activity = "idle"
    /\ panelVisible = FALSE
    /\ panelPhase = "hidden"
    /\ panelSize = "pill"
    /\ panelClickThrough = FALSE
    /\ activeScreen = "primary"
    /\ panelScreen = "primary"
    /\ activeSpace = "desktop"
    /\ panelPinned = PinBeforeOrdering
    /\ panelSpace = "desktop"
    /\ panelStranded = FALSE
    /\ redMicVisible = FALSE

\* Environment: user moves cursor/focus to the other display while idle (including mid-fade).
MoveCursorScreen ==
    /\ activity = "idle"
    /\ activeScreen' = IF activeScreen = "primary" THEN "secondary" ELSE "primary"
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelSize, panelClickThrough, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* A swipe can interleave with any phase, including a click-through fade.
SwitchSpace ==
    /\ activeSpace' = IF activeSpace = "desktop" THEN "fullscreen" ELSE "desktop"
    /\ panelSpace' = IF Active /\ panelPinned THEN activeSpace' ELSE panelSpace
    /\ panelStranded' = IF Active THEN ~panelPinned ELSE panelStranded
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, redMicVisible>>

\* User presses Right Option -> Activity::Starting (opens unified dock; interrupts any exit fade on frame 0).
PressStart ==
    /\ activity = "idle"
    /\ activity' = "starting"
    /\ panelPinned' = ~SkipActivePin
    /\ IF HideDuringStarting THEN
           /\ panelVisible' = FALSE
           /\ panelPhase' = "hidden"
           /\ panelClickThrough' = FALSE
           /\ redMicVisible' = FALSE
           /\ UNCHANGED <<panelSize, panelScreen, panelSpace, panelStranded>>
       ELSE
           /\ panelVisible' = TRUE
           /\ panelPhase' = "starting"
           /\ panelSize' = "pill"
           /\ panelClickThrough' = FALSE
           /\ panelScreen' = ResolvedScreen("pill", FALSE)
           /\ panelSpace' = IF panelPinned THEN panelSpace ELSE activeSpace
           /\ panelStranded' = (panelPinned /\ panelSpace # activeSpace)
           /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* CoreAudio capture opened -> Activity::Recording (red mic indicator turns on, 0 pt width jump).
MicOpened ==
    /\ activity = "starting"
    /\ activity' = "recording"
    /\ panelVisible' = TRUE
    /\ panelPhase' = "recording"
    /\ panelSize' = "pill"
    /\ panelClickThrough' = FALSE
    /\ panelScreen' = ResolvedScreen("pill", panelVisible)
    /\ UNCHANGED <<panelPinned, panelSpace, panelStranded>>
    /\ redMicVisible' = TRUE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* CoreAudio failed to open mic -> return to idle and dissolve cleanly if visible.
MicStartFailed ==
    /\ activity = "starting"
    /\ panelPinned' = PinBeforeOrdering
    /\ activity' = "idle"
    /\ IF panelVisible THEN
           /\ panelVisible' = TRUE
           /\ panelPhase' = "fading"
           /\ panelClickThrough' = TRUE
           /\ redMicVisible' = FALSE
           /\ UNCHANGED <<panelSize, panelScreen, panelSpace, panelStranded>>
       ELSE
           /\ panelVisible' = FALSE
           /\ panelPhase' = "hidden"
           /\ panelSize' = "pill"
           /\ panelClickThrough' = FALSE
           /\ panelStranded' = FALSE
           /\ redMicVisible' = FALSE
           /\ UNCHANGED <<panelScreen, panelSpace>>
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* Queued Stop during slow mic startup -> immediately finalize in unified dock.
QueuedStopFires ==
    /\ activity = "starting"
    /\ activity' = "transcribing"
    /\ panelVisible' = TRUE
    /\ panelPhase' = "transcribing"
    /\ panelSize' = "pill"
    /\ panelClickThrough' = FALSE
    /\ panelScreen' = ResolvedScreen("pill", panelVisible)
    /\ UNCHANGED <<panelPinned, panelSpace, panelStranded>>
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* Live draft text arrives -> panel grows away from its pinned edge on same screen.
DraftArrives ==
    /\ activity = "recording"
    /\ panelSize = "pill"
    /\ panelSize' = "draft"
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* User presses Stop -> red indicator turns off immediately; card holds calm (<120 ms).
PressStop ==
    /\ activity = "recording"
    /\ activity' = "transcribing"
    /\ panelVisible' = TRUE
    /\ panelPhase' = "transcribing"
    /\ panelSize' = panelSize
    /\ panelClickThrough' = FALSE
    /\ panelScreen' = panelScreen
    /\ UNCHANGED <<panelPinned, panelSpace, panelStranded>>
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* Slow transcription (>=120 ms) collapses draft back to a pill with progress dots.
SlowTranscribing ==
    /\ activity = "transcribing"
    /\ panelSize = "draft"
    /\ panelSize' = "pill"
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* Final delivery or silence completes -> begin non-blocking click-through Clean Dissolve.
FinishDelivery ==
    /\ activity = "transcribing"
    /\ panelPinned' = PinBeforeOrdering
    /\ activity' = "idle"
    /\ panelVisible' = TRUE
    /\ panelPhase' = "fading"
    /\ panelClickThrough' = TRUE
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<panelSize, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded>>

\* User cancels during Starting, Recording, or Transcribing -> begin click-through dissolve, wait for drain.
RequestCancel ==
    /\ activity \in {"starting", "recording", "transcribing"}
    /\ panelPinned' = PinBeforeOrdering
    /\ activity' = "canceling"
    /\ IF panelVisible THEN
           /\ panelVisible' = TRUE
           /\ panelPhase' = "fading"
           /\ panelClickThrough' = TRUE
           /\ redMicVisible' = FALSE
           /\ UNCHANGED <<panelSize, panelScreen, panelSpace, panelStranded>>
       ELSE
           /\ panelVisible' = FALSE
           /\ panelPhase' = "hidden"
           /\ panelSize' = "pill"
           /\ panelClickThrough' = FALSE
           /\ panelStranded' = FALSE
           /\ redMicVisible' = FALSE
           /\ UNCHANGED <<panelScreen, panelSpace>>
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* Clean Dissolve reaches alpha == 0 -> orderOut panel and return event loop to ControlFlow::Wait.
FinishFade ==
    /\ panelPhase = "fading"
    /\ panelVisible' = FALSE
    /\ panelPhase' = "hidden"
    /\ panelSize' = "pill"
    /\ panelClickThrough' = FALSE
    /\ panelStranded' = FALSE
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<panelPinned, activity, activeScreen, panelScreen, activeSpace, panelSpace>>

\* Workers confirmed cancel drain/reap -> return to idle.
CancelDrained ==
    /\ activity = "canceling"
    /\ activity' = "idle"
    /\ UNCHANGED <<panelPinned, panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

Next ==
    \/ MoveCursorScreen
    \/ SwitchSpace
    \/ PressStart
    \/ MicOpened
    \/ MicStartFailed
    \/ QueuedStopFires
    \/ DraftArrives
    \/ PressStop
    \/ SlowTranscribing
    \/ FinishDelivery
    \/ RequestCancel
    \/ FinishFade
    \/ CancelDrained

\* ---- Safety Invariants ----

\* Every active dictation phase (including Starting) must show an interactive, unstranded overlay.
ActiveDictationVisible ==
    Active => (panelVisible /\ ~panelStranded /\ ~panelClickThrough /\ panelSpace = activeSpace)

\* Whenever actively dictating, the panel frame must sit on the active display containing the cursor.
VisibleOnActiveScreen ==
    (activity \in {"starting", "recording", "transcribing"} /\ panelVisible) => (panelScreen = activeScreen)

\* Idle and Canceling never leave an interactive or red ghost overlay (only hidden or click-through fading).
IdleHidden ==
    activity \in {"idle", "canceling"} =>
        ( (~panelVisible /\ panelPhase = "hidden" /\ ~panelClickThrough)
          \/ (panelVisible /\ panelPhase = "fading" /\ panelClickThrough /\ ~redMicVisible) )

\* dictation-spec.md: red indicator means microphone is actively recording (never during Starting, Stop, or Dissolve).
RedIndicatorHonesty ==
    redMicVisible <=> (activity = "recording" /\ panelVisible /\ panelPhase = "recording")

\* Unified dock: Starting starts in pill; Recording/Transcribing/Fading hold pill or draft without compact snap.
SizeMatchesPhase ==
    /\ (panelPhase = "starting" => panelSize = "pill")
    /\ (panelPhase \in {"recording", "transcribing", "fading"} => panelSize \in {"pill", "draft"})
====

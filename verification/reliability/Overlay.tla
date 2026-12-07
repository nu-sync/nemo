---- MODULE Overlay ----
\* Models Nemo's unified 464 pt floating non-activating dictation overlay across
\* display changes, macOS Spaces / full-screen apps, Clean Dissolve exit fades,
\* mid-fade Start interrupts, and the daemon session lifecycle.
\*
\* Toggle any of the four bug-injection constants to TRUE as negative controls
\* to reproduce the concrete failure modes observed in crates/nemo-daemon/src/ui.rs.

CONSTANTS
    SkipRepositionOnSameSize,   \* Bug 1: skip setFrame when width/height unchanged
    UseMainScreenOnly,          \* Bug 2: anchor to primary screen instead of cursor screen
    UseStationaryBehavior,      \* Bug 3a: Stationary collection behavior across Spaces/FS
    HideDuringStarting          \* Bug 3b: leave overlay hidden during Activity::Starting

VARIABLES
    activity,           \* Daemon Activity: idle, starting, recording, transcribing, canceling
    panelVisible,       \* NSPanel currently ordered front (active or Clean Dissolve fade)
    panelPhase,         \* Visual phase: hidden, starting, recording, transcribing, fading
    panelSize,          \* Unified 464 pt frame class: pill (464x46) or draft (464xN)
    panelClickThrough,  \* NSPanel ignoresMouseEvents = TRUE during Clean Dissolve
    activeScreen,       \* Display containing cursor / focused editor: primary, secondary
    panelScreen,        \* Display where NSPanel's NSWindow frame origin actually sits
    activeSpace,        \* Current macOS Space type: desktop, fullscreen
    panelSpace,         \* Space where Stationary panel was last ordered front
    panelStranded,      \* Panel ordered behind fullscreen window or stuck on prior Space
    redMicVisible       \* Red live-microphone indicator visible (dictation-spec invariant)

vars == <<activity, panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

Screens == {"primary", "secondary"}
Spaces == {"desktop", "fullscreen"}

TargetScreen == IF UseMainScreenOnly THEN "primary" ELSE activeScreen

\* Next physical window screen after a show/resize step.
\* Treat a fresh Start (including interrupting a fading exit) as a visibility entry.
ResolvedScreen(nextSize, wasActivelyVisible) ==
    IF ~wasActivelyVisible /\ SkipRepositionOnSameSize /\ nextSize = panelSize
    THEN panelScreen
    ELSE TargetScreen

\* Stationary panels ordered out and back across Space/Full-Screen transitions can strand.
ResolvedStranded(wasActivelyVisible) ==
    IF UseStationaryBehavior /\ (activeSpace = "fullscreen" \/ (~wasActivelyVisible /\ panelSpace # activeSpace))
    THEN TRUE
    ELSE FALSE

Init ==
    /\ activity = "idle"
    /\ panelVisible = FALSE
    /\ panelPhase = "hidden"
    /\ panelSize = "pill"
    /\ panelClickThrough = FALSE
    /\ activeScreen = "primary"
    /\ panelScreen = "primary"
    /\ activeSpace = "desktop"
    /\ panelSpace = "desktop"
    /\ panelStranded = FALSE
    /\ redMicVisible = FALSE

\* Environment: user moves cursor/focus to the other display while idle (including mid-fade).
MoveCursorScreen ==
    /\ activity = "idle"
    /\ activeScreen' = IF activeScreen = "primary" THEN "secondary" ELSE "primary"
    /\ UNCHANGED <<activity, panelVisible, panelPhase, panelSize, panelClickThrough, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* Environment: user switches between Desktop and a Full-Screen Space while idle (including mid-fade).
SwitchSpace ==
    /\ activity = "idle"
    /\ activeSpace' = IF activeSpace = "desktop" THEN "fullscreen" ELSE "desktop"
    /\ UNCHANGED <<activity, panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, panelSpace, panelStranded, redMicVisible>>

\* User presses Right Option -> Activity::Starting (opens unified 464 pt dock; interrupts any exit fade on frame 0).
PressStart ==
    /\ activity = "idle"
    /\ activity' = "starting"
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
           /\ panelSpace' = IF UseStationaryBehavior THEN panelSpace ELSE activeSpace
           /\ panelStranded' = ResolvedStranded(FALSE)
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
    /\ panelSpace' = IF UseStationaryBehavior THEN panelSpace ELSE activeSpace
    /\ panelStranded' = ResolvedStranded(panelVisible)
    /\ redMicVisible' = TRUE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* CoreAudio failed to open mic -> return to idle and dissolve cleanly if visible.
MicStartFailed ==
    /\ activity = "starting"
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

\* Queued Stop during slow mic startup -> immediately finalize in unified 464 pt dock.
QueuedStopFires ==
    /\ activity = "starting"
    /\ activity' = "transcribing"
    /\ panelVisible' = TRUE
    /\ panelPhase' = "transcribing"
    /\ panelSize' = "pill"
    /\ panelClickThrough' = FALSE
    /\ panelScreen' = ResolvedScreen("pill", panelVisible)
    /\ panelSpace' = IF UseStationaryBehavior THEN panelSpace ELSE activeSpace
    /\ panelStranded' = ResolvedStranded(panelVisible)
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* Live draft text arrives -> panel grows smoothly upwards into 464xN draft card on same screen.
DraftArrives ==
    /\ activity = "recording"
    /\ panelSize = "pill"
    /\ panelSize' = "draft"
    /\ UNCHANGED <<activity, panelVisible, panelPhase, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* User presses Stop -> red indicator turns off immediately; card holds calm (<120 ms).
PressStop ==
    /\ activity = "recording"
    /\ activity' = "transcribing"
    /\ panelVisible' = TRUE
    /\ panelPhase' = "transcribing"
    /\ panelSize' = panelSize
    /\ panelClickThrough' = FALSE
    /\ panelScreen' = panelScreen
    /\ panelSpace' = IF UseStationaryBehavior THEN panelSpace ELSE activeSpace
    /\ panelStranded' = ResolvedStranded(panelVisible)
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* Slow transcription (>=120 ms) collapses draft back to 464 pt pill and shows "Transcribing…".
SlowTranscribing ==
    /\ activity = "transcribing"
    /\ panelSize = "draft"
    /\ panelSize' = "pill"
    /\ UNCHANGED <<activity, panelVisible, panelPhase, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* Final delivery or silence completes -> begin non-blocking click-through Clean Dissolve.
FinishDelivery ==
    /\ activity = "transcribing"
    /\ activity' = "idle"
    /\ panelVisible' = TRUE
    /\ panelPhase' = "fading"
    /\ panelClickThrough' = TRUE
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<panelSize, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded>>

\* User cancels during Starting, Recording, or Transcribing -> begin click-through dissolve, wait for drain.
RequestCancel ==
    /\ activity \in {"starting", "recording", "transcribing"}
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
    /\ UNCHANGED <<activity, activeScreen, panelScreen, activeSpace, panelSpace>>

\* Workers confirmed cancel drain/reap -> return to idle.
CancelDrained ==
    /\ activity = "canceling"
    /\ activity' = "idle"
    /\ UNCHANGED <<panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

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
    activity \in {"starting", "recording", "transcribing"} => (panelVisible /\ ~panelStranded /\ ~panelClickThrough)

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

\* Unified 464 pt dock: Starting starts in pill; Recording/Transcribing/Fading hold pill or draft without compact snap.
SizeMatchesPhase ==
    /\ (panelPhase = "starting" => panelSize = "pill")
    /\ (panelPhase \in {"recording", "transcribing", "fading"} => panelSize \in {"pill", "draft"})
====

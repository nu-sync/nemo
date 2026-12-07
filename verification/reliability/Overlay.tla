---- MODULE Overlay ----
\* Models Nemo's floating non-activating dictation overlay across display changes,
\* macOS Spaces / full-screen apps, and the daemon session lifecycle.
\*
\* Toggle any of the four bug-injection constants to TRUE as negative controls
\* to reproduce the concrete failure modes observed in twin-daemon/src/ui.rs.

CONSTANTS
    SkipRepositionOnSameSize,   \* Bug 1: skip setFrame when width/height unchanged
    UseMainScreenOnly,          \* Bug 2: anchor to primary screen instead of cursor screen
    UseStationaryBehavior,      \* Bug 3a: Stationary collection behavior across Spaces/FS
    HideDuringStarting          \* Bug 3b: leave overlay hidden during Activity::Starting

VARIABLES
    activity,       \* Daemon Activity: idle, starting, recording, transcribing, canceling
    panelVisible,   \* NSPanel currently ordered front
    panelPhase,     \* Visual phase: hidden, starting, recording, transcribing
    panelSize,      \* Cached frame size class: compact (210x46), recording (464x46), draft (464xN)
    activeScreen,   \* Display containing cursor / focused editor: primary, secondary
    panelScreen,    \* Display where NSPanel's NSWindow frame origin actually sits
    activeSpace,    \* Current macOS Space type: desktop, fullscreen
    panelSpace,     \* Space where Stationary panel was last ordered front
    panelStranded,  \* Panel ordered behind fullscreen window or stuck on prior Space
    redMicVisible   \* Red live-microphone indicator visible (dictation-spec invariant)

vars == <<activity, panelVisible, panelPhase, panelSize, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

Screens == {"primary", "secondary"}
Spaces == {"desktop", "fullscreen"}

TargetScreen == IF UseMainScreenOnly THEN "primary" ELSE activeScreen

\* Next physical window screen after a show/resize step.
ResolvedScreen(nextSize, wasVisible) ==
    IF ~wasVisible /\ SkipRepositionOnSameSize /\ nextSize = panelSize
    THEN panelScreen
    ELSE TargetScreen

\* Stationary panels ordered out and back across Space/Full-Screen transitions can strand.
ResolvedStranded(wasVisible) ==
    IF UseStationaryBehavior /\ (activeSpace = "fullscreen" \/ (~wasVisible /\ panelSpace # activeSpace))
    THEN TRUE
    ELSE FALSE

Init ==
    /\ activity = "idle"
    /\ panelVisible = FALSE
    /\ panelPhase = "hidden"
    /\ panelSize = "compact"
    /\ activeScreen = "primary"
    /\ panelScreen = "primary"
    /\ activeSpace = "desktop"
    /\ panelSpace = "desktop"
    /\ panelStranded = FALSE
    /\ redMicVisible = FALSE

\* Environment: user moves cursor/focus to the other display while idle.
MoveCursorScreen ==
    /\ activity = "idle"
    /\ activeScreen' = IF activeScreen = "primary" THEN "secondary" ELSE "primary"
    /\ UNCHANGED <<activity, panelVisible, panelPhase, panelSize, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* Environment: user switches between Desktop and a Full-Screen Space while idle.
SwitchSpace ==
    /\ activity = "idle"
    /\ activeSpace' = IF activeSpace = "desktop" THEN "fullscreen" ELSE "desktop"
    /\ UNCHANGED <<activity, panelVisible, panelPhase, panelSize, activeScreen, panelScreen, panelSpace, panelStranded, redMicVisible>>

\* User presses Right Option -> Activity::Starting (CoreAudio opening mic).
PressStart ==
    /\ activity = "idle"
    /\ activity' = "starting"
    /\ IF HideDuringStarting THEN
           /\ panelVisible' = FALSE
           /\ panelPhase' = "hidden"
           /\ redMicVisible' = FALSE
           /\ UNCHANGED <<panelSize, panelScreen, panelSpace, panelStranded>>
       ELSE
           /\ panelVisible' = TRUE
           /\ panelPhase' = "starting"
           /\ panelSize' = "compact"
           /\ panelScreen' = ResolvedScreen("compact", panelVisible)
           /\ panelSpace' = IF UseStationaryBehavior THEN panelSpace ELSE activeSpace
           /\ panelStranded' = ResolvedStranded(panelVisible)
           /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* CoreAudio capture opened -> Activity::Recording (red mic indicator turns on).
MicOpened ==
    /\ activity = "starting"
    /\ activity' = "recording"
    /\ panelVisible' = TRUE
    /\ panelPhase' = "recording"
    /\ panelSize' = "recording"
    /\ panelScreen' = ResolvedScreen("recording", panelVisible)
    /\ panelSpace' = IF UseStationaryBehavior THEN panelSpace ELSE activeSpace
    /\ panelStranded' = ResolvedStranded(panelVisible)
    /\ redMicVisible' = TRUE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* CoreAudio failed to open mic -> back to idle & hidden.
MicStartFailed ==
    /\ activity = "starting"
    /\ activity' = "idle"
    /\ panelVisible' = FALSE
    /\ panelPhase' = "hidden"
    /\ panelSize' = "compact"
    /\ panelStranded' = FALSE
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, panelScreen, activeSpace, panelSpace>>

\* Queued Stop during slow mic startup -> immediately finalize without lingering in recording.
QueuedStopFires ==
    /\ activity = "starting"
    /\ activity' = "transcribing"
    /\ panelVisible' = TRUE
    /\ panelPhase' = "transcribing"
    /\ panelSize' = "compact"
    /\ panelScreen' = ResolvedScreen("compact", panelVisible)
    /\ panelSpace' = IF UseStationaryBehavior THEN panelSpace ELSE activeSpace
    /\ panelStranded' = ResolvedStranded(panelVisible)
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* Live draft text arrives -> panel grows upwards into draft card while staying on same screen.
DraftArrives ==
    /\ activity = "recording"
    /\ panelSize = "recording"
    /\ panelSize' = "draft"
    /\ UNCHANGED <<activity, panelVisible, panelPhase, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* User presses Stop -> draft clears immediately and compact Transcribing capsule displays.
PressStop ==
    /\ activity = "recording"
    /\ activity' = "transcribing"
    /\ panelVisible' = TRUE
    /\ panelPhase' = "transcribing"
    /\ panelSize' = "compact"
    /\ panelScreen' = panelScreen
    /\ panelSpace' = IF UseStationaryBehavior THEN panelSpace ELSE activeSpace
    /\ panelStranded' = ResolvedStranded(panelVisible)
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, activeSpace>>

\* Final delivery or silence completes -> hide overlay cleanly.
FinishDelivery ==
    /\ activity = "transcribing"
    /\ activity' = "idle"
    /\ panelVisible' = FALSE
    /\ panelPhase' = "hidden"
    /\ panelSize' = "compact"
    /\ panelStranded' = FALSE
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, panelScreen, activeSpace, panelSpace>>

\* User cancels during Starting, Recording, or Transcribing -> hide immediately, wait for drain.
RequestCancel ==
    /\ activity \in {"starting", "recording", "transcribing"}
    /\ activity' = "canceling"
    /\ panelVisible' = FALSE
    /\ panelPhase' = "hidden"
    /\ panelSize' = "compact"
    /\ panelStranded' = FALSE
    /\ redMicVisible' = FALSE
    /\ UNCHANGED <<activeScreen, panelScreen, activeSpace, panelSpace>>

\* Workers confirmed cancel drain/reap -> return to idle.
CancelDrained ==
    /\ activity = "canceling"
    /\ activity' = "idle"
    /\ UNCHANGED <<panelVisible, panelPhase, panelSize, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

Next ==
    \/ MoveCursorScreen
    \/ SwitchSpace
    \/ PressStart
    \/ MicOpened
    \/ MicStartFailed
    \/ QueuedStopFires
    \/ DraftArrives
    \/ PressStop
    \/ FinishDelivery
    \/ RequestCancel
    \/ CancelDrained

\* ---- Safety Invariants ----

\* Every active dictation phase (including Starting) must show an unstranded overlay.
ActiveDictationVisible ==
    activity \in {"starting", "recording", "transcribing"} => (panelVisible /\ ~panelStranded)

\* Whenever visible, the panel frame must sit on the active display containing the cursor.
VisibleOnActiveScreen ==
    panelVisible => (panelScreen = activeScreen)

\* Idle and Canceling must leave the overlay hidden (zero ghost UI, zero idle wakeups).
IdleHidden ==
    activity \in {"idle", "canceling"} => (~panelVisible /\ panelPhase = "hidden")

\* dictation-spec.md: red indicator means microphone is actively recording (never during Starting).
RedIndicatorHonesty ==
    redMicVisible <=> (activity = "recording" /\ panelVisible)

\* Compact 210 pt capsule during Starting/Transcribing; 464 pt recording/draft during Recording.
SizeMatchesPhase ==
    /\ (panelPhase = "starting" => panelSize = "compact")
    /\ (panelPhase = "transcribing" => panelSize = "compact")
    /\ (panelPhase = "recording" => panelSize \in {"recording", "draft"})
====

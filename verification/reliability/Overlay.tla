---- MODULE Overlay ----
\* Models Nemo's floating non-activating dictation overlay across
\* display changes, macOS Spaces / full-screen apps, Clean Dissolve exit fades,
\* mid-fade Start interrupts, and the daemon session lifecycle.
\*
\* Toggle individual constants to TRUE as negative controls.

CONSTANTS
    SkipRepositionOnSameSize,   \* Bug 1: skip setFrame when width/height unchanged
    UseMainScreenOnly,          \* Bug 2: anchor to primary screen instead of cursor screen
    PinBeforeOrdering,          \* Keep Stationary while hidden and re-ordering
    SkipActivePin,              \* Leave the recorder transient during Mission Control
    HideDuringStarting,         \* Leave overlay hidden during Activity::Starting
    WaitForFirstFrame,          \* Start at alpha zero until the view gets a callback
    SkipWindowRecovery,         \* Leave a lost panel out of view at the frame deadline
    SkipPanelReplacement        \* Retry only the original window when detached

VARIABLES
    activity,           \* Daemon Activity: idle, starting, recording, transcribing, canceling
    panelVisible,       \* Coordinator requests an active panel or Clean Dissolve fade
    presentation,       \* Physical window during active phases, independent of ordering intent
    panelPhase,         \* Visual phase: hidden, starting, recording, transcribing, fading
    panelSize,          \* Connected recording row, with or without a draft
    panelClickThrough,  \* NSPanel ignoresMouseEvents = TRUE during Clean Dissolve
    activeScreen,       \* Display containing cursor / focused editor: primary, secondary
    panelScreen,        \* Display where NSPanel's NSWindow frame origin actually sits
    activeSpace,        \* Current macOS Space type: desktop, fullscreen
    panelPinned,        \* Stationary after ordering front, cleared before a fade
    panelSpace,         \* Space targeted by ordering and pinning (actual visibility is presentation)
    panelStranded,      \* Panel ordered behind fullscreen window or stuck on prior Space
    redMicVisible       \* Red live-microphone indicator visible (dictation-spec invariant)

session == <<panelPinned, activity, panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>
vars == <<session, presentation>>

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
    /\ presentation = "inactive"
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
    /\ UNCHANGED presentation
    /\ activeScreen' = IF activeScreen = "primary" THEN "secondary" ELSE "primary"
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelSize, panelClickThrough, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* A swipe can interleave with any phase, including a click-through fade.
SwitchSpace ==
    /\ UNCHANGED presentation
    /\ activeSpace' = IF activeSpace = "desktop" THEN "fullscreen" ELSE "desktop"
    /\ panelSpace' = IF Active /\ panelPinned THEN activeSpace' ELSE panelSpace
    /\ panelStranded' = IF Active THEN ~panelPinned ELSE panelStranded
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, redMicVisible>>

\* User presses Right Option -> Activity::Starting (opens unified dock; interrupts any exit fade on frame 0).
PressStart ==
    /\ activity = "idle"
    /\ activity' = "starting"
    \* An idle panel can already be detached when Start orders it front.
    /\ presentation' \in IF WaitForFirstFrame THEN {"transparent"} ELSE {"opaque", "detached"}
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

\* A first display callback is optional. Microphone readiness, drafts and
\* even Stop can all arrive without a callback from the view.
FirstFrame ==
    /\ Active /\ presentation = "transparent"
    /\ presentation' = "opaque"
    /\ UNCHANGED session

\* A missing panel responds to ordering. A detached panel stays invisible
\* and off the active Space even after ordering the same window again.
LoseWindow ==
    /\ Active /\ presentation = "opaque"
    /\ presentation' = "missing"
    /\ UNCHANGED session

DetachWindow ==
    /\ Active /\ presentation = "opaque"
    /\ presentation' = "detached"
    /\ UNCHANGED session

FrameDeadline ==
    /\ Active /\ presentation = "missing"
    /\ presentation' = IF SkipWindowRecovery THEN "unrecovered" ELSE "opaque"
    /\ UNCHANGED session

\* Reorder, inspect and replace run in one main-thread deadline callback.
\* Assume a fresh window joins the active Space and resumes display frames.
DetachedDeadline ==
    /\ Active /\ presentation = "detached"
    /\ presentation' = IF SkipWindowRecovery \/ SkipPanelReplacement THEN "unrecovered" ELSE "opaque"
    /\ UNCHANGED session

\* CoreAudio capture opened -> Activity::Recording (red mic indicator turns on, 0 pt width jump).
MicOpened ==
    /\ activity = "starting"
    /\ UNCHANGED presentation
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
    /\ presentation' = "inactive"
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
    /\ UNCHANGED presentation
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
    /\ UNCHANGED presentation
    /\ panelSize = "pill"
    /\ panelSize' = "draft"
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* User presses Stop -> red indicator turns off immediately; card holds calm (<120 ms).
PressStop ==
    /\ activity = "recording"
    /\ UNCHANGED presentation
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
    /\ UNCHANGED presentation
    /\ panelSize = "draft"
    /\ panelSize' = "pill"
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* Final delivery or silence completes -> begin non-blocking click-through Clean Dissolve.
FinishDelivery ==
    /\ activity = "transcribing"
    /\ presentation' = "inactive"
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
    /\ presentation' = "inactive"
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
    /\ UNCHANGED presentation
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
    /\ UNCHANGED presentation
    /\ activity' = "idle"
    /\ UNCHANGED <<panelPinned, panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

Next ==
    \/ MoveCursorScreen
    \/ SwitchSpace
    \/ PressStart
    \/ FirstFrame
    \/ LoseWindow
    \/ DetachWindow
    \/ FrameDeadline
    \/ DetachedDeadline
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

\* Check the requested Space and interactivity. WindowRecovery covers physical loss.
ActiveDictationVisible ==
    Active => (panelVisible /\ ~panelStranded /\ ~panelClickThrough /\ panelSpace = activeSpace)

\* A lost window may await its deadline. No active phase depends on a first frame.
ActiveOpacity == Active => presentation # "transparent"
WindowRecovery == IF Active THEN presentation \in {"opaque", "transparent", "missing", "detached"}
                  ELSE presentation = "inactive"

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

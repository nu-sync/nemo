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
    SkipWindowRecovery,         \* Never check or repair a lost panel
    SkipPanelReplacement,       \* Retry only the original window when a reorder fails
    TrustAppKitVisibility       \* Check only when frames stop and AppKit reports the panel hidden

VARIABLES
    activity,           \* Daemon Activity: idle, starting, recording, transcribing, canceling
    panelVisible,       \* Coordinator requests an active panel or Clean Dissolve fade
    presentation,       \* What WindowServer displays during active phases, independent of ordering intent
    misses,             \* Consecutive presence checks that found the panel off screen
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
window == <<presentation, misses>>
vars == <<session, window>>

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
    /\ misses = 0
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
    /\ UNCHANGED window
    /\ activeScreen' = IF activeScreen = "primary" THEN "secondary" ELSE "primary"
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelSize, panelClickThrough, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* A swipe can interleave with any phase, including a click-through fade.
SwitchSpace ==
    /\ UNCHANGED window
    /\ activeSpace' = IF activeSpace = "desktop" THEN "fullscreen" ELSE "desktop"
    /\ panelSpace' = IF Active /\ panelPinned THEN activeSpace' ELSE panelSpace
    /\ panelStranded' = IF Active THEN ~panelPinned ELSE panelStranded
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, redMicVisible>>

\* User presses Right Option -> Activity::Starting (opens unified dock; interrupts any exit fade on frame 0).
PressStart ==
    /\ activity = "idle"
    /\ activity' = "starting"
    \* An idle panel can already be unshowable when Start orders it front.
    /\ presentation' \in IF WaitForFirstFrame THEN {"transparent"} ELSE {"opaque", "detached", "ghost"}
    /\ misses' = 0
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
    /\ UNCHANGED <<session, misses>>

\* WindowServer can stop displaying the panel in three ways.
\*   missing   Ordering the same window front again shows it.
\*   detached  AppKit reports it hidden and off the active Space. Frames stop
\*             and ordering the same window again does not show it.
\*   ghost     AppKit reports it visible and on the active Space and keeps
\*             delivering frames, while WindowServer has it ordered in on no
\*             Space. Ordering the same window again does not show it.
LoseWindow ==
    /\ Active /\ presentation = "opaque"
    /\ presentation' = "missing"
    /\ UNCHANGED <<session, misses>>

DetachWindow ==
    /\ Active /\ presentation = "opaque"
    /\ presentation' = "detached"
    /\ UNCHANGED <<session, misses>>

GhostWindow ==
    /\ Active /\ presentation = "opaque"
    /\ presentation' = "ghost"
    /\ UNCHANGED <<session, misses>>

\* Every 50 ms, from a display callback or the frame deadline, Nemo asks
\* WindowServer whether the panel is on screen. A miss reorders the same
\* window. If AppKit then reports it hidden and off the active Space, or a
\* second check still misses, the live view moves to a new window.
\* Assume a fresh window joins the active Space. It can be lost again.
\* Trusting AppKit never checks a ghost, because its frames keep arriving.
PresenceCheck ==
    /\ Active /\ presentation \in {"missing", "detached", "ghost"}
    /\ IF SkipWindowRecovery \/ (TrustAppKitVisibility /\ presentation = "ghost")
       THEN presentation' = "unrecovered" /\ UNCHANGED misses
       ELSE IF presentation = "missing"
       THEN presentation' = "opaque" /\ misses' = 0
       ELSE IF presentation = "ghost" /\ misses = 0
       THEN misses' = 1 /\ UNCHANGED presentation
       ELSE /\ presentation' = IF SkipPanelReplacement THEN "unrecovered" ELSE "opaque"
            /\ misses' = 0
    /\ UNCHANGED session

\* CoreAudio capture opened -> Activity::Recording (red mic indicator turns on, 0 pt width jump).
MicOpened ==
    /\ activity = "starting"
    /\ UNCHANGED window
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
    /\ misses' = 0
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
    /\ UNCHANGED window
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
    /\ UNCHANGED window
    /\ panelSize = "pill"
    /\ panelSize' = "draft"
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* User presses Stop -> red indicator turns off immediately; card holds calm (<120 ms).
PressStop ==
    /\ activity = "recording"
    /\ UNCHANGED window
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
    /\ UNCHANGED window
    /\ panelSize = "draft"
    /\ panelSize' = "pill"
    /\ UNCHANGED <<panelPinned, activity, panelVisible, panelPhase, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

\* Final delivery or silence completes -> begin non-blocking click-through Clean Dissolve.
FinishDelivery ==
    /\ activity = "transcribing"
    /\ presentation' = "inactive"
    /\ misses' = 0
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
    /\ misses' = 0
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
    /\ UNCHANGED window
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
    /\ UNCHANGED window
    /\ activity' = "idle"
    /\ UNCHANGED <<panelPinned, panelVisible, panelPhase, panelSize, panelClickThrough, activeScreen, panelScreen, activeSpace, panelSpace, panelStranded, redMicVisible>>

Next ==
    \/ MoveCursorScreen
    \/ SwitchSpace
    \/ PressStart
    \/ FirstFrame
    \/ LoseWindow
    \/ DetachWindow
    \/ GhostWindow
    \/ PresenceCheck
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
WindowRecovery == IF Active THEN presentation \in {"opaque", "transparent", "missing", "detached", "ghost"}
                  ELSE presentation = "inactive"

\* A panel WindowServer is not showing gets a new window by the second check.
RepairBounded ==
    /\ misses \in {0, 1}
    /\ (misses = 1 => presentation = "ghost")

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

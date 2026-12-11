--------------------------- MODULE Preview ---------------------------
\* A projection of the current coordinator session. Late events from other
\* sessions are rejected upstream. Text is abstracted to present or absent.
EXTENDS TLC

VARIABLES phase, choice, latched, drawn, show, words, controls
vars == <<phase, choice, latched, drawn, show, words, controls>>

Shapes == {"Classic", "Split", "Slate", "Linen", "Tide", "Ember",
           "Iris", "Fern", "Quartz", "Ink", "Halo", "Aurora"}
Edges == {"Top", "Bottom"}
Looks == [shape: Shapes, edge: Edges]
Idle == "Hidden"
Active == {"Opening", "Listening", "Finishing"}
\* Controls describe available actions. Escape provides Cancel even when
\* the preview has no on-screen Cancel button.
Both == {"Stop", "Cancel"}
Finishing == {"Cancel"}

Init ==
    /\ phase = Idle
    /\ choice \in Looks
    /\ latched = choice
    /\ drawn = choice
    /\ show \in BOOLEAN
    /\ words = FALSE
    /\ controls = {}

ChooseShape ==
    /\ \E s \in Shapes \ {choice.shape}: choice' = [choice EXCEPT !.shape = s]
    /\ UNCHANGED <<phase, latched, drawn, show, words, controls>>

ChooseEdge ==
    /\ \E e \in Edges \ {choice.edge}: choice' = [choice EXCEPT !.edge = e]
    /\ UNCHANGED <<phase, latched, drawn, show, words, controls>>

ToggleDraft ==
    /\ show' = ~show
    /\ words' \in (IF show' /\ phase = "Listening" THEN BOOLEAN ELSE {FALSE})
    /\ UNCHANGED <<phase, latched, drawn, choice, controls>>

Start ==
    /\ phase \in {Idle, "Exiting", "Recovery"}
    /\ phase' = "Opening"
    /\ latched' = choice
    /\ drawn' = choice
    /\ words' = FALSE
    /\ controls' = Both
    /\ UNCHANGED <<choice, show>>

FirstInput ==
    /\ phase = "Opening"
    /\ phase' = "Listening"
    /\ UNCHANGED <<choice, latched, drawn, show, words, controls>>

Draft ==
    /\ phase = "Listening"
    /\ words' = show
    /\ UNCHANGED <<phase, choice, latched, drawn, show, controls>>

Stop ==
    /\ phase \in {"Opening", "Listening"}
    /\ phase' = "Finishing"
    /\ controls' = Finishing
    /\ words' = FALSE
    /\ UNCHANGED <<choice, latched, drawn, show>>

Leave ==
    /\ phase \in Active
    /\ phase' \in {"Exiting", "Recovery"}
    /\ words' = FALSE
    /\ controls' = {}
    /\ UNCHANGED <<choice, latched, drawn, show>>

Dismiss ==
    /\ phase \in {"Exiting", "Recovery"}
    /\ phase' = Idle
    /\ UNCHANGED <<choice, latched, drawn, show, words, controls>>

Next == Start \/ FirstInput \/ Draft \/ Stop \/ Leave \/ Dismiss
        \/ ChooseShape \/ ChooseEdge \/ ToggleDraft

Spec == Init /\ [][Next]_vars
WellTyped == /\ phase \in Active \cup {Idle, "Exiting", "Recovery"}
             /\ choice \in Looks /\ latched \in Looks /\ drawn \in Looks
             /\ show \in BOOLEAN /\ words \in BOOLEAN
             /\ controls \subseteq Both
StableAppearance == drawn = latched
PrivateDraft == words => (show /\ phase = "Listening")
ReachableControls == /\ ("Stop" \in controls) = (phase \in {"Opening","Listening"})
                     /\ ("Cancel" \in controls) = (phase \in Active)
======================================================================

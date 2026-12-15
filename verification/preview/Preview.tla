--------------------------- MODULE Preview ---------------------------
\* A projection of the current coordinator session. Late events from other
\* sessions are rejected upstream. Text is abstracted to present or absent.
EXTENDS TLC

VARIABLES phase, choice, drawn, show, words, controls
vars == <<phase, choice, drawn, show, words, controls>>

CONSTANT Compact
\* The two compact examples preserve every type of edit for the diagram.
\* The full set uses the first 30 presets. No rule depends on which color or
\* waveform is chosen. A native test keeps these examples in step with the app.
Examples == {<<"Aurora","Capsule","Flow">>, <<"Iris","Round","Silk">>}
Presets == IF Compact THEN Examples ELSE Examples \cup {
    <<"Tide","Cove","Current">>,
    <<"Quartz","Panorama","Fine">>,
    <<"Slate","Slim","Echo">>,
    <<"Bluebell","Card","Fold">>,
    <<"Glacier","Cut","Facets">>,
    <<"Mist","Round","Strings">>,
    <<"Cobalt","Panorama","Peaks">>,
    <<"Ink","Console","Scope">>,
    <<"Fern","Leaf","Steps">>,
    <<"Matcha","Book","Ridge">>,
    <<"Lagoon","Cove","Plume">>,
    <<"Mint","Capsule","Outline">>,
    <<"Moss","Cut","Fins">>,
    <<"Linen","Book","Bars">>,
    <<"Ember","Leaf","Flare">>,
    <<"Honey","Slim","Levels">>,
    <<"Copper","Console","Fold">>,
    <<"Peach","Cove","Brush">>,
    <<"Plum","Round","Flow">>,
    <<"Rose","Leaf","Plume">>,
    <<"Cherry","Card","Outline">>,
    <<"Orchid","Panorama","Cascade">>,
    <<"Dusk","Book","Ridge">>,
    <<"Sand","Console","Peaks">>,
    <<"Neon","Cut","Strings">>,
    <<"Pearl","Slim","Fine">>,
    <<"Eclipse","Capsule","Cascade">>,
    <<"Classic","Card","Levels">>
}
Colors == {p[1] : p \in Presets}
Shapes == {p[2] : p \in Presets}
ExtraWaves == IF Compact THEN {} ELSE {"Veil", "Braid", "Canyon", "Swell", "Delta", "Prism", "Harp", "Radar", "Rails", "Bloom"}
Waves == {p[3] : p \in Presets} \cup ExtraWaves
Edges == {"Top", "Bottom"}
Looks == [color: Colors, shape: Shapes, wave: Waves, edge: Edges]
\* Exit pixels and recovery hints are not interactive recording panels.
NoPanel == [color |-> "-", shape |-> "-", wave |-> "-", edge |-> "-"]
Idle == "Hidden"
Active == {"Opening", "Listening", "Finishing"}
\* Controls describe available actions. Escape provides Cancel.
Both == {"Stop", "Cancel"}
Finishing == {"Cancel"}

Init ==
    /\ phase = Idle
    /\ choice \in Looks
    /\ drawn = NoPanel
    /\ show \in BOOLEAN
    /\ words = FALSE
    /\ controls = {}

ApplyChoice ==
    /\ drawn' = IF phase \in Active THEN choice' ELSE NoPanel
    /\ UNCHANGED <<phase, show, words, controls>>

ChoosePreset ==
    /\ \E p \in Presets:
          choice' = [choice EXCEPT !.color = p[1], !.shape = p[2], !.wave = p[3]]
    /\ choice' # choice
    /\ ApplyChoice

ChooseColor ==
    /\ \E c \in Colors \ {choice.color}: choice' = [choice EXCEPT !.color = c]
    /\ ApplyChoice

ChooseShape ==
    /\ \E s \in Shapes \ {choice.shape}: choice' = [choice EXCEPT !.shape = s]
    /\ ApplyChoice

ChooseWave ==
    /\ \E w \in Waves \ {choice.wave}: choice' = [choice EXCEPT !.wave = w]
    /\ ApplyChoice

ChooseEdge ==
    /\ \E e \in Edges \ {choice.edge}: choice' = [choice EXCEPT !.edge = e]
    /\ ApplyChoice

ToggleDraft ==
    /\ show' = ~show
    /\ words' \in (IF show' /\ phase = "Listening" THEN BOOLEAN ELSE {FALSE})
    /\ UNCHANGED <<phase, drawn, choice, controls>>

Start ==
    /\ phase \in {Idle, "Exiting", "Recovery"}
    /\ phase' = "Opening"
    /\ drawn' = choice
    /\ words' = FALSE
    /\ controls' = Both
    /\ UNCHANGED <<choice, show>>

FirstInput ==
    /\ phase = "Opening"
    /\ phase' = "Listening"
    /\ UNCHANGED <<choice, drawn, show, words, controls>>

Draft ==
    /\ phase = "Listening"
    /\ words' = show
    /\ UNCHANGED <<phase, choice, drawn, show, controls>>

Stop ==
    /\ phase \in {"Opening", "Listening"}
    /\ phase' = "Finishing"
    /\ controls' = Finishing
    /\ words' = FALSE
    /\ UNCHANGED <<choice, drawn, show>>

Leave ==
    /\ phase \in Active
    /\ phase' \in {"Exiting", "Recovery"}
    /\ words' = FALSE
    /\ controls' = {}
    /\ drawn' = NoPanel
    /\ UNCHANGED <<choice, show>>

Dismiss ==
    /\ phase \in {"Exiting", "Recovery"}
    /\ phase' = Idle
    /\ UNCHANGED <<choice, drawn, show, words, controls>>

Next == Start \/ FirstInput \/ Draft \/ Stop \/ Leave \/ Dismiss
        \/ ChoosePreset \/ ChooseColor \/ ChooseShape \/ ChooseWave \/ ChooseEdge \/ ToggleDraft

Spec == Init /\ [][Next]_vars
WellTyped == /\ phase \in Active \cup {Idle, "Exiting", "Recovery"}
             /\ choice.color \in Colors /\ choice.shape \in Shapes
             /\ choice.wave \in Waves /\ choice.edge \in Edges
             /\ show \in BOOLEAN /\ words \in BOOLEAN
             /\ controls \subseteq Both
LiveAppearance == (phase \in Active) => (drawn = choice)
NoRevival == (phase \notin Active) => (drawn = NoPanel)
PrivateDraft == words => (show /\ phase = "Listening")
ReachableControls == /\ ("Stop" \in controls) = (phase \in {"Opening","Listening"})
                     /\ ("Cancel" \in controls) = (phase \in Active)
======================================================================

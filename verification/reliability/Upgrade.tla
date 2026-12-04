---- MODULE Upgrade ----
CONSTANT LaunchOnly
VARIABLES phase, grant, oldRow
vars == <<phase, grant, oldRow>>

\* Previously authorized. A changed identity can leave an enabled but stale row.
Init == /\ phase = "installed"
        /\ grant \in BOOLEAN /\ oldRow \in BOOLEAN /\ ~(grant /\ oldRow)
Launch == /\ phase = "installed"
          /\ phase' = IF LaunchOnly THEN "accessible" ELSE "checking"
          /\ UNCHANGED <<grant, oldRow>>
Observe == /\ phase \in {"checking","unknown","repair","accessible"}
           /\ phase' \in {"unknown", IF grant THEN "accessible" ELSE "repair"}
           /\ UNCHANGED <<grant, oldRow>>
Remove == /\ phase = "repair" /\ oldRow /\ oldRow' = FALSE
          /\ UNCHANGED <<phase, grant>>
Ask == /\ phase = "repair" /\ ~grant /\ phase' = "confirm"
       /\ UNCHANGED <<grant, oldRow>>
\* Cancel, failed reset, or access already granted while the dialog was open.
Dismiss == /\ phase = "confirm" /\ phase' = "checking"
           /\ UNCHANGED <<grant, oldRow>>
\* Treat the final trust check and scoped reset as one step.
Reset == /\ phase = "confirm" /\ ~grant
         /\ phase' = (IF grant THEN "lostGrant" ELSE "checking")
         /\ oldRow' = FALSE /\ grant' = FALSE
Enable == /\ phase \in {"repair", "confirm"} /\ ~oldRow /\ grant' = TRUE
          /\ UNCHANGED <<phase, oldRow>>
Revoke == /\ grant /\ grant' = FALSE /\ phase' = "checking"
          /\ UNCHANGED oldRow
Next == Launch \/ Observe \/ Remove \/ Ask \/ Dismiss \/ Reset \/ Enable \/ Revoke
AccessibleRequiresGrant == phase = "accessible" => grant
PreserveGrant == phase # "lostGrant"
====

---- MODULE Fast ----
EXTENDS Naturals
CONSTANT EarlyReuse
VARIABLES phase, canceled, helpers, outstanding, retried, pasted, available
vars == <<phase,canceled,helpers,outstanding,retried,pasted,available>>
Init == /\ phase \in {"load","preview","final"}
        /\ available \in BOOLEAN
        /\ helpers = 1 /\ outstanding = TRUE /\ canceled = FALSE /\ retried = FALSE /\ pasted = FALSE
Advance == /\ phase \in {"load","preview"} /\ phase' = "final"
           /\ UNCHANGED <<canceled,helpers,outstanding,retried,pasted,available>>
Timeout == /\ phase \in {"load","preview","final","fallback"}
           /\ phase' = "draining"
           /\ UNCHANGED <<canceled,helpers,outstanding,retried,pasted,available>>
Cancel == /\ phase \notin {"done","blocked"} /\ ~canceled
          /\ canceled' = TRUE /\ phase' = "draining"
          /\ UNCHANGED <<helpers,outstanding,retried,pasted,available>>
\* The worker can return before or after the process supervisor confirms exit.
Complete == /\ outstanding /\ phase \in {"final","fallback","draining"}
            /\ outstanding' = FALSE
            /\ phase' = IF phase = "draining" THEN "draining" ELSE "delivery"
            /\ UNCHANGED <<canceled,helpers,retried,pasted,available>>
Reap == /\ phase = "draining" /\ helpers > 0 /\ helpers' = helpers - 1
        /\ UNCHANGED <<phase,canceled,outstanding,retried,pasted,available>>
Unconfirmed == /\ phase = "draining" /\ (helpers > 0 \/ outstanding)
               /\ phase' = "blocked"
               /\ UNCHANGED <<canceled,helpers,outstanding,retried,pasted,available>>
Resolve == /\ phase = "draining" /\ ~outstanding /\ (helpers = 0 \/ EarlyReuse)
           /\ LET retry == available /\ ~retried /\ ~canceled IN
                /\ phase' = IF retry THEN "fallback" ELSE "done"
                /\ retried' = (retried \/ retry)
                /\ outstanding' = retry
           /\ helpers' = IF phase' = "fallback" THEN helpers + 1 ELSE helpers
           /\ UNCHANGED <<canceled,pasted,available>>
Dispatch == /\ phase = "delivery" /\ pasted' = TRUE /\ phase' = "done"
            /\ UNCHANGED <<canceled,helpers,outstanding,retried,available>>
End == /\ phase \in {"done","blocked"} /\ UNCHANGED vars
Next == Advance \/ Timeout \/ Cancel \/ Complete \/ Reap \/ Unconfirmed \/ Resolve \/ Dispatch \/ End
NoCanceledPaste == canceled => ~pasted
NoCanceledRetry == canceled => phase # "fallback"
NoOverlap == helpers <= 1
NoPrematureIdle == (phase = "done" /\ ~pasted) => (helpers = 0 /\ ~outstanding)
====

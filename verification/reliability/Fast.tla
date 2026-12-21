---- MODULE Fast ----
EXTENDS Naturals
CONSTANT EarlyReuse
VARIABLES phase, canceled, helpers, outstanding, retries, pasted, cause
vars == <<phase,canceled,helpers,outstanding,retries,pasted,cause>>
Init == /\ phase \in {"load","preview","final"}
        /\ cause = "none"
        /\ helpers = 1 /\ outstanding = TRUE /\ canceled = FALSE /\ retries = 0 /\ pasted = FALSE
Advance == /\ phase \in {"load","preview","restart"} /\ phase' = "final"
           /\ UNCHANGED <<canceled,helpers,outstanding,retries,pasted,cause>>
\* Loss before the final request is handled by normal startup with full audio.
\* A second disconnect while sending the retry must not buy a third attempt.
Fail == /\ phase \in {"load","preview","final","restart"}
        /\ cause' \in IF phase = "final" THEN {"disconnect","error","timeout"} ELSE {"error","timeout"}
        /\ phase' = "draining"
        /\ UNCHANGED <<canceled,helpers,outstanding,retries,pasted>>
\* Retirement may exhaust the remaining budget, even after the exit is confirmed.
Expire == /\ phase = "draining" /\ cause = "disconnect"
          /\ cause' = "timeout"
          /\ UNCHANGED <<phase,canceled,helpers,outstanding,retries,pasted>>
Cancel == /\ phase \notin {"done","blocked"} /\ ~canceled
          /\ canceled' = TRUE /\ phase' = "draining"
          /\ UNCHANGED <<helpers,outstanding,retries,pasted,cause>>
\* The worker can return before or after the process supervisor confirms exit.
Complete == /\ outstanding /\ phase \in {"final","draining"}
            /\ outstanding' = FALSE
            /\ phase' = IF phase = "draining" THEN "draining" ELSE "delivery"
            /\ UNCHANGED <<canceled,helpers,retries,pasted,cause>>
Reap == /\ phase = "draining" /\ helpers > 0 /\ helpers' = helpers - 1
        /\ UNCHANGED <<phase,canceled,outstanding,retries,pasted,cause>>
Unconfirmed == /\ phase = "draining" /\ (helpers > 0 \/ outstanding)
               /\ phase' = "blocked"
               /\ UNCHANGED <<canceled,helpers,outstanding,retries,pasted,cause>>
Resolve == /\ phase = "draining" /\ ~outstanding /\ (helpers = 0 \/ EarlyReuse)
           /\ LET retry == cause = "disconnect" /\ retries = 0 /\ ~canceled IN
                /\ phase' = IF retry THEN "restart" ELSE "done"
                /\ retries' = IF retry THEN retries + 1 ELSE retries
                /\ outstanding' = retry
                /\ helpers' = IF retry THEN helpers + 1 ELSE helpers
           /\ UNCHANGED <<canceled,pasted,cause>>
Dispatch == /\ phase = "delivery" /\ pasted' = TRUE /\ phase' = "done"
            /\ UNCHANGED <<canceled,helpers,outstanding,retries,cause>>
End == /\ phase \in {"done","blocked"} /\ UNCHANGED vars
Next == Advance \/ Fail \/ Expire \/ Cancel \/ Complete \/ Reap \/ Unconfirmed \/ Resolve \/ Dispatch \/ End
NoCanceledPaste == canceled => ~pasted
NoCanceledRetry == canceled => phase # "restart"
RetryAfterDisconnect == phase = "restart" => cause = "disconnect"
AtMostOneRetry == retries <= 1
PasteIsTerminal == pasted => phase = "done"
NoOverlap == helpers <= 1
NoPrematureIdle == (phase = "done" /\ ~pasted) => (helpers = 0 /\ ~outstanding)
====

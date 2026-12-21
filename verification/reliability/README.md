# Upgrade and dictation recovery

## Recording panel visibility

The [panel](../../crates/nemo-daemon/src/ui.rs) starts at full opacity. Only its
position animates on entry. The microphone can become ready before AppKit
delivers a single frame, even on a restart during the exit fade.

```mermaid
stateDiagram-v2
    [*] --> Hidden
    Hidden --> Active: Start
    state Active {
        [*] --> Ordered
        Ordered --> Shown: WindowServer displays it
        Ordered --> Detached: On no Space, AppKit says hidden
        Ordered --> Ghost: On no Space, AppKit says visible
        Shown --> Missing: Ordered out
        Shown --> Detached: Leaves every Space, frames stop
        Shown --> Ghost: Leaves every Space, frames continue
        Missing --> Shown: Reorder
        Detached --> Shown: Reorder fails, new window
        Ghost --> Retry: Reorder fails
        Retry --> Shown: New window at the next check
    }
    Active --> Fading: Finish or cancel
    Fading --> Active: Start again
    Fading --> Hidden: Fade ends
```

AppKit's `isVisible` and `isOnActiveSpace` describe what the app asked for.
The [display driver](../../crates/nemo-daemon/src/ui/display_link.rs) asks
WindowServer instead, through `CGWindowListCopyWindowInfo` for its own window.
The check runs every 50 ms from display callbacks, and from a 100 ms deadline
when callbacks stop. The same deadline keeps the draft, meter and timer
moving. Draft edits cannot defer it. A recovery hint is checked the same way
until it is on screen. A hidden panel has no timer.

A miss puts the same window back on the active Space. Nemo briefly drops
`CanJoinAllSpaces`, which makes WindowServer assign the window to the active
Space, orders it front and restores the behavior. If AppKit then reports the
window hidden and off the active Space, or the next check still misses, the
root view moves to a new nonactivating panel. The draft, timer, meter and display
link stay with the view. A replacement can be lost too. During a long outage,
such as a locked screen, Nemo keeps reordering and tries a new window after
one second, then four times later each time. That is at most five windows in
a two-minute recording. Each repair writes an `overlay_presence`
[telemetry event](../../.agents/skills/read-nemo-telemetry/references/events.md)
with AppKit's claims at that moment.

On December 14, 2026 an outside probe watched the installed build for six
dictations in full-screen Chrome, Antigravity and Claude. WindowServer had the panel
ordered in at level 101 with its usual tags, and in none of the eight Spaces.
It was never drawn. Its frame kept animating at display rate, so AppKit was
still delivering callbacks and the earlier deadline-only check never ran.
When a ninth Space was created, WindowServer added the panel to that Space
alone. The next dictation there was visible and the ones elsewhere were not.
Invisible test panels with the same settings joined every Space through about
fifteen Space changes. Thirteen sequences of ordering, pinning, closing and
changing collection behavior on one Space did not reproduce the loss. Its
trigger is unknown. Neither repair step has met a naturally stuck panel yet.
The telemetry shows which step restores one, or that neither does.

The diagram groups opening, recording and transcription. [Overlay.tla](Overlay.tla)
covers two displays and two Space types. It assumes the event loop services
checks and a fresh panel joins the active Space, and it lets that panel be
lost again. It treats every reorder of a panel on no Space as failing, and
leaves out the recovery hint and the retry schedule.
The [native checks](../../docs/live-preview.md#inspect-without-recording)
exercise the repair steps and the view transfer offscreen with a scripted
WindowServer answer. Neither reproduces a WindowServer failure or measures
how macOS composites a Space transition.

```sh
spec=verification/reliability
for view in overlay-view overlay-window-view; do
  sh "$HOME/.agents/skills/statechart/scripts/statechart" "$spec/Overlay.tla" \
    --view "$spec/$view.mjs" --out "$(mktemp -d)"
done
```

The second view shows only what WindowServer displays. To reproduce the
policy that left the panel invisible, set `TrustAppKitVisibility = TRUE` in a
copy of [Overlay.cfg](Overlay.cfg) and pass it with `--config`. Start with a
ghost panel and the first check violates `WindowRecovery`. Other negative
controls retry only the original window (`SkipPanelReplacement`), allow a
transparent Start (`WaitForFirstFrame`) or skip all window recovery
(`SkipWindowRecovery`).

To watch a repair on a real screen without a microphone, order the example
panel out behind AppKit's back and make one reorder fail. The `repairs` in
its report should end with `restored`.

```sh
mbx build --locked -p nemo-daemon --examples
target/debug/examples/preview-motion --duration 4 --idle-seconds 1 \
  --lose-window-ms 2000 --ignore-reorders 1
```

## Upgrade permissions

```mermaid
stateDiagram-v2
    [*] --> Installed
    Installed --> Checking: Launch expected build
    Checking --> Unknown: No matching daemon report
    Unknown --> Checking: Retry
    Checking --> Repair: Required access missing
    Repair --> Confirm: Reset Accessibility
    Confirm --> Checking: Cancel, failure, or already granted
    Confirm --> AddApp: Reset succeeds, System Settings opens
    Repair --> AddApp: Remove old row manually
    AddApp --> Checking: Turn Nemo on
    Repair --> Checking: Observe grants
    Checking --> Accessible: Daemon confirms access
    Accessible --> Checking: Next upgrade or permission change
```

Ad hoc upgrades work without a certificate. A stable signing identity can reduce repeated approvals. The [migration procedure](../../docs/development.md#safe-upgrades) preserves the two-way designated requirement check. A certificate on the build Mac can sign updates for a work Mac that has no local signing key. An ad hoc update can still require renewed approval.

The [installer](../../crates/nemo-build/src/install.rs) checks the running app's identity, active settings and grants. A permissions problem leaves the installed build in place. Deferred installs arrange a check on launch. The installer clears old Accessibility entries only when the signer changed, `--allow-permission-reset` was given and the app is in a standard location. In Setup & Repair, **Reset & Open Accessibility…** clears the running bundle’s entry, registers this build again and opens System Settings. Turn Nemo on there. If reset fails, remove the old row and drag the app in.

macOS refuses `tccutil` inside the dictation sandbox. Setup asks Launch Services to open the same app in a separate, short-lived repair mode. Launch Services strips arguments from sandboxed callers. An empty directory in the user’s temporary folder signals the request for this executable. The new instance consumes it once, within 30 seconds. The request can only open a confirmation dialog. That process runs outside the dictation sandbox, shows the confirmation, checks its own Accessibility trust, and can reset only its own bundle ID. It exits without loading a model or starting a daemon. The original daemon keeps its network restrictions and checks for the new grant.

The model allows a grant while confirmation is open. Removing the final trust check in `Reset` lets that grant be lost. The model treats the check and reset as atomic. In macOS another process could change access between those calls. The model assumes a failed reset leaves the row unchanged and cannot establish whether management policy permits a new grant.

### Local ad hoc upgrade check

On December 4, 2026, two ad hoc builds shared a disposable bundle ID and isolated data directory. The first daemon reported paste allowed. After replacement, System Settings still showed the switch on while the new daemon reported paste blocked. After microphone approval, the reset button cleared the old row. Dragging the running app back and enabling it restored all three setup checks in the same daemon. Two short recordings reported successful delivery. Visible insertion in another app was unchecked.

To repeat, use a separate bundle ID, app path, data directory and shortcut. Check the running daemon with `upgrade-status` at each step. Run the reset from the actual Setup button. Running `tccutil` directly misses the sandbox restriction, and launching a second copy with command-line arguments from Terminal misses Launch Services stripping those arguments.

On the managed Mac, test two distinct signed builds. Grant access once, verify the shortcut, microphone and paste, upgrade again, and repeat without touching System Settings. A matching code requirement alone cannot establish permission continuity.

## Recovery after Stop

```mermaid
stateDiagram-v2
    [*] --> Waiting: Stop
    Waiting --> Delivery: Current result
    Waiting --> Retiring: Disconnect, cancel, deadline or error
    Delivery --> Retiring: Cancel before dispatch
    Delivery --> Done: Dispatch committed
    Retiring --> Retiring: Discard late result
    Retiring --> Blocked: Cannot confirm exit
    Retiring --> Restart: Exit confirmed and eligible for retry
    Retiring --> Done: Exit confirmed and no retry
    Restart --> Waiting: Resend full audio
    Restart --> Retiring: Cancel, deadline or error
```

One engine process serves previews and the final transcript. The [engine worker](../../crates/nemo-daemon/src/engine_worker.rs) bounds each wait.

| Wait | Limit |
| --- | --- |
| Initial engine start and model load | 120 s |
| Final request, including any restart and retry | 60 s total |
| Engine acknowledges a cancel during recording | 500 ms |

A lost connection during the final request can trigger one retry. The worker must first finish the old request and confirm that the engine exited. If time remains and the session is still active, it starts a replacement and resends the same audio from memory. Loss before the final request uses the existing initial load and full-audio path.

Timeouts, model errors and delivery failures never trigger a retry. Canceling during transcription also stops the engine, and the canceled result cannot paste. Canceling during recording keeps the loaded engine if it acknowledges in time. Cancellation cannot retract an already dispatched keystroke.

[Fast.tla](Fast.tla) models one session. `Fail` distinguishes a disconnect from an error or timeout. `Expire` lets the deadline pass during retirement. `Resolve` checks eligibility once the request has finished and the supervisor has confirmed exit. `Dispatch` represents the single delivery commitment. The model treats cancellation during a recording conservatively as retirement. It assumes the worker recognizes failure causes correctly and checks its deadline. See [diagnostic events](../../docs/development.md#trace-a-slow-or-canceled-dictation).

## Model checks

On December 20, 2026, TLC 1.7.4 found 16 distinct states for [Upgrade](Upgrade.tla) and 112 for [Fast](Fast.tla). All configured invariants and deadlock checks passed. A blocked outcome is terminal for that attempt. The models check ordering under their assumptions. They cannot establish bounded OS cleanup, actual grants, wall-clock responsiveness or correspondence with every implementation path.

From the repository root, with the statechart skill installed, run

```sh
out=$(mktemp -d)
for m in Upgrade Fast; do
  sh "$HOME/.agents/skills/statechart/scripts/statechart" \
    "verification/reliability/$m.tla" --out "$out/$m"
done
```

As negative controls, copy each cfg, change FALSE to TRUE and pass that file with --config and a fresh output directory. Launch alone permits a false grant in one step. Reuse on worker completion alone breaks `NoPrematureIdle` in three steps. Remove that invariant from the modified config to expose `NoOverlap` on retry.

For each retry control, start from fresh copies of Fast.tla and Fast.cfg. Change only the `retry` condition in `Resolve`.

| Mutation | Expected violation |
| --- | --- |
| Allow `retries < 2` | `AtMostOneRetry` |
| Drop the cancellation check | `NoCanceledRetry` |
| Replace `"disconnect"` with `"timeout"` | `RetryAfterDisconnect` |

## Exercise the real worker without a microphone or model

```sh
cargo test --locked -p nemo-daemon --test mock_uds_e2e
```

These tests run the real coordinator and engine worker against a scripted engine. They cover canceling during a slow Stop, canceling during a cold load, an engine that disappears mid-recording, idle unload and shutdown. They cannot show a genuine GPU hang, microphone capture or visible paste.

## Signing check, December 4, 2026

Two disposable app bundles used the same test bundle identifier with different executables. With the same Apple Development certificate each passed the other's designated requirement. With ad hoc signatures both directions failed. Neither bundle was installed. Permission continuity on a managed laptop still needs a check on that device.

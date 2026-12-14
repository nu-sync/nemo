// What WindowServer displays, whichever phase the recording is in.
export const title = 'What WindowServer shows while Nemo is recording';

export function state(v) {
    if (v.presentation === 'inactive') return 'No recording';
    if (v.presentation === 'unrecovered') return 'BUG: recording with no panel';
    if (v.presentation === 'transparent') return 'BUG: transparent panel';
    if (v.presentation === 'opaque') return 'Panel on screen';
    if (v.presentation === 'missing') return 'Ordered out';
    if (v.presentation === 'detached') return ['On no Space', 'AppKit says hidden'];
    return ['On no Space', v.misses === 1 ? 'AppKit says visible, reorder failed' : 'AppKit says visible'];
}

export function step(action, from, to) {
    if (from.presentation === to.presentation && from.misses === to.misses) return null;
    if (action === 'PressStart') {
        if (to.presentation === 'opaque') return 'Start';
        return to.presentation === 'ghost'
            ? 'Start, frames arrive anyway'
            : 'Start, no frames';
    }
    if (action === 'PresenceCheck') {
        if (to.presentation === 'unrecovered') {
            return from.presentation === 'ghost' && from.misses === 0
                ? 'AppKit trusted, no check runs'
                : 'check, window never replaced';
        }
        if (from.presentation === 'missing') return '100 ms without a frame: reorder';
        if (to.misses === 1) return '50 ms check: reorder fails';
        return from.misses === 1
            ? 'next check: new window'
            : '100 ms without a frame: reorder fails, new window';
    }
    const labels = {
        FirstFrame: 'display callback',
        LoseWindow: 'ordered out',
        DetachWindow: 'leaves every Space, frames stop',
        GhostWindow: 'leaves every Space, frames continue',
        MicStartFailed: 'finish or cancel',
        FinishDelivery: 'finish or cancel',
        RequestCancel: 'finish or cancel',
    };
    return labels[action] ?? null;
}

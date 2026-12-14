export const title = 'Nemo recording panel visibility';

export function state(v) {
    if (v.presentation === 'transparent') return v.activity + ' (BUG: transparent)';
    if (v.presentation === 'detached') return v.activity + ' (detached from Spaces)';
    if (v.presentation === 'missing') return v.activity + ' (waiting for frame deadline)';
    if (v.presentation === 'unrecovered') return v.activity + ' (BUG: still missing)';
    if (v.activity === 'idle') {
        return v.panelPhase === 'fading'
            ? 'Idle (click-through Clean Dissolve)'
            : 'Idle (hidden, 0% CPU)';
    }
    if (v.activity === 'canceling') {
        return v.panelPhase === 'fading'
            ? 'Canceling (dissolving, draining)'
            : 'Canceling (hidden, draining)';
    }
    if (v.activity === 'starting') {
        if (!v.panelVisible) return 'Starting (BUG: hidden)';
        if (v.panelStranded) return 'Starting (BUG: stranded)';
        if (v.panelScreen !== v.activeScreen) return 'Starting (BUG: wrong display)';
        return v.panelPinned ? 'Starting (pinned, no red dot)' : 'Starting (transient)';
    }
    if (v.activity === 'recording') {
        if (v.panelStranded) return 'Recording (BUG: stranded)';
        if (v.panelScreen !== v.activeScreen) return 'Recording (BUG: wrong display)';
        return v.panelSize === 'draft'
            ? 'Recording (smooth live draft)'
            : 'Recording (red dot + waveform)';
    }
    if (v.activity === 'transcribing') {
        if (v.panelStranded) return 'Transcribing (BUG: stranded)';
        if (v.panelScreen !== v.activeScreen) return 'Transcribing (BUG: wrong display)';
        return v.panelSize === 'draft'
            ? 'Transcribing (calm hold <120 ms, red off)'
            : 'Transcribing (pill, red off)';
    }
    return v.activity;
}

export function step(action, from, to) {
    if (action === 'PressStart' && to.presentation === 'detached') return 'Start with detached panel';
    if (action === 'DetachedDeadline' && to.presentation === 'unrecovered') return '100 ms / still detached';
    const labels = {
        MoveCursorScreen: 'move cursor to other display',
        SwitchSpace: 'switch Space',
        PressStart: 'Right Option (order front / interrupt fade)',
        FirstFrame: 'display callback',
        LoseWindow: 'panel disappears',
        DetachWindow: 'window loses Space membership',
        FrameDeadline: '100 ms / reorder',
        DetachedDeadline: '100 ms / reorder fails, replace panel',
        MicOpened: 'CoreAudio live (red dot on, 0 pt jump)',
        MicStartFailed: 'mic start failed',
        QueuedStopFires: 'queued Stop',
        DraftArrives: 'live draft arrives (smooth height ease)',
        PressStop: 'Stop (red off, calm hold)',
        SlowTranscribing: '>=120 ms slow clip (progress dots)',
        FinishDelivery: 'paste done (120 ms click-through dissolve)',
        RequestCancel: 'Cancel (click-through dissolve)',
        FinishFade: 'dissolve done (orderOut, 0% CPU)',
        CancelDrained: 'workers drained',
    };
    return labels[action] ?? action;
}

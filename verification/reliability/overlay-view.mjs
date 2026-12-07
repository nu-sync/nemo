export const title = 'Nemo floating overlay visibility lifecycle';

export function state(v) {
    if (v.activity === 'idle') return 'Idle (hidden)';
    if (v.activity === 'canceling') return 'Canceling (hidden, draining)';
    if (v.activity === 'starting') {
        if (!v.panelVisible) return 'Starting (BUG: hidden)';
        if (v.panelStranded) return 'Starting (BUG: stranded)';
        if (v.panelScreen !== v.activeScreen) return 'Starting (BUG: wrong display)';
        return 'Starting (compact capsule, no red dot)';
    }
    if (v.activity === 'recording') {
        if (v.panelStranded) return 'Recording (BUG: stranded)';
        if (v.panelScreen !== v.activeScreen) return 'Recording (BUG: wrong display)';
        return v.panelSize === 'draft'
            ? 'Recording (expanded live draft)'
            : 'Recording (red dot + waveform)';
    }
    if (v.activity === 'transcribing') {
        if (v.panelStranded) return 'Transcribing (BUG: stranded)';
        if (v.panelScreen !== v.activeScreen) return 'Transcribing (BUG: wrong display)';
        return 'Transcribing (compact capsule)';
    }
    return v.activity;
}

export function step(action) {
    const labels = {
        MoveCursorScreen: 'move cursor to other display',
        SwitchSpace: 'switch Desktop / Full-Screen Space',
        PressStart: 'Right Option (open mic, reposition to cursor screen)',
        MicOpened: 'CoreAudio live (red dot on)',
        MicStartFailed: 'mic start failed',
        QueuedStopFires: 'queued Stop',
        DraftArrives: 'live draft arrives',
        PressStop: 'Stop (clear draft, compact)',
        FinishDelivery: 'paste / silence done',
        RequestCancel: 'Cancel (hide immediately)',
        CancelDrained: 'workers drained',
    };
    return labels[action] ?? action;
}

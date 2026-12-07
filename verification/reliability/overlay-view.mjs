export const title = 'Nemo unified 464 pt overlay & Clean Dissolve lifecycle';

export function state(v) {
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
        return 'Starting (464 pt shimmer, no red dot)';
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
            : 'Transcribing (464 pt pill, red off)';
    }
    return v.activity;
}

export function step(action) {
    const labels = {
        MoveCursorScreen: 'move cursor to other display',
        SwitchSpace: 'switch Desktop / Full-Screen Space',
        PressStart: 'Right Option (464 pt glide-in / interrupt fade)',
        MicOpened: 'CoreAudio live (red dot on, 0 pt jump)',
        MicStartFailed: 'mic start failed',
        QueuedStopFires: 'queued Stop',
        DraftArrives: 'live draft arrives (smooth height ease)',
        PressStop: 'Stop (red off, calm hold)',
        SlowTranscribing: '>=120 ms slow clip (in-place Transcribing)',
        FinishDelivery: 'paste done (120 ms click-through dissolve)',
        RequestCancel: 'Cancel (click-through dissolve)',
        FinishFade: 'dissolve done (orderOut, 0% CPU)',
        CancelDrained: 'workers drained',
    };
    return labels[action] ?? action;
}

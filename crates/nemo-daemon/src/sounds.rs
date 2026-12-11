//! Dedicated-thread macOS `NSSound` cue player with cancel-aware recording cues,
//! session-scoped stop/complete coalescing, and non-blocking shutdown.

pub use crate::settings::SoundPack;
use anyhow::{Context, Result};
use objc2::{
    AllocAnyThread,
    rc::{Retained, autoreleasepool},
};
use objc2_app_kit::NSSound;
use objc2_foundation::{NSData, NSString};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

/// Grace window before firing `Cue::Stop` so fast dictations that deliver within
/// the human direct-manipulation threshold play a single clean `Cue::Complete`
/// instead of a clipped Stop+Complete collision.
pub const STOP_COALESCE_DELAY: Duration = Duration::from_millis(80);

/// Minimum rhythmic separation from `Cue::Stop` onset to `Cue::Complete` onset
/// once `Cue::Stop` has already begun playing, derived from each pack's −20 dB
/// audible body so the two cues read as a clean cadence rather than a stutter.
pub(crate) fn min_stop_to_complete_gap(pack: SoundPack) -> Duration {
    Duration::from_millis(match pack {
        SoundPack::HandyMarimba => 280,
        SoundPack::MacosRecording => 250,
        SoundPack::Chime => 240,
        SoundPack::StudioWoodblock => 120,
        SoundPack::Minimal => 120,
        SoundPack::DeskTap => 110,
        SoundPack::AirTap => 110,
        SoundPack::WhisperPulse => 100,
        SoundPack::WoodenDot => 100,
        SoundPack::Off => 0,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cue {
    Start,
    Stop,
    Complete,
    Blocked,
}

struct Cues {
    start: Retained<NSSound>,
    stop: Retained<NSSound>,
    complete: Retained<NSSound>,
}

impl Cues {
    fn bundled(start: &[u8], stop: &[u8], complete: &[u8]) -> Result<Self> {
        let load = |bytes: &[u8]| {
            NSSound::initWithData(NSSound::alloc(), &NSData::with_bytes(bytes))
                .context("Cannot decode bundled sound")
        };
        Ok(Self {
            start: load(start)?,
            stop: load(stop)?,
            complete: load(complete)?,
        })
    }

    fn sound(&self, cue: Cue) -> &NSSound {
        match cue {
            Cue::Start => &self.start,
            Cue::Stop => &self.stop,
            Cue::Complete | Cue::Blocked => &self.complete,
        }
    }

    fn stop(&self) {
        self.start.stop();
        self.stop.stop();
        self.complete.stop();
    }
}

enum Command {
    PlayNow {
        pack: SoundPack,
        cue: Cue,
        canceled: Option<Arc<AtomicBool>>,
        interrupt_previous: bool,
    },
    ArmStop {
        session_id: u32,
        pack: SoundPack,
        canceled: Arc<AtomicBool>,
        fire_at: Instant,
    },
    ResolveComplete {
        session_id: u32,
        pack: SoundPack,
    },
    ResolveStoppedWithoutDelivery {
        session_id: u32,
        pack: SoundPack,
    },
    CancelSession {
        session_id: u32,
    },
}

enum PendingCue {
    ArmedStop {
        session_id: u32,
        pack: SoundPack,
        canceled: Arc<AtomicBool>,
        fire_at: Instant,
    },
    SpacedComplete {
        session_id: u32,
        pack: SoundPack,
        fire_at: Instant,
    },
}

impl PendingCue {
    fn fire_at(&self) -> Instant {
        match self {
            Self::ArmedStop { fire_at, .. } | Self::SpacedComplete { fire_at, .. } => *fire_at,
        }
    }

    fn session_id(&self) -> u32 {
        match self {
            Self::ArmedStop { session_id, .. } | Self::SpacedComplete { session_id, .. } => {
                *session_id
            }
        }
    }
}

struct ActiveStop {
    session_id: u32,
    pack: SoundPack,
    started_at: Instant,
}

pub struct SoundPlayer {
    commands: mpsc::Sender<Command>,
    closing: Arc<AtomicBool>,
}

impl SoundPlayer {
    pub fn new() -> Result<Self> {
        Self::spawn_with_mode(|| {
            let mut bank = SoundBank::new()?;
            Ok(move |pack, cue, interrupt_previous| bank.play(pack, cue, interrupt_previous))
        })
    }

    #[cfg(test)]
    fn spawn<P>(initialize: impl FnOnce() -> Result<P> + Send + 'static) -> Result<Self>
    where
        P: FnMut(SoundPack, Cue) + 'static,
    {
        Self::spawn_with_mode(move || {
            let mut play = initialize()?;
            Ok(move |pack, cue, _interrupt_previous| play(pack, cue))
        })
    }

    fn spawn_with_mode<P>(initialize: impl FnOnce() -> Result<P> + Send + 'static) -> Result<Self>
    where
        P: FnMut(SoundPack, Cue, bool) + 'static,
    {
        // Construct, use, and release all NSSounds exclusively on their worker thread.
        let (commands, pending_rx) = mpsc::channel::<Command>();
        let (initialized, ready) = mpsc::sync_channel(0);
        let closing = Arc::new(AtomicBool::new(false));
        let worker_closing = closing.clone();
        let worker = thread::Builder::new()
            .name("nemo-sounds".into())
            .spawn(move || {
                autoreleasepool(|_| {
                    let mut play = match initialize() {
                        Ok(play) => play,
                        Err(error) => {
                            let _ = initialized.send(Err(error));
                            return;
                        }
                    };
                    if initialized.send(Ok(())).is_err() {
                        return;
                    }
                    let mut pending_cue: Option<PendingCue> = None;
                    let mut active_stop: Option<ActiveStop> = None;

                    loop {
                        if worker_closing.load(Ordering::Acquire) {
                            break;
                        }

                        let recv_result = match pending_cue.as_ref() {
                            Some(cue) => {
                                let wait = cue.fire_at().saturating_duration_since(Instant::now());
                                pending_rx.recv_timeout(wait)
                            }
                            None => pending_rx
                                .recv()
                                .map_err(|_| RecvTimeoutError::Disconnected),
                        };

                        if worker_closing.load(Ordering::Acquire) {
                            break;
                        }

                        match recv_result {
                            Ok(command) => match command {
                                Command::PlayNow {
                                    pack,
                                    cue,
                                    canceled,
                                    interrupt_previous,
                                } => {
                                    if cue == Cue::Start || cue == Cue::Blocked {
                                        pending_cue = None;
                                        active_stop = None;
                                    }
                                    if pack == SoundPack::Off && cue != Cue::Blocked {
                                        continue;
                                    }
                                    if canceled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                                        continue;
                                    }
                                    autoreleasepool(|_| play(pack, cue, interrupt_previous));
                                }
                                Command::ArmStop {
                                    session_id,
                                    pack,
                                    canceled,
                                    fire_at,
                                } => {
                                    if pack == SoundPack::Off || canceled.load(Ordering::Acquire) {
                                        continue;
                                    }
                                    active_stop = None;
                                    pending_cue = Some(PendingCue::ArmedStop {
                                        session_id,
                                        pack,
                                        canceled,
                                        fire_at,
                                    });
                                }
                                Command::ResolveComplete { session_id, pack } => {
                                    if pack == SoundPack::Off {
                                        if pending_cue
                                            .as_ref()
                                            .is_some_and(|p| p.session_id() == session_id)
                                        {
                                            pending_cue = None;
                                        }
                                        if active_stop
                                            .as_ref()
                                            .is_some_and(|a| a.session_id == session_id)
                                        {
                                            active_stop = None;
                                        }
                                        continue;
                                    }

                                    if matches!(
                                        pending_cue.as_ref(),
                                        Some(PendingCue::ArmedStop { session_id: s, .. })
                                            if *s == session_id
                                    ) {
                                        // Coalesced inside grace window: cancel Stop, play Complete alone.
                                        pending_cue = None;
                                        active_stop = None;
                                        autoreleasepool(|_| play(pack, Cue::Complete, true));
                                    } else if let Some(active) =
                                        active_stop.as_ref().filter(|a| a.session_id == session_id)
                                    {
                                        let ready_at = active.started_at
                                            + min_stop_to_complete_gap(active.pack);
                                        active_stop = None;
                                        if Instant::now() >= ready_at {
                                            autoreleasepool(|_| play(pack, Cue::Complete, false));
                                        } else {
                                            pending_cue = Some(PendingCue::SpacedComplete {
                                                session_id,
                                                pack,
                                                fire_at: ready_at,
                                            });
                                        }
                                    } else {
                                        autoreleasepool(|_| play(pack, Cue::Complete, true));
                                    }
                                }
                                Command::ResolveStoppedWithoutDelivery { session_id, pack } => {
                                    if matches!(
                                        pending_cue.as_ref(),
                                        Some(PendingCue::ArmedStop { session_id: s, .. })
                                            if *s == session_id
                                    ) && let Some(PendingCue::ArmedStop {
                                        pack: armed_pack,
                                        canceled,
                                        ..
                                    }) = pending_cue.take()
                                    {
                                        active_stop = None;
                                        if pack != SoundPack::Off
                                            && armed_pack != SoundPack::Off
                                            && !canceled.load(Ordering::Acquire)
                                        {
                                            autoreleasepool(|_| play(armed_pack, Cue::Stop, true));
                                        }
                                    }
                                }
                                Command::CancelSession { session_id } => {
                                    if pending_cue
                                        .as_ref()
                                        .is_some_and(|p| p.session_id() == session_id)
                                    {
                                        pending_cue = None;
                                    }
                                    if active_stop
                                        .as_ref()
                                        .is_some_and(|a| a.session_id == session_id)
                                    {
                                        active_stop = None;
                                    }
                                }
                            },
                            Err(RecvTimeoutError::Timeout) => {
                                if let Some(cue) = pending_cue.take() {
                                    match cue {
                                        PendingCue::ArmedStop {
                                            session_id,
                                            pack,
                                            canceled,
                                            ..
                                        } => {
                                            if pack != SoundPack::Off
                                                && !canceled.load(Ordering::Acquire)
                                            {
                                                autoreleasepool(|_| play(pack, Cue::Stop, true));
                                                active_stop = Some(ActiveStop {
                                                    session_id,
                                                    pack,
                                                    started_at: Instant::now(),
                                                });
                                            }
                                        }
                                        PendingCue::SpacedComplete { pack, .. } => {
                                            if pack != SoundPack::Off {
                                                autoreleasepool(|_| {
                                                    play(pack, Cue::Complete, false)
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                            Err(RecvTimeoutError::Disconnected) => break,
                        }
                    }
                });
            })
            .context("Cannot start nemo-sounds worker")?;
        ready
            .recv()
            .context("Sound worker stopped during startup")??;
        // An audio driver can stall inside a cue; never block shutdown waiting for the worker.
        drop(worker);
        Ok(Self { commands, closing })
    }

    pub fn play(&self, pack: SoundPack, cue: Cue) {
        if pack == SoundPack::Off {
            return;
        }
        let _ = self.commands.send(Command::PlayNow {
            pack,
            cue,
            canceled: None,
            interrupt_previous: true,
        });
    }

    pub fn play_recording(&self, pack: SoundPack, cue: Cue, canceled: Arc<AtomicBool>) {
        if pack == SoundPack::Off {
            return;
        }
        let _ = self.commands.send(Command::PlayNow {
            pack,
            cue,
            canceled: Some(canceled),
            interrupt_previous: true,
        });
    }

    /// Arm a session-scoped `Cue::Stop` that waits `STOP_COALESCE_DELAY` before
    /// firing so fast deliveries can coalesce into a single clean `Cue::Complete`.
    pub fn arm_stop(&self, pack: SoundPack, session_id: u32, canceled: Arc<AtomicBool>) {
        self.arm_stop_with_delay(pack, session_id, canceled, STOP_COALESCE_DELAY);
    }

    fn arm_stop_with_delay(
        &self,
        pack: SoundPack,
        session_id: u32,
        canceled: Arc<AtomicBool>,
        delay: Duration,
    ) {
        if pack == SoundPack::Off {
            return;
        }
        let _ = self.commands.send(Command::ArmStop {
            session_id,
            pack,
            canceled,
            fire_at: Instant::now() + delay,
        });
    }

    /// Resolve a session's delivery with `Cue::Complete`: cancels a still-armed
    /// `Cue::Stop`, or spaces `Cue::Complete` cleanly after an already-playing
    /// `Cue::Stop` without hard-cutting its decay tail.
    pub fn resolve_complete(&self, pack: SoundPack, session_id: u32) {
        let _ = self
            .commands
            .send(Command::ResolveComplete { session_id, pack });
    }

    /// Flush any still-armed `Cue::Stop` immediately when a session ends without
    /// delivery (silence, empty transcript, error, or missing paste permission).
    pub fn resolve_stopped_without_delivery(&self, pack: SoundPack, session_id: u32) {
        let _ = self
            .commands
            .send(Command::ResolveStoppedWithoutDelivery { session_id, pack });
    }

    /// Drop any pending `Cue::Stop` or spaced `Cue::Complete` for a canceled session.
    pub fn cancel_session(&self, session_id: u32) {
        let _ = self.commands.send(Command::CancelSession { session_id });
    }

    /// Play a non-cancelable warning cue (e.g. dictation blocked or preempted by benchmarks).
    pub fn play_warning(&self) {
        let _ = self.commands.send(Command::PlayNow {
            pack: SoundPack::MacosRecording,
            cue: Cue::Blocked,
            canceled: None,
            interrupt_previous: true,
        });
    }
}

impl Drop for SoundPlayer {
    fn drop(&mut self) {
        self.closing.store(true, Ordering::Release);
    }
}

#[derive(Default)]
struct SoundBank {
    marimba: Option<Cues>,
    macos: Option<Option<Cues>>,
    minimal: Option<Cues>,
    chime: Option<Cues>,
    studio_woodblock: Option<Cues>,
    whisper_pulse: Option<Cues>,
    wooden_dot: Option<Cues>,
    air_tap: Option<Cues>,
    desk_tap: Option<Cues>,
    blocked: Option<Option<Retained<NSSound>>>,
}

impl SoundBank {
    /// Create an empty sound bank; individual packs are decoded lazily on first use
    /// so idle daemon memory stays minimal and `SoundPack::Off` decodes zero `NSSound`s.
    fn new() -> Result<Self> {
        Ok(Self::default())
    }

    fn load_marimba() -> Result<Cues> {
        Cues::bundled(
            include_bytes!("../../../assets/sounds/handy-marimba-start.wav"),
            include_bytes!("../../../assets/sounds/handy-marimba-stop.wav"),
            include_bytes!("../../../assets/sounds/handy-marimba-complete.wav"),
        )
        .context("Cannot load Handy Marimba")
    }

    fn load_minimal() -> Result<Cues> {
        Cues::bundled(
            include_bytes!("../../../assets/sounds/minimal-start.wav"),
            include_bytes!("../../../assets/sounds/minimal-stop.wav"),
            include_bytes!("../../../assets/sounds/minimal-complete.wav"),
        )
        .context("Cannot load Minimal")
    }

    fn load_chime() -> Result<Cues> {
        Cues::bundled(
            include_bytes!("../../../assets/sounds/chime-start.wav"),
            include_bytes!("../../../assets/sounds/chime-stop.wav"),
            include_bytes!("../../../assets/sounds/chime-complete.wav"),
        )
        .context("Cannot load Chime")
    }

    fn load_studio_woodblock() -> Result<Cues> {
        Cues::bundled(
            include_bytes!("../../../assets/sounds/studio-woodblock-start.wav"),
            include_bytes!("../../../assets/sounds/studio-woodblock-stop.wav"),
            include_bytes!("../../../assets/sounds/studio-woodblock-complete.wav"),
        )
        .context("Cannot load Studio Woodblock")
    }

    fn load_whisper_pulse() -> Result<Cues> {
        Cues::bundled(
            include_bytes!("../../../assets/sounds/whisper-pulse-start.wav"),
            include_bytes!("../../../assets/sounds/whisper-pulse-stop.wav"),
            include_bytes!("../../../assets/sounds/whisper-pulse-complete.wav"),
        )
        .context("Cannot load Whisper Pulse")
    }

    fn load_wooden_dot() -> Result<Cues> {
        Cues::bundled(
            include_bytes!("../../../assets/sounds/wooden-dot-start.wav"),
            include_bytes!("../../../assets/sounds/wooden-dot-stop.wav"),
            include_bytes!("../../../assets/sounds/wooden-dot-complete.wav"),
        )
        .context("Cannot load Wooden Dot")
    }

    fn load_air_tap() -> Result<Cues> {
        Cues::bundled(
            include_bytes!("../../../assets/sounds/air-tap-start.wav"),
            include_bytes!("../../../assets/sounds/air-tap-stop.wav"),
            include_bytes!("../../../assets/sounds/air-tap-complete.wav"),
        )
        .context("Cannot load Air Tap")
    }

    fn load_desk_tap() -> Result<Cues> {
        Cues::bundled(
            include_bytes!("../../../assets/sounds/desk-tap-start.wav"),
            include_bytes!("../../../assets/sounds/desk-tap-stop.wav"),
            include_bytes!("../../../assets/sounds/desk-tap-complete.wav"),
        )
        .context("Cannot load Desk Tap")
    }

    fn load_macos() -> Option<Cues> {
        let load_system = |path: &str| {
            NSSound::initWithContentsOfFile_byReference(
                NSSound::alloc(),
                &NSString::from_str(path),
                false,
            )
        };
        let system = "/System/Library/Components/CoreAudio.component/Contents/SharedSupport/SystemSounds/system";
        let macos = load_system(&format!("{system}/begin_record.caf"))
            .zip(load_system(&format!("{system}/end_record.caf")))
            .zip(load_system("/System/Library/Sounds/Glass.aiff"))
            .map(|((start, stop), complete)| Cues {
                start,
                stop,
                complete,
            });
        if macos.is_none() {
            eprintln!("macOS Recording sounds unavailable; using Handy Marimba as fallback");
        }
        macos
    }

    fn load_blocked() -> Option<Retained<NSSound>> {
        let load_system = |path: &str| {
            NSSound::initWithContentsOfFile_byReference(
                NSSound::alloc(),
                &NSString::from_str(path),
                false,
            )
        };
        load_system("/System/Library/Sounds/Basso.aiff")
            .or_else(|| load_system("/System/Library/Sounds/Funk.aiff"))
    }

    fn stop(&self) {
        for cues in [
            self.marimba.as_ref(),
            self.minimal.as_ref(),
            self.chime.as_ref(),
            self.studio_woodblock.as_ref(),
            self.whisper_pulse.as_ref(),
            self.wooden_dot.as_ref(),
            self.air_tap.as_ref(),
            self.desk_tap.as_ref(),
            self.macos.as_ref().and_then(Option::as_ref),
        ]
        .into_iter()
        .flatten()
        {
            cues.stop();
        }
        if let Some(Some(sound)) = self.blocked.as_ref() {
            sound.stop();
        }
    }

    fn play(&mut self, pack: SoundPack, cue: Cue, interrupt_previous: bool) {
        if interrupt_previous {
            self.stop();
        }
        if cue == Cue::Blocked {
            if self.blocked.is_none() {
                self.blocked = Some(Self::load_blocked());
            }
            if let Some(Some(sound)) = self.blocked.as_ref() {
                let _ = sound.play();
                return;
            }
        }
        let Some(cues) = self.cues(pack) else {
            return;
        };
        let sound = cues.sound(cue);
        if !interrupt_previous {
            // Rewind only the target cue so a previously playing Stop cue's decay
            // tail rings out naturally instead of hard-cutting.
            sound.stop();
        }
        if !sound.play() {
            eprintln!("Could not play {} sound", pack.label());
        }
    }

    fn ensure_marimba(&mut self) -> Option<&Cues> {
        if self.marimba.is_none() {
            match Self::load_marimba() {
                Ok(cues) => self.marimba = Some(cues),
                Err(err) => {
                    eprintln!("{err:#}");
                    return None;
                }
            }
        }
        self.marimba.as_ref()
    }

    fn cues(&mut self, pack: SoundPack) -> Option<&Cues> {
        match pack {
            SoundPack::HandyMarimba => self.ensure_marimba(),
            SoundPack::MacosRecording => {
                if self.macos.is_none() {
                    self.macos = Some(Self::load_macos());
                }
                if self.macos.as_ref().is_some_and(Option::is_some) {
                    self.macos.as_ref().and_then(Option::as_ref)
                } else {
                    self.ensure_marimba()
                }
            }
            SoundPack::Minimal => {
                if self.minimal.is_none() {
                    match Self::load_minimal() {
                        Ok(cues) => self.minimal = Some(cues),
                        Err(err) => {
                            eprintln!("{err:#}");
                            return None;
                        }
                    }
                }
                self.minimal.as_ref()
            }
            SoundPack::Chime => Self::ensure_slot(&mut self.chime, Self::load_chime),
            SoundPack::StudioWoodblock => {
                Self::ensure_slot(&mut self.studio_woodblock, Self::load_studio_woodblock)
            }
            SoundPack::WhisperPulse => {
                Self::ensure_slot(&mut self.whisper_pulse, Self::load_whisper_pulse)
            }
            SoundPack::WoodenDot => Self::ensure_slot(&mut self.wooden_dot, Self::load_wooden_dot),
            SoundPack::AirTap => Self::ensure_slot(&mut self.air_tap, Self::load_air_tap),
            SoundPack::DeskTap => Self::ensure_slot(&mut self.desk_tap, Self::load_desk_tap),
            SoundPack::Off => None,
        }
    }

    fn ensure_slot(slot: &mut Option<Cues>, load: fn() -> Result<Cues>) -> Option<&Cues> {
        if slot.is_none() {
            match load() {
                Ok(cues) => *slot = Some(cues),
                Err(err) => {
                    eprintln!("{err:#}");
                    return None;
                }
            }
        }
        slot.as_ref()
    }
}

impl Drop for SoundBank {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // NSSound initializes a shared macOS file-type cache during player construction.
    static SOUND_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn queued_cues_preserve_order_while_playback_is_blocked() {
        let deadline = std::time::Duration::from_secs(3);
        let (handled, calls) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let player = SoundPlayer::spawn(move || {
            Ok(move |pack, cue| {
                handled.send((pack, cue)).unwrap();
                if cue == Cue::Start {
                    blocked.recv_timeout(deadline).unwrap();
                }
            })
        })
        .unwrap();

        player.play(SoundPack::Chime, Cue::Start);
        assert_eq!(
            calls.recv_timeout(deadline).unwrap(),
            (SoundPack::Chime, Cue::Start)
        );
        player.play(SoundPack::Minimal, Cue::Stop);
        player.play(SoundPack::MacosRecording, Cue::Complete);
        assert_eq!(calls.try_recv(), Err(mpsc::TryRecvError::Empty));
        release.send(()).unwrap();
        assert_eq!(
            calls.recv_timeout(deadline).unwrap(),
            (SoundPack::Minimal, Cue::Stop)
        );
        assert_eq!(
            calls.recv_timeout(deadline).unwrap(),
            (SoundPack::MacosRecording, Cue::Complete)
        );
        drop(player);
        assert_eq!(
            calls.recv_timeout(deadline),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn off_pack_is_a_noop_for_play_and_play_recording() {
        let deadline = std::time::Duration::from_secs(3);
        let (handled, calls) = mpsc::channel();
        let player = SoundPlayer::spawn(move || {
            Ok(move |pack, cue| {
                handled.send((pack, cue)).unwrap();
            })
        })
        .unwrap();

        player.play(SoundPack::Off, Cue::Start);
        player.play_recording(SoundPack::Off, Cue::Stop, Arc::new(AtomicBool::new(false)));
        player.play(SoundPack::Minimal, Cue::Complete);

        assert_eq!(
            calls.recv_timeout(deadline).unwrap(),
            (SoundPack::Minimal, Cue::Complete)
        );
        drop(player);
        assert_eq!(
            calls.recv_timeout(deadline),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn shutdown_returns_while_playing_and_discards_pending_cues() {
        let deadline = std::time::Duration::from_secs(3);
        let (handled, calls) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let player = SoundPlayer::spawn(move || {
            Ok(move |_, cue| {
                handled.send(cue).unwrap();
                if cue == Cue::Start {
                    blocked.recv_timeout(deadline).unwrap();
                }
            })
        })
        .unwrap();

        player.play(SoundPack::Chime, Cue::Start);
        assert_eq!(calls.recv_timeout(deadline).unwrap(), Cue::Start);
        player.play(SoundPack::Chime, Cue::Stop);
        let (dropped, close_result) = mpsc::channel();
        let shutdown = thread::spawn(move || {
            drop(player);
            dropped.send(()).unwrap();
        });

        close_result.recv_timeout(deadline).unwrap();
        release.send(()).unwrap();
        shutdown.join().unwrap();
        assert_eq!(
            calls.recv_timeout(deadline),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn canceled_recording_cues_do_not_delay_the_next_recording_or_audition() {
        let deadline = std::time::Duration::from_secs(3);
        let (handled, calls) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let player = SoundPlayer::spawn(move || {
            Ok(move |pack, cue| {
                handled.send((pack, cue)).unwrap();
                if cue == Cue::Complete {
                    blocked.recv_timeout(deadline).unwrap();
                }
            })
        })
        .unwrap();
        player.play(SoundPack::Chime, Cue::Complete);
        assert_eq!(
            calls.recv_timeout(deadline).unwrap(),
            (SoundPack::Chime, Cue::Complete)
        );

        let canceled = Arc::new(AtomicBool::new(false));
        player.play_recording(SoundPack::HandyMarimba, Cue::Start, canceled.clone());
        player.play_recording(SoundPack::HandyMarimba, Cue::Stop, canceled.clone());
        canceled.store(true, Ordering::Release);
        player.play_recording(
            SoundPack::Minimal,
            Cue::Start,
            Arc::new(AtomicBool::new(false)),
        );
        player.play(SoundPack::MacosRecording, Cue::Stop);

        release.send(()).unwrap();
        assert_eq!(
            calls.recv_timeout(deadline).unwrap(),
            (SoundPack::Minimal, Cue::Start)
        );
        assert_eq!(
            calls.recv_timeout(deadline).unwrap(),
            (SoundPack::MacosRecording, Cue::Stop)
        );
    }

    #[test]
    fn sound_worker_returns_initialization_errors() {
        let Err(error) =
            SoundPlayer::spawn::<fn(SoundPack, Cue)>(|| anyhow::bail!("decode failed"))
        else {
            panic!("expected initialization failure");
        };
        assert_eq!(error.to_string(), "decode failed");
    }

    #[test]
    fn lazy_sound_bank_starts_empty_and_decodes_only_requested_pack() {
        let _guard = SOUND_TEST.lock().unwrap();
        let mut bank = SoundBank::new().unwrap();
        assert!(bank.marimba.is_none());
        assert!(bank.minimal.is_none());
        assert!(bank.chime.is_none());
        assert!(bank.macos.is_none());

        assert!(bank.cues(SoundPack::Off).is_none());
        assert!(bank.marimba.is_none());
        assert!(bank.minimal.is_none());

        assert!(bank.cues(SoundPack::Minimal).is_some());
        assert!(bank.minimal.is_some());
        assert!(bank.marimba.is_none());
        assert!(bank.chime.is_none());
        assert!(bank.macos.is_none());
    }

    #[test]
    fn bundled_marimba_decodes_with_the_expected_recording_cues() {
        let _guard = SOUND_TEST.lock().unwrap();
        let mut bank = SoundBank::new().unwrap();
        let marimba = bank.cues(SoundPack::HandyMarimba).unwrap();
        assert!((marimba.start.duration() - 0.580).abs() < 0.005);
        assert!((marimba.stop.duration() - 0.788).abs() < 0.005);
    }

    #[test]
    fn bundled_packs_decode_all_three_auditioned_cues() {
        let _guard = SOUND_TEST.lock().unwrap();
        let mut bank = SoundBank::new().unwrap();
        for (pack, durations) in [
            (SoundPack::HandyMarimba, [0.580, 0.788, 0.520]),
            (SoundPack::Minimal, [0.170, 0.170, 0.210]),
            (SoundPack::Chime, [0.430, 0.430, 0.650]),
            (SoundPack::StudioWoodblock, [0.180, 0.180, 0.280]),
            (SoundPack::WhisperPulse, [0.120, 0.080, 0.160]),
            (SoundPack::WoodenDot, [0.090, 0.075, 0.150]),
            (SoundPack::AirTap, [0.100, 0.085, 0.120]),
            (SoundPack::DeskTap, [0.110, 0.100, 0.180]),
        ] {
            for (cue, duration) in [Cue::Start, Cue::Stop, Cue::Complete]
                .into_iter()
                .zip(durations)
            {
                assert!((bank.cues(pack).unwrap().sound(cue).duration() - duration).abs() < 0.005);
            }
        }
        assert!(bank.cues(SoundPack::Off).is_none());
    }

    #[test]
    fn unavailable_macos_pack_falls_back_for_every_cue() {
        let _guard = SOUND_TEST.lock().unwrap();
        let mut bank = SoundBank::new().unwrap();
        bank.macos = Some(None);
        for cue in [Cue::Start, Cue::Stop, Cue::Complete] {
            let macos_ptr: *const NSSound =
                bank.cues(SoundPack::MacosRecording).unwrap().sound(cue);
            let marimba_ptr: *const NSSound =
                bank.cues(SoundPack::HandyMarimba).unwrap().sound(cue);
            assert_eq!(macos_ptr, marimba_ptr);
        }
    }

    #[test]
    fn fast_complete_within_coalesce_window_suppresses_stop_cue() {
        let deadline = Duration::from_secs(3);
        let (handled, calls) = mpsc::channel();
        let player = SoundPlayer::spawn_with_mode(move || {
            Ok(move |pack, cue, interrupt_previous| {
                handled.send((pack, cue, interrupt_previous)).unwrap();
            })
        })
        .unwrap();

        let canceled = Arc::new(AtomicBool::new(false));
        player.arm_stop_with_delay(SoundPack::AirTap, 42, canceled, Duration::from_millis(120));
        player.resolve_complete(SoundPack::AirTap, 42);

        assert_eq!(
            calls.recv_timeout(deadline).unwrap(),
            (SoundPack::AirTap, Cue::Complete, true)
        );
        // Ensure the suppressed Stop never fires later.
        assert_eq!(
            calls.recv_timeout(Duration::from_millis(180)),
            Err(RecvTimeoutError::Timeout)
        );
    }

    #[test]
    fn slow_stop_fires_after_coalesce_and_spaces_complete_without_hard_cut() {
        let deadline = Duration::from_secs(3);
        let (handled, calls) = mpsc::channel();
        let player = SoundPlayer::spawn_with_mode(move || {
            Ok(move |pack, cue, interrupt_previous| {
                handled
                    .send((pack, cue, interrupt_previous, Instant::now()))
                    .unwrap();
            })
        })
        .unwrap();

        let canceled = Arc::new(AtomicBool::new(false));
        player.arm_stop_with_delay(SoundPack::AirTap, 7, canceled, Duration::from_millis(25));

        let (pack, cue, interrupt_stop, stop_at) = calls.recv_timeout(deadline).unwrap();
        assert_eq!(
            (pack, cue, interrupt_stop),
            (SoundPack::AirTap, Cue::Stop, true)
        );

        // Delivery arrives immediately after Stop starts: Complete must wait for
        // AirTap's rhythmic gap and must NOT hard-cut Stop (interrupt_previous == false).
        player.resolve_complete(SoundPack::AirTap, 7);
        let (pack, cue, interrupt_complete, complete_at) = calls.recv_timeout(deadline).unwrap();
        assert_eq!(
            (pack, cue, interrupt_complete),
            (SoundPack::AirTap, Cue::Complete, false)
        );
        let gap = complete_at.saturating_duration_since(stop_at);
        assert!(
            gap >= min_stop_to_complete_gap(SoundPack::AirTap) - Duration::from_millis(15),
            "expected >= {:?} spacing, got {:?}",
            min_stop_to_complete_gap(SoundPack::AirTap),
            gap
        );
    }

    #[test]
    fn stopped_without_delivery_flushes_armed_stop_immediately() {
        let deadline = Duration::from_secs(3);
        let (handled, calls) = mpsc::channel();
        let player = SoundPlayer::spawn_with_mode(move || {
            Ok(move |pack, cue, interrupt_previous| {
                handled.send((pack, cue, interrupt_previous)).unwrap();
            })
        })
        .unwrap();

        let canceled = Arc::new(AtomicBool::new(false));
        let started = Instant::now();
        player.arm_stop_with_delay(SoundPack::AirTap, 9, canceled, Duration::from_secs(5));
        player.resolve_stopped_without_delivery(SoundPack::AirTap, 9);

        assert_eq!(
            calls.recv_timeout(deadline).unwrap(),
            (SoundPack::AirTap, Cue::Stop, true)
        );
        assert!(started.elapsed() < Duration::from_millis(250));
    }

    #[test]
    fn cancel_session_drops_armed_stop_and_spaced_complete() {
        let deadline = Duration::from_secs(3);
        let (handled, calls) = mpsc::channel();
        let player = SoundPlayer::spawn_with_mode(move || {
            Ok(move |pack, cue, interrupt_previous| {
                handled.send((pack, cue, interrupt_previous)).unwrap();
            })
        })
        .unwrap();

        let canceled = Arc::new(AtomicBool::new(false));
        player.arm_stop_with_delay(SoundPack::AirTap, 11, canceled, Duration::from_millis(50));
        player.cancel_session(11);
        assert_eq!(
            calls.recv_timeout(Duration::from_millis(120)),
            Err(RecvTimeoutError::Timeout)
        );

        // Also verify canceling a spaced Complete drops it cleanly.
        let canceled2 = Arc::new(AtomicBool::new(false));
        player.arm_stop_with_delay(
            SoundPack::HandyMarimba,
            12,
            canceled2,
            Duration::from_millis(15),
        );
        assert_eq!(
            calls.recv_timeout(deadline).unwrap(),
            (SoundPack::HandyMarimba, Cue::Stop, true)
        );
        player.resolve_complete(SoundPack::HandyMarimba, 12);
        player.cancel_session(12);
        assert_eq!(
            calls.recv_timeout(Duration::from_millis(350)),
            Err(RecvTimeoutError::Timeout)
        );
    }
}

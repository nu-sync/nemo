//! Drive visible previews on their display's clock. Audio capture, delivery
//! and coordinator events never run on or wait for this callback.
use super::{Appearance, EXIT_DURATION_SECS, OverlayController, OverlayPhase, OverlaySnapshot};
use crate::capture::VoiceFrame;
use objc2::{DefinedClass, MainThreadOnly, define_class, msg_send, rc::Retained, sel};
use objc2_app_kit::NSView;
use objc2_foundation::{NSObject, NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes};
use objc2_quartz_core::{CADisplayLink, CAFrameRateRange};
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
    time::{Duration, Instant},
};

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Box<dyn Fn(f64)>]
    struct NemoDisplayTarget;

    unsafe impl NSObjectProtocol for NemoDisplayTarget {}

    impl NemoDisplayTarget {
        #[unsafe(method(displayFrame:))]
        fn display_frame(&self, sender: &CADisplayLink) {
            self.ivars()(sender.targetTimestamp());
        }
    }
);

/// A paused, main-thread display link. AppKit follows the view between
/// displays and stops delivering callbacks while the view is hidden.
pub struct DisplayLink(Retained<CADisplayLink>);

impl DisplayLink {
    /// The callback receives the predicted presentation timestamp in seconds.
    pub fn new(view: &NSView, max_fps: u32, callback: impl Fn(f64) + 'static) -> Self {
        let target = NemoDisplayTarget::alloc(view.mtm()).set_ivars(Box::new(callback));
        // SAFETY: The target is an NSObject subclass with its callback initialized.
        let target: Retained<NemoDisplayTarget> = unsafe { msg_send![super(target), init] };
        // SAFETY: The selector above takes a CADisplayLink and returns void.
        let link = unsafe { view.displayLinkWithTarget_selector(&target, sel!(displayFrame:)) };
        link.setPaused(true);
        // AppKit negotiates the actual rate with the current display. Permit
        // 60 Hz fallback on ProMotion without hard-coding the initial screen.
        let max = max_fps.clamp(1, 120) as f32;
        link.setPreferredFrameRateRange(CAFrameRateRange::new(max.min(60.), max, max));
        // SAFETY: NSView guarantees the main thread. Common modes include
        // events tracked in menus and scroll views.
        unsafe { link.addToRunLoop_forMode(&NSRunLoop::mainRunLoop(), NSRunLoopCommonModes) };
        Self(link)
    }

    pub fn set_paused(&self, paused: bool) {
        if self.0.isPaused() != paused {
            self.0.setPaused(paused);
        }
    }
}

impl Drop for DisplayLink {
    fn drop(&mut self) {
        // Release both the run loop's reference and the retained target.
        self.0.invalidate();
    }
}

/// The coordinator applies content and control state immediately. The
/// display link only advances animation and collects new audio measurements.
pub struct LiveOverlay {
    link: DisplayLink,
    panel: RefCell<OverlayController>,
    started_at: Cell<Option<Instant>>,
    last_target: Cell<Option<f64>>,
    dismiss_at: Cell<Option<Instant>>,
}

impl LiveOverlay {
    pub fn new(panel: OverlayController, level: impl Fn() -> VoiceFrame + 'static) -> Rc<Self> {
        Self::with_observer(panel, level, 120, |_| {})
    }

    /// The visible performance harness measures the actual display callbacks,
    /// including any that arrive after the coordinator has hidden the panel.
    pub fn with_observer(
        panel: OverlayController,
        level: impl Fn() -> VoiceFrame + 'static,
        max_fps: u32,
        observer: impl Fn(f64) + 'static,
    ) -> Rc<Self> {
        Rc::new_cyclic(|weak: &Weak<Self>| {
            let weak = weak.clone();
            let link = DisplayLink::new(panel.display_view(), max_fps, move |target| {
                observer(target);
                if let Some(overlay) = weak.upgrade() {
                    overlay.frame(target, &level);
                }
            });
            Self {
                link,
                panel: RefCell::new(panel),
                started_at: Cell::new(None),
                last_target: Cell::new(None),
                dismiss_at: Cell::new(None),
            }
        })
    }

    pub fn refresh_reduce_motion(&self) {
        self.panel.borrow_mut().refresh_reduce_motion();
    }

    pub fn apply(
        &self,
        snapshot: &OverlaySnapshot,
        appearance: Appearance,
        started_at: Option<Instant>,
        notice: Option<&'static str>,
    ) {
        self.started_at.set(started_at);
        let mut panel = self.panel.borrow_mut();
        if !panel.apply_with_appearance(snapshot, appearance) && notice.is_none() {
            return;
        }
        if let Some(message) = notice {
            panel.notice(message);
        }
        let active = panel.motion.is_panel_visible();
        if !active {
            self.last_target.set(None);
        }
        self.link.set_paused(!active);
        self.dismiss_at.set(dismiss_deadline(
            Instant::now(),
            panel.motion.exiting,
            panel.notice_until,
        ));
    }

    fn frame(&self, target: f64, level: &impl Fn() -> VoiceFrame) {
        // A nested AppKit event loop can reenter during an update. Skip
        // this frame instead of borrowing twice or queueing stale work.
        let Ok(mut panel) = self.panel.try_borrow_mut() else {
            return;
        };
        if !panel.motion.is_panel_visible() {
            return;
        }
        let dt = frame_delta(self.last_target.replace(Some(target)), target);
        let elapsed = self
            .started_at
            .get()
            .map(|t| t.elapsed())
            .unwrap_or_default();
        let voice = if panel.motion.phase == OverlayPhase::Recording {
            level()
        } else {
            VoiceFrame::default()
        };
        panel.tick_with_voice(dt, elapsed, voice);
        if !panel.motion.is_panel_visible() {
            self.link.set_paused(true);
            self.last_target.set(None);
            self.dismiss_at.set(None);
        }
    }

    /// Only static recovery and a bounded fallback for an interrupted fade
    /// require a timer. A hidden/off-display view can stop getting frames.
    pub fn poll_deadline(&self, now: Instant) -> Option<Instant> {
        let deadline = self.dismiss_at.get()?;
        if now < deadline {
            return Some(deadline);
        }
        self.dismiss_at.set(None);
        self.last_target.set(None);
        self.link.set_paused(true);
        let mut panel = self.panel.borrow_mut();
        if panel.notice_until.is_some() || panel.motion.exiting {
            panel.finish_exit();
        }
        None
    }
}

fn dismiss_deadline(now: Instant, exiting: bool, notice: Option<Instant>) -> Option<Instant> {
    notice.or_else(|| exiting.then(|| now + Duration::from_secs_f64(EXIT_DURATION_SECS)))
}

/// Step time shared by the live panel and its synthetic frame-pacing harness.
pub fn frame_delta(previous: Option<f64>, target: f64) -> f64 {
    previous.map_or(1. / 120., |t| (target - t).clamp(0.001, 0.050))
}

/// Exercise the main-thread driver without presenting a window. A real
/// display link never delivers frames to an offscreen view.
pub(super) fn verify_display_link(mtm: objc2::MainThreadMarker) -> anyhow::Result<()> {
    use crate::state::Activity;
    use anyhow::{Context, ensure};

    let overlay = LiveOverlay::new(OverlayController::new_offscreen(mtm), VoiceFrame::default);
    let apply = |activity, notice| {
        overlay.apply(
            &OverlaySnapshot::from_state(activity, true, ""),
            Appearance::default(),
            None,
            notice,
        );
    };
    let edit = |activity| {
        overlay.apply(
            &OverlaySnapshot::from_state(activity, true, ""),
            crate::preview::Palette::Iris.preset(crate::preview::Edge::Top),
            None,
            None,
        );
    };
    let paused = || overlay.link.0.isPaused();
    // Read the actual NSPanel properties, including on a restart during a fade.
    let verify_spaces = |pinned: bool| -> anyhow::Result<()> {
        use objc2_app_kit::NSWindowCollectionBehavior as Behavior;
        let panel = overlay.panel.borrow();
        let flags = panel.panel.collectionBehavior();
        ensure!(
            flags.contains(
                Behavior::CanJoinAllSpaces
                    | Behavior::CanJoinAllApplications
                    | Behavior::FullScreenAuxiliary
                    | Behavior::IgnoresCycle
            ) && flags.contains(Behavior::Stationary) == pinned
                && !flags.intersects(
                    Behavior::Transient | Behavior::Managed | Behavior::MoveToActiveSpace
                )
                && !panel.panel.hidesOnDeactivate()
                && !panel.panel.canBecomeKeyWindow(),
            "Unexpected recording panel behavior {flags:?}, pinned={pinned}"
        );
        Ok(())
    };
    edit(Activity::Idle);
    verify_spaces(false)?;
    ensure!(paused(), "Hidden display link is active");
    apply(Activity::Starting, None);
    overlay.frame(1., &VoiceFrame::default);
    edit(Activity::Starting);
    verify_spaces(true)?;
    ensure!(
        overlay.last_target.get() == Some(1.),
        "An edit restarted the display clock"
    );
    overlay.frame(1.04, &VoiceFrame::default);
    ensure!(
        !paused() && overlay.dismiss_at.get().is_none(),
        "Opening must use display frames only"
    );
    apply(Activity::Recording, None);
    verify_spaces(true)?;
    apply(Activity::Transcribing, None);
    verify_spaces(true)?;
    apply(Activity::Idle, None);
    verify_spaces(false)?;
    let deadline = overlay
        .dismiss_at
        .get()
        .context("Exit needs a fallback deadline")?;
    edit(Activity::Idle);
    ensure!(
        overlay.dismiss_at.get() == Some(deadline),
        "An edit delayed exit"
    );
    apply(Activity::Starting, None);
    verify_spaces(true)?;
    ensure!(
        overlay.poll_deadline(deadline).is_none() && !paused(),
        "An old exit interrupted Start"
    );
    overlay.frame(1.08, &VoiceFrame::default);
    apply(Activity::Idle, None);
    overlay.poll_deadline(deadline + Duration::from_secs(1));
    ensure!(
        paused() && !overlay.panel.borrow().motion.is_panel_visible(),
        "Offscreen exit kept ticking"
    );
    apply(Activity::Idle, Some("Press ⌘V to paste."));
    verify_spaces(false)?;
    let recovery = overlay.dismiss_at.get();
    edit(Activity::Idle);
    ensure!(
        overlay.dismiss_at.get() == recovery,
        "An edit delayed recovery"
    );
    ensure!(
        paused() && overlay.dismiss_at.get().is_some(),
        "Recovery should arm only a deadline"
    );
    apply(Activity::Starting, None);
    ensure!(
        !paused() && overlay.dismiss_at.get().is_none(),
        "Recovery blocked restart"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_dismissals_arm_a_timer_and_restart_clears_it() {
        let now = Instant::now();
        let until = now + Duration::from_secs(3);
        assert_eq!(dismiss_deadline(now, false, Some(until)), Some(until));
        assert_eq!(
            dismiss_deadline(now, true, None),
            Some(now + Duration::from_secs_f64(EXIT_DURATION_SECS))
        );
        assert_eq!(dismiss_deadline(now, false, None), None);
    }

    #[test]
    fn display_time_tracks_the_current_rate_and_bounds_discontinuities() {
        for hz in [60., 80., 120.] {
            let dt = 1. / hz;
            assert!((frame_delta(Some(2.), 2. + dt) - dt).abs() < 1e-9);
        }
        assert_eq!(frame_delta(None, 300.), 1. / 120.);
        assert_eq!(frame_delta(Some(1.), 300.), 0.050);
        assert_eq!(frame_delta(Some(3.), 2.), 0.001);
    }
}

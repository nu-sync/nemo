//! A short, local example for Settings. Never opens the microphone or runs inference.
use super::*;

const WORDS: &[(u64, &str)] = &[
    (0, "Meet me"),
    (550, "Meet me by the garden"),
    (1100, "Meet me by the garden gate"),
    (1750, "Meet me by the garden gate after lunch."),
    (
        2350,
        "Meet me by the garden gate after lunch. Bring the watering can.",
    ),
];
const LEVELS: [f32; 28] = [
    0., 0.002, 0.011, 0.031, 0.048, 0.015, 0.002, 0., 0.004, 0.018, 0.009, 0., 0., 0., 0.001,
    0.021, 0.063, 0.042, 0.022, 0.004, 0., 0.012, 0.032, 0.014, 0.004, 0., 0., 0.,
];

pub(crate) struct Sample {
    overlay: Overlay,
    started: Option<Instant>,
    next: Instant,
}

impl Sample {
    pub fn new(parent: &NSView, stop: impl Fn() + 'static) -> Self {
        let overlay = Overlay::new(parent.mtm(), move |_| stop());
        for button in [&overlay.stop, &overlay.cancel] {
            button.setAccessibilityLabel(Some(&NSString::from_str("End sample")));
            button.setToolTip(Some(&NSString::from_str("End sample")));
        }
        parent.addSubview(overlay.view());
        Self {
            overlay,
            started: None,
            next: Instant::now(),
        }
    }

    pub fn show(&mut self, theme: Theme, play: bool) {
        self.overlay.configure(theme);
        self.overlay.phase(Phase::Recording);
        self.started = play.then(Instant::now);
        self.next = Instant::now();
        if play {
            self.animate();
        } else {
            self.draw(Duration::from_millis(3100), false);
        }
    }

    pub fn view(&self) -> &NSView {
        self.overlay.view()
    }

    pub fn animate(&mut self) -> Option<Instant> {
        let start = self.started?;
        let now = Instant::now();
        if now >= self.next {
            let elapsed = now.saturating_duration_since(start);
            self.draw(elapsed, true);
            if elapsed >= Duration::from_millis(3100) {
                self.started = None;
                return None;
            }
            self.next = now + FRAME_INTERVAL;
        }
        Some(self.next)
    }

    fn draw(&mut self, elapsed: Duration, playing: bool) {
        let now = Instant::now();
        let ms = elapsed.as_millis() as u64;
        let (_, words) = WORDS.iter().rev().find(|(at, _)| *at <= ms).unwrap();
        let overlay = &mut self.overlay;
        if overlay.draft.current.as_ref() != *words {
            overlay
                .draft
                .update((*words).into(), now, playing && !overlay.theme.instant_text);
            let size = overlay.layout(143.);
            place(overlay, size);
            overlay.refresh_status();
        }
        if let Some(size) = overlay.animate_draft(now) {
            place(overlay, size);
        }
        overlay
            .timer
            .setStringValue(&NSString::from_str(&elapsed_label(elapsed)));
        let mut state = overlay.view.ivars().borrow_mut();
        let end = (ms / 33) as usize;
        for (i, level) in state.levels.iter_mut().enumerate() {
            *level = (end + i)
                .checked_sub(WAVE_BARS - 1)
                .map_or(0., |t| displayed_level(LEVELS[t % LEVELS.len()]));
        }
        overlay.view.setNeedsDisplay(true);
    }
}

fn place(overlay: &Overlay, size: NSSize) {
    let y = match overlay.theme.position {
        Position::Bottom => 323.,
        Position::Top => 323. + 143. - size.height,
    };
    overlay.view().setFrame(NSRect::new(
        NSPoint::new((crate::window_style::WIDTH - size.width) / 2., y),
        size,
    ));
}

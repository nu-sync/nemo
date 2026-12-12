//! A single delivery intent travels with the microphone permit through finalization.
//! No target or transcript is serialized. Only categorical outcomes leave the session.
#![forbid(unsafe_code)]
use crate::delivery::{DeliveryOutcome, DeliveryTarget, LastDictation};
use std::{
    fmt,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

/// The same short wait governs the optional compact cue and delayed progress label.
pub const QUICK_FINISH_MS: u64 = 120;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    Shortcut,
    Menu,
    Control,
    Setup,
}

impl Origin {
    pub fn name(self) -> &'static str {
        match self {
            Self::Shortcut => "shortcut",
            Self::Menu => "menu",
            Self::Control => "control",
            Self::Setup => "setup",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Dispatched,
    Copied,
    Empty,
    Canceled,
    Failed,
}

impl Outcome {
    pub fn result(self) -> &'static str {
        match self {
            Self::Dispatched => "paste_dispatched",
            Self::Copied => "copied",
            other => other.control(),
        }
    }

    pub fn control(self) -> &'static str {
        match self {
            Self::Dispatched | Self::Copied => "delivered",
            Self::Empty => "empty",
            Self::Canceled => "canceled",
            Self::Failed => "failed",
        }
    }
}

impl From<DeliveryOutcome> for Outcome {
    fn from(value: DeliveryOutcome) -> Self {
        match value {
            DeliveryOutcome::Pasted => Self::Dispatched,
            DeliveryOutcome::CopiedOnly
            | DeliveryOutcome::CopiedAccessibilityMissing
            | DeliveryOutcome::CopiedTargetChanged => Self::Copied,
            DeliveryOutcome::Empty => Self::Empty,
            DeliveryOutcome::CanceledBeforeCopy | DeliveryOutcome::CanceledBeforePaste => {
                Self::Canceled
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Text,
    Audio,
}

pub struct Stop {
    pub at: Instant,
    pub output: Output,
    pub target: DeliveryTarget,
}

pub struct TestField {
    pub focused: Arc<AtomicBool>,
    pub expected: LastDictation,
}

pub struct Session {
    pub id: u32,
    pub origin: Origin,
    pub requested: Instant,
    pub canceled: Arc<AtomicBool>,
    pub start_cue_canceled: Arc<AtomicBool>,
    pub dry_run: bool,
    pub test: Option<TestField>,
    pub ready: OnceLock<Instant>,
    pub stopped: OnceLock<Stop>,
    paste: bool,
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("id", &self.id)
            .field("origin", &self.origin)
            .finish_non_exhaustive()
    }
}

impl Session {
    pub(crate) fn new(
        id: u32,
        canceled: Arc<AtomicBool>,
        origin: Origin,
        requested: Instant,
        dry_run: bool,
        paste: bool,
    ) -> Self {
        Self {
            id,
            origin,
            requested,
            start_cue_canceled: Arc::default(),
            canceled,
            dry_run,
            paste,
            test: (origin == Origin::Setup).then(|| TestField {
                focused: Arc::new(AtomicBool::new(true)),
                expected: LastDictation::default(),
            }),
            ready: OnceLock::new(),
            stopped: OnceLock::new(),
        }
    }

    pub fn kind(&self) -> &'static str {
        if self.test.is_some() {
            "setup"
        } else if self.dry_run {
            "dry_run"
        } else {
            "live"
        }
    }

    /// Only the first Stop can choose a destination and output.
    pub fn stop(&self, at: Instant, output: Output) -> &Stop {
        self.start_cue_canceled.store(true, Ordering::Release);
        self.stopped.get_or_init(|| {
            let target = if self.dry_run || !self.paste || self.canceled.load(Ordering::Acquire) {
                DeliveryTarget::default()
            } else if let Some(test) = &self.test {
                DeliveryTarget::setup(Arc::clone(&test.focused))
            } else {
                DeliveryTarget::capture()
            };
            Stop {
                at,
                output: if self.test.is_some() {
                    Output::Text
                } else {
                    output
                },
                target,
            }
        })
    }

    pub fn paste_allowed(&self) -> bool {
        self.paste
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_stop_cannot_change_output_or_move_the_clock() {
        let at = Instant::now();
        let session = Session::new(1, Arc::default(), Origin::Shortcut, at, true, true);
        session.stop(at, Output::Text);
        let repeat = session.stop(at + std::time::Duration::from_secs(1), Output::Audio);
        assert_eq!(repeat.at, at);
        assert_eq!(repeat.output, Output::Text);
        assert!(session.start_cue_canceled.load(Ordering::Acquire));
        assert!(!session.canceled.load(Ordering::Acquire));
    }

    #[test]
    fn setup_stays_text_and_copy_only_preserves_the_chosen_output() {
        let at = Instant::now();
        let setup = Session::new(1, Arc::default(), Origin::Setup, at, true, true);
        assert_eq!(setup.stop(at, Output::Audio).output, Output::Text);
        let session = Session::new(2, Arc::default(), Origin::Shortcut, at, true, false);
        assert_eq!(session.stop(at, Output::Audio).output, Output::Audio);
        assert_eq!(session.stop(at, Output::Text).output, Output::Audio);
        assert!(!session.paste_allowed());
        assert_eq!(
            Outcome::from(DeliveryOutcome::CopiedOnly).control(),
            "delivered"
        );
        assert_eq!(Outcome::from(DeliveryOutcome::Empty).control(), "empty");
    }
}

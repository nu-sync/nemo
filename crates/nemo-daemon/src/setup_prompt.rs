//! Can Nemo dictate, and when to open Setup & Repair about it.
//!
//! Nemo is a menu bar app, so a first launch that only adds an icon looks like nothing
//! happened. Open the window while something is missing, and leave people alone once they
//! have closed it. The choice is remembered per missing part, across launches.
//!
//! The event loop tells [`SetupGuide`] what happened and does what it answers. The rules
//! live here because they can be tested without a window.

use crate::{
    control::run_dir,
    engine_runtime::{EngineRuntime, RuntimeProblem},
    permissions::PermissionsSnapshot,
};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

/// A part of the setup that is not done.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Missing {
    Model,
    Engine,
    Microphone,
    Accessibility,
}

impl Missing {
    const ALL: [Self; 4] = [
        Self::Model,
        Self::Engine,
        Self::Microphone,
        Self::Accessibility,
    ];

    const fn code(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Engine => "engine",
            Self::Microphone => "microphone",
            Self::Accessibility => "accessibility",
        }
    }
}

/// A part without which Nemo refuses to record. Permissions are not among them, because
/// macOS asks for the microphone and the menu works without Accessibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocker {
    Model,
    Engine,
}

impl Blocker {
    /// Menu bar note.
    pub const fn note(self) -> &'static str {
        match self {
            Self::Model => "Speech model not ready — open Setup & Repair",
            Self::Engine => "Speech engine not ready — open Setup & Repair",
        }
    }

    /// Answer to a command from the terminal.
    pub const fn refusal(self) -> &'static str {
        match self {
            Self::Model => "ERR:model not ready",
            Self::Engine => {
                "ERR:speech engine not ready. Nemo is checking it again. If this repeats, run `nemo check-engine` or open Setup & Repair."
            }
        }
    }
}

/// What the event loop knows about the other parts of the setup.
#[derive(Clone, Copy, Debug)]
pub struct Parts {
    pub model_ready: bool,
    pub permissions: PermissionsSnapshot,
}

/// Follows the engine's runtime and decides when to open Setup & Repair.
pub struct SetupGuide {
    engine: EngineRuntime,
    prompt: SetupPrompt,
    /// The first check belongs to the launch. Later ones never open a window.
    launching: bool,
    start_check: Box<dyn Fn()>,
}

impl SetupGuide {
    /// `start_check` looks for the engine's runtime in the background. Its result comes
    /// back through [`Self::engine_checked`]. Without `may_open`, only a relaunch from
    /// Setup opens the window.
    pub fn new(data_dir: &Path, may_open: bool, start_check: impl Fn() + 'static) -> Self {
        Self {
            engine: EngineRuntime::default(),
            prompt: SetupPrompt::load(data_dir),
            launching: may_open,
            start_check: Box::new(start_check),
        }
    }

    pub fn engine(&self) -> EngineRuntime {
        self.engine
    }

    fn missing(&self, parts: Parts) -> Vec<Missing> {
        [
            (Missing::Model, !parts.model_ready),
            (Missing::Engine, self.engine.blocks_dictation()),
            (Missing::Microphone, !parts.permissions.recording_allowed()),
            (Missing::Accessibility, !parts.permissions.accessibility),
        ]
        .into_iter()
        .filter_map(|(part, missing)| missing.then_some(part))
        .collect()
    }

    /// Nemo has started. Returns whether to open the window now. The check that starts
    /// here can still open it a moment later.
    #[must_use]
    pub fn launched(&mut self, reopen: bool, parts: Parts) -> bool {
        (self.start_check)();
        let open = reopen || (self.launching && self.prompt.should_open(&self.missing(parts)));
        self.launching &= !open; // Open it only once.
        open
    }

    /// A check finished. Returns whether to open the window.
    #[must_use]
    pub fn engine_checked(
        &mut self,
        result: Result<(), RuntimeProblem>,
        engine_loaded: bool,
        busy: bool,
        parts: Parts,
        note: &mut Option<String>,
    ) -> bool {
        self.engine = self.engine.after_check(result, engine_loaded);
        let blocked = self.engine.blocks_dictation();
        if blocked {
            note.get_or_insert_with(|| Blocker::Engine.note().into());
        } else if note.as_deref() == Some(Blocker::Engine.note()) {
            *note = None;
        }
        let launching = std::mem::take(&mut self.launching);
        let open = launching && blocked && !busy && self.prompt.should_open(&[Missing::Engine]);
        self.refresh(parts);
        open
    }

    /// What stops a dictation that was just asked for. The result of the last check may be
    /// old, because people fix this in Terminal, so look again for the next attempt.
    pub fn blocker(&self, model_ready: bool) -> Option<Blocker> {
        self.recheck_if_blocked();
        if !model_ready {
            Some(Blocker::Model)
        } else if self.engine.blocks_dictation() {
            Some(Blocker::Engine)
        } else {
            None
        }
    }

    /// The window has focus, perhaps after someone fixed the engine in Terminal.
    pub fn focused(&self) {
        self.recheck_if_blocked();
    }

    fn recheck_if_blocked(&self) {
        if self.engine.blocks_dictation() {
            (self.start_check)();
        }
    }

    /// "Check Again".
    pub fn check_again(&mut self) {
        self.engine = EngineRuntime::Checking;
        (self.start_check)();
    }

    /// "Try Again". Returns whether to load the engine, which is the only real proof.
    #[must_use]
    pub fn try_again(&mut self, engine_loaded: bool, busy: bool, model_ready: bool) -> bool {
        if engine_loaded {
            self.engine = EngineRuntime::Ready;
            false
        } else if !model_ready {
            self.check_again(); // Nothing can load yet. Show what is still missing.
            false
        } else {
            if !busy {
                self.engine = EngineRuntime::Checking;
            }
            !busy
        }
    }

    pub fn engine_loaded(&mut self, parts: Parts) {
        self.engine = EngineRuntime::Ready;
        self.refresh(parts);
    }

    /// The engine did not become ready. A check may find out why.
    pub fn engine_start_failed(&mut self) {
        self.engine = self.engine.after_failed_start();
        (self.start_check)();
    }

    /// The person closed the window.
    pub fn closed(&mut self, parts: Parts) {
        let missing = self.missing(parts);
        self.prompt.closed(&missing);
    }

    /// Something was installed or allowed.
    pub fn refresh(&mut self, parts: Parts) {
        let missing = self.missing(parts);
        self.prompt.refresh(&missing);
    }
}

/// Remembers which missing parts the person has already dismissed.
#[derive(Debug)]
struct SetupPrompt {
    file: PathBuf,
    dismissed: BTreeSet<Missing>,
    closed: bool,
}

impl SetupPrompt {
    fn load(data_dir: &Path) -> Self {
        let file = run_dir(data_dir).join("setup-dismissed");
        let saved = fs::read_to_string(&file).unwrap_or_default();
        let dismissed = Missing::ALL
            .into_iter()
            .filter(|part| saved.lines().any(|line| line == part.code()))
            .collect();
        Self {
            file,
            dismissed,
            closed: false,
        }
    }

    /// Should a launch that found `missing` open the window?
    fn should_open(&self, missing: &[Missing]) -> bool {
        !self.closed && missing.iter().any(|part| !self.dismissed.contains(part))
    }

    /// The person closed the window. Stay quiet until something else goes missing.
    fn closed(&mut self, missing: &[Missing]) {
        self.closed = true;
        self.save(missing.iter().copied().collect());
    }

    /// Forget dismissed parts that work again, so that losing one later is reported.
    fn refresh(&mut self, missing: &[Missing]) {
        let still: BTreeSet<_> = self
            .dismissed
            .iter()
            .copied()
            .filter(|part| missing.contains(part))
            .collect();
        self.save(still);
    }

    fn save(&mut self, dismissed: BTreeSet<Missing>) {
        if dismissed == self.dismissed {
            return;
        }
        self.dismissed = dismissed;
        if self.dismissed.is_empty() {
            let _ = fs::remove_file(&self.file);
            return;
        }
        let codes: Vec<_> = self.dismissed.iter().map(|part| part.code()).collect();
        if let Some(parent) = self.file.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&self.file, codes.join("\n"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::permissions::MicrophoneStatus;
    use std::{cell::Cell, rc::Rc};

    const MODEL: &[Missing] = &[Missing::Model];
    const ENGINE: &[Missing] = &[Missing::Engine];

    #[test]
    fn opens_only_while_something_is_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let prompt = SetupPrompt::load(tmp.path());
        assert!(!prompt.should_open(&[]));
        assert!(prompt.should_open(MODEL));
        assert!(prompt.should_open(ENGINE));
    }

    #[test]
    fn stays_closed_across_launches_until_something_else_is_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let mut prompt = SetupPrompt::load(tmp.path());
        prompt.closed(MODEL);
        assert!(!prompt.should_open(MODEL));
        // Never twice in one launch, even if a slower check finds more.
        assert!(!prompt.should_open(ENGINE));

        let next = SetupPrompt::load(tmp.path());
        assert!(!next.should_open(MODEL));
        assert!(next.should_open(ENGINE));
        assert!(next.should_open(&[Missing::Model, Missing::Engine]));
    }

    #[test]
    fn reports_a_part_that_breaks_again_after_it_worked() {
        let tmp = tempfile::tempdir().unwrap();
        SetupPrompt::load(tmp.path()).closed(&[Missing::Model, Missing::Engine]);
        SetupPrompt::load(tmp.path()).refresh(ENGINE);
        let mut next = SetupPrompt::load(tmp.path());
        assert!(next.should_open(MODEL));
        assert!(!next.should_open(ENGINE));
        next.refresh(&[]);
        assert!(!next.file.exists());
        assert!(SetupPrompt::load(tmp.path()).should_open(ENGINE));
    }

    #[test]
    fn closing_a_complete_setup_dismisses_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let mut prompt = SetupPrompt::load(tmp.path());
        prompt.closed(&[]);
        assert!(!prompt.file.exists());
        assert!(SetupPrompt::load(tmp.path()).should_open(MODEL));
    }

    const GRANTED: PermissionsSnapshot = PermissionsSnapshot {
        accessibility: true,
        post_events: true,
        microphone: MicrophoneStatus::Authorized,
    };
    /// What `cargo xtask setup` leaves for the first launch.
    const NOT_ASKED: PermissionsSnapshot = PermissionsSnapshot {
        accessibility: false,
        post_events: false,
        microphone: MicrophoneStatus::NotDetermined,
    };
    const COMPLETE: Parts = Parts {
        model_ready: true,
        permissions: GRANTED,
    };
    const NO_MODEL: Parts = Parts {
        model_ready: false,
        permissions: GRANTED,
    };
    const NO_PERMISSIONS: Parts = Parts {
        model_ready: true,
        permissions: NOT_ASKED,
    };

    /// A guide, and the number of checks it has started.
    fn launch(data_dir: &Path) -> (SetupGuide, Rc<Cell<u32>>) {
        let checks = Rc::new(Cell::new(0));
        let counter = Rc::clone(&checks);
        let guide = SetupGuide::new(data_dir, true, move || counter.set(counter.get() + 1));
        (guide, checks)
    }

    fn checked(guide: &mut SetupGuide, result: Result<(), RuntimeProblem>, parts: Parts) -> bool {
        guide.engine_checked(result, false, false, parts, &mut None)
    }

    #[test]
    fn a_complete_launch_checks_the_engine_and_opens_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut guide, checks) = launch(tmp.path());
        assert!(!guide.launched(false, COMPLETE));
        assert_eq!(checks.get(), 1);
        assert_eq!(guide.engine(), EngineRuntime::Checking);
        assert!(!checked(&mut guide, Ok(()), COMPLETE));
        assert_eq!(guide.engine(), EngineRuntime::Ready);
        assert_eq!(guide.blocker(true), None);
        assert_eq!(checks.get(), 1);
    }

    #[test]
    fn the_first_launch_opens_setup_for_each_missing_part() {
        for parts in [
            NO_MODEL,
            NO_PERMISSIONS,
            Parts {
                permissions: PermissionsSnapshot {
                    accessibility: false,
                    ..GRANTED
                },
                ..COMPLETE
            },
            Parts {
                permissions: PermissionsSnapshot {
                    microphone: MicrophoneStatus::NotDetermined,
                    ..GRANTED
                },
                ..COMPLETE
            },
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let (mut guide, _) = launch(tmp.path());
            assert!(guide.launched(false, parts), "{parts:?}");
            // The window is already open, so the check must not bring it up again.
            assert!(!checked(&mut guide, Err(RuntimeProblem::UvMissing), parts));
            guide.closed(parts);

            let (mut next, _) = launch(tmp.path());
            assert!(!next.launched(false, parts), "{parts:?} was dismissed");
        }
    }

    #[test]
    fn the_launch_check_opens_setup_once_for_a_missing_engine() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut guide, _) = launch(tmp.path());
        assert!(!guide.launched(false, COMPLETE));
        let missing = Err(RuntimeProblem::UvMissing);
        let mut note = None;
        assert!(guide.engine_checked(missing, false, false, COMPLETE, &mut note));
        assert_eq!(note.as_deref(), Some(Blocker::Engine.note()));
        // Later checks answer a question, so they never open a window.
        assert!(!guide.engine_checked(missing, false, false, COMPLETE, &mut note));
        guide.closed(COMPLETE);
        assert!(!guide.engine_checked(Ok(()), false, false, COMPLETE, &mut note));
        assert_eq!(note, None);

        // It worked in between, so losing it again is news.
        let (mut next, _) = launch(tmp.path());
        assert!(!next.launched(false, COMPLETE));
        assert!(checked(&mut next, missing, COMPLETE));
        next.closed(COMPLETE);
        let (mut quiet, _) = launch(tmp.path());
        assert!(!quiet.launched(false, COMPLETE));
        assert!(!checked(&mut quiet, missing, COMPLETE));
    }

    #[test]
    fn the_launch_check_never_interrupts_a_dictation_or_other_notes() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut guide, _) = launch(tmp.path());
        assert!(!guide.launched(false, COMPLETE));
        let mut note = Some("Download failed".to_owned());
        let missing = Err(RuntimeProblem::PackagesMissing);
        assert!(!guide.engine_checked(missing, false, true, COMPLETE, &mut note));
        assert_eq!(note.as_deref(), Some("Download failed"));
    }

    #[test]
    fn only_a_relaunch_from_setup_opens_it_when_launch_prompts_are_off() {
        let tmp = tempfile::tempdir().unwrap();
        let mut guide = SetupGuide::new(tmp.path(), false, || {});
        assert!(!guide.launched(false, NO_PERMISSIONS));
        assert!(!checked(
            &mut guide,
            Err(RuntimeProblem::UvMissing),
            NO_MODEL
        ));
        let mut guide = SetupGuide::new(tmp.path(), false, || {});
        assert!(guide.launched(true, COMPLETE));
    }

    #[test]
    fn a_granted_permission_is_forgotten_and_reported_when_lost() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut guide, _) = launch(tmp.path());
        assert!(guide.launched(false, NO_PERMISSIONS));
        guide.closed(NO_PERMISSIONS);
        let (mut guide, _) = launch(tmp.path());
        assert!(!guide.launched(false, COMPLETE));
        assert!(!checked(&mut guide, Ok(()), COMPLETE));
        // A new ad hoc build loses its permissions.
        let (mut guide, _) = launch(tmp.path());
        assert!(guide.launched(false, NO_PERMISSIONS));
    }

    #[test]
    fn a_refused_dictation_looks_again_so_the_next_one_can_work() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut guide, checks) = launch(tmp.path());
        let _ = guide.launched(false, COMPLETE);
        let _ = checked(&mut guide, Err(RuntimeProblem::PackagesMissing), COMPLETE);
        assert_eq!(guide.blocker(true), Some(Blocker::Engine));
        assert_eq!(checks.get(), 2);
        guide.focused();
        assert_eq!(checks.get(), 3);
        let _ = checked(&mut guide, Ok(()), COMPLETE);
        assert_eq!(guide.blocker(true), None);
        guide.focused();
        assert_eq!(checks.get(), 3);
        assert_eq!(guide.blocker(false), Some(Blocker::Model));
    }

    #[test]
    fn permissions_and_one_failed_start_do_not_refuse_a_dictation() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut guide, checks) = launch(tmp.path());
        let _ = guide.launched(false, NO_PERMISSIONS);
        assert_eq!(guide.blocker(true), None, "the check is still running");
        guide.engine_start_failed();
        assert_eq!(checks.get(), 2);
        assert_eq!(guide.blocker(true), None);
        let problem = guide.engine().problem();
        assert_eq!(problem, Some(RuntimeProblem::StartFailed));
    }

    #[test]
    fn the_setup_buttons_check_or_load_the_engine() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut guide, checks) = launch(tmp.path());
        guide.check_again();
        assert_eq!(guide.engine(), EngineRuntime::Checking);
        assert_eq!(checks.get(), 1);

        guide.engine_start_failed();
        let failed = guide.engine();
        assert!(!guide.try_again(false, true, true), "busy");
        assert_eq!(guide.engine(), failed);
        assert!(guide.try_again(false, false, true));
        assert_eq!(guide.engine(), EngineRuntime::Checking);
        assert_eq!(checks.get(), 2);
        assert!(!guide.try_again(false, false, false), "no model to load");
        assert_eq!(checks.get(), 3);
        assert!(!guide.try_again(true, false, true), "already running");
        assert_eq!(guide.engine(), EngineRuntime::Ready);

        guide.engine_start_failed();
        guide.engine_loaded(COMPLETE);
        assert_eq!(guide.engine(), EngineRuntime::Ready);
    }
}

//! Whether the person is at the machine, from when they last touched it.

use std::time::Duration;

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn CGEventSourceSecondsSinceLastEventType(state: i32, event: u32) -> f64;
}

/// Time since the last keyboard, mouse or trackpad input. It reads when, never what, and
/// needs no permission. Only hardware input counts, so Nemo's own paste keystroke and other
/// software's synthetic events do not look like a person.
pub fn since_input() -> Option<Duration> {
    const HARDWARE: i32 = 1;
    const ANY_INPUT: u32 = u32::MAX;
    let seconds = unsafe { CGEventSourceSecondsSinceLastEventType(HARDWARE, ANY_INPUT) };
    // A week is as good as forever, and keeps the conversion in range.
    (seconds.is_finite() && seconds >= 0.0)
        .then(|| Duration::from_secs_f64(seconds.min(7.0 * 86_400.0)))
}

/// What the idle timer does when it fires with the model loaded.
#[derive(Debug, PartialEq, Eq)]
pub enum Idle {
    /// Someone used the machine within the timeout and may dictate next. Look again then.
    Stay(Duration),
    /// Nobody has, for the whole timeout. `away` says the person's return should load the
    /// model again; it is false when their presence is not being watched.
    Unload { away: bool },
}

pub fn idle_step(timeout: Duration, since_input: Option<Duration>) -> Idle {
    match since_input {
        Some(quiet) if quiet < timeout => Idle::Stay((timeout - quiet).max(Duration::from_secs(1))),
        Some(_) => Idle::Unload { away: true },
        None => Idle::Unload { away: false },
    }
}

/// How often an unloaded daemon looks for the person's return.
pub const RETURN_POLL: Duration = Duration::from_secs(2);

/// Whether input arrived since the last look.
pub fn returned(since_input: Option<Duration>) -> bool {
    since_input.is_some_and(|quiet| quiet < RETURN_POLL * 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn this_mac_reports_when_it_was_last_touched() {
        let quiet = since_input().expect("a login session reports its last input");
        assert!(quiet <= Duration::from_secs(7 * 86_400));
    }

    #[test]
    fn the_model_stays_while_the_person_is_at_the_machine() {
        let timeout = Duration::from_secs(1200);
        let minutes = |minutes: u64| Some(Duration::from_secs(minutes * 60));
        assert_eq!(idle_step(timeout, minutes(0)), Idle::Stay(timeout));
        // Left five minutes ago: unload when twenty have passed, not twenty from now.
        assert_eq!(
            idle_step(timeout, minutes(5)),
            Idle::Stay(Duration::from_secs(900))
        );
        assert_eq!(
            idle_step(timeout, Some(timeout - Duration::from_millis(1))),
            Idle::Stay(Duration::from_secs(1))
        );
    }

    #[test]
    fn the_model_unloads_once_the_person_has_been_away_for_the_timeout() {
        let timeout = Duration::from_secs(1200);
        assert_eq!(
            idle_step(timeout, Some(timeout)),
            Idle::Unload { away: true }
        );
        assert_eq!(
            idle_step(timeout, Some(Duration::from_secs(86_400))),
            Idle::Unload { away: true }
        );
    }

    #[test]
    fn without_a_presence_reading_the_timeout_counts_from_the_last_dictation() {
        assert_eq!(
            idle_step(Duration::from_secs(60), None),
            Idle::Unload { away: false }
        );
    }

    #[test]
    fn a_return_is_input_since_the_last_look() {
        assert!(returned(Some(Duration::from_millis(300))));
        assert!(!returned(Some(RETURN_POLL * 2)));
        assert!(!returned(Some(Duration::from_secs(3600))));
        assert!(!returned(None));
    }
}

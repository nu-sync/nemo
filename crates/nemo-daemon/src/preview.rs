//! The preview is a projection of the dictation lifecycle, never a source of
//! recording, focus or delivery decisions. See verification/preview/Preview.tla.
use crate::state::Activity;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    Split,
    #[default]
    #[serde(other)]
    Classic,
}

impl Shape {
    pub const ALL: [Self; 2] = [Self::Classic, Self::Split];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Classic => "Classic",
            Self::Split => "Split",
        }
    }

    /// Geometry is in points, measured away from the pinned control strip.
    /// A new silhouette can change the path and text area, never the controls.
    pub const fn geometry(self) -> Geometry {
        match self {
            Self::Classic => Geometry {
                inset: 6.,
                gap: 0.,
                lines: 9,
                radius: 12.,
            },
            Self::Split => Geometry {
                inset: 26.,
                gap: 9.,
                lines: 4,
                radius: 18.,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub inset: f64,
    pub gap: f64,
    pub lines: u8,
    pub radius: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edge {
    Top,
    #[default]
    #[serde(other)]
    Bottom,
}

impl Edge {
    pub const ALL: [Self; 2] = [Self::Bottom, Self::Top];

    pub fn label(self) -> &'static str {
        match self {
            Self::Bottom => "Bottom center",
            Self::Top => "Top center",
        }
    }

    /// Convert a bottom-oriented rectangle to the selected screen edge.
    pub fn y(self, height: f64, bottom: f64, size: f64) -> f64 {
        match self {
            Self::Bottom => bottom,
            Self::Top => height - bottom - size,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Appearance {
    pub shape: Shape,
    pub edge: Edge,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OverlayPhase {
    #[default]
    Hidden,
    Starting,
    Recording,
    Transcribing,
}

/// ReachableControls in Preview.tla. A fading panel has already transitioned
/// to Hidden, even when it still has pixels on screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Controls {
    pub stop: bool,
    pub cancel: bool,
}

impl OverlayPhase {
    pub const fn controls(self) -> Controls {
        match self {
            Self::Hidden => Controls {
                stop: false,
                cancel: false,
            },
            Self::Starting | Self::Recording => Controls {
                stop: true,
                cancel: true,
            },
            Self::Transcribing => Controls {
                stop: false,
                cancel: true,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlaySnapshot {
    pub phase: OverlayPhase,
    pub status_label: &'static str,
    pub draft_text: String,
}

impl OverlaySnapshot {
    pub fn from_state(activity: Activity, drafts_enabled: bool, latest_draft: &str) -> Self {
        use OverlayPhase::*;
        let (phase, status_label) = match activity {
            Activity::Starting => (Starting, "Opening mic…"),
            Activity::Recording => (Recording, "Listening"),
            Activity::Transcribing => (Transcribing, "Transcribing…"),
            Activity::Idle | Activity::Canceling => (Hidden, ""),
        };
        let draft_text = if phase == Recording && drafts_enabled {
            latest_draft.trim().to_owned()
        } else {
            String::new()
        };
        Self {
            phase,
            status_label,
            draft_text,
        }
    }

    pub fn display_text(&self) -> &str {
        if self.draft_text.is_empty() {
            self.status_label
        } else {
            &self.draft_text
        }
    }
}

/// Orthogonal preferences region of the statechart. Latch the current
/// geometry on entry. Visibility is sampled on every event for privacy.
/// The coordinator already rejects events from prior recordings.
#[derive(Default)]
pub struct PreviewSession {
    active: Option<Appearance>,
}

impl PreviewSession {
    pub fn project(
        &mut self,
        activity: Activity,
        selected: Appearance,
        show: bool,
        draft: &str,
    ) -> (Appearance, OverlaySnapshot) {
        let snapshot = OverlaySnapshot::from_state(activity, show, draft);
        let appearance = if snapshot.phase == OverlayPhase::Hidden {
            self.active.take().unwrap_or(selected)
        } else {
            *self.active.get_or_insert(selected)
        };
        (appearance, snapshot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shape_obeys_the_same_session_contract() {
        for shape in Shape::ALL {
            for edge in Edge::ALL {
                let mut session = PreviewSession::default();
                let appearance = Appearance { shape, edge };
                let next = Appearance {
                    shape: Shape::ALL.into_iter().find(|s| *s != shape).unwrap(),
                    edge: Edge::ALL.into_iter().find(|e| *e != edge).unwrap(),
                };
                let (_, opening) = session.project(Activity::Starting, appearance, true, "stale");
                assert!(opening.draft_text.is_empty());
                for show in [true, false, true] {
                    let (applied, frame) =
                        session.project(Activity::Recording, next, show, "draft");
                    assert_eq!(applied, appearance);
                    assert_eq!(frame.draft_text, if show { "draft" } else { "" });
                }
                for end in [Activity::Transcribing, Activity::Canceling, Activity::Idle] {
                    let (_, frame) = session.project(end, next, true, "late");
                    assert!(frame.draft_text.is_empty());
                }
                assert_eq!(session.project(Activity::Starting, next, true, "").0, next);
            }
        }
    }
}

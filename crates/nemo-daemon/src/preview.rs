//! The preview is a projection of the dictation lifecycle, never a source of
//! recording, focus or delivery decisions. See verification/preview/Preview.tla.
use crate::state::Activity;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    Split,
    Slate,
    Linen,
    Tide,
    Ember,
    Iris,
    Fern,
    Quartz,
    Ink,
    Halo,
    Aurora,
    #[default]
    #[serde(other)]
    Classic,
}

impl Shape {
    pub const ALL: [Self; 12] = [
        Self::Classic,
        Self::Split,
        Self::Slate,
        Self::Linen,
        Self::Tide,
        Self::Ember,
        Self::Iris,
        Self::Fern,
        Self::Quartz,
        Self::Ink,
        Self::Halo,
        Self::Aurora,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Classic => "Classic",
            Self::Split => "Split",
            Self::Slate => "Slate",
            Self::Linen => "Linen",
            Self::Tide => "Tide",
            Self::Ember => "Ember",
            Self::Iris => "Iris",
            Self::Fern => "Fern",
            Self::Quartz => "Quartz",
            Self::Ink => "Ink",
            Self::Halo => "Halo",
            Self::Aurora => "Aurora",
        }
    }

    /// Only the original two shapes have a scrollable, line-limited draft.
    pub const fn geometry(self) -> Geometry {
        let (width, inset, gap, line_limit, line_height, radius) = match self {
            Self::Classic => (464., 6., 0., Some(9), 21., 12.),
            Self::Split => (464., 26., 9., Some(4), 21., 18.),
            Self::Slate => (416., 18., 0., None, 22., 22.),
            Self::Linen => (464., 20., 0., None, 25., 14.),
            Self::Tide => (452., 19., 0., None, 23., 19.),
            Self::Ember => (420., 20., 0., None, 23., 17.),
            Self::Iris => (442., 20., 0., None, 24., 23.),
            Self::Fern => (456., 19., 0., None, 23., 15.),
            Self::Quartz => (478., 20., 0., None, 24., 20.),
            Self::Ink => (480., 16., 0., None, 22., 10.),
            Self::Halo => (414., 21., 0., None, 23., 23.),
            Self::Aurora => (472., 21., 0., None, 24., 21.),
        };
        Geometry {
            width,
            inset,
            gap,
            line_limit,
            line_height,
            radius,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub width: f64,
    pub inset: f64,
    pub gap: f64,
    pub line_limit: Option<u8>,
    pub line_height: f64,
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

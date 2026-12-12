//! The preview is a projection of the dictation lifecycle, never a source of
//! recording, focus or delivery decisions. See verification/preview/Preview.tla.
use crate::state::Activity;
use serde::{Deserialize, Serialize};

mod catalog;
pub use catalog::{Colors, Geometry, Palette, Shape, Waveform};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "StoredAppearance")]
pub struct Appearance {
    pub color: Palette,
    pub shape: Shape,
    pub waveform: Waveform,
    pub edge: Edge,
}

impl Default for Appearance {
    fn default() -> Self {
        Palette::Classic.preset(Edge::default())
    }
}

/// Earlier settings stored a whole theme in the shape field. Read those
/// names once and always write independent values, in both JSON and TOML.
#[derive(Deserialize)]
#[serde(untagged)]
enum StoredShape {
    Geometry(Shape),
    Replaced(Retired),
    Theme(Palette),
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Retired {
    Halo,
    Split,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct StoredAppearance {
    color: Option<Palette>,
    shape: Option<StoredShape>,
    waveform: Option<Waveform>,
    edge: Edge,
}

impl From<StoredAppearance> for Appearance {
    fn from(saved: StoredAppearance) -> Self {
        let mut look = match saved.shape {
            Some(StoredShape::Replaced(Retired::Halo)) => Palette::Aurora.preset(saved.edge),
            Some(StoredShape::Theme(palette)) => palette.preset(saved.edge),
            Some(StoredShape::Geometry(shape)) => Self {
                shape,
                edge: saved.edge,
                ..Self::default()
            },
            Some(StoredShape::Replaced(Retired::Split)) | None => {
                Palette::Classic.preset(saved.edge)
            }
        };
        if let Some(color) = saved.color {
            look.color = color;
        }
        if let Some(waveform) = saved.waveform {
            look.waveform = waveform;
        }
        look
    }
}

/// Resolve edits against the latest saved selection, even when several
/// clicks are queued between two display frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edit {
    Preset(Palette),
    Color(Palette),
    Shape(Shape),
    Waveform(Waveform),
    Edge(Edge),
}

impl Edit {
    pub fn apply(self, look: Appearance) -> Appearance {
        match self {
            Self::Preset(palette) => palette.preset(look.edge),
            Self::Color(color) => Appearance { color, ..look },
            Self::Shape(shape) => Appearance { shape, ..look },
            Self::Waveform(waveform) => Appearance { waveform, ..look },
            Self::Edge(edge) => Appearance { edge, ..look },
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_are_independent_and_presets_keep_the_position() {
        let mut n = 0;
        for edge in Edge::ALL {
            for &color in Palette::ALL {
                let preset =
                    Edit::Preset(color).apply(Edit::Edge(edge).apply(Appearance::default()));
                assert_eq!(preset, color.preset(edge));
                for &shape in Shape::ALL {
                    for &waveform in Waveform::ALL {
                        let look = Edit::Waveform(waveform).apply(Edit::Shape(shape).apply(preset));
                        assert_eq!(
                            look,
                            Appearance {
                                color,
                                shape,
                                waveform,
                                edge
                            }
                        );
                        let changed = Edit::Color(Palette::Iris).apply(look);
                        assert_eq!(
                            changed,
                            Appearance {
                                color: Palette::Iris,
                                ..look
                            }
                        );
                        let json = serde_json::to_string(&look).unwrap();
                        assert_eq!(serde_json::from_str::<Appearance>(&json).unwrap(), look);
                        n += 1;
                    }
                }
            }
        }
        assert_eq!(n, 2 * 30 * 10 * 30);
    }

    #[test]
    fn each_preset_is_distinct_and_the_model_covers_custom_waveforms() {
        let presets: Vec<_> = Palette::ALL.iter().map(|p| p.preset(Edge::Top)).collect();
        let model = include_str!("../../../verification/preview/Preview.tla");
        assert_eq!(model.matches("<<\"").count(), presets.len());
        for (i, preset) in presets.iter().enumerate() {
            let entry = format!(
                r#"<<"{}","{}","{}">>"#,
                preset.color.label(),
                preset.shape.label(),
                preset.waveform.label()
            );
            assert!(model.contains(&entry), "Missing model preset {entry}");
            assert!(
                !presets[..i]
                    .iter()
                    .any(|p| p.color.colors() == preset.color.colors())
            );
        }
        for &shape in Shape::ALL {
            assert!(presets.iter().any(|p| p.shape == shape));
        }
        for &wave in Waveform::ALL {
            assert!(
                model.contains(&format!(r#""{}""#, wave.label())),
                "Missing {wave:?}"
            );
        }
    }

    #[test]
    fn previews_show_only_active_opted_in_drafts() {
        for phase in [
            Activity::Idle,
            Activity::Starting,
            Activity::Recording,
            Activity::Transcribing,
            Activity::Canceling,
        ] {
            for show in [true, false, true] {
                let frame = OverlaySnapshot::from_state(phase, show, " draft ");
                assert_eq!(
                    frame.draft_text,
                    if show && phase == Activity::Recording {
                        "draft"
                    } else {
                        ""
                    }
                );
            }
        }
    }
}

//! The preview is a projection of the dictation lifecycle, never a source of
//! recording, focus or delivery decisions. See verification/preview/Preview.tla.
use crate::state::Activity;
use serde::{Deserialize, Serialize};

mod catalog;
pub use catalog::{Colors, Family, Geometry, Palette, Shape, Waveform};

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
    fn each_edit_changes_one_setting_and_presets_keep_the_position() {
        let mix = Appearance {
            color: Palette::Iris,
            shape: Shape::Book,
            waveform: Waveform::Echo,
            edge: Edge::Top,
        };
        for look in [Appearance::default(), mix] {
            for &color in Palette::ALL {
                assert_eq!(Edit::Color(color).apply(look), Appearance { color, ..look });
                let preset = Edit::Preset(color).apply(look);
                assert_eq!(preset, color.preset(look.edge));
                assert_eq!((preset.color, preset.edge), (color, look.edge));
            }
            for &shape in Shape::ALL {
                assert_eq!(Edit::Shape(shape).apply(look), Appearance { shape, ..look });
            }
            for &waveform in Waveform::ALL {
                assert_eq!(
                    Edit::Waveform(waveform).apply(look),
                    Appearance { waveform, ..look }
                );
            }
            for edge in Edge::ALL {
                assert_eq!(Edit::Edge(edge).apply(look), Appearance { edge, ..look });
            }
        }
    }

    /// The model checks rules that hold for any color or waveform, so it uses
    /// the first 30 of each. These names are also in people's saved settings.
    #[test]
    fn the_model_matches_presets_in_the_catalog() {
        let model = include_str!("../../../verification/preview/Preview.tla");
        let examples: Vec<[&str; 3]> = model
            .split("<<\"")
            .filter_map(|entry| entry.split_once("\">>"))
            .map(|(entry, _)| entry.split("\",\"").collect::<Vec<_>>())
            .map(|names| names.try_into().expect("color, shape and waveform"))
            .collect();
        assert_eq!(examples.len(), 30);
        let presets: Vec<_> = Palette::ALL
            .iter()
            .map(|color| color.preset(Edge::Top))
            .map(|look| {
                [
                    look.color.label(),
                    look.shape.label(),
                    look.waveform.label(),
                ]
            })
            .collect();
        for example in &examples {
            assert!(presets.contains(example), "No preset matches {example:?}");
        }
        for shape in Shape::ALL {
            assert!(examples.iter().any(|[_, name, _]| *name == shape.label()));
        }
        let (_, extra) = model.split_once("ExtraWaves ==").expect("other waveforms");
        let (extra, _) = extra.split_once("\n").expect("one line of waveforms");
        let extra: Vec<_> = extra.split('"').skip(1).step_by(2).collect();
        assert_eq!(extra.len(), 10);
        for name in extra {
            let known = Waveform::ALL.iter().any(|wave| wave.label() == name);
            assert!(known, "No waveform is named {name}");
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

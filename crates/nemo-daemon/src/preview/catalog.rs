//! The catalog is shared by the picker, the live panel and the comparison
//! fixtures. A preset is just a starting combination, never a fourth setting.
use super::{Appearance, Edge};
use serde::{Deserialize, Serialize};

/// Separating surface, text and both traces makes every waveform usable
/// on every background. Colors are sRGB. Recording red is a separate cue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Colors {
    pub start: u32,
    pub end: u32,
    pub ink: u32,
    pub wave: u32,
    pub echo: u32,
    pub light: bool,
}

impl Colors {
    pub const fn recording_red(self) -> u32 {
        if self.light { 0xcb2438 } else { 0xff4646 }
    }
}

macro_rules! palettes {
    ($($name:ident, $light:ident, [$start:literal, $end:literal, $ink:literal, $wave:literal, $echo:literal],
        $shape:ident, $meter:ident, $description:literal;)+) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Palette {
            $($name,)+
            #[default]
            #[serde(other)]
            Classic,
        }

        impl Palette {
            pub const ALL: &[Self] = &[$(Self::$name,)+ Self::Classic];

            pub const fn label(self) -> &'static str {
                match self { $(Self::$name => stringify!($name),)+ Self::Classic => "Classic" }
            }

            pub const fn description(self) -> &'static str {
                match self {
                    $(Self::$name => $description,)+
                    Self::Classic => "Cobalt and sky blue on soft black.",
                }
            }

            pub const fn colors(self) -> Colors {
                let (light, [start, end, ink, wave, echo]) = match self {
                    $(Self::$name => ($light, [$start, $end, $ink, $wave, $echo]),)+
                    Self::Classic => (DARK, [0x111114, 0x111114, 0xffffff, 0x6896ff, 0x96cfff]),
                };
                Colors { start, end, ink, wave, echo, light }
            }

            pub const fn preset(self, edge: Edge) -> Appearance {
                let (shape, waveform) = match self {
                    $(Self::$name => (Shape::$shape, Waveform::$meter),)+
                    Self::Classic => (Shape::Card, Waveform::Levels),
                };
                Appearance { color: self, shape, waveform, edge }
            }
        }
    };
}

const LIGHT: bool = true;
const DARK: bool = false;

// The picker opens with the most expressive light and dark pairings.
//                                  surface start → end, text, primary, secondary
palettes! {
    Aurora, DARK, [0x15162e, 0x2f2550, 0xf7f5ff, 0x87f3ff, 0xee91ff],
        Capsule, Flow, "Cyan and orchid over a midnight violet gradient.";
    Iris, LIGHT, [0xf8f5ff, 0xe6deff, 0x302444, 0x7440cb, 0x9652be],
        Round, Silk, "Deep violet on pale lilac.";
    Tide, DARK, [0x092532, 0x103b41, 0xf3fffe, 0x83fff0, 0x3ccae0],
        Cove, Current, "Seafoam and turquoise on deep teal.";
    Quartz, LIGHT, [0xf5faff, 0xf5faff, 0x112738, 0x115aa4, 0x3e5789],
        Panorama, Fine, "Sapphire on translucent, frosted white.";
    Slate, DARK, [0x191a1e, 0x191a1e, 0xfafafa, 0xffffff, 0x9499a4],
        Slim, Echo, "White and silver on solid graphite.";

    Bluebell, LIGHT, [0xf1f5ff, 0xd9e5ff, 0x172a52, 0x2844b3, 0x7652a4],
        Card, Fold, "Cobalt and mulberry over powder blue.";
    Glacier, DARK, [0x0d233c, 0x183953, 0xeaf6ff, 0x8cdbff, 0xe0f8ff],
        Cut, Facets, "Glacial blue and snow on a navy gradient.";
    Mist, LIGHT, [0xecfafb, 0xd5ecef, 0x143239, 0x08677d, 0x48498b],
        Round, Strings, "Petrol blue and indigo on sea glass.";
    Cobalt, DARK, [0x111c52, 0x173a80, 0xf5faff, 0xb2efff, 0xffcd8c],
        Panorama, Peaks, "Ice blue and apricot over saturated royal blue.";
    Ink, LIGHT, [0xf4f5f6, 0xf4f5f6, 0x181b21, 0x16191d, 0x575d67],
        Console, Scope, "Carbon black on cool white.";

    Fern, DARK, [0x112d25, 0x112d25, 0xf4f8e9, 0xb7ef85, 0xe1ffac],
        Leaf, Steps, "Fresh lime on forest green.";
    Matcha, LIGHT, [0xf4fae9, 0xe1edce, 0x273521, 0x436825, 0x86521e],
        Book, Ridge, "Olive green and toasted amber on light sage.";
    Lagoon, DARK, [0x062425, 0x004944, 0xf0fff9, 0x76ffcc, 0xffdc8d],
        Cove, Plume, "Mint and sunlight across a dark lagoon.";
    Mint, LIGHT, [0xf1fff6, 0xcff3e6, 0x0c382a, 0x00644e, 0x295f92],
        Capsule, Outline, "Jade and denim blue on cool mint.";
    Moss, DARK, [0x202817, 0x343e1a, 0xfaffec, 0xd4f88f, 0xffc583],
        Cut, Fins, "Chartreuse and honey on dark olive.";

    Linen, LIGHT, [0xfff7e9, 0xfff7e9, 0x392d24, 0x835039, 0x9d633b],
        Book, Bars, "Walnut on warm ivory.";
    Ember, DARK, [0x2a1924, 0x42232a, 0xfff1e6, 0xff826e, 0xffbd7d],
        Leaf, Flare, "Coral and gold over smoldering burgundy.";
    Honey, LIGHT, [0xfff7de, 0xffe5a4, 0x3c2b0d, 0x8a4705, 0x79522c],
        Slim, Levels, "Burnt orange and bronze on pale honey.";
    Copper, DARK, [0x271d19, 0x483128, 0xfff6eb, 0xffb680, 0x88e3db],
        Console, Fold, "Copper and turquoise over dark umber.";
    Peach, LIGHT, [0xfff4ea, 0xffdcd1, 0x44232b, 0xa5373e, 0x80447a],
        Cove, Brush, "Persimmon and plum on soft peach.";

    Plum, DARK, [0x24142d, 0x4c2040, 0xfff4ff, 0xff9bdf, 0xffd88b],
        Round, Flow, "Pink and marigold over rich aubergine.";
    Rose, LIGHT, [0xfff3f7, 0xffdeea, 0x46162e, 0xac205a, 0x7141a2],
        Leaf, Plume, "Raspberry and purple on a rose wash.";
    Cherry, DARK, [0x340f1c, 0x58172a, 0xfff4f4, 0xffb5be, 0xffe1ae],
        Card, Outline, "Blush and champagne on black cherry.";
    Orchid, LIGHT, [0xfff1ff, 0xecd9f7, 0x401b4b, 0x873190, 0x4458a1],
        Panorama, Cascade, "Magenta and indigo on pale orchid.";
    Dusk, DARK, [0x201d41, 0x482d55, 0xfff5fa, 0xffb99b, 0xbfa9ff],
        Book, Ridge, "Sunset peach and lavender on dusky purple.";

    Sand, LIGHT, [0xf5efe6, 0xe8ded2, 0x332921, 0x614132, 0x1d6368],
        Console, Peaks, "Espresso and dark teal on warm stone.";
    Neon, DARK, [0x090e19, 0x131d2a, 0xfafff9, 0xbaff61, 0x60f4f2],
        Cut, Strings, "Electric lime and aqua on blue black.";
    Pearl, LIGHT, [0xffffff, 0xe6e9ee, 0x222935, 0x39465a, 0x68477d],
        Slim, Fine, "Steel and muted violet on pearl gray.";
    Eclipse, DARK, [0x050508, 0x09090e, 0xffffff, 0xffe298, 0xffffff],
        Capsule, Cascade, "Pale gold and bright white on near black.";
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub width: f64,
    pub inset: f64,
    pub line_height: f64,
    pub radius: f64,
}

macro_rules! shapes {
    ($($name:ident, [$width:literal, $inset:literal, $line:literal, $radius:literal], $desc:literal;)+) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Shape { $($name,)+ }

        impl Shape {
            pub const ALL: &[Self] = &[$(Self::$name,)+];
            pub const fn label(self) -> &'static str {
                match self { $(Self::$name => stringify!($name),)+ }
            }
            pub const fn description(self) -> &'static str {
                match self { $(Self::$name => $desc,)+ }
            }
            pub const fn geometry(self) -> Geometry {
                match self {
                    $(Self::$name => Geometry {
                        width: $width, inset: $inset, line_height: $line, radius: $radius
                    },)+
                }
            }
        }
    };
}

shapes! {
    Card,     [464., 18., 22., 13.], "A balanced rectangle with gently rounded corners.";
    Capsule,  [472., 21., 24., 21.], "A long pill with a medium-weight system font.";
    Round,    [442., 20., 24., 23.], "Full curves and generous, rounded lettering.";
    Slim,     [386., 18., 22., 21.], "A narrow pill with a compact, sturdy face.";
    Panorama, [538., 22., 24., 19.], "A broad reading column with larger type.";
    Book,     [464., 20., 25., 11.], "An inset reading panel set in Georgia.";
    Console,  [480., 16., 22.,  6.], "Tight corners and a monospaced system font.";
    Leaf,     [420., 20., 23., 22.], "Opposite curved corners with geometric lettering.";
    Cove,     [452., 19., 23., 22.], "A curved control edge with a flatter draft edge.";
    Cut,      [450., 18., 23., 12.], "Beveled corners with clean, open lettering.";
}

macro_rules! waveforms {
    ($($name:ident, $desc:literal;)+) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Waveform { $($name,)+ #[serde(other)] Levels }

        impl Waveform {
            pub const ALL: &[Self] = &[$(Self::$name,)+ Self::Levels];
            pub const fn label(self) -> &'static str {
                match self { $(Self::$name => stringify!($name),)+ Self::Levels => "Levels" }
            }
            pub const fn description(self) -> &'static str {
                match self {
                    $(Self::$name => $desc,)+
                    Self::Levels => "Equalizer bars with brighter loud passages.",
                }
            }
        }
    };
}

waveforms! {
    Flow, "Two colored traces cross over a translucent ribbon.";
    Silk, "A solid silhouette follows both peaks of your voice.";
    Current, "Three closely spaced lines follow each syllable.";
    Fine, "A dense row of fine, rounded vertical strokes.";
    Echo, "A fine trailing line follows a brighter lead.";
    Bars, "Wide, softly rounded bars scroll from right to left.";
    Scope, "A single fine line follows quick changes in speech.";
    Flare, "Two-tone bars spread out from the center.";
    Steps, "A segmented meter grows in small rectangular steps.";
    Peaks, "Two-tone columns show upper and lower peaks separately.";
    Outline, "Two outlines surround the shape of each word.";
    Ridge, "A filled landscape with a contrasting crest.";
    Plume, "Twin plumes unfold from the newest sound at the center.";
    Strings, "Five fine strands fan apart and meet as you speak.";
    Fins, "Slanted blades lean into the strongest syllables.";
    Fold, "A fine line folds through a translucent voice envelope.";
    Facets, "Angular peaks meet along a sharp, faceted edge.";
    Cascade, "Three staggered ridges fade behind the front trace.";
    Brush, "A fluid brushstroke bends and thickens with each syllable.";
    Veil, "Overlapping translucent waves follow the rise and fall of speech.";
    Braid, "Two thick strands weave around a fine center line.";
    Canyon, "Facing ridges open a winding gap as your voice grows.";
    Swell, "A smooth, mirrored wave rolls outward from the center.";
    Delta, "A staircase traces the strongest peak of each short interval.";
    Prism, "Two-tone diamonds stretch with the peaks of your voice.";
    Harp, "Fine vertical strings follow a bending voice contour.";
    Radar, "Paired bars fan out from the center above and below a narrow gap.";
    Rails, "Short horizontal strokes follow the upper and lower contours.";
    Bloom, "Tapered petals spread out on either side of the newest sound.";
}

impl Palette {
    pub const fn opacity(self) -> f64 {
        if matches!(self, Self::Quartz) {
            0.86
        } else {
            1.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Check both desktop extremes for translucent surfaces, including the
    // gradient midpoint. Test relative luminance in linearized sRGB.
    fn luminance(rgb: u32, opacity: f64, desktop: f64) -> f64 {
        let channel = |shift| {
            let value =
                (f64::from((rgb >> shift) & 255u32) / 255.) * opacity + desktop * (1. - opacity);
            if value <= 0.04045 {
                value / 12.92
            } else {
                ((value + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * channel(16) + 0.7152 * channel(8) + 0.0722 * channel(0)
    }

    #[test]
    fn text_traces_and_recording_indicator_retain_contrast_on_all_surfaces() {
        for &palette in Palette::ALL {
            let c = palette.colors();
            let midpoint = ((c.start & 0xfefefe) >> 1) + ((c.end & 0xfefefe) >> 1);
            for background in [c.start, midpoint, c.end] {
                for desktop in [0., 1.] {
                    let bg = luminance(background, palette.opacity(), desktop);
                    for (ink, minimum) in [
                        (c.ink, 7.),
                        (c.wave, 3.),
                        (c.echo, 3.),
                        (c.recording_red(), 3.),
                    ] {
                        let fg = luminance(ink, 1., 0.);
                        assert_eq!(fg < bg, c.light, "{palette:?}");
                        let ratio = (bg.max(fg) + 0.05) / (bg.min(fg) + 0.05);
                        assert!(
                            ratio >= minimum,
                            "{palette:?} #{ink:06x} contrast {ratio:.2}"
                        );
                    }
                }
            }
        }
    }
}

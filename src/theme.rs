//! Stable preference names, independent of the order of the menus.
use serde::{Deserialize, Serialize};

macro_rules! choices {
    ($name:ident { $first:ident => $first_title:literal, $($item:ident => $title:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "kebab-case")]
        pub enum $name { #[default] $first, $($item),+ }
        impl $name {
            pub const ALL: &'static [Self] = &[Self::$first,$(Self::$item),+];
            pub fn title(self) -> &'static str {
                match self { Self::$first => $first_title, $(Self::$item => $title),+ }
            }
        }
    };
}

choices!(Preset {
    Midnight => "Midnight", Quiet => "Quiet", Joined => "Joined", Basalt => "Basalt", Ink => "Ink",
    Contour => "Contour", Dusk => "Dusk", Carbon => "Carbon", Reading => "Reading", Noir => "Noir",
    Compact => "Compact", Silk => "Silk", Studio => "Studio", Pulse => "Pulse", Cloud => "Cloud",
    Porcelain => "Porcelain", Paper => "Paper", Graphite => "Graphite", Index => "Index", Snow => "Snow"
});
choices!(Layout { Heading => "Draft above text", Column => "Draft beside text", Inline => "Inline draft label", Plain => "Text only" });
choices!(Order { Timer => "Timer first", Meter => "Meter first", Status => "Status first" });
choices!(Position { Bottom => "Bottom", Top => "Top" });

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BarSize {
    Small,
    #[default]
    Medium,
    Large,
}

impl BarSize {
    pub const ALL: &'static [Self] = &[Self::Small, Self::Medium, Self::Large];

    pub fn title(self) -> &'static str {
        match self {
            Self::Small => "Small",
            Self::Medium => "Medium",
            Self::Large => "Large",
        }
    }

    pub fn scale(self) -> f64 {
        match self {
            Self::Small => 0.75,
            Self::Medium => 0.875,
            Self::Large => 1.,
        }
    }

    fn is_medium(&self) -> bool {
        *self == Self::Medium
    }
}
choices!(Shape { Soft => "Rounded", Round => "Extra rounded", Square => "Subtle corners" });
choices!(Typeface { System => "System", Georgia => "Georgia", Menlo => "Menlo", Avenir => "Avenir Next" });
choices!(Size { Small => "Small", Regular => "Standard", Large => "Large" });
choices!(Meter { Cloud => "Cloud · smooth", Porcelain => "Porcelain · rising bars", Paper => "Paper · centered bars", Graphite => "Graphite · steps" });
choices!(Button { Circle => "Circle", Tile => "Square", Label => "Labeled", SolidCircle => "Filled circle", SolidTile => "Filled square", SolidLabel => "Filled label" });

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Theme {
    #[serde(skip_serializing_if = "BarSize::is_medium")]
    pub bar_size: BarSize,
    #[serde(skip_serializing_if = "is_bottom")]
    pub position: Position,
    #[serde(skip_serializing_if = "is_opaque")]
    pub opacity_percent: u8,
    pub preset: Preset,
    pub colors: Option<Preset>,
    pub layout: Option<Layout>,
    pub order: Option<Order>,
    pub shape: Option<Shape>,
    pub font: Option<Typeface>,
    pub size: Option<Size>,
    pub meter: Option<Meter>,
    pub stop: Option<Button>,
    pub instant_text: bool,
}

// Older builds reject unknown theme keys. Keep their files readable while
// the recording bar still uses the default size, position and opacity.
fn is_bottom(position: &Position) -> bool {
    *position == Position::Bottom
}

fn is_opaque(percent: &u8) -> bool {
    *percent == 100
}

impl Default for Theme {
    fn default() -> Self {
        Self {
            bar_size: BarSize::default(),
            position: Position::Bottom,
            opacity_percent: 100,
            preset: Preset::default(),
            colors: None,
            layout: None,
            order: None,
            shape: None,
            font: None,
            size: None,
            meter: None,
            stop: None,
            instant_text: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Style {
    pub colors: Preset,
    pub layout: Layout,
    pub order: Order,
    pub shape: Shape,
    pub font: Typeface,
    pub size: Size,
    pub meter: Meter,
    pub stop: Button,
}

impl Theme {
    pub const MIN_OPACITY: u8 = 25;

    pub fn alpha(self) -> f64 {
        f64::from(self.opacity_percent) / 100.
    }

    pub fn with_preset(self, preset: Preset) -> Self {
        Self {
            preset,
            bar_size: self.bar_size,
            position: self.position,
            opacity_percent: self.opacity_percent,
            instant_text: self.instant_text,
            ..Self::default()
        }
    }

    pub fn style(self) -> Style {
        let base = self.preset.style();
        Style {
            colors: self.colors.unwrap_or(base.colors),
            layout: self.layout.unwrap_or(base.layout),
            order: self.order.unwrap_or(base.order),
            shape: self.shape.unwrap_or(base.shape),
            font: self.font.unwrap_or(base.font),
            size: self.size.unwrap_or(base.size),
            meter: self.meter.unwrap_or(base.meter),
            stop: self.stop.unwrap_or(base.stop),
        }
    }
}

impl Preset {
    pub fn style(self) -> Style {
        use {Button::*, Layout::*, Shape::*, Size::*};
        let (layout, shape, size, meter, stop) = match self {
            Self::Midnight => (Heading, Soft, Regular, Meter::Cloud, Circle),
            Self::Quiet => (Plain, Soft, Regular, Meter::Cloud, SolidLabel),
            Self::Joined => (Column, Round, Regular, Meter::Cloud, Tile),
            Self::Basalt => (Inline, Soft, Regular, Meter::Cloud, Label),
            Self::Ink => (Plain, Soft, Regular, Meter::Cloud, SolidCircle),
            Self::Contour => (Inline, Round, Regular, Meter::Cloud, SolidCircle),
            Self::Dusk => (Plain, Round, Regular, Meter::Cloud, SolidCircle),
            Self::Carbon => (Column, Soft, Regular, Meter::Cloud, SolidLabel),
            Self::Reading => (Heading, Round, Large, Meter::Cloud, Tile),
            Self::Noir => (Plain, Soft, Regular, Meter::Cloud, SolidLabel),
            Self::Compact => (Inline, Square, Small, Meter::Paper, Tile),
            Self::Silk => (Plain, Round, Regular, Meter::Cloud, SolidCircle),
            Self::Studio => (Heading, Square, Regular, Meter::Graphite, SolidLabel),
            Self::Pulse => (Column, Soft, Regular, Meter::Porcelain, Circle),
            Self::Cloud => (Plain, Round, Regular, Meter::Cloud, SolidCircle),
            Self::Porcelain => (Heading, Soft, Regular, Meter::Porcelain, SolidCircle),
            Self::Paper => (Inline, Soft, Regular, Meter::Paper, SolidLabel),
            Self::Graphite => (Inline, Soft, Regular, Meter::Graphite, SolidTile),
            Self::Index => (Inline, Square, Small, Meter::Cloud, Tile),
            Self::Snow => (Heading, Round, Regular, Meter::Cloud, Circle),
        };
        Style {
            colors: self,
            order: match self {
                Self::Compact => Order::Meter,
                Self::Dusk => Order::Status,
                _ => Order::Timer,
            },
            layout,
            shape,
            font: Typeface::System,
            size,
            meter,
            stop,
        }
    }

    pub fn palette(self) -> Palette {
        // Surface, control strip, draft accent and level history from the overlay studies.
        let (surface, strip, accent, wave) = match self {
            Self::Midnight => (0x08090c, 0x0e1117, 0x9bc6f9, 0x8ebff7),
            Self::Quiet => (0x161d28, 0x1b2533, 0xa2c7ee, 0x89b9e8),
            Self::Joined => (0x17191e, 0x17191e, 0xb0c9e0, 0xb2c7e1),
            Self::Basalt => (0x101115, 0x101115, 0xb0c9e0, 0xa9c2dc),
            Self::Ink => (0x0e0e14, 0x0e0e14, 0xbbc1ee, 0xabaee2),
            Self::Contour => (0x151b24, 0x151b24, 0x9acbda, 0x89b9c8),
            Self::Dusk => (0x161923, 0x161923, 0xbbc1ee, 0xa3acdf),
            Self::Carbon => (0x0b0e12, 0x121820, 0xb0c9e0, 0x9ebbd3),
            Self::Reading => (0x151b24, 0x1b2330, 0xa2c7ee, 0x94bbe2),
            Self::Noir => (0x0a0b0e, 0x0a0b0e, 0xa2c7ee, 0x94bbe2),
            Self::Compact => (0x0a0b0e, 0x0a0b0e, 0xbbc1ee, 0xa3acdf),
            Self::Silk => (0x151d21, 0x151d21, 0xa7cdbb, 0x94bcab),
            Self::Studio => (0x0a0b0e, 0x111318, 0x9acbda, 0x89b9c8),
            Self::Pulse => (0x0a0b0e, 0x111318, 0xb0c9e0, 0x9ebbd3),
            Self::Cloud => (0xf8fafc, 0xeef3f8, 0x345d87, 0x547faa),
            Self::Porcelain => (0xfafbfc, 0xf1f4f7, 0x3d607a, 0x587c98),
            Self::Paper => (0xf7fafb, 0xf7fafb, 0x30637a, 0x497b90),
            Self::Graphite => (0xfafafe, 0xf1f2f9, 0x505e94, 0x6978aa),
            Self::Index => (0xf7fafb, 0xeaf2f5, 0x30637a, 0x497b90),
            Self::Snow => (0xfcfaf7, 0xfcfaf7, 0x745a43, 0x906f52),
        };
        let light = surface > 0x808080;
        Palette {
            surface,
            strip,
            accent,
            wave,
            light,
            ink: if light { 0x202d39 } else { 0xf1f4fa },
            secondary: if light { 0x526274 } else { 0xb6c3d3 },
            timer: match self {
                Self::Ink | Self::Dusk => 0xb8c7ff,
                Self::Silk => 0xa4d6ef,
                _ if light => 0x2f6191,
                _ => 0x98caff,
            },
            dot: if light { 0xd44451 } else { 0xff606b },
        }
    }
}

#[derive(Clone, Copy)]
pub struct Palette {
    pub surface: u32,
    pub strip: u32,
    pub accent: u32,
    pub wave: u32,
    pub light: bool,
    pub ink: u32,
    pub secondary: u32,
    pub timer: u32,
    pub dot: u32,
}

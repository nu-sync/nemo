//! The catalog is shared by the picker, the live panel and the comparison
//! fixtures. A preset is just a starting combination, never a fourth setting.
use super::{Appearance, Edge, Sensitivity};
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

/// The picker shows one family of related choices at a time.
#[derive(Debug)]
pub struct Family<T: 'static> {
    pub label: &'static str,
    pub members: &'static [T],
}

fn family<T: PartialEq>(families: &[Family<T>], item: T) -> usize {
    families
        .iter()
        .position(|family| family.members.contains(&item))
        .unwrap_or_default()
}

macro_rules! palettes {
    ($($family:literal { $($(#[$attr:meta])* $name:ident, $light:ident,
        [$start:literal, $end:literal, $ink:literal, $wave:literal, $echo:literal],
        $shape:ident, $meter:ident, $description:literal;)+ })+) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Palette { $($($(#[$attr])* $name,)+)+ }

        impl Palette {
            pub const ALL: &[Self] = &[$($(Self::$name,)+)+];
            pub const FAMILIES: &[Family<Self>] = &[
                $(Family { label: $family, members: &[$(Self::$name,)+] },)+
            ];

            pub const fn label(self) -> &'static str {
                match self { $($(Self::$name => stringify!($name),)+)+ }
            }

            pub const fn description(self) -> &'static str {
                match self { $($(Self::$name => $description,)+)+ }
            }

            pub const fn colors(self) -> Colors {
                let (light, [start, end, ink, wave, echo]) = match self {
                    $($(Self::$name => ($light, [$start, $end, $ink, $wave, $echo]),)+)+
                };
                Colors { start, end, ink, wave, echo, light }
            }

            pub const fn preset(self, edge: Edge) -> Appearance {
                let (shape, waveform) = match self {
                    $($(Self::$name => (Shape::$shape, Waveform::$meter),)+)+
                };
                Appearance {
                    color: self,
                    shape,
                    waveform,
                    edge,
                    sensitivity: Sensitivity::Medium,
                }
            }

            pub fn family(self) -> usize {
                family(Self::FAMILIES, self)
            }
        }
    };
}

const LIGHT: bool = true;
const DARK: bool = false;

// Two rows of light surfaces, then three rows of dark ones in every family.
// The last color is also the fallback for names saved by a newer version.
//                                  surface start → end, text, primary, secondary
palettes! {
    "Blue" {
        Quartz, LIGHT, [0xf5faff, 0xf5faff, 0x112738, 0x115aa4, 0x3e5789],
            Panorama, Fine, "Sapphire on translucent, frosted white.";
        Frost, LIGHT, [0xf5fbfe, 0xcfeef7, 0x13283a, 0x114b75, 0x157171],
            Cut, Icicles, "Deep ocean blue and teal on icy white.";
        Polar, LIGHT, [0xeef6fd, 0xcde1f0, 0x1c2639, 0x15284b, 0xaf4002],
            Cut, Buoys, "Navy and signal orange on arctic white.";
        Mist, LIGHT, [0xecfafb, 0xd5ecef, 0x143239, 0x08677d, 0x48498b],
            Round, Strings, "Petrol blue and indigo on sea glass.";
        Breeze, LIGHT, [0xc2f3f2, 0xf7f5ca, 0x062c2e, 0x065e62, 0xae4024],
            Cove, Drift, "Teal and terracotta from pale aqua to pale yellow.";
        Aqua, LIGHT, [0xa1f3ef, 0x73e6ea, 0x0a2c2f, 0x004c53, 0x443493],
            Cove, Drops, "Deep teal and violet on bright aqua.";

        Powder, LIGHT, [0xcce5fb, 0xbad8f8, 0x1a263c, 0x28467d, 0x90314e],
            Round, Cloud, "Slate blue and dusty rose on powder blue.";
        Sky, LIGHT, [0xb1e3fe, 0x7ecbf9, 0x19263f, 0x0a2f77, 0x820154],
            Panorama, Runway, "Navy and berry across a clear blue sky.";
        Azure, LIGHT, [0x87e1f3, 0x89c8fe, 0x131b34, 0x152569, 0x550f95],
            Cove, Sails, "Deep blue and violet from turquoise to azure.";
        Horizon, LIGHT, [0xc1e3fc, 0xfedfbb, 0x16273f, 0x104a97, 0xa24102],
            Cove, Mirage, "Royal blue and burnt orange from pale blue to peach.";
        Bluebell, LIGHT, [0xf1f5ff, 0xd9e5ff, 0x172a52, 0x2844b3, 0x7652a4],
            Card, Fold, "Cobalt and mulberry over powder blue.";
        Hydrangea, LIGHT, [0xd0d9ff, 0xfcd4ed, 0x21243f, 0x3f36b4, 0xab1d72],
            Round, Polka, "Violet and raspberry from periwinkle to pink.";

        Tide, DARK, [0x092532, 0x103b41, 0xf3fffe, 0x83fff0, 0x3ccae0],
            Cove, Current, "Seafoam and turquoise on deep teal.";
        Peacock, DARK, [0x033949, 0x034933, 0xeef9fd, 0x60eae2, 0xeeb154],
            Cove, Feather, "Turquoise and bronze from peacock blue to green.";
        Marine, DARK, [0x01435f, 0x002c45, 0xeef9ff, 0x81ecec, 0xfe9ead],
            Cove, Shoal, "Bright aqua and coral on deep sea blue.";
        Fjord, DARK, [0x002839, 0x073c33, 0xf0f8fd, 0xb3eef4, 0xa6cc80],
            Cove, Ocean, "Glacial aqua and lichen from deep blue to green.";
        Abyss, DARK, [0x00070d, 0x012933, 0xf2f8fb, 0x2af0d5, 0x3ba6f5],
            Cove, Stipple, "Glowing sea green and blue in deep, dark water.";
        Glacier, DARK, [0x0d233c, 0x183953, 0xeaf6ff, 0x8cdbff, 0xe0f8ff],
            Cut, Facets, "Glacial blue and snow on a navy gradient.";

        Denim, DARK, [0x223956, 0x172a41, 0xf2f7fe, 0xb1d6f6, 0xefa464],
            Card, Stitch, "Faded blue and copper stitching on dark denim.";
        Storm, DARK, [0x2e3945, 0x15202d, 0xf3f7fb, 0xfae770, 0xacc1d3],
            Cut, Bolt, "Lightning yellow and rain gray on storm clouds.";
        Blueprint, DARK, [0x083f78, 0x083f78, 0xf1f7ff, 0xf0f6fc, 0x8cc4f4],
            Console, Hatch, "White and light blue lines on blueprint paper.";
        Cobalt, DARK, [0x111c52, 0x173a80, 0xf5faff, 0xb2efff, 0xffcd8c],
            Panorama, Peaks, "Ice blue and apricot over saturated royal blue.";
        Sapphire, DARK, [0x0a2f94, 0x0e1771, 0xf3f7fe, 0xb6e6ff, 0x87b1fd],
            Panorama, Ripple, "Ice and sky blue on saturated sapphire.";
        Lapis, DARK, [0x112282, 0x091357, 0xf4f7fe, 0xf7cb58, 0xbfdbf8],
            Capsule, Zodiac, "Gold and pale blue on ultramarine.";

        Navy, DARK, [0x11254b, 0x11254b, 0xf3f7fe, 0xf0f6fc, 0xf98f87],
            Panorama, Banner, "White and coral on classic navy.";
        Midnight, DARK, [0x070e23, 0x101836, 0xf4f7fd, 0xc4daf5, 0xe6c77c],
            Capsule, Lunar, "Moonlight blue and pale gold on a midnight sky.";
        Orca, DARK, [0x05080c, 0x131c23, 0xf4f7fa, 0xf6f9fb, 0x8ad0eb],
            Capsule, Sonar, "White and ice blue on cold black.";
        Harbor, DARK, [0x04203a, 0x3a1b3c, 0xf1f8fe, 0xfac871, 0x74c2ee],
            Cove, Wake, "Lamplight and sea blue from navy to plum.";
        Nocturne, DARK, [0x051027, 0x2d1a49, 0xf3f7fe, 0xe9bceb, 0x7dc7f7],
            Slim, Piano, "Lilac and soft blue from blue black to violet.";
        Indigo, DARK, [0x201c69, 0x1e0f50, 0xf5f6fe, 0xbdbcfe, 0xff98ca],
            Card, Chorus, "Periwinkle and pink on rich indigo.";
    }

    "Green" {
        Mint, LIGHT, [0xf1fff6, 0xcff3e6, 0x0c382a, 0x00644e, 0x295f92],
            Capsule, Outline, "Jade and denim blue on cool mint.";
        Aloe, LIGHT, [0xd7f3e5, 0xb2e5d0, 0x0f2c25, 0x044e40, 0x2e5794],
            Leaf, Contour, "Evergreen and denim blue on cool aloe.";
        Spearmint, LIGHT, [0xa6f1d3, 0x87e8bf, 0x0f2d23, 0x034937, 0x203f7c],
            Round, Plus, "Deep teal and navy on cool spearmint.";
        Clover, LIGHT, [0xa8ebb5, 0x8de29a, 0x152c1e, 0x064425, 0x6b2094],
            Leaf, Triad, "Deep green and violet on fresh clover.";
        Sage, LIGHT, [0xd8e6d7, 0xc3d7c3, 0x192b1f, 0x294b35, 0x964a2f],
            Book, Cairn, "Forest green and terracotta on soft sage.";
        Meadow, LIGHT, [0xe0f7d5, 0xfcf0b6, 0x192c14, 0x2b641d, 0x8a3091],
            Leaf, Tulips, "Grass green and wildflower pink from green to yellow.";

        Matcha, LIGHT, [0xf4fae9, 0xe1edce, 0x273521, 0x436825, 0x86521e],
            Book, Ridge, "Olive green and toasted amber on light sage.";
        Pistachio, LIGHT, [0xe2f3c7, 0xcdeba2, 0x1c2b18, 0x2f5227, 0x8a4143],
            Leaf, Beads, "Dark green and rosy brown on pistachio.";
        Celery, LIGHT, [0xf5f9d6, 0xe5efae, 0x252910, 0x515c19, 0x086b6c],
            Slim, Tubes, "Olive and teal on pale celery.";
        Lime, LIGHT, [0xd5f96e, 0xc1f354, 0x1d2b1a, 0x1c3517, 0x2a3c97],
            Cut, Zigzag, "Black green and cobalt on bright lime.";
        Avocado, LIGHT, [0xe5eba5, 0xb9dc8d, 0x332214, 0x54351a, 0x2d531f],
            Leaf, Rings, "Walnut brown and dark green on ripe avocado.";
        Melon, LIGHT, [0xc9f2c0, 0xffd4bc, 0x152d19, 0x175f2a, 0xbe2132],
            Round, Seesaw, "Leaf green and watermelon red from green to peach.";

        Fern, DARK, [0x112d25, 0x112d25, 0xf4f8e9, 0xb7ef85, 0xe1ffac],
            Leaf, Steps, "Fresh lime on forest green.";
        Forest, DARK, [0x0f2e17, 0x0a2312, 0xf2f9f3, 0xf7efd1, 0x86d489],
            Panorama, Pines, "Cream and leaf green on deep forest green.";
        Ivy, DARK, [0x10431d, 0x041608, 0xf1faf2, 0xdbf1c7, 0x87d576],
            Leaf, Vine, "Pale green and leaf green fading into black.";
        Holly, DARK, [0x013219, 0x013219, 0xf1f9f3, 0xff7871, 0xf3efd9],
            Panorama, Bunting, "Berry red and cream on holly green.";
        Malachite, DARK, [0x003820, 0x014a23, 0xf0faf3, 0x56f39b, 0xbdf6e9],
            Cut, Agate, "Vivid green and pale seafoam on malachite.";
        Emerald, DARK, [0x00472c, 0x013222, 0xeffaf4, 0xb9f4d9, 0xf2cd64],
            Cut, Dice, "Pale mint and gold on rich emerald.";

        Moss, DARK, [0x202817, 0x343e1a, 0xfaffec, 0xd4f88f, 0xffc583],
            Cut, Fins, "Chartreuse and honey on dark olive.";
        Olive, DARK, [0x333515, 0x25260a, 0xf7f8f0, 0xdfde7d, 0xb3c5a3],
            Leaf, Pins, "Golden olive and pale sage on dark olive.";
        Kelp, DARK, [0x272508, 0x023536, 0xf7f7f0, 0xf5c25f, 0x8cdcd1],
            Leaf, Reeds, "Golden amber and aqua from olive to teal.";
        Basil, DARK, [0x163618, 0x321739, 0xf2f9f2, 0xa9ea83, 0xe5a3e8],
            Leaf, Weave, "Fresh green and orchid from basil to purple.";
        Jungle, DARK, [0x09260c, 0x013b3b, 0xf2f9f2, 0xffa659, 0xcbef63],
            Leaf, Flutter, "Tropical orange and lime on deep jungle green.";
        Jade, DARK, [0x02362f, 0x0d4838, 0xf0f9f7, 0x80e9c6, 0xf6f3dc],
            Capsule, Necklace, "Bright jade and ivory on dark blue green.";

        Lagoon, DARK, [0x062425, 0x004944, 0xf0fff9, 0x76ffcc, 0xffdc8d],
            Cove, Plume, "Mint and sunlight across a dark lagoon.";
        Spruce, DARK, [0x003331, 0x011a1c, 0xf0f9f8, 0xd2f2fa, 0xe4ba6a],
            Card, Wedge, "Frost white and pinecone gold on blue spruce.";
        Juniper, DARK, [0x1b3332, 0x10282a, 0xf1f8f8, 0xabd9cf, 0xd1a5db],
            Console, Morse, "Frosted green and lilac on smoky blue green.";
        Borealis, DARK, [0x01201b, 0x311852, 0xf0f9f7, 0x69f8a5, 0xe3a2f2],
            Cove, Vapor, "Northern green and pink from teal to violet.";
        Venom, DARK, [0x06050a, 0x0e2608, 0xf7f6fa, 0xbaff3f, 0xd59bff],
            Card, Helix, "Acid green and purple from black to deep green.";
        Terminal, DARK, [0x030904, 0x030904, 0xf4f8f4, 0x5cf974, 0x53af65],
            Console, Matrix, "Phosphor green in two strengths on black.";
    }

    "Warm" {
        Linen, LIGHT, [0xfff7e9, 0xfff7e9, 0x392d24, 0x835039, 0x9d633b],
            Book, Bars, "Walnut on warm ivory.";
        Sand, LIGHT, [0xf5efe6, 0xe8ded2, 0x332921, 0x614132, 0x1d6368],
            Console, Peaks, "Espresso and dark teal on warm stone.";
        Butter, LIGHT, [0xfef6d0, 0xffefb3, 0x352211, 0x6c411a, 0x2e5297],
            Book, Plait, "Caramel brown and cornflower blue on soft butter.";
        Lemon, LIGHT, [0xfff467, 0xffeb4e, 0x282717, 0x2c2918, 0x09672e],
            Capsule, Sparks, "Near black and leaf green on bright lemon yellow.";
        Honey, LIGHT, [0xfff7de, 0xffe5a4, 0x3c2b0d, 0x8a4705, 0x79522c],
            Slim, Levels, "Burnt orange and bronze on pale honey.";
        Marigold, LIGHT, [0xfed079, 0xfeb765, 0x3b1d1a, 0x651818, 0x5a217c],
            Leaf, Daisy, "Maroon and purple on golden orange.";

        Tangerine, LIGHT, [0xffc485, 0xffb57c, 0x2b170f, 0x4c2817, 0x17397b],
            Card, Halftone, "Dark brown and navy on juicy orange.";
        Apricot, LIGHT, [0xffdab7, 0xffc79e, 0x3b1d14, 0x8e3415, 0x045766],
            Capsule, Pleat, "Rust and petrol blue on ripe apricot.";
        Papaya, LIGHT, [0xffc6ac, 0xffd988, 0x3b1c1a, 0x8d1a1e, 0x295a2c],
            Capsule, Pivot, "Crimson and green from coral to golden yellow.";
        Sunrise, LIGHT, [0xffd0d9, 0xffeab1, 0x3a1b23, 0xa7024d, 0x9b4805],
            Round, Rainbow, "Magenta and copper from pink to pale yellow.";
        Peach, LIGHT, [0xfff4ea, 0xffdcd1, 0x44232b, 0xa5373e, 0x80447a],
            Cove, Brush, "Persimmon and plum on soft peach.";
        Coral, LIGHT, [0xfec1a9, 0xffaea0, 0x301316, 0x5e1020, 0x1c386e],
            Cove, Bubbles, "Dark wine and navy on warm coral.";

        Ember, DARK, [0x2a1924, 0x42232a, 0xfff1e6, 0xff826e, 0xffbd7d],
            Leaf, Flare, "Coral and gold over smoldering burgundy.";
        Rust, DARK, [0x60270e, 0x491b0c, 0xfef4f1, 0xffa65f, 0xa1d4e8],
            Slim, Coil, "Bright orange and pale blue on weathered rust.";
        Brick, DARK, [0x592119, 0x421612, 0xfff4f2, 0xf9edd5, 0xfeaf83],
            Card, Stack, "Cream and peach on fired red brick.";
        Paprika, DARK, [0x751805, 0x650f0c, 0xfff4f2, 0xfde89a, 0xffb4b3],
            Card, Chevron, "Pale yellow and salmon on spicy red.";
        Lava, DARK, [0x0e0504, 0x6f0f07, 0xfbf5f4, 0xffc762, 0xff8162],
            Cut, Ombre, "Molten yellow and orange from black to deep red.";
        Volcano, DARK, [0x231e1d, 0x590a0e, 0xfaf6f5, 0xff7c52, 0xd0c9c4],
            Panorama, Summit, "Hot orange and ash gray from charcoal to dark red.";

        Copper, DARK, [0x271d19, 0x483128, 0xfff6eb, 0xffb680, 0x88e3db],
            Console, Fold, "Copper and turquoise over dark umber.";
        Cinnamon, DARK, [0x512e13, 0x43210d, 0xfdf5ef, 0xfdc495, 0xa6daaf],
            Slim, Curls, "Peach and sage green on cinnamon brown.";
        Sunset, DARK, [0x3b144a, 0x67260c, 0xfaf4fd, 0xfec675, 0xfe9ead],
            Cove, Dunes, "Golden light and pink from purple to orange brown.";
        Campfire, DARK, [0x0f1932, 0x4e1c0a, 0xf3f7fe, 0xff9b52, 0xf7df69],
            Panorama, Flame, "Flame orange and yellow from night blue to brown.";
        Saffron, DARK, [0x480c1a, 0x581d0f, 0xfff4f5, 0xffcc5a, 0xfeadbf],
            Capsule, Checkers, "Saffron yellow and pink on deep maroon.";
        Amber, DARK, [0x311d03, 0x593301, 0xfbf6f0, 0xffc75a, 0xff8950],
            Panorama, Honeycomb, "Glowing amber and burnt orange on deep brown.";

        Mahogany, DARK, [0x451914, 0x32110f, 0xfef4f3, 0xebb077, 0xf3e6d2],
            Book, Candles, "Amber and cream on polished red brown.";
        Cocoa, DARK, [0x412a1e, 0x321e16, 0xfcf5f2, 0xf6e9d5, 0xedab9f],
            Book, Cord, "Cream and rosy caramel on dark cocoa.";
        Bourbon, DARK, [0x321801, 0x4f2704, 0xfcf5f0, 0xfcbe62, 0xf2e8c3],
            Book, Louver, "Honey gold and vanilla on dark amber.";
        Bronze, DARK, [0x332a16, 0x271e0e, 0xf9f6f1, 0xe3b667, 0x90cdb7],
            Capsule, Chain, "Polished bronze and verdigris on dark olive brown.";
        Espresso, DARK, [0x160d07, 0x281911, 0xfaf6f3, 0xe2bd93, 0xf5eee0],
            Card, Dials, "Golden crema and milk white on dark roast.";
        Tiger, DARK, [0x0e0a07, 0x0e0a07, 0xf9f6f3, 0xfe9c48, 0xf9f4ee],
            Cut, Barcode, "Bright orange and white on near black.";
    }

    "Pink & purple" {
        Rose, LIGHT, [0xfff3f7, 0xffdeea, 0x46162e, 0xac205a, 0x7141a2],
            Leaf, Plume, "Raspberry and purple on a rose wash.";
        Blush, LIGHT, [0xfceae8, 0xf8d9d8, 0x3b1b20, 0x812a3b, 0x955a50],
            Round, Twin, "Burgundy and clay on the palest pink.";
        Sakura, LIGHT, [0xfef1f6, 0xfed4e3, 0x3a1b25, 0xa62f5f, 0x644436],
            Leaf, Confetti, "Cherry pink and branch brown on blossom white.";
        Peony, LIGHT, [0xfec5dc, 0xffb0ce, 0x3a1b25, 0x850344, 0x154f2f],
            Round, Hearts, "Deep magenta and leaf green on bright pink.";
        Flamingo, LIGHT, [0xfebfdc, 0xfeaeb7, 0x371c2c, 0x5a1642, 0x00494f],
            Round, Bounce, "Dark plum and teal on flamingo pink.";
        Taffy, LIGHT, [0xfecee4, 0xb7eded, 0x371c2c, 0xa00074, 0x055b63],
            Round, Twist, "Magenta and teal from candy pink to aqua.";

        Orchid, LIGHT, [0xfff1ff, 0xecd9f7, 0x401b4b, 0x873190, 0x4458a1],
            Panorama, Cascade, "Magenta and indigo on pale orchid.";
        Mauve, LIGHT, [0xe7cfe1, 0xdfbfd9, 0x331e2f, 0x53234a, 0x0d5279],
            Panorama, Shadow, "Dark plum and slate blue on dusty mauve.";
        Lilac, LIGHT, [0xe7cbfa, 0xd8b8f5, 0x2f1f38, 0x571974, 0x213688],
            Round, Melody, "Dark purple and blue violet on lilac.";
        Lavender, LIGHT, [0xebe3fc, 0xd8ccf7, 0x28213c, 0x563199, 0x336144],
            Book, Staff, "Deep violet and sage green on lavender.";
        Iris, LIGHT, [0xf8f5ff, 0xe6deff, 0x302444, 0x7440cb, 0x9652be],
            Round, Silk, "Deep violet on pale lilac.";
        Opal, LIGHT, [0xf5e9fe, 0xd6f7ef, 0x24233e, 0x483a9a, 0xa53458],
            Capsule, Sequins, "Indigo and rose from pale lilac to pale green.";

        Aurora, DARK, [0x15162e, 0x2f2550, 0xf7f5ff, 0x87f3ff, 0xee91ff],
            Capsule, Flow, "Cyan and orchid over a midnight violet gradient.";
        Dusk, DARK, [0x201d41, 0x482d55, 0xfff5fa, 0xffb99b, 0xbfa9ff],
            Book, Ridge, "Sunset peach and lavender on dusky purple.";
        Twilight, DARK, [0x06235e, 0x681946, 0xf3f7fe, 0xfbe08a, 0x89cef6],
            Panorama, Skyline, "Starlight yellow and sky blue from blue to rose.";
        Nebula, DARK, [0x070512, 0x410f5d, 0xf6f6fc, 0xfa7ed5, 0x60ceef],
            Capsule, Meteors, "Hot pink and blue from black to bright purple.";
        Arcade, DARK, [0x0c0a28, 0x2f1141, 0xf5f6fe, 0xfe7fc0, 0x4deef6],
            Panorama, Lane, "Neon pink and cyan on a retro purple night.";
        Violet, DARK, [0x321083, 0x4e1586, 0xf6f6ff, 0xe8dffc, 0x73ecbc],
            Slim, Equalizer, "Pale violet and mint on electric violet.";

        Amethyst, DARK, [0x4a1e75, 0x36155c, 0xf8f5ff, 0xe4ccfc, 0xfc9ed4],
            Cut, Geode, "Pale lilac and pink on rich purple.";
        Grape, DARK, [0x2e1e58, 0x281641, 0xf7f5fe, 0xbfea6c, 0xcdaef2],
            Round, Discs, "Lime green and lilac on dark grape.";
        Raisin, DARK, [0x332636, 0x251b29, 0xf9f5fa, 0xd1afe2, 0xedc889],
            Round, Pebbles, "Dusty lilac and gold on muted purple.";
        Velvet, DARK, [0x320c24, 0x3e173b, 0xfdf4f9, 0xf1b8a9, 0xc5a9e6],
            Book, Drape, "Rose gold and lavender on wine red velvet.";
        Plum, DARK, [0x24142d, 0x4c2040, 0xfff4ff, 0xff9bdf, 0xffd88b],
            Round, Flow, "Pink and marigold over rich aubergine.";
        Fuchsia, DARK, [0x6a005d, 0x570145, 0xfdf3fb, 0xfeace3, 0xf5df74],
            Console, Pixels, "Light pink and yellow on vivid fuchsia.";

        Mulberry, DARK, [0x58133c, 0x410f34, 0xfff3f8, 0xffa5c8, 0xfac092],
            Capsule, Pluck, "Soft pink and apricot on ripe mulberry.";
        Sangria, DARK, [0x590915, 0x420d46, 0xfff4f3, 0xffb578, 0xfaa6ce],
            Card, Fizz, "Orange and pink from red wine to plum.";
        Cherry, DARK, [0x340f1c, 0x58172a, 0xfff4f4, 0xffb5be, 0xffe1ae],
            Card, Outline, "Blush and champagne on black cherry.";
        Ruby, DARK, [0x6b071d, 0x520116, 0xfff4f4, 0xfbc8d2, 0xfaf4ef],
            Cut, Twinkle, "Soft pink and white on deep ruby.";
        Garnet, DARK, [0x43060c, 0x32060a, 0xfff4f3, 0xff8a83, 0xe8d0b0],
            Cut, Hourglass, "Coral and warm beige on dark garnet.";
        Merlot, DARK, [0x430e17, 0x2b070f, 0xfff4f4, 0xf4c8c4, 0xeac25a],
            Book, Lantern, "Pale rose and gold on dark red wine.";
    }

    "Neutral" {
        Snow, LIGHT, [0xffffff, 0xffffff, 0x12283e, 0x0574c7, 0x69737d],
            Card, Mirror, "Clear blue and cool gray on pure white.";
        Paper, LIGHT, [0xfbfaf7, 0xfbfaf7, 0x2a261b, 0x1c1a18, 0xc90f1a],
            Console, Punch, "Ink black and proofreading red on paper white.";
        Ivory, LIGHT, [0xfcf9eb, 0xf6eed8, 0x2b2617, 0x3a2a20, 0x815c0a],
            Book, Pianola, "Dark umber and antique gold on ivory.";
        Porcelain, LIGHT, [0xffffff, 0xe1edfa, 0x19263f, 0x144097, 0x4e7698],
            Panorama, Trellis, "Delft blue and gray blue on white porcelain.";
        Pearl, LIGHT, [0xffffff, 0xe6e9ee, 0x222935, 0x39465a, 0x68477d],
            Slim, Fine, "Steel and muted violet on pearl gray.";
        Ink, LIGHT, [0xf4f5f6, 0xf4f5f6, 0x181b21, 0x16191d, 0x575d67],
            Console, Scope, "Carbon black on cool white.";

        Chalk, LIGHT, [0xf2f4f3, 0xe4e7e5, 0x1d2a23, 0x29302e, 0xa43144],
            Slim, Tally, "Charcoal and red chalk on soft white.";
        Bone, LIGHT, [0xede7db, 0xe3d9c9, 0x322319, 0x463326, 0x883931],
            Book, Abacus, "Dark brown and brick red on bone.";
        Dove, LIGHT, [0xe7e2eb, 0xd7d1de, 0x321e33, 0x623265, 0x04585c],
            Book, Braille, "Plum and teal on soft dove gray.";
        Silver, LIGHT, [0xeaebed, 0xc5c7cb, 0x202731, 0x151618, 0x285077],
            Slim, Zipper, "Black and steel blue on brushed silver.";
        Stone, LIGHT, [0xdcd6cf, 0xcec6bc, 0x2e2519, 0x362b25, 0x3b4e30],
            Book, Terrace, "Dark brown and moss on warm gray.";
        Fog, LIGHT, [0xd1d4da, 0xc3c7cf, 0x1f2734, 0x2b3342, 0x5a406e],
            Slim, Fade, "Dark slate and muted purple on cool gray.";

        Slate, DARK, [0x191a1e, 0x191a1e, 0xfafafa, 0xffffff, 0x9499a4],
            Slim, Echo, "White and silver on solid graphite.";
        Graphite, DARK, [0x3c3d40, 0x252629, 0xf5f7fa, 0xf4f5f7, 0xffa15c],
            Console, Tremor, "White and orange on smooth graphite.";
        Smoke, DARK, [0x403f44, 0x29282b, 0xf7f6fa, 0xffc6cf, 0x97d4f8],
            Slim, Lens, "Pale pink and pale blue on soft gray.";
        Steel, DARK, [0x333e4a, 0x232c36, 0xf3f7fb, 0xfae859, 0xdfe5ec],
            Console, Barbell, "Signal yellow and white on blue steel.";
        Gunmetal, DARK, [0x2c373e, 0x19232a, 0xf3f8fa, 0x4ddae9, 0xdfe6eb],
            Console, Gauge, "Cyan and pale silver on blue gray metal.";
        Titanium, DARK, [0x3a342c, 0x26201b, 0xf9f6f2, 0xf0d39f, 0x85bcf5],
            Card, Saw, "Champagne and blue on warm gray metal.";

        Charcoal, DARK, [0x2b2b2b, 0x1b1b1b, 0xf9f6f7, 0xfca07c, 0xf3e7ce],
            Card, Brackets, "Terracotta and cream on neutral charcoal.";
        Basalt, DARK, [0x191513, 0x0f0d0b, 0xfaf6f4, 0x99cda3, 0xe6d5bb],
            Console, Hollow, "Sage green and sand on warm black.";
        Carbon, DARK, [0x08090a, 0x252628, 0xf5f7fa, 0x7de2fa, 0xbcbec1],
            Console, Heat, "Ice blue and silver over dark carbon.";
        Obsidian, DARK, [0x040305, 0x231942, 0xf7f6fa, 0xc4a4fe, 0x7feae3],
            Cut, Glow, "Violet and aqua on black volcanic glass.";
        Raven, DARK, [0x050b18, 0x001625, 0xf4f7fc, 0x8caafe, 0x77e3b7],
            Slim, Comet, "Blue violet and sea green on blue black.";
        Neon, DARK, [0x090e19, 0x131d2a, 0xfafff9, 0xbaff61, 0x60f4f2],
            Cut, Strings, "Electric lime and aqua on blue black.";

        Eclipse, DARK, [0x050508, 0x09090e, 0xffffff, 0xffe298, 0xffffff],
            Capsule, Cascade, "Pale gold and bright white on near black.";
        Onyx, DARK, [0x000000, 0x000000, 0xffffff, 0xffffff, 0xa4a4a4],
            Slim, Slats, "White and gray on pure black.";
        Noir, DARK, [0x030303, 0x030303, 0xf9f6f7, 0xf1eeeb, 0xfb5668],
            Slim, Stereo, "Warm white and crimson on black.";
        Volt, DARK, [0x10100b, 0x181911, 0xf7f7f3, 0xf3fb31, 0xf5f5f2],
            Console, Circuit, "High-voltage yellow and white on black.";
        Laser, DARK, [0x080307, 0x130915, 0xf9f5f9, 0xff6a95, 0x2cecf5],
            Console, Faders, "Neon pink and cyan beams on near black.";
        #[default]
        #[serde(other)]
        Classic, DARK, [0x111114, 0x111114, 0xffffff, 0x6896ff, 0x96cfff],
            Card, Levels, "Cobalt and sky blue on soft black.";
    }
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
    ($($family:literal { $($(#[$attr:meta])* $name:ident, $desc:literal;)+ })+) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Waveform { $($($(#[$attr])* $name,)+)+ }

        impl Waveform {
            pub const ALL: &[Self] = &[$($(Self::$name,)+)+];
            pub const FAMILIES: &[Family<Self>] = &[
                $(Family { label: $family, members: &[$(Self::$name,)+] },)+
            ];
            pub const fn label(self) -> &'static str {
                match self { $($(Self::$name => stringify!($name),)+)+ }
            }
            pub const fn description(self) -> &'static str {
                match self { $($(Self::$name => $desc,)+)+ }
            }
            pub fn family(self) -> usize {
                family(Self::FAMILIES, self)
            }
        }
    };
}

waveforms! {
    "Lines" {
        Flow, "Two colored traces cross over a translucent ribbon.";
        Current, "Three closely spaced lines follow each syllable.";
        Echo, "A fine trailing line follows a brighter lead.";
        Scope, "A single fine line follows quick changes in speech.";
        Outline, "Two outlines surround the shape of each word.";
        Strings, "Five fine strands fan apart and meet as you speak.";
        Braid, "Two thick strands weave around a fine center line.";
        Cascade, "Three staggered ridges fade behind the front trace.";
        Glow, "A thin, bright line with a soft neon halo.";
        Twin, "Two parallel lines bend together with your voice.";
        Stitch, "Small cross-stitches run along the rise and fall of speech.";
        Contour, "Nested outlines open like the lines on a map.";
        Ripple, "Waves of sound spread outward from the center.";
        Zigzag, "A crisp zigzag grows with the strength of each syllable.";
        Helix, "Two strands twist around each other, joined by fine rungs.";
        Coil, "A spring whose loops open wider as you get louder.";
        Chorus, "Three waves of different lengths swell together.";
        Mirage, "A bright line floats above its dashed reflection.";
        Circuit, "Square steps connect small nodes like a circuit board.";
        Wake, "A bright line leaves four fading copies behind it.";
        Staff, "Five parallel lines bend like a musical staff.";
        Cord, "A striped cord sways with each phrase.";
        Lane, "A winding road with a dashed center line.";
        Comet, "A two-tone tail tapers away behind a bright head.";
        Tremor, "A fine needle records every quick change in your voice.";
        Bounce, "High and low arches bounce along a fixed floor.";
        Pluck, "A single string vibrates between two fixed ends.";
        Drift, "Slow, medium and fast lines follow the same words.";
        Plait, "Three strands cross over and under one another.";
        Saw, "Sharp teeth rise and fall along a center line.";
    }
    "Ribbons" {
        Silk, "A solid silhouette follows both peaks of your voice.";
        Ridge, "A filled landscape with a contrasting crest.";
        Plume, "Twin plumes unfold from the newest sound at the center.";
        Fold, "A fine line folds through a translucent voice envelope.";
        Facets, "Angular peaks meet along a sharp, faceted edge.";
        Brush, "A fluid brushstroke bends and thickens with each syllable.";
        Veil, "Overlapping translucent waves follow the rise and fall of speech.";
        Canyon, "Facing ridges open a winding gap as your voice grows.";
        Swell, "A smooth, mirrored wave rolls outward from the center.";
        Delta, "A staircase traces the strongest peak of each short interval.";
        Dunes, "Three layers of hills roll past at different distances.";
        Lantern, "A bright core glows outward from the center.";
        Ocean, "Two translucent seas rise and fall together.";
        Drape, "Cloth hangs from a rail and falls lower as you get louder.";
        Shadow, "A solid shape casts a soft, offset shadow.";
        Agate, "Uneven layers of color part and bend like polished stone.";
        Terrace, "Wide, stepped blocks mirror each other in two tones.";
        Twist, "A ribbon shows a new color with every half turn.";
        Vapor, "Layers of colored mist drift apart as words fade.";
        Lens, "Three nested lenses widen with the sound of the moment.";
        Summit, "Mirrored mountains rise above a colored snow line.";
        Flame, "Sharp tongues of flame with a bright inner core.";
        Pleat, "Accordion folds in two alternating colors.";
        Louver, "Horizontal slats fill the outline of each word.";
        Hatch, "Fine diagonal lines shade the space between two outlines.";
        Ombre, "A solid shape that shifts color from older to newer sound.";
        Mirror, "A solid silhouette above a faint reflection.";
        Cloud, "Rounded puffs billow up with each word.";
        Banner, "A striped flag waves with the rhythm of your voice.";
        Geode, "Angular crystals in four shades grow along the center.";
    }
    "Dots" {
        Steps, "A segmented meter grows in small rectangular steps.";
        Rails, "Short horizontal strokes follow the upper and lower contours.";
        Beads, "Round beads grow along a straight thread.";
        Buoys, "Small floats ride up and down on the surface.";
        Halftone, "Printed dots swell from the center outward.";
        Matrix, "Columns of round lights switch on from the bottom up.";
        Checkers, "A checkerboard grows from the center row.";
        Confetti, "Small pieces of paper scatter farther as you get louder.";
        Bubbles, "Hollow bubbles grow and drift apart.";
        Morse, "Dots stretch into dashes as you speak.";
        Discs, "Translucent circles grow and overlap.";
        Rings, "Interlocking rings widen with each syllable.";
        Chain, "Open links tighten and swell along a chain.";
        Abacus, "Beads slide up thin wires one at a time.";
        Braille, "Six-dot cells raise more dots as you get louder.";
        Stipple, "Fine pen dots fill the shape of your voice.";
        Runway, "Lights run outward from the center with the current level.";
        Stereo, "Two rows of segments show high and low peaks.";
        Necklace, "Beads grow along a hanging string.";
        Pebbles, "Smooth stones of different sizes sit in a row.";
        Pianola, "Short notes climb a piano roll.";
        Zodiac, "Stars joined by fine lines form a new constellation.";
        Polka, "Three staggered rows of spots grow together.";
        Fizz, "Tiny bubbles rise from the bottom and shrink.";
        Meteors, "Bright streaks fall at an angle.";
        Dice, "Dice show higher numbers as you get louder.";
        Punch, "Round holes open in a solid paper tape.";
        Pixels, "A blocky pixel line with a second color below it.";
        Sequins, "Shiny discs flip over to show another color.";
        Cairn, "Flat stones stack into small towers.";
    }
    "Patterns" {
        Prism, "Two-tone diamonds stretch with the peaks of your voice.";
        Bloom, "Tapered petals spread out on either side of the newest sound.";
        Chevron, "Arrowheads in two colors point to the newest sound.";
        Twinkle, "Four-pointed stars sparkle with each syllable.";
        Hearts, "A row of hearts swells with your voice.";
        Plus, "Plus signs grow in two staggered rows.";
        Daisy, "Flowers open their petals as you speak.";
        Vine, "Leaves unfold along a winding stem.";
        Bunting, "Notched flags drop from a straight cord.";
        Sails, "Small boats raise their sails with each word.";
        Honeycomb, "Hexagon cells fill with color from the middle.";
        Drops, "Water drops swell in two alternating colors.";
        Sonar, "Curved pulses travel out from a bright center.";
        Hourglass, "Paired triangles meet at a narrow waist.";
        Bolt, "Lightning bolts strike taller with louder speech.";
        Shoal, "A school of small fish grows and spreads apart.";
        Pines, "A line of pine trees rises with your words.";
        Lunar, "Moons wax from crescent to full as you get louder.";
        Sparks, "Bursts of long and short rays flash with each syllable.";
        Brackets, "Pairs of square brackets open around each sound.";
        Melody, "Eighth notes climb higher as you get louder.";
        Dials, "A row of small gauges turns with your voice.";
        Rainbow, "Small three-band rainbows rise from the ground.";
        Feather, "Fine barbs spread from a gently bending quill.";
        Zipper, "Interlocking teeth pull apart as you speak.";
        Trellis, "Crossed lines form a lattice of diamonds.";
        Tulips, "Tulips grow taller on their stems.";
        Curls, "Small spirals unwind with each syllable.";
        Flutter, "Butterflies open their wings as you speak.";
        Weave, "Crossed strands light up like woven cloth.";
    }
    "Bars" {
        Fine, "A dense row of fine, rounded vertical strokes.";
        Bars, "Wide, softly rounded bars scroll from right to left.";
        Flare, "Two-tone bars spread out from the center.";
        Peaks, "Two-tone columns show upper and lower peaks separately.";
        Fins, "Slanted blades lean into the strongest syllables.";
        Harp, "Fine vertical strings follow a bending voice contour.";
        Radar, "Paired bars fan out from the center above and below a narrow gap.";
        Equalizer, "Bars jump in place beneath slow-falling peak markers.";
        Icicles, "Sharp points hang down and lengthen as you speak.";
        Piano, "Long and short keys press down with your voice.";
        Triad, "Tall bars stand between two shorter neighbors.";
        Barcode, "Thick and thin stripes stand close together.";
        Slats, "Full-height slats widen instead of growing taller.";
        Stack, "Three colors stack up in every column.";
        Hollow, "Outlined bars in two colors leave their centers open.";
        Tubes, "Glass tubes fill from the bottom with color.";
        Candles, "Chart candles show whether each moment rose or fell.";
        Gauge, "Three wide bars show the current level from the center.";
        Barbell, "Thin bars carry a round weight at each end.";
        Pins, "Round-headed pins rise from the bottom.";
        Fade, "Rounded bars fade away as they get older.";
        Seesaw, "Bars alternate above and below the center line.";
        Reeds, "Slender stalks sway as your voice changes.";
        Skyline, "Buildings with lit windows form a moving skyline.";
        Pivot, "Flat dashes stand up as you speak.";
        Faders, "Sliders move up and down like a mixing desk.";
        Heat, "Full-height stripes change color as your voice warms up.";
        Wedge, "A rising row of bars lights up with the current level.";
        Tally, "Tally marks grow in groups of five.";
        #[serde(other)]
        Levels, "Equalizer bars with brighter loud passages.";
    }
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

    /// The picker shows one family at a time on a page of 30 tiles.
    #[test]
    fn every_family_fits_on_one_page_and_every_choice_is_distinct() {
        fn check<T: Copy + PartialEq + std::fmt::Debug>(
            all: &[T],
            families: &[Family<T>],
            family: fn(T) -> usize,
        ) {
            let mut members = Vec::new();
            for (i, group) in families.iter().enumerate() {
                assert!((1..=30).contains(&group.members.len()), "{}", group.label);
                assert!(group.members.iter().all(|&m| family(m) == i));
                members.extend_from_slice(group.members);
            }
            assert_eq!(members, all);
        }
        check(Palette::ALL, Palette::FAMILIES, Palette::family);
        check(Waveform::ALL, Waveform::FAMILIES, Waveform::family);
        for (i, color) in Palette::ALL.iter().enumerate() {
            let twin = Palette::ALL[..i]
                .iter()
                .find(|p| p.colors() == color.colors());
            assert_eq!(twin, None, "{color:?} repeats another color");
        }
        for &shape in Shape::ALL {
            let used = Palette::ALL
                .iter()
                .any(|p| p.preset(Edge::Top).shape == shape);
            assert!(used, "No preset shows {shape:?}");
        }
    }

    /// Each name is also its saved value, and earlier settings kept a whole
    /// theme in the shape field. One name can only ever mean one thing.
    #[test]
    fn names_and_descriptions_are_unique() {
        let colors = Palette::ALL.iter().map(|p| (p.label(), p.description()));
        let shapes = Shape::ALL.iter().map(|s| (s.label(), s.description()));
        let waves = Waveform::ALL.iter().map(|w| (w.label(), w.description()));
        let mut names = vec!["Halo", "Split"];
        let mut descriptions = Vec::new();
        for (name, description) in colors.chain(shapes).chain(waves) {
            assert!(!names.contains(&name), "{name} is used twice");
            assert!(name.chars().all(|c| c.is_ascii_alphabetic()), "{name}");
            assert!(!descriptions.contains(&description), "{description}");
            assert!(description.ends_with('.'), "{description}");
            names.push(name);
            descriptions.push(description);
        }
    }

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

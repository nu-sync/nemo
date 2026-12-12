//! Menu bar artwork. macOS tints the N, while the status light retains its
//! own color. Both use points relative to the center of a 22 pt status item.
use super::*;
use objc2_app_kit::NSAutoresizingMaskOptions as Resize;

const SIDE: usize = 44; // 22 pt at Retina scale
const BYTES: usize = SIDE * SIDE * 4;

fn mask() -> Result<Vec<u8>> {
    let rep = build_rgba_bitmap_rep(SIDE, SIDE, NSSize::new(22., 22.), &[0; BYTES])
        .context("allocate menu bar icon")?;
    let context = NSGraphicsContext::graphicsContextWithBitmapImageRep(&rep)
        .context("create menu bar drawing context")?;
    NSGraphicsContext::saveGraphicsState_class();
    NSGraphicsContext::setCurrentContext(Some(&context));

    // The two short levels flank a single continuous stroke. The right
    // stem stops early to make room for the light, even during recording.
    let p = NSPoint::new;
    let path = NSBezierPath::bezierPath();
    path.setLineWidth(2.15);
    path.setLineCapStyle(NSLineCapStyle::Round);
    path.moveToPoint(p(2., 9.));
    path.lineToPoint(p(2., 13.));
    path.moveToPoint(p(6., 5.));
    path.lineToPoint(p(6., 15.));
    path.curveToPoint_controlPoint1_controlPoint2(p(9.6, 15.35), p(6., 17.6), p(8.65, 17.7));
    path.lineToPoint(p(13.2, 6.85));
    path.curveToPoint_controlPoint1_controlPoint2(p(16., 7.1), p(14.2, 4.3), p(16., 4.2));
    path.lineToPoint(p(16., 12.));
    path.moveToPoint(p(20., 9.));
    path.lineToPoint(p(20., 12.));
    NSColor::blackColor().setStroke();
    path.stroke();
    NSGraphicsContext::restoreGraphicsState_class();

    // SAFETY: build_rgba_bitmap_rep checks the buffer and fixes the row
    // stride at SIDE * 4. Copy while the owning representation is alive.
    Ok(unsafe { std::slice::from_raw_parts(rep.bitmapData(), BYTES) }.to_vec())
}

pub(super) fn mark() -> Result<Icon> {
    Ok(Icon::from_rgba(mask()?, SIDE as u32, SIDE as u32)?)
}

#[derive(Clone, Copy)]
pub(super) struct Light {
    color: [u8; 3],
    recording: bool,
    cold: bool,
}

impl From<&MenuSnapshot> for Light {
    fn from(menu: &MenuSnapshot) -> Self {
        Self {
            color: menu.icon_rgb(),
            recording: menu.activity == Activity::Recording,
            cold: menu.activity == Activity::Idle && !menu.engine_loaded,
        }
    }
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Cell<Light>]
    pub(super) struct StatusBadge;

    unsafe impl NSObjectProtocol for StatusBadge {}

    impl StatusBadge {
        // Preserve the tray library's native left and right click targets.
        #[unsafe(method(hitTest:))]
        fn hit_test(&self, _point: NSPoint) -> *mut NSView {
            std::ptr::null_mut()
        }

        #[unsafe(method(drawRect:))]
        fn draw_rect(&self, _dirty: NSRect) {
            let light = self.ivars().get();
            let [r, g, b] = light.color.map(|v| f64::from(v) / 255.);
            let bounds = self.bounds();
            let radius = if light.cold {
                1.85
            } else if light.recording {
                3.
            } else {
                2.5
            };
            let circle = NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
                NSPoint::new(
                    bounds.size.width * 0.5 + 5. - radius,
                    bounds.size.height * 0.5 + 6. - radius,
                ),
                NSSize::new(2. * radius, 2. * radius),
            ));
            let color = srgb(r, g, b, 1.);
            if light.cold {
                color.setStroke();
                circle.setLineWidth(1.3);
                circle.stroke();
            } else {
                color.setFill();
                circle.fill();
            }
        }
    }
);

impl StatusBadge {
    pub(super) fn attach(tray: &TrayIcon, menu: &MenuSnapshot) -> Result<Retained<Self>> {
        let mtm = MainThreadMarker::new().context("menu bar requires the main thread")?;
        let button = tray
            .ns_status_item()
            .and_then(|item| item.button(mtm))
            .context("missing menu bar button")?;
        let badge = Self::alloc(mtm).set_ivars(Cell::new(menu.into()));
        // SAFETY: NSView initializer on the main thread with initialized ivars.
        let badge: Retained<Self> =
            unsafe { msg_send![super(badge), initWithFrame: button.bounds()] };
        badge.setAutoresizingMask(Resize::ViewWidthSizable | Resize::ViewHeightSizable);
        badge.setAccessibilityElement(false);
        button.setAccessibilityLabel(Some(&NSString::from_str(menu.effective_app_name())));
        button.addSubview(&badge);
        Ok(badge)
    }

    pub(super) fn update(&self, menu: &MenuSnapshot) {
        self.ivars().set(menu.into());
        self.setNeedsDisplay(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_has_antialiased_strokes_and_room_for_the_live_light() {
        let rgba = mask().unwrap();
        let alpha = |x: usize, y: usize| rgba[(y * SIDE + x) * 4 + 3];
        assert!(rgba.chunks_exact(4).any(|p| (1..255).contains(&p[3])));
        for x in [4, 12, 22, 32, 40] {
            assert!(alpha(x, 22) > 180, "missing stroke at {x}");
        }
        for y in 0..SIDE {
            for x in 0..SIDE {
                let dx = x as f64 + 0.5 - 32.;
                let dy = y as f64 + 0.5 - 10.;
                if dx * dx + dy * dy < 36. || [x, y].contains(&0) || [x, y].contains(&(SIDE - 1)) {
                    assert_eq!(alpha(x, y), 0, "unexpected ink at {x}, {y}");
                }
            }
        }
    }
}

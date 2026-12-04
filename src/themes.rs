use crate::{indicator::Sample, theme::*, window_style::*};
use objc2::{DefinedClass, MainThreadOnly, define_class, msg_send, rc::Retained, sel};
use objc2_app_kit::{NSAccessibility, NSButton, NSColor, NSPopUpButton, NSTextField, NSView};
use objc2_foundation::{NSObject, NSObjectProtocol, NSString};
use std::{cell::Cell, rc::Rc, time::Instant};

pub const HEIGHT: f64 = 560.;

#[derive(Clone, Copy)]
pub enum Change {
    Save(Theme),
    Sample(bool),
}

// Keep each menu’s labels, selection and edit together. Native menu indices
// are local to this window and never appear in the saved preferences.
type Edit = dyn Fn(&mut Theme, usize);

struct Menu {
    title: &'static str,
    items: Vec<String>,
    selected: Box<dyn Fn(Theme) -> isize>,
    edit: Box<Edit>,
}

fn menu<T: Copy + PartialEq + 'static>(
    title: &'static str,
    choices: &'static [T],
    name: impl Fn(T) -> String,
    read: fn(Theme) -> T,
    write: fn(&mut Theme, T),
) -> Menu {
    Menu {
        title,
        items: choices.iter().copied().map(name).collect(),
        selected: Box::new(move |theme| index(choices, read(theme))),
        edit: Box::new(move |theme, i| {
            if let Some(&choice) = choices.get(i) {
                write(theme, choice)
            }
        }),
    }
}

fn menus() -> Vec<Menu> {
    let name = |p: Preset| {
        format!(
            "{}   ·   {}",
            p.title(),
            if p.palette().light { "Light" } else { "Dark" }
        )
    };
    vec![
        menu(
            "Theme",
            Preset::ALL,
            name,
            |t| t.preset,
            |t, preset| {
                *t = Theme {
                    preset,
                    instant_text: t.instant_text,
                    ..Default::default()
                }
            },
        ),
        menu(
            "Colors",
            Preset::ALL,
            name,
            |t| t.style().colors,
            |t, v| t.colors = override_if_changed(v, t.preset.style().colors),
        ),
        menu(
            "Draft layout",
            Layout::ALL,
            |v| v.title().into(),
            |t| t.style().layout,
            |t, v| t.layout = override_if_changed(v, t.preset.style().layout),
        ),
        menu(
            "Control order",
            Order::ALL,
            |v| v.title().into(),
            |t| t.style().order,
            |t, v| t.order = override_if_changed(v, t.preset.style().order),
        ),
        menu(
            "Corners",
            Shape::ALL,
            |v| v.title().into(),
            |t| t.style().shape,
            |t, v| t.shape = override_if_changed(v, t.preset.style().shape),
        ),
        menu(
            "Draft font",
            Typeface::ALL,
            |v| v.title().into(),
            |t| t.style().font,
            |t, v| t.font = override_if_changed(v, t.preset.style().font),
        ),
        menu(
            "Text size",
            Size::ALL,
            |v| v.title().into(),
            |t| t.style().size,
            |t, v| t.size = override_if_changed(v, t.preset.style().size),
        ),
        menu(
            "Voice meter",
            Meter::ALL,
            |v| v.title().into(),
            |t| t.style().meter,
            |t, v| t.meter = override_if_changed(v, t.preset.style().meter),
        ),
        menu(
            "Stop button",
            Button::ALL,
            |v| v.title().into(),
            |t| t.style().stop,
            |t, v| t.stop = override_if_changed(v, t.preset.style().stop),
        ),
    ]
}

struct Actions {
    menus: Vec<Menu>,
    theme: Cell<Theme>,
    send: Rc<dyn Fn(Change)>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind=MainThreadOnly]
    #[ivars=Actions]
    struct Target;
    unsafe impl NSObjectProtocol for Target {}
    impl Target {
        #[unsafe(method(choose:))]
        fn choose(&self, sender: &NSPopUpButton) {
            let actions = self.ivars();
            if let Some(menu) = actions.menus.get(sender.tag() as usize) {
                let mut theme = actions.theme.get();
                (menu.edit)(&mut theme, sender.indexOfSelectedItem() as usize);
                (actions.send)(Change::Save(theme));
            }
        }
        #[unsafe(method(fade:))]
        fn fade(&self, sender: &NSButton) {
            (self.ivars().send)(Change::Save(Theme {instant_text: sender.state() != 1, ..self.ivars().theme.get()}));
        }
        #[unsafe(method(reset:))]
        fn reset(&self, _sender: &NSButton) {
            let theme = self.ivars().theme.get();
            (self.ivars().send)(Change::Save(Theme {preset: theme.preset, instant_text: theme.instant_text, ..Default::default()}));
        }
        #[unsafe(method(play:))]
        fn play(&self, _sender: &NSButton) {
            (self.ivars().send)(Change::Sample(true));
        }
    }
);

fn override_if_changed<T: PartialEq>(choice: T, base: T) -> Option<T> {
    (choice != base).then_some(choice)
}

pub struct Themes {
    target: Retained<Target>,
    menus: Vec<Retained<NSPopUpButton>>,
    reset: Retained<NSButton>,
    fade: Retained<NSButton>,
    status: Retained<NSTextField>,
    sample: Sample,
}

impl Themes {
    pub fn new(view: &NSView, theme: Theme, send: impl Fn(Change) + 'static) -> Self {
        let mtm = view.mtm();
        let send: Rc<dyn Fn(Change)> = Rc::new(send);
        let target = Target::alloc(mtm).set_ivars(Actions {
            menus: menus(),
            theme: Cell::new(theme),
            send: send.clone(),
        });
        let target: Retained<Target> = unsafe { msg_send![super(target), init] };
        page_heading(view, "Recording appearance");
        let sample = Sample::new(view, move || send(Change::Sample(false)));
        let play = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Play sample"),
                Some(&target),
                Some(sel!(play:)),
                mtm,
            )
        };
        play.setFrame(frame(WIDTH - GUTTER - 118., 285., 118., 30.));
        view.addSubview(&play);
        let status = row_detail(view, frame(GUTTER, 290., CONTENT - 120., 18.), "");
        let mut menus = vec![];
        for (i, menu) in target.ivars().menus.iter().enumerate() {
            let title = menu.title;
            let y = if i == 0 {
                469.
            } else {
                252. - 28. * (i - 1) as f64
            };
            if menus.is_empty() {
                row_heading(view, y - 12., title, Topic::Theme, 126.);
            } else {
                label(
                    view,
                    mtm,
                    title,
                    frame(ROW_TEXT_X, y + 4., 132., 20.),
                    13.,
                    Font::Body,
                );
            }
            let picker = NSPopUpButton::new(mtm);
            picker.setFrame(frame(208., y, WIDTH - GUTTER - 208., 28.));
            picker.setAccessibilityLabel(Some(&NSString::from_str(title)));
            picker.setTag(menus.len() as isize);
            for item in &menu.items {
                picker.addItemWithTitle(&NSString::from_str(item));
            }
            unsafe {
                picker.setTarget(Some(&target));
                picker.setAction(Some(sel!(choose:)));
            }
            view.addSubview(&picker);
            menus.push(picker);
        }
        for (i, preset) in Preset::ALL.iter().enumerate() {
            let swatch = crate::indicator::swatch(preset.palette());
            for menu in &menus[..2] {
                if let Some(item) = menu.itemAtIndex(i as isize) {
                    item.setImage(Some(&swatch));
                }
            }
        }
        let reset = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Reset to preset"),
                Some(&target),
                Some(sel!(reset:)),
                mtm,
            )
        };
        reset.setFrame(frame(WIDTH - GUTTER - 144., 7., 144., 30.));
        view.addSubview(&reset);
        let fade = unsafe {
            NSButton::checkboxWithTitle_target_action(
                &NSString::from_str("Fade in new words"),
                Some(&target),
                Some(sel!(fade:)),
                mtm,
            )
        };
        fade.setFrame(frame(ROW_TEXT_X, 9., 235., 26.));
        fade.setToolTip(Some(&NSString::from_str(
            "Skipped when Reduce Motion is on in macOS.",
        )));
        view.addSubview(&fade);
        let mut pane = Self {
            target,
            menus,
            reset,
            fade,
            status,
            sample,
        };
        pane.show(theme, false);
        pane
    }

    pub fn show(&mut self, theme: Theme, failed: bool) {
        self.target.ivars().theme.set(theme);
        let s = theme.style();
        for (picker, menu) in self.menus.iter().zip(&self.target.ivars().menus) {
            picker.selectItemAtIndex((menu.selected)(theme));
        }
        self.reset.setEnabled(s != theme.preset.style());
        self.fade.setState(isize::from(!theme.instant_text));
        let (message, color) = if failed {
            (
                "Couldn’t save changes. Restored your settings.",
                NSColor::systemRedColor(),
            )
        } else if s != theme.preset.style() {
            (
                "Customized. Choosing a theme replaces these changes.",
                NSColor::secondaryLabelColor(),
            )
        } else {
            (
                "Play a short example without using your microphone.",
                NSColor::secondaryLabelColor(),
            )
        };
        self.status.setStringValue(&NSString::from_str(message));
        self.status.setTextColor(Some(&color));
        self.play(false);
    }

    pub fn play(&mut self, play: bool) {
        self.sample.show(self.target.ivars().theme.get(), play);
    }
    pub fn deadline(&mut self, visible: bool, deadline: Instant) -> Instant {
        if visible {
            self.sample
                .animate()
                .map_or(deadline, |next| next.min(deadline))
        } else {
            deadline
        }
    }
}

fn index<T: PartialEq>(items: &[T], selected: T) -> isize {
    items
        .iter()
        .position(|v| *v == selected)
        .expect("Listed theme choice") as isize
}

#[cfg(feature = "preview-tools")]
mod verify;
#[cfg(feature = "preview-tools")]
pub(crate) use verify::verify;

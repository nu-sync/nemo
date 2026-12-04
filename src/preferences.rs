use crate::window_style::{GUTTER, WIDTH, background, frame};
use crate::{settings, setup, themes};
use anyhow::Result;
use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, rc::Retained, sel,
};
use objc2_app_kit::{
    NSAccessibility, NSAutoresizingMaskOptions as Resize, NSSegmentDistribution, NSSegmentStyle,
    NSSegmentSwitchTracking, NSSegmentedControl, NSView,
};
use objc2_foundation::{NSArray, NSObject, NSObjectProtocol, NSString};
use std::cell::Cell;
use tao::{
    dpi::LogicalSize,
    event_loop::EventLoopWindowTarget,
    platform::macos::WindowExtMacOS,
    window::{Window, WindowBuilder},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pane {
    Settings,
    Setup,
    Themes,
}

impl Pane {
    const ALL: [Self; 3] = [Self::Settings, Self::Setup, Self::Themes];

    fn title(self) -> &'static str {
        match self {
            Self::Settings => "Settings",
            Self::Setup => "Setup & Repair",
            Self::Themes => "Themes",
        }
    }

    fn height(self) -> f64 {
        match self {
            Self::Settings => settings::HEIGHT,
            Self::Setup => setup::HEIGHT,
            Self::Themes => themes::HEIGHT,
        }
    }
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Box<dyn Fn(Pane)>]
    struct Navigation;

    unsafe impl NSObjectProtocol for Navigation {}

    impl Navigation {
        #[unsafe(method(selectPane:))]
        fn select_pane(&self, sender: &NSSegmentedControl) {
            if let Some(&pane) = Pane::ALL.get(sender.selectedSegment() as usize) {
                (self.ivars())(pane);
            }
        }
    }
);

pub struct Preferences {
    pub window: Window,
    panes: [Retained<NSView>; 3],
    selected: Cell<Pane>,
    navigation: Retained<NSSegmentedControl>,
    _target: Retained<Navigation>,
}

impl Preferences {
    pub fn new<T>(
        event_loop: &EventLoopWindowTarget<T>,
        on_select: impl Fn(Pane) + 'static,
    ) -> Result<Self> {
        let size = LogicalSize::new(WIDTH, setup::HEIGHT + 51.0);
        let window = WindowBuilder::new()
            .with_title("Nemo")
            .with_inner_size(size)
            .with_min_inner_size(size)
            .with_visible(false)
            .with_focused(false)
            .build(event_loop)?;
        let mtm = MainThreadMarker::new().expect("Preferences are created on the main thread");
        let view = unsafe { &*window.ns_view().cast::<NSView>() };
        // Menu-bar apps opt in to a primary full-screen Space for their preferences window.
        if let Some(native) = view.window() {
            native.setCollectionBehavior(
                native.collectionBehavior()
                    | objc2_app_kit::NSWindowCollectionBehavior::FullScreenPrimary,
            );
        }
        background(view, mtm);
        let column = NSView::initWithFrame(NSView::alloc(mtm), view.bounds());
        column.setAutoresizingMask(
            Resize::ViewMinXMargin | Resize::ViewMaxXMargin | Resize::ViewMinYMargin,
        );
        view.addSubview(&column);
        let selected = Pane::Settings;
        let target = Navigation::alloc(mtm).set_ivars(Box::new(on_select));
        let target: Retained<Navigation> = unsafe { msg_send![super(target), init] };
        let titles = Pane::ALL.map(|pane| NSString::from_str(pane.title()));
        let navigation = unsafe {
            NSSegmentedControl::segmentedControlWithLabels_trackingMode_target_action(
                &NSArray::from_slice(&titles.each_ref().map(|t| &**t)),
                NSSegmentSwitchTracking::SelectOne,
                Some(&target),
                Some(sel!(selectPane:)),
                mtm,
            )
        };
        navigation.setFrame(frame(
            GUTTER,
            setup::HEIGHT + 9.0,
            WIDTH - 2.0 * GUTTER,
            29.0,
        ));
        navigation.setSegmentStyle(NSSegmentStyle::Rounded);
        navigation.setSegmentDistribution(NSSegmentDistribution::FillEqually);
        navigation.setAccessibilityLabel(Some(&NSString::from_str("Nemo sections")));
        navigation.setSelectedSegment(selected as isize);
        column.addSubview(&navigation);
        let panes = Pane::ALL.map(|pane| {
            let height = pane.height();
            let page = NSView::initWithFrame(
                NSView::alloc(mtm),
                frame(0.0, setup::HEIGHT - height, WIDTH, height),
            );
            page.setHidden(pane != selected);
            column.addSubview(&page);
            page
        });
        Ok(Self {
            window,
            panes,
            selected: Cell::new(selected),
            navigation,
            _target: target,
        })
    }

    pub fn content(&self, pane: Pane) -> Retained<NSView> {
        self.panes[pane as usize].clone()
    }

    pub fn selected(&self) -> Pane {
        self.selected.get()
    }

    pub fn is_visible(&self, pane: Pane) -> bool {
        self.window.is_visible() && !self.window.is_minimized() && self.selected() == pane
    }

    pub(crate) fn select(&self, pane: Pane) {
        let previous = self.selected.replace(pane);
        if previous != pane {
            let previous_view = &self.panes[previous as usize];
            if let Some(window) = previous_view.window() {
                window.makeFirstResponder(Some(&self.navigation));
            }
            previous_view.setHidden(true);
            self.panes[pane as usize].setHidden(false);
            self.navigation.setSelectedSegment(pane as isize);
        }
    }

    pub fn show(&self, pane: Pane) {
        self.select(pane);
        if self.window.is_minimized() {
            self.window.set_minimized(false);
        }
        self.window.set_visible(true);
        self.window.set_focus();
    }
}

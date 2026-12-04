use crate::audio::{Inputs, Microphone};
use crate::config::{Config, SpeechProfile};
use crate::sounds::{Cue, SoundPack};
use crate::window_style::{
    CONTENT, Font, GUTTER, PANEL_TEXT_X, ROW_TEXT_X, Topic, WIDTH, card, frame, label,
    page_heading, panel_heading, row_detail, row_heading,
};
use objc2::{DefinedClass, MainThreadOnly, define_class, msg_send, rc::Retained, sel};
use objc2_app_kit::{
    NSAccessibility, NSButton, NSColor, NSPopUpButton, NSTextField, NSView, NSWorkspace,
};
use objc2_foundation::{NSObject, NSObjectProtocol, NSString, NSURL};
use std::cell::{Cell, RefCell};

#[derive(Clone)]
pub enum Change {
    SpeechEngine(SpeechProfile),
    Microphone(Option<Microphone>),
    RemoveTrailingPeriod(bool),
    LaunchOnStartup(bool),
    KeepRecentRecordings(bool),
    ShowRecentRecordings,
    SoundPack(SoundPack),
    PreviewSound(Cue),
}

#[derive(PartialEq, Eq)]
enum MicrophoneChoice {
    SystemDefault,
    Connected(Microphone),
    Disconnected(Microphone),
}

impl MicrophoneChoice {
    fn list(inputs: &Inputs, preferred: Option<&Microphone>) -> Vec<Self> {
        let mut choices = vec![Self::SystemDefault];
        choices.extend(inputs.devices.iter().cloned().map(Self::Connected));
        if let Some(preferred) = preferred
            && !inputs
                .devices
                .iter()
                .any(|device| device.id == preferred.id)
        {
            choices.push(Self::Disconnected(preferred.clone()));
        }
        choices
    }

    fn microphone(&self) -> Option<&Microphone> {
        match self {
            Self::SystemDefault => None,
            Self::Connected(device) | Self::Disconnected(device) => Some(device),
        }
    }

    fn title(&self) -> String {
        match self {
            Self::SystemDefault => "System default".into(),
            Self::Connected(device) => device.name.clone(),
            Self::Disconnected(device) => format!("{} (disconnected)", device.name),
        }
    }
}

struct Actions {
    on_change: Box<dyn Fn(Change)>,
    microphones: RefCell<Vec<MicrophoneChoice>>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Actions]
    struct SettingsAction;

    unsafe impl NSObjectProtocol for SettingsAction {}

    impl SettingsAction {
        #[unsafe(method(selectSpeechEngine:))]
        fn select_speech_engine(&self, sender: &NSPopUpButton) {
            if let Some(profile) = SpeechProfile::ALL.get(sender.indexOfSelectedItem() as usize) {
                (self.ivars().on_change)(Change::SpeechEngine(*profile));
            }
        }

        #[unsafe(method(selectMicrophone:))]
        fn select_microphone(&self, sender: &NSPopUpButton) {
            if let Some(choice) = self.ivars().microphones.borrow().get(sender.indexOfSelectedItem() as usize) {
                (self.ivars().on_change)(Change::Microphone(choice.microphone().cloned()));
            }
        }

        #[unsafe(method(togglePeriod:))]
        fn toggle_period(&self, sender: &NSButton) {
            (self.ivars().on_change)(Change::RemoveTrailingPeriod(sender.state() == 1));
        }
        #[unsafe(method(selectSoundPack:))]
        fn select_sound_pack(&self, sender: &NSPopUpButton) {
            if let Some(pack) = SoundPack::ALL.get(sender.indexOfSelectedItem() as usize) {
                (self.ivars().on_change)(Change::SoundPack(*pack));
            }
        }
        #[unsafe(method(previewStart:))]
        fn preview_start(&self, _sender: &NSButton) {
            (self.ivars().on_change)(Change::PreviewSound(Cue::Start));
        }
        #[unsafe(method(previewStop:))]
        fn preview_stop(&self, _sender: &NSButton) {
            (self.ivars().on_change)(Change::PreviewSound(Cue::Stop));
        }
        #[unsafe(method(previewComplete:))]
        fn preview_complete(&self, _sender: &NSButton) {
            (self.ivars().on_change)(Change::PreviewSound(Cue::Complete));
        }
        #[unsafe(method(toggleStartup:))]
        fn toggle_startup(&self, sender: &NSButton) {
            (self.ivars().on_change)(Change::LaunchOnStartup(sender.state() == 1));
        }
        #[unsafe(method(toggleRecentRecordings:))]
        fn toggle_recent_recordings(&self, sender: &NSButton) {
            (self.ivars().on_change)(Change::KeepRecentRecordings(sender.state() == 1));
        }
        #[unsafe(method(showRecentRecordings:))]
        fn show_recent_recordings(&self, _sender: &NSButton) {
            (self.ivars().on_change)(Change::ShowRecentRecordings);
        }
    }
);

pub struct Settings {
    engine: Retained<NSPopUpButton>,
    engine_status: Retained<NSTextField>,
    saved_engine: Cell<SpeechProfile>,
    checkbox: Retained<NSButton>,
    startup: Retained<NSButton>,
    keep_recordings: Retained<NSButton>,
    show_recordings: Retained<NSButton>,
    sound_pack: Retained<NSPopUpButton>,
    microphone: Retained<NSPopUpButton>,
    input_status: Retained<NSTextField>,
    error: Retained<NSTextField>,
    action: Retained<SettingsAction>,
}

pub(crate) const HEIGHT: f64 = 560.0;
const PICKER_X: f64 = 222.0;
const PICKER_WIDTH: f64 = WIDTH - GUTTER - PICKER_X;
const PANEL_CONTROL_WIDTH: f64 = WIDTH - GUTTER - 18.0 - PANEL_TEXT_X;

fn speech_engine_status(
    selected: SpeechProfile,
    running: SpeechProfile,
    rust_metal_available: bool,
) -> &'static str {
    if selected == SpeechProfile::RustMetal && !rust_metal_available {
        "The Rust/Metal launcher is missing. Prepare the profile again."
    } else if selected != running {
        "Quit and reopen Nemo to use this engine."
    } else if selected != SpeechProfile::NemoFast {
        "Deprecated. Choose Nemo Fast for rolling dictation."
    } else {
        ""
    }
}

impl Settings {
    pub fn new(view: &NSView, config: &Config, on_change: impl Fn(Change) + 'static) -> Self {
        let mtm = view.mtm();
        let action = SettingsAction::alloc(mtm).set_ivars(Actions {
            on_change: Box::new(on_change),
            microphones: RefCell::default(),
        });
        let action: Retained<SettingsAction> = unsafe { msg_send![super(action), init] };
        page_heading(view, "Dictation settings");
        row_heading(
            view,
            438.0,
            "Speech engine",
            Topic::Engine,
            PICKER_X - ROW_TEXT_X,
        );
        let engine = NSPopUpButton::new(mtm);
        engine.setFrame(frame(PICKER_X, 449.0, PICKER_WIDTH, 30.0));
        engine.setAccessibilityLabel(Some(&NSString::from_str("Speech engine")));
        engine.setAutoenablesItems(false);
        for profile in SpeechProfile::ALL {
            engine.addItemWithTitle(&NSString::from_str(profile.settings_title()));
        }
        unsafe {
            engine.setTarget(Some(&action));
            engine.setAction(Some(sel!(selectSpeechEngine:)));
        }
        view.addSubview(&engine);
        let engine_status = row_detail(view, frame(ROW_TEXT_X, 424.0, CONTENT - 46.0, 20.0), "");
        row_heading(
            view,
            369.0,
            "Microphone",
            Topic::Microphone,
            PICKER_X - ROW_TEXT_X,
        );
        let microphone = NSPopUpButton::new(mtm);
        microphone.setFrame(frame(PICKER_X, 380.0, PICKER_WIDTH, 30.0));
        microphone.setAccessibilityLabel(Some(&NSString::from_str("Preferred microphone")));
        unsafe {
            microphone.setTarget(Some(&action));
            microphone.setAction(Some(sel!(selectMicrophone:)));
        }
        view.addSubview(&microphone);
        let input_status = row_detail(
            view,
            frame(ROW_TEXT_X, 344.0, CONTENT - 46.0, 30.0),
            "Checking microphones…",
        );

        card(view, mtm, frame(GUTTER, 191.0, CONTENT, 137.0));
        panel_heading(view, 292.0, "Sounds", Topic::Sounds);
        let sound_pack = NSPopUpButton::new(mtm);
        sound_pack.setFrame(frame(PANEL_TEXT_X, 249.0, PANEL_CONTROL_WIDTH, 30.0));
        sound_pack.setAccessibilityLabel(Some(&NSString::from_str("Sound pack")));
        for pack in SoundPack::ALL {
            sound_pack.addItemWithTitle(&NSString::from_str(pack.label()));
        }
        unsafe {
            sound_pack.setTarget(Some(&action));
            sound_pack.setAction(Some(sel!(selectSoundPack:)));
        }
        view.addSubview(&sound_pack);
        let preview_width = (PANEL_CONTROL_WIDTH - 16.0) / 3.0;
        for (index, (title, selector)) in [
            ("Play start", sel!(previewStart:)),
            ("Play stop", sel!(previewStop:)),
            ("Play finish", sel!(previewComplete:)),
        ]
        .into_iter()
        .enumerate()
        {
            let preview = unsafe {
                NSButton::buttonWithTitle_target_action(
                    &NSString::from_str(title),
                    Some(&action),
                    Some(selector),
                    mtm,
                )
            };
            let x = PANEL_TEXT_X + index as f64 * (preview_width + 8.0);
            preview.setFrame(frame(x, 207.0, preview_width, 30.0));
            view.addSubview(&preview);
        }

        row_heading(view, 141.0, "General", Topic::General, CONTENT - 46.0);
        // The target is retained for the window's lifetime and implements this selector.
        let checkbox = unsafe {
            NSButton::checkboxWithTitle_target_action(
                &NSString::from_str("Remove trailing period"),
                Some(&action),
                Some(sel!(togglePeriod:)),
                mtm,
            )
        };
        checkbox.setState(isize::from(config.remove_trailing_period));
        checkbox.setFrame(frame(ROW_TEXT_X, 122.0, CONTENT - 46.0, 28.0));
        view.addSubview(&checkbox);
        let startup = unsafe {
            NSButton::checkboxWithTitle_target_action(
                &NSString::from_str("Launch on startup"),
                Some(&action),
                Some(sel!(toggleStartup:)),
                mtm,
            )
        };
        startup.setFrame(frame(ROW_TEXT_X, 93.0, CONTENT - 46.0, 28.0));
        startup.setEnabled(crate::startup::available());
        if !crate::startup::available() {
            startup.setToolTip(Some(&NSString::from_str(
                "Open Nemo.app to change launch on startup.",
            )));
        }
        view.addSubview(&startup);
        let keep_recordings = unsafe {
            NSButton::checkboxWithTitle_target_action(
                &NSString::from_str("Keep recent recordings"),
                Some(&action),
                Some(sel!(toggleRecentRecordings:)),
                mtm,
            )
        };
        keep_recordings.setFrame(frame(ROW_TEXT_X, 64.0, 264.0, 28.0));
        view.addSubview(&keep_recordings);
        let show_recordings = unsafe {
            NSButton::buttonWithTitle_target_action(
                &NSString::from_str("Show in Finder"),
                Some(&action),
                Some(sel!(showRecentRecordings:)),
                mtm,
            )
        };
        show_recordings.setFrame(frame(WIDTH - GUTTER - 128.0, 63.0, 128.0, 30.0));
        view.addSubview(&show_recordings);
        row_detail(
            view,
            frame(ROW_TEXT_X + 20.0, 43.0, CONTENT - 66.0, 18.0),
            "Save the last 10 delivered recordings in a temporary folder.",
        );
        let error = label(
            view,
            mtm,
            "",
            frame(GUTTER + 18.0, 6.0, CONTENT - 36.0, 32.0),
            12.0,
            Font::Body,
        );
        error.setTextColor(Some(&NSColor::systemOrangeColor()));
        let settings = Self {
            engine,
            engine_status,
            saved_engine: Cell::new(config.speech_profile()),
            checkbox,
            startup,
            keep_recordings,
            show_recordings,
            sound_pack,
            microphone,
            input_status,
            error,
            action,
        };
        settings.set_sound_pack(config.sound_pack);
        settings.set_keep_recent_recordings(config.keep_recent_recordings);
        settings.set_engine_choice(config, config.speech_profile());
        settings.refresh_startup();
        settings
    }

    pub fn set_inputs(
        &self,
        inputs: &Inputs,
        selected: Option<&Microphone>,
        active: Option<&Microphone>,
        busy: bool,
    ) {
        let choices = MicrophoneChoice::list(inputs, selected);
        if *self.action.ivars().microphones.borrow() != choices {
            self.microphone.removeAllItems();
            let mut titles = std::collections::HashSet::new();
            for choice in &choices {
                let title = choice.title();
                let mut unique = title.clone();
                let mut suffix = 2;
                while !titles.insert(unique.clone()) {
                    unique = format!("{title} ({suffix})");
                    suffix += 1;
                }
                self.microphone
                    .addItemWithTitle(&NSString::from_str(&unique));
            }
            *self.action.ivars().microphones.borrow_mut() = choices;
        }
        let index = self
            .action
            .ivars()
            .microphones
            .borrow()
            .iter()
            .position(|choice| choice.microphone().map(|d| &d.id) == selected.map(|d| &d.id))
            .unwrap_or(0);
        self.microphone.selectItemAtIndex(index as isize);
        self.microphone.setEnabled(!busy);
        let message = if let Some(active) = active {
            format!("Recording: {}", active.name)
        } else {
            match inputs.resolve(selected) {
                Some(device) => format!("Input: {}", device.name),
                None => "No microphone available. Connect one or choose an input above.".into(),
            }
        };
        let message = NSString::from_str(&message);
        self.input_status.setStringValue(&message);
        self.input_status.setToolTip(Some(&message));
    }

    pub fn prepare_to_show(&self) {
        self.set_error("");
        self.refresh_startup();
    }

    pub fn set_engine_choice(&self, saved: &Config, running: SpeechProfile) {
        let selected = saved.speech_profile();
        let rust_metal_available = saved.rust_metal_available();
        if let Some(item) = self.engine.itemWithTitle(&NSString::from_str(
            SpeechProfile::RustMetal.settings_title(),
        )) {
            item.setEnabled(rust_metal_available);
        }
        if let Some(item) = self.engine.itemWithTitle(&NSString::from_str(
            SpeechProfile::NemoFast.settings_title(),
        )) {
            item.setEnabled(
                saved.nemo_fast_runtime.is_none() || saved.check_registered_fast().is_ok(),
            );
        }
        self.saved_engine.set(selected);
        self.restore_engine_choice();
        let message = if selected == SpeechProfile::NemoFast
            && saved.nemo_fast_runtime.is_some()
            && saved.check_registered_fast().is_err()
        {
            "Nemo Fast is unavailable. Check the registered launcher and weights."
        } else if selected == SpeechProfile::NemoFast
            && selected == running
            && saved.check_assets().is_err()
        {
            "Open Setup & Repair to prepare Nemo Fast."
        } else {
            speech_engine_status(selected, running, rust_metal_available)
        };
        self.engine_status
            .setStringValue(&NSString::from_str(message));
    }

    pub fn restore_engine_choice(&self) {
        let index = SpeechProfile::ALL
            .iter()
            .position(|profile| *profile == self.saved_engine.get())
            .unwrap();
        self.engine.selectItemAtIndex(index as isize);
    }

    pub fn set_remove_trailing_period(&self, enabled: bool) {
        self.checkbox.setState(isize::from(enabled));
    }

    pub fn set_keep_recent_recordings(&self, enabled: bool) {
        self.keep_recordings.setState(isize::from(enabled));
        self.show_recordings.setHidden(!enabled);
    }

    pub fn open_recordings_folder(&self) -> anyhow::Result<()> {
        let directory = crate::replay_capture::directory()?;
        let url = NSURL::from_directory_path(directory)
            .ok_or_else(|| anyhow::anyhow!("Could not locate the recordings folder"))?;
        anyhow::ensure!(
            NSWorkspace::sharedWorkspace().openURL(&url),
            "Finder could not open the recordings folder"
        );
        Ok(())
    }

    pub fn set_sound_pack(&self, pack: SoundPack) {
        let index = SoundPack::ALL
            .iter()
            .position(|item| *item == pack)
            .unwrap();
        self.sound_pack.selectItemAtIndex(index as isize);
    }

    pub fn refresh_startup(&self) {
        use objc2_service_management::SMAppServiceStatus;
        let status = crate::startup::status();
        self.startup.setState(match status {
            SMAppServiceStatus::Enabled => 1,
            SMAppServiceStatus::RequiresApproval => -1,
            _ => 0,
        });
        let message = self.error.stringValue().to_string();
        if message.is_empty() || message == "Approve Nemo in Login Items." {
            self.set_error(if status == SMAppServiceStatus::RequiresApproval {
                "Approve Nemo in Login Items."
            } else {
                ""
            });
        }
    }

    pub fn set_error(&self, message: &str) {
        self.error.setStringValue(&NSString::from_str(message));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_status_distinguishes_pending_selection_and_missing_rust_metal_assets() {
        use SpeechProfile::{MlxAudio, RustMetal};

        assert_eq!(
            speech_engine_status(RustMetal, MlxAudio, true),
            "Quit and reopen Nemo to use this engine."
        );
        assert_eq!(
            speech_engine_status(SpeechProfile::NemoFast, SpeechProfile::NemoFast, false),
            ""
        );
        assert_eq!(
            speech_engine_status(MlxAudio, MlxAudio, false),
            "Deprecated. Choose Nemo Fast for rolling dictation."
        );
        assert_eq!(
            speech_engine_status(RustMetal, RustMetal, false),
            "The Rust/Metal launcher is missing. Prepare the profile again."
        );
    }

    #[test]
    fn preferred_microphone_label_refreshes_when_the_last_device_disconnects_and_returns() {
        let preferred = Microphone {
            id: "usb".into(),
            name: "USB microphone".into(),
        };
        let mut inputs = Inputs::default();
        inputs.devices.push(preferred.clone());
        let connected = MicrophoneChoice::list(&inputs, Some(&preferred));
        inputs.devices.clear();
        let disconnected = MicrophoneChoice::list(&inputs, Some(&preferred));
        assert!(connected != disconnected);
        assert_eq!(connected[1].title(), "USB microphone");
        assert_eq!(disconnected[1].title(), "USB microphone (disconnected)");
        assert_eq!(disconnected[1].microphone(), Some(&preferred));
        inputs.devices.push(preferred.clone());
        assert!(MicrophoneChoice::list(&inputs, Some(&preferred)) == connected);
    }
}

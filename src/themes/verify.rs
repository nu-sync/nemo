use super::*;

pub(crate) fn verify(
    events: &tao::event_loop::EventLoopWindowTarget<()>,
    output: &std::path::Path,
) -> anyhow::Result<()> {
    use crate::{
        config::Config,
        indicator::snapshot,
        preferences::{Pane, Preferences},
    };
    use anyhow::{Context, ensure};
    use objc2_app_kit::{
        NSAppearance, NSAppearanceCustomization, NSAppearanceNameAqua, NSAppearanceNameDarkAqua,
    };
    let preferences = Preferences::new(events, |_| {})?;
    let _settings = crate::settings::Settings::new(
        &preferences.content(Pane::Settings),
        &Config::default(),
        |_| {},
    );
    let setup = crate::setup::Setup::new(preferences.content(Pane::Setup), |_| {});
    let config = Config::default();
    setup.render(
        &crate::readiness::Readiness::checking(&config.hotkey),
        crate::permissions::Snapshot {
            accessibility: true,
            microphone: crate::permissions::Microphone::Authorized,
        },
        &config,
        None,
        crate::setup::Status {
            runtime: crate::setup::RuntimePreparation::Ready,
            operation: "",
            download: None,
            testing_dictation: false,
        },
    );
    setup.set_update_state(false, "");
    let page = preferences.content(Pane::Themes);
    let window = page.window().context("Missing preferences window")?;
    let content = window
        .contentView()
        .context("Missing preferences content")?;
    let (send, receive) = std::sync::mpsc::channel();
    let mut pane = Themes::new(&page, Theme::default(), move |change| {
        let _ = send.send(change);
    });
    for (name, appearance) in [
        ("light", unsafe { NSAppearanceNameAqua }),
        ("dark", unsafe { NSAppearanceNameDarkAqua }),
    ] {
        window.setAppearance(NSAppearance::appearanceNamed(appearance).as_deref());
        for (section, id) in [
            (Pane::Settings, "settings"),
            (Pane::Setup, "setup"),
            (Pane::Themes, "themes"),
        ] {
            preferences.select(section);
            snapshot(&content, &output.join(format!("{id}-{name}.png")))?;
        }
    }
    pane.play(true);
    ensure!(pane.sample.animate().is_some(), "Sample did not start");
    pane.play(false);
    ensure!(
        pane.sample.animate().is_none(),
        "Stopped sample kept animating"
    );
    let apply = |pane: &mut Themes| -> anyhow::Result<Theme> {
        let Change::Save(theme) = receive.try_recv()? else {
            anyhow::bail!("Expected theme edit")
        };
        let saved: Config = toml::from_str(&toml::to_string(&Config {
            theme,
            ..Default::default()
        })?)?;
        ensure!(saved.theme == theme, "Theme did not round-trip");
        pane.show(saved.theme, false);
        Ok(theme)
    };
    let choose = |pane: &mut Themes, field: usize, i: usize| -> anyhow::Result<Theme> {
        let picker = &pane.menus[field];
        picker.selectItemAtIndex(i as isize);
        unsafe {
            picker.sendAction_to(picker.action(), picker.target().as_deref());
        }
        let theme = apply(pane)?;
        ensure!(
            pane.menus[field].indexOfSelectedItem() == i as isize,
            "Choice reverted"
        );
        Ok(theme)
    };
    for (i, preset) in Preset::ALL.iter().enumerate() {
        ensure!(choose(&mut pane, 0, i)?.preset == *preset, "Wrong preset");
        snapshot(
            &content,
            &output.join(format!("preset-{}.png", preset.title())),
        )?;
    }
    for field in 1..pane.menus.len() {
        for i in 0..pane.menus[field].numberOfItems() {
            choose(&mut pane, field, i as usize)?;
        }
    }
    unsafe {
        pane.fade.performClick(None);
    }
    ensure!(
        apply(&mut pane)?.instant_text,
        "Fade checkbox did not change"
    );
    snapshot(&content, &output.join("custom.png"))?;
    unsafe {
        pane.reset.performClick(None);
    }
    let reset = apply(&mut pane)?;
    ensure!(
        reset.style() == Preset::Snow.style() && reset.instant_text,
        "Reset lost motion preference or left overrides"
    );
    Ok(())
}

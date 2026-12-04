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
    ensure!(
        pane.position.selectedSegment() == index(Position::ALL, Position::Bottom)
            && pane.bar_size.selectedSegment() == index(BarSize::ALL, BarSize::Medium)
            && pane.opacity.minValue() == 25.
            && pane.opacity.maxValue() == 100.
            && pane.opacity.doubleValue() == 100.,
        "Wrong recording appearance defaults"
    );
    for size in [BarSize::Large, BarSize::Medium, BarSize::Small] {
        pane.bar_size.setSelectedSegment(index(BarSize::ALL, size));
        unsafe {
            pane.bar_size
                .sendAction_to(pane.bar_size.action(), pane.bar_size.target().as_deref());
        }
        let theme = apply(&mut pane)?;
        let sample = pane.sample.view();
        ensure!(
            theme.bar_size == size
                && sample.frame().size.width == CONTENT * size.scale()
                && sample.frame().origin.x + sample.frame().size.width / 2. == WIDTH / 2.,
            "Bar size did not round-trip or center the preview"
        );
        snapshot(sample, &output.join(format!("bar-{}.png", size.title())))?;
        snapshot(
            &content,
            &output.join(format!("themes-{}.png", size.title())),
        )?;
    }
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
    pane.position
        .setSelectedSegment(index(Position::ALL, Position::Top));
    unsafe {
        pane.position
            .sendAction_to(pane.position.action(), pane.position.target().as_deref());
    }
    ensure!(
        apply(&mut pane)?.position == Position::Top,
        "Top did not save"
    );
    let update_opacity = |pane: &Themes, percent: f64| {
        pane.opacity.setDoubleValue(percent);
        unsafe {
            pane.opacity
                .sendAction_to(pane.opacity.action(), pane.opacity.target().as_deref());
        }
    };
    // Exercise continuous slider actions without sending system mouse events.
    pane.opacity.ivars().set(true);
    update_opacity(&pane, 63.2);
    ensure!(
        pane.sample.view().alphaValue() == 0.63
            && pane.target.ivars().percent.stringValue().to_string() == "63%"
            && receive.try_recv().is_err(),
        "Dragging should preview the rounded percentage without saving"
    );
    pane.opacity.ivars().set(false);
    for percent in [25, 100, 65] {
        update_opacity(&pane, f64::from(percent));
        let theme = apply(&mut pane)?;
        ensure!(
            theme.opacity_percent == percent
                && pane.sample.view().alphaValue() == theme.alpha()
                && pane.target.ivars().percent.stringValue().to_string() == format!("{percent}%"),
            "Opacity did not round-trip through the slider and preview"
        );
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
        reset.style() == Preset::Snow.style()
            && reset.instant_text
            && reset.bar_size == BarSize::Small
            && reset.position == Position::Top
            && reset.opacity_percent == 65,
        "Reset lost recording preferences or left overrides"
    );
    let midnight = choose(&mut pane, 0, 0)?;
    ensure!(
        midnight.position == Position::Top
            && midnight.opacity_percent == 65
            && midnight.bar_size == BarSize::Small,
        "Changing presets lost recording preferences"
    );
    snapshot(&content, &output.join("themes-top.png"))?;
    pane.show(Theme::default(), true);
    ensure!(
        pane.opacity.doubleValue() == 100.
            && pane.bar_size.selectedSegment() == index(BarSize::ALL, BarSize::Medium)
            && pane.sample.view().alphaValue() == 1.
            && pane.position.selectedSegment() == index(Position::ALL, Position::Bottom),
        "Failed save did not restore the recording appearance"
    );
    // Render all three native samples at the same scale for the documentation.
    window.setAppearance(NSAppearance::appearanceNamed(unsafe { NSAppearanceNameAqua }).as_deref());
    let mtm = page.mtm();
    let comparison = NSView::initWithFrame(NSView::alloc(mtm), frame(0., 0., WIDTH, 518.));
    page.addSubview(&comparison);
    background(&comparison, mtm);
    let mut y = comparison.bounds().size.height - 20.;
    for &bar_size in BarSize::ALL {
        let mut sample = Sample::new(&comparison, || {});
        sample.show(
            Theme {
                bar_size,
                ..Default::default()
            },
            false,
        );
        let mut rect = sample.view().frame();
        label(
            &comparison,
            mtm,
            bar_size.title(),
            frame(GUTTER, y - 21., 78., 21.),
            15.,
            Font::Heading,
        );
        label(
            &comparison,
            mtm,
            &format!("{} pt wide", rect.size.width),
            frame(GUTTER + 84., y - 21., 160., 20.),
            13.,
            Font::Body,
        );
        rect.origin.y = y - 28. - rect.size.height;
        sample.view().setFrame(rect);
        y = rect.origin.y - 24.;
    }
    snapshot(&comparison, &output.join("recording-sizes.png"))?;
    Ok(())
}

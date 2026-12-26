//! reims-ctl's desktop interface: a window for what `reims-ctl` does, on Linux, macOS and Windows.
//!
//! - [`app`] is what the window holds and what each event does to it (iced's update);
//! - [`view`] draws it: a few plain questions first, and every option one switch away;
//! - [`widget`], [`popup`], [`tip`] and [`theme`] are its buttons, its context menu, the words
//!   behind a "?" and its colours.
//!
//! It is drawn on the CPU, and only where something changed: iced draws again for an event that a
//! widget or [`app::App::update`] takes, and the session's thread sleeps where nothing happens
//! (reims_ctl::desktop).

pub mod app;
#[cfg(test)]
mod drawing;
pub mod icon;
#[cfg(any(test, feature = "shots"))]
pub mod pages;
pub mod popup;
#[cfg(target_os = "macos")]
mod quit;
mod reveal;
pub mod theme;
pub mod tip;
pub mod view;
pub mod widget;

/// Opens the window, and returns once it closed. With `vm`, it starts the VM of that name, as the
/// VM's shortcut does, and the window opens only where that needs the person ([`app::Launch`]).
pub fn run(vm: Option<String>) -> iced::Result {
    let boot = move || app::App::new(vm.clone());
    // A daemon has no window until the App opens one.
    let mut start = iced::daemon(boot, app::App::update, shown)
        .title(|app: &app::App, _| app.title())
        // Given a theme, macOS and Windows no longer tell the window of the system's: there iced
        // picks its own light or dark one by it, which the colours here follow ([`theme::tones`]).
        .theme(|app: &app::App, _| cfg!(target_os = "linux").then(|| app.theme()))
        .style(|_, theme| iced::theme::Style {
            background_color: theme::tones(theme).page,
            text_color: theme::tones(theme).text,
        })
        .subscription(app::App::subscription)
        .default_font(theme::SANS);
    for font in theme::FONTS {
        start = start.font(font);
    }
    start.run()
}

/// What the window shows: the App opens one at the most.
fn shown(app: &app::App, _: iced::window::Id) -> iced::Element<'_, app::Message> {
    app.view()
}

fn window() -> iced::window::Settings {
    iced::window::Settings {
        // The App asks first.
        exit_on_close_request: false,
        size: app::WINDOW,
        // Where the system leaves it to the program; a screen too small for it it then fills.
        position: iced::window::Position::Centered,
        min_size: Some(iced::Size::new(780.0, 540.0)),
        icon: icon::window(),
        #[cfg(target_os = "linux")]
        platform_specific: iced::window::settings::PlatformSpecific {
            // Its desktop entry's name, by which a desktop finds its icon.
            application_id: "reims-ctl-gui".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

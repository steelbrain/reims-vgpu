//! reims-ctl's desktop interface: a window for what `reims-ctl` does, on Linux, macOS and Windows.
//!
//! - [`app`] is what the window holds and what each event does to it (iced's update);
//! - [`view`] draws it: a few plain questions first, and every option one switch away;
//! - [`widget`] and [`theme`] are its buttons and colours.
//!
//! It is drawn on the CPU, and only where something changed: iced draws again for an event that a
//! widget or [`app::App::update`] takes, and the session's thread sleeps where nothing happens
//! (reims_ctl::desktop).

pub mod app;
mod commands;
pub mod icon;
#[cfg(any(test, feature = "shots"))]
pub mod pages;
#[cfg(target_os = "macos")]
mod quit;
mod reveal;
pub mod theme;
pub mod view;
pub mod widget;

/// Opens the window, and returns once it closed.
pub fn run() -> iced::Result {
    let mut start = iced::application(app::App::new, app::App::update, app::App::view)
        .title(app::App::title)
        // Given a theme, macOS and Windows no longer tell the window of the system's: there iced
        // picks its own light or dark one by it, which the colours here follow ([`theme::tones`]).
        .theme(|app: &app::App| cfg!(target_os = "linux").then(|| app.theme()))
        .style(|_, theme| iced::theme::Style {
            background_color: theme::tones(theme).page,
            text_color: theme::tones(theme).text,
        })
        .subscription(app::App::subscription)
        .default_font(theme::SANS)
        .window(window())
        .exit_on_close_request(false);
    for font in theme::FONTS {
        start = start.font(font);
    }
    start.run()
}

fn window() -> iced::window::Settings {
    iced::window::Settings {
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

//! The interface's colours, after the icon's: its navy, its off-white and its orange, which is the
//! one accent. A light and a dark set, by the system's setting.

use iced::theme::{Mode, Palette};
use iced::widget::{container, pick_list, progress_bar, scrollable, text_editor, text_input};
use iced::{Background, Border, Color, Font, Shadow, Theme, border, color, font};

/// The interface's text.
pub const SANS: Font = Font::with_name("IBM Plex Sans");
/// Its headings and labels.
pub const STRONG: Font = Font {
    weight: font::Weight::Semibold,
    ..SANS
};
/// Commands, logs and paths.
pub const MONO: Font = Font::with_name("IBM Plex Mono");

/// The fonts, which the program carries: a computer may have none. A character they lack is drawn
/// from the computer's own.
pub const FONTS: [&[u8]; 3] = [
    include_bytes!("../fonts/IBMPlexSans-Regular.ttf"),
    include_bytes!("../fonts/IBMPlexSans-SemiBold.ttf"),
    include_bytes!("../fonts/IBMPlexMono-Regular.ttf"),
];

/// Has a test's texts measured in [`FONTS`], not in what the system has in their place. Every test
/// of a process shares one set of fonts, which so stays the same from its first page on.
#[cfg(test)]
pub fn load_fonts() {
    static LOADED: std::sync::Once = std::sync::Once::new();
    LOADED.call_once(|| {
        let settings = iced::Settings {
            fonts: FONTS.map(Into::into).to_vec(),
            ..iced::Settings::default()
        };
        let none = iced::widget::Space::new();
        let _: iced_test::Simulator<'_, ()> =
            iced_test::Simulator::with_size(settings, iced::Size::new(1.0, 1.0), none);
    });
}

/// A set of colours.
#[derive(Debug)]
pub struct Tones {
    pub page: Color,
    pub side: Color,
    /// What lies on the page: a card, a field.
    pub raised: Color,
    /// Under the pointer.
    pub hover: Color,
    /// Under the pointer on what is [`Tones::raised`].
    pub lit: Color,
    pub line: Color,
    pub text: Color,
    pub quiet: Color,
    pub accent: Color,
    pub accent_hover: Color,
    pub on_accent: Color,
    /// The accent as text, or as a thin line, on the page.
    pub accent_text: Color,
    pub good: Color,
    pub warn: Color,
    pub bad: Color,
    /// How dark the shadow under a menu is, of 1.
    pub shadow: f32,
}

static DARK: Tones = Tones {
    page: color!(0x14172c),
    side: color!(0x0f1122),
    raised: color!(0x1d213c),
    hover: color!(0x282d4e),
    lit: color!(0x343b63),
    line: color!(0x30365a),
    text: color!(0xeceaf6),
    quiet: color!(0xa5a8c6),
    accent: color!(0xff7e4f),
    accent_hover: color!(0xff9670),
    on_accent: color!(0x12152b),
    accent_text: color!(0xff9670),
    good: color!(0x5fd39a),
    warn: color!(0xf2c14e),
    bad: color!(0xff8088),
    shadow: 0.5,
};

static LIGHT: Tones = Tones {
    page: color!(0xfaf9fd),
    side: color!(0xefedf6),
    raised: color!(0xffffff),
    hover: color!(0xe5e2f0),
    lit: color!(0xe5e2f0),
    line: color!(0xd5d2e3),
    text: color!(0x12152b),
    quiet: color!(0x5a5d7a),
    accent: color!(0xff7e4f),
    accent_hover: color!(0xf56a38),
    on_accent: color!(0x12152b),
    accent_text: color!(0xb23c0c),
    good: color!(0x137a4b),
    warn: color!(0x8a5a00),
    bad: color!(0xb3261e),
    shadow: 0.2,
};

/// The icon's navy, on which a VM's screen lies in both themes.
pub const SCREEN: Color = color!(0x12152b);

/// The theme of the system's `mode`; dark, as the icon is, where it has none.
pub fn of(mode: Mode) -> Theme {
    let (name, t) = match mode {
        Mode::Light => ("reims light", &LIGHT),
        Mode::Dark | Mode::None => ("reims dark", &DARK),
    };
    Theme::custom(
        name,
        Palette {
            background: t.page,
            text: t.text,
            primary: t.accent,
            success: t.good,
            warning: t.warn,
            danger: t.bad,
        },
    )
}

/// The colours of `theme`, one of [`of`]'s.
pub fn tones(theme: &Theme) -> &'static Tones {
    if theme.extended_palette().is_dark {
        &DARK
    } else {
        &LIGHT
    }
}

pub fn side(theme: &Theme) -> container::Style {
    container::Style {
        background: Some(tones(theme).side.into()),
        ..container::Style::default()
    }
}

pub fn card(theme: &Theme) -> container::Style {
    let t = tones(theme);
    container::Style {
        background: Some(t.raised.into()),
        border: border::rounded(10).width(1).color(t.line),
        ..container::Style::default()
    }
}

/// A card edged in `edge`'s colour, for what needs a look.
pub fn edged(edge: fn(&Tones) -> Color) -> impl Fn(&Theme) -> container::Style {
    move |theme| {
        let t = tones(theme);
        container::Style {
            background: Some(t.raised.into()),
            border: border::rounded(10).width(1).color(edge(t)),
            ..container::Style::default()
        }
    }
}

/// What lies behind an open question.
pub fn veil(_: &Theme) -> container::Style {
    container::Style {
        background: Some(Color::from_rgba8(8, 9, 20, 0.6).into()),
        ..container::Style::default()
    }
}

/// A line between two parts.
pub fn line(theme: &Theme) -> container::Style {
    container::Style {
        background: Some(tones(theme).line.into()),
        ..container::Style::default()
    }
}

fn field_border(t: &Tones, focused: bool, hovered: bool) -> Border {
    let (width, color) = match (focused, hovered) {
        (true, _) => (2, t.accent_text),
        (_, true) => (1, t.quiet),
        _ => (1, t.line),
    };
    border::rounded(8).width(width).color(color)
}

/// A field to type in; one that holds something `wrong` is edged so.
pub fn input(wrong: bool) -> impl Fn(&Theme, text_input::Status) -> text_input::Style {
    move |theme, status| {
        let t = tones(theme);
        let focused = matches!(status, text_input::Status::Focused { .. });
        let border = field_border(t, focused, status == text_input::Status::Hovered);
        text_input::Style {
            background: t.raised.into(),
            border: if wrong { border.color(t.bad) } else { border },
            icon: t.quiet,
            placeholder: if wrong { t.bad } else { t.quiet },
            value: t.text,
            selection: t.accent.scale_alpha(0.4),
        }
    }
}

pub fn editor(theme: &Theme, _: text_editor::Status) -> text_editor::Style {
    let t = tones(theme);
    text_editor::Style {
        background: t.raised.into(),
        border: border::rounded(10).width(1).color(t.line),
        placeholder: t.quiet,
        value: t.text,
        selection: t.accent.scale_alpha(0.4),
    }
}

pub fn pick(theme: &Theme, status: pick_list::Status) -> pick_list::Style {
    let t = tones(theme);
    pick_list::Style {
        text_color: t.text,
        placeholder_color: t.quiet,
        handle_color: t.quiet,
        background: t.raised.into(),
        border: field_border(
            t,
            matches!(status, pick_list::Status::Opened { .. }),
            status == pick_list::Status::Hovered,
        ),
    }
}

pub fn menu(theme: &Theme) -> iced::overlay::menu::Style {
    let t = tones(theme);
    iced::overlay::menu::Style {
        background: t.raised.into(),
        border: border::rounded(8).width(1).color(t.quiet),
        text_color: t.text,
        selected_text_color: t.text,
        selected_background: t.hover.into(),
        shadow: Shadow::default(),
    }
}

pub fn scroll(theme: &Theme, status: scrollable::Status) -> scrollable::Style {
    let t = tones(theme);
    let held = matches!(
        status,
        scrollable::Status::Hovered {
            is_vertical_scrollbar_hovered: true,
            ..
        } | scrollable::Status::Dragged { .. }
    );
    let rail = scrollable::Rail {
        background: None,
        border: Border::default(),
        scroller: scrollable::Scroller {
            background: if held { t.quiet } else { t.line }.into(),
            border: border::rounded(4),
        },
    };
    scrollable::Style {
        container: container::Style::default(),
        vertical_rail: rail,
        horizontal_rail: rail,
        gap: None,
        auto_scroll: scrollable::AutoScroll {
            background: t.raised.into(),
            border: border::rounded(100).width(1).color(t.line),
            shadow: Shadow::default(),
            icon: t.text,
        },
    }
}

pub fn progress(theme: &Theme) -> progress_bar::Style {
    let t = tones(theme);
    progress_bar::Style {
        background: Background::Color(t.hover),
        bar: Background::Color(t.accent),
        border: border::rounded(4),
    }
}

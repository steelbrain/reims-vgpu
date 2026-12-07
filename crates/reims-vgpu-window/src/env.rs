//! The `REIMS_VGPU_WINDOW_*` variables, read once per process. An unset or unparsable value is
//! the default.
//!
//! - `REIMS_VGPU_WINDOW_BORDERLESS`: `1`, `true`, `yes` or `on`, in any case, makes each
//!   window a borderless one that fills its screen. Default: titled windows.
//! - `REIMS_VGPU_WINDOW_LOCK_ASPECT`: the same switch values lock a titled window's aspect
//!   ratio to the guest mode. Default: freely resizable.
//! - `REIMS_VGPU_WINDOW_SCREENS`: a comma-separated list of host screen indices (spaces
//!   allowed): display i opens on the screen the list's i-th entry names. One bad entry unsets
//!   the whole list. Default: display i on screen i (`screens::pick_screen`).
//! - `REIMS_VGPU_WINDOW_REFRESH_RATE`: a refresh rate in hertz, above 0 and at most 1000, such
//!   as `60` or `59.94`: each window's display offers every size at that one rate alone, at most
//!   its screen's (reims-vgpu-graphics' `Screen::fixed_rate`), titled or borderless. Default: the
//!   screen's rates.
//! - `REIMS_VGPU_WINDOW_IMPL`: on macOS, `sdl`, in any case, opens SDL3's window (`sdl`) in
//!   place of AppKit's, in a build with the `macos-sdl` feature, on by default (one without it
//!   logs that, and opens AppKit's). Default: AppKit's. Linux has SDL3's alone, and reads no
//!   value.

use std::sync::OnceLock;

/// The borderless switch's variable.
pub const BORDERLESS_VAR: &str = "REIMS_VGPU_WINDOW_BORDERLESS";
/// The aspect ratio lock switch's variable.
pub const LOCK_ASPECT_VAR: &str = "REIMS_VGPU_WINDOW_LOCK_ASPECT";
/// The screen list's variable.
pub const SCREENS_VAR: &str = "REIMS_VGPU_WINDOW_SCREENS";
/// The window implementation's variable (macOS).
pub const IMPL_VAR: &str = "REIMS_VGPU_WINDOW_IMPL";
/// The set refresh rate's variable.
pub const REFRESH_RATE_VAR: &str = "REIMS_VGPU_WINDOW_REFRESH_RATE";
/// The highest refresh rate the variable takes, in hertz.
pub const REFRESH_RATE_MAX_HZ: f64 = 1000.0;
/// What the variables say.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Borderless windows that fill their screens.
    pub borderless: bool,
    /// Whether a titled window's resize keeps the guest mode's aspect ratio.
    pub lock_aspect: bool,
    /// The host screen of each display, by port; empty when unset.
    pub screens: Vec<usize>,
    /// Which window a display opens on macOS.
    pub window_impl: WindowImpl,
    /// The one refresh rate each display offers, in thousandths of a hertz; `None` when unset.
    pub refresh_mhz: Option<u32>,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            borderless: false,
            lock_aspect: false,
            screens: Vec::new(),
            window_impl: WindowImpl::AppKit,
            refresh_mhz: None,
        }
    }
}

/// Which window a display opens on macOS (`REIMS_VGPU_WINDOW_IMPL`). Linux has SDL3's alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindowImpl {
    /// AppKit's window, view and events (`shell`, `view`).
    #[default]
    AppKit,
    /// SDL3's window, over Cocoa, with the macOS extensions (`sdl`).
    Sdl,
}

/// The window implementation a value names: SDL3's for `sdl`, in any case and spaces aside, else
/// AppKit's.
pub fn parse_impl(value: Option<&str>) -> WindowImpl {
    match value {
        Some(value) if value.trim().eq_ignore_ascii_case("sdl") => WindowImpl::Sdl,
        _ => WindowImpl::AppKit,
    }
}

/// The settings the variables' values give, each `None` where unset.
pub fn parse(borderless: Option<&str>, screens: Option<&str>) -> Settings {
    Settings {
        borderless: borderless.is_some_and(parse_switch),
        screens: screens.and_then(parse_screens).unwrap_or_default(),
        ..Settings::default()
    }
}

/// Whether the aspect ratio lock switch is on.
pub fn parse_lock_aspect(value: Option<&str>) -> bool {
    value.is_some_and(parse_switch)
}

/// A refresh rate in hertz, spaces aside, in thousandths of a hertz: `None` for one that is not
/// a number above 0 and at most [`REFRESH_RATE_MAX_HZ`].
pub fn parse_refresh_rate(value: Option<&str>) -> Option<u32> {
    let hz = value?.trim().parse::<f64>().ok()?;
    if !(hz.is_finite() && hz > 0.0 && hz <= REFRESH_RATE_MAX_HZ) {
        return None;
    }
    #[expect(
        clippy::as_conversions,
        reason = "a rate above 0 and at most 1000 Hz, rounded to nearest: at most 1 000 000"
    )]
    let mhz = (hz * 1000.0).round() as u32;
    (mhz > 0).then_some(mhz)
}

/// Whether a switch's value turns it on.
fn parse_switch(value: &str) -> bool {
    let value = value.trim();
    ["1", "true", "yes", "on"]
        .iter()
        .any(|on| value.eq_ignore_ascii_case(on))
}

/// A list of screen indices, or `None` if any entry is not one.
fn parse_screens(value: &str) -> Option<Vec<usize>> {
    value
        .split(',')
        .map(|entry| entry.trim().parse::<usize>().ok())
        .collect()
}

/// The process's settings, read from its environment the first time they are asked for. A
/// value that is not UTF-8 counts as unset.
pub fn settings() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    SETTINGS.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        let (borderless, screens) = (var(BORDERLESS_VAR), var(SCREENS_VAR));
        Settings {
            lock_aspect: parse_lock_aspect(var(LOCK_ASPECT_VAR).as_deref()),
            window_impl: parse_impl(var(IMPL_VAR).as_deref()),
            refresh_mhz: parse_refresh_rate(var(REFRESH_RATE_VAR).as_deref()),
            ..parse(borderless.as_deref(), screens.as_deref())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unset or unparsable values are the defaults
    #[test]
    fn unset_or_unparsable_values_are_the_defaults() {
        assert_eq!(parse(None, None), Settings::default());
        assert_eq!(parse(Some("maybe"), Some("one,two")), Settings::default());
        assert_eq!(parse(Some(""), Some("")), Settings::default());
    }

    /// Borderless is on for 1, true, yes and on, in any case
    #[test]
    fn borderless_takes_the_usual_words() {
        for on in ["1", "true", "TRUE", "Yes", "on", "ON", " on "] {
            assert!(parse(Some(on), None).borderless, "{on:?}");
        }
        for off in ["0", "false", "no", "off", "2", "enabled", "y"] {
            assert!(!parse(Some(off), None).borderless, "{off:?}");
        }
    }

    #[test]
    fn aspect_lock_takes_the_usual_words_and_defaults_off() {
        for on in ["1", "true", "yes", "on", "TRUE", " Yes ", "\tON\n"] {
            assert!(parse_lock_aspect(Some(on)), "{on:?}");
        }
        for off in ["0", "false", "no", "off", "", " ", "maybe"] {
            assert!(!parse_lock_aspect(Some(off)), "{off:?}");
        }
        assert!(!parse_lock_aspect(None));
        assert!(!Settings::default().lock_aspect);
    }

    /// The screen list is comma-separated indices, spaces allowed; one bad entry unsets it
    #[test]
    fn the_screen_list_is_all_or_nothing() {
        assert_eq!(parse(None, Some("1,0")).screens, vec![1, 0]);
        assert_eq!(parse(None, Some(" 2 , 0,1 ")).screens, vec![2, 0, 1]);
        assert_eq!(parse(None, Some("3")).screens, vec![3]);
        for bad in ["1,,0", "1,0,", "1;0", "-1,0", "1,x", "1.5", ","] {
            assert_eq!(
                parse(None, Some(bad)).screens,
                Vec::<usize>::new(),
                "{bad:?}"
            );
        }
    }

    /// The refresh rate is a number of hertz above 0 and at most 1000, decimals and spaces
    /// allowed; anything else is unset
    #[test]
    fn the_refresh_rate_is_a_positive_number_of_hertz() {
        assert_eq!(parse_refresh_rate(Some("60")), Some(60_000));
        assert_eq!(parse_refresh_rate(Some(" 120 ")), Some(120_000));
        assert_eq!(parse_refresh_rate(Some("59.94")), Some(59_940));
        assert_eq!(parse_refresh_rate(Some("1000")), Some(1_000_000));
        assert_eq!(parse_refresh_rate(None), None);
        for bad in [
            "", "0", "-60", "0.0001", "1000.5", "nan", "inf", "60Hz", "sixty", "6O",
        ] {
            assert_eq!(parse_refresh_rate(Some(bad)), None, "{bad:?}");
        }
    }

    /// The window is AppKit's unless the variable names SDL3's
    #[test]
    fn the_window_is_appkits_unless_sdl_is_named() {
        for sdl in ["sdl", "SDL", " Sdl "] {
            assert_eq!(parse_impl(Some(sdl)), WindowImpl::Sdl, "{sdl:?}");
        }
        for other in ["", "appkit", "sdl3", "1", "cocoa"] {
            assert_eq!(parse_impl(Some(other)), WindowImpl::AppKit, "{other:?}");
        }
        assert_eq!(parse_impl(None), WindowImpl::AppKit);
    }

    /// The settings are read once and kept
    #[test]
    fn the_settings_are_read_once() {
        assert!(std::ptr::eq(settings(), settings()));
    }
}

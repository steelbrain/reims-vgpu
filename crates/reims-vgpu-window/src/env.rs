//! The `REIMS_VGPU_WINDOW_*` variables, read once per process. An unset or unparsable value is
//! the default.
//!
//! - `REIMS_VGPU_WINDOW_BORDERLESS`: `1`, `true`, `yes` or `on`, in any case, makes each
//!   window a borderless one that fills its screen. Default: titled windows.
//! - `REIMS_VGPU_WINDOW_SCREENS`: a comma-separated list of host screen indices (spaces
//!   allowed): display i opens on the screen the list's i-th entry names. One bad entry unsets
//!   the whole list. Default: display i on screen i (`screens::pick_screen`).
//! - `REIMS_VGPU_WINDOW_REFRESH_RATE`: a refresh rate in hertz, above 0 and at most 1000, such
//!   as `60` or `59.94`: each window's display offers every size at that one rate alone, at most
//!   its screen's (reims-vgpu-graphics' `Screen::fixed_rate`), titled or borderless. Default: the
//!   screen's rates.
//! - `REIMS_VGPU_WINDOW_HOST_DROP_URL`: `http://127.0.0.1:<port>/<path>` and nothing else (the
//!   literal loopback address, a port in 1..=65535): files dropped on a guest window are posted
//!   there (`crate::host_drop`). Any other value leaves host-drop off, logged once without the
//!   value. Default: off.
//! - `REIMS_VGPU_WINDOW_HOST_DROP_TOKEN`: the bearer token such a post carries; empty is none.
//!   Default: none.
//! - `REIMS_VGPU_WINDOW_DRAG_OUT_DIR`: the full path of a directory: on a Windows host, files a
//!   launcher stages there for a drag that leaves the guest go out as the host's own drag
//!   (`crate::drag_out`). A path that is not absolute leaves it off, and so does a host other
//!   than Windows, each logged once. Default: off.

use std::path::PathBuf;
use std::sync::OnceLock;

/// The borderless switch's variable.
pub const BORDERLESS_VAR: &str = "REIMS_VGPU_WINDOW_BORDERLESS";
/// The screen list's variable.
pub const SCREENS_VAR: &str = "REIMS_VGPU_WINDOW_SCREENS";
/// The set refresh rate's variable.
pub const REFRESH_RATE_VAR: &str = "REIMS_VGPU_WINDOW_REFRESH_RATE";
/// The highest refresh rate the variable takes, in hertz.
pub const REFRESH_RATE_MAX_HZ: f64 = 1000.0;
/// The host-drop endpoint's variable.
pub const HOST_DROP_URL_VAR: &str = "REIMS_VGPU_WINDOW_HOST_DROP_URL";
/// The host-drop post's bearer token's variable.
pub const HOST_DROP_TOKEN_VAR: &str = "REIMS_VGPU_WINDOW_HOST_DROP_TOKEN";
/// The live host-drag endpoint, for a window that offers a real drop target: `POST` enter/over/leave/drop events and reads the drop's effect.
pub const HOST_DRAG_URL_VAR: &str = "REIMS_VGPU_WINDOW_HOST_DRAG_URL";
/// The live host-drag post's bearer token.
pub const HOST_DRAG_TOKEN_VAR: &str = "REIMS_VGPU_WINDOW_HOST_DRAG_TOKEN";
/// The drag-out exchange's variable.
pub const DRAG_OUT_DIR_VAR: &str = "REIMS_VGPU_WINDOW_DRAG_OUT_DIR";

/// What the variables say.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    /// Borderless windows that fill their screens.
    pub borderless: bool,
    /// The host screen of each display, by port; empty when unset.
    pub screens: Vec<usize>,
    /// The one refresh rate each display offers, in thousandths of a hertz; `None` when unset.
    pub refresh_mhz: Option<u32>,
    /// Where files dropped on a guest window are posted, the loopback URL of
    /// `REIMS_VGPU_WINDOW_HOST_DROP_URL`; `None` (host-drop off) when unset, empty, or not that
    /// URL.
    pub host_drop_url: Option<String>,
    /// The bearer token such a post carries (`REIMS_VGPU_WINDOW_HOST_DROP_TOKEN`); `None` when
    /// unset or empty. Its `Debug` writes nothing ([`HostDropToken`]).
    pub host_drop_token: Option<HostDropToken>,
    /// Where live host-drag events go (`REIMS_VGPU_WINDOW_HOST_DRAG_URL`); `None` when unset or
    /// not a loopback URL.
    pub host_drag_url: Option<String>,
    /// The bearer token live host-drag events carry (`REIMS_VGPU_WINDOW_HOST_DRAG_TOKEN`).
    pub host_drag_token: Option<HostDropToken>,
    /// Where a launcher stages files dragged out of the guest, `REIMS_VGPU_WINDOW_DRAG_OUT_DIR`;
    /// `None` when unset, empty or not absolute, and on a host other than Windows.
    pub drag_out_dir: Option<PathBuf>,
}

/// A host-drop post's bearer token ([`HOST_DROP_TOKEN_VAR`]). Its `Debug` writes nothing, so no
/// `{:?}` of the settings ever shows the token.
#[derive(Clone, PartialEq, Eq)]
pub struct HostDropToken(String);

impl HostDropToken {
    /// The token, as the post's `Authorization` header carries it.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for HostDropToken {
    /// Nothing: the token is never written by a `{:?}`.
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Ok(())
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

/// The host-drop endpoint a value names, spaces aside: the value itself where it is the
/// loopback URL of [`HOST_DROP_URL_VAR`] ([`crate::host_drop::parse_host_drop_url`]), else
/// `None` — unset, empty, or any other value, which [`settings`] logs once without it.
fn host_drop_url(value: Option<&str>) -> Option<String> {
    let value = value?.trim();
    if value.is_empty() {
        return None;
    }
    crate::host_drop::parse_host_drop_url(value).map(|_| value.to_owned())
}

/// The bearer token a value gives, spaces aside: `None` where unset or empty, and where it
/// holds whitespace or a control (no such token can ride in a header).
fn host_drop_token(value: Option<&str>) -> Option<HostDropToken> {
    let token = value?.trim();
    if token.is_empty() || token.chars().any(|c| c.is_whitespace() || c.is_control()) {
        None
    } else {
        Some(HostDropToken(token.to_owned()))
    }
}

/// The drag-out exchange's directory a value names: `None` where unset, empty or not an absolute
/// path, and where the host's window has no drag of its own to give the files to (`supported`).
fn drag_out_dir(value: Option<&str>, supported: bool) -> Option<PathBuf> {
    let dir = PathBuf::from(value?);
    (supported && dir.is_absolute()).then_some(dir)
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
        let (drop_url, drop_token) = (var(HOST_DROP_URL_VAR), var(HOST_DROP_TOKEN_VAR));
        let (drag_url, drag_token) = (var(HOST_DRAG_URL_VAR), var(HOST_DRAG_TOKEN_VAR));
        let host_drop_endpoint = host_drop_url(drop_url.as_deref());
        let host_drag_endpoint = host_drop_url(drag_url.as_deref());
        // Read once, here: an unusable endpoint is logged once, and neither value is logged.
        if drop_url.as_deref().is_some_and(|v| !v.trim().is_empty()) && host_drop_endpoint.is_none() {
            log::warn!(
                "{HOST_DROP_URL_VAR} is not http://127.0.0.1:<port>/<path>: host-drop stays off"
            );
        }
        if drag_url.as_deref().is_some_and(|v| !v.trim().is_empty()) && host_drag_endpoint.is_none() {
            log::warn!(
                "{HOST_DRAG_URL_VAR} is not http://127.0.0.1:<port>/<path>: host-drag stays off"
            );
        }
        let drag_out = var(DRAG_OUT_DIR_VAR).filter(|value| !value.is_empty());
        let drag_out_dir = drag_out_dir(drag_out.as_deref(), cfg!(target_os = "windows"));
        if drag_out.is_some() && drag_out_dir.is_none() {
            log::warn!(
                "{DRAG_OUT_DIR_VAR} is not a full path on a Windows host: no file is dragged out of a window"
            );
        }
        Settings {
            drag_out_dir,
            refresh_mhz: parse_refresh_rate(var(REFRESH_RATE_VAR).as_deref()),
            host_drop_token: host_drop_token(drop_token.as_deref()),
            host_drop_url: host_drop_endpoint,
            host_drag_token: host_drop_token(drag_token.as_deref()),
            host_drag_url: host_drag_endpoint,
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

    /// The host-drop endpoint is the literal loopback URL, spaces aside; unset or empty is off
    #[test]
    fn the_host_drop_url_is_the_loopback_url_or_off() {
        assert_eq!(host_drop_url(None), None);
        assert_eq!(host_drop_url(Some("")), None);
        assert_eq!(host_drop_url(Some("  ")), None);
        assert_eq!(
            host_drop_url(Some(" http://127.0.0.1:7311/host-drop ")),
            Some("http://127.0.0.1:7311/host-drop".to_owned())
        );
        assert_eq!(
            host_drop_url(Some("https://127.0.0.1:7311/host-drop")),
            None
        );
        assert_eq!(host_drop_url(Some("http://localhost:7311/host-drop")), None);
    }

    /// The bearer token is the trimmed value; unset, empty, or holding whitespace is none
    #[test]
    fn the_host_drop_token_is_the_trimmed_value_or_none() {
        assert_eq!(host_drop_token(None), None);
        assert_eq!(host_drop_token(Some("")), None);
        assert_eq!(host_drop_token(Some("  ")), None);
        assert_eq!(
            host_drop_token(Some(" sekrit ")),
            Some(HostDropToken("sekrit".to_owned()))
        );
        assert_eq!(host_drop_token(Some("sek rit")), None);
        assert_eq!(host_drop_token(Some("sek\trit")), None);
    }

    /// The drag-out exchange is an absolute path, and off where the host has no drag for it
    #[test]
    fn the_drag_out_directory_is_a_full_path_or_off() {
        let full = std::env::temp_dir();
        let value = full.to_str();
        assert_eq!(drag_out_dir(value, true), Some(full.clone()));
        assert_eq!(drag_out_dir(value, false), None);
        for off in [None, Some(""), Some("staged"), Some("../staged")] {
            assert_eq!(drag_out_dir(off, true), None, "{off:?}");
        }
    }

    /// Every variable the window reads is named for the window: `REIMS_VGPU_WINDOW_*`
    #[test]
    fn every_variable_is_named_for_the_window() {
        for name in [
            BORDERLESS_VAR,
            SCREENS_VAR,
            REFRESH_RATE_VAR,
            HOST_DROP_URL_VAR,
            HOST_DROP_TOKEN_VAR,
            HOST_DRAG_URL_VAR,
            HOST_DRAG_TOKEN_VAR,
            DRAG_OUT_DIR_VAR,
        ] {
            assert!(name.starts_with("REIMS_VGPU_WINDOW_"), "{name}");
        }
        assert_eq!(HOST_DROP_URL_VAR, "REIMS_VGPU_WINDOW_HOST_DROP_URL");
        assert_eq!(HOST_DROP_TOKEN_VAR, "REIMS_VGPU_WINDOW_HOST_DROP_TOKEN");
        assert_eq!(HOST_DRAG_URL_VAR, "REIMS_VGPU_WINDOW_HOST_DRAG_URL");
        assert_eq!(HOST_DRAG_TOKEN_VAR, "REIMS_VGPU_WINDOW_HOST_DRAG_TOKEN");
    }

    /// The token never shows in a `{:?}` of the settings, nor of itself
    #[test]
    fn the_token_never_shows_in_debug() {
        let settings = Settings {
            host_drop_url: Some("http://127.0.0.1:7311/host-drop".to_owned()),
            host_drop_token: host_drop_token(Some("sekrit")),
            host_drag_url: Some("http://127.0.0.1:7311/host-drag".to_owned()),
            host_drag_token: host_drop_token(Some("drag-sekrit")),
            ..Settings::default()
        };
        assert_eq!(
            settings.host_drop_token.as_ref().map(HostDropToken::as_str),
            Some("sekrit")
        );
        assert_eq!(
            settings.host_drag_token.as_ref().map(HostDropToken::as_str),
            Some("drag-sekrit")
        );
        let printed = format!(
            "{settings:?} {:?} {:?}",
            settings.host_drop_token, settings.host_drag_token
        );
        assert!(!printed.contains("sekrit"), "{printed}");
        assert!(!printed.contains("drag-sekrit"), "{printed}");
        assert!(printed.contains("host_drop_token"), "{printed}");
        assert!(printed.contains("host_drag_token"), "{printed}");
    }

    /// The settings are read once and kept
    #[test]
    fn the_settings_are_read_once() {
        assert!(std::ptr::eq(settings(), settings()));
    }
}

//! What kind of keyboard the host has, ANSI, ISO or JIS, which QEMU's `usb-kbd` tells the guest in
//! its `layout`. macOS never takes it from a keyboard not made by Apple: at each login it asks, in
//! its Keyboard Setup Assistant, until a type is saved. So RgfxGate, one of the guest's kexts, saves
//! this one where none is (`guest/rgfxgate/src/rgfx_keyboard.h`).
//!
//! The kind decides two keys. An ISO keyboard has a key between left Shift and Z that an ANSI one
//! lacks, and macOS takes it and the key left of 1 the other way round on the two kinds.
//!
//! A Mac says which kind its keyboard is, and Windows whether it is Japanese. Otherwise the kind
//! is read off the keyboard layout the host is set to: ISO for the layouts of [`ISO`], JIS for
//! Japan's, and ANSI for the rest and where the host names none.

/// A keyboard's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Ansi,
    Iso,
    Jis,
}

impl Kind {
    /// `usb-kbd`'s `layout` for it.
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Ansi => "ansi",
            Kind::Iso => "iso",
            Kind::Jis => "jis",
        }
    }
}

/// The layouts whose key right of left Shift writes a character no other key writes, by
/// xkeyboard-config's names and symbols, of Europe, Latin America and Turkey, whose keyboards have
/// that key. Each with the language identifiers of Windows' layouts for it.
#[cfg_attr(target_os = "macos", allow(dead_code))]
const ISO: &[(&str, &[u16])] = &[
    ("al", &[0x041c]),
    ("at", &[0x0c07]),
    ("ba", &[0x141a, 0x201a]),
    ("be", &[0x080c, 0x0813]),
    ("br", &[0x0416]),
    ("ch", &[0x0807, 0x100c]),
    ("cz", &[0x0405]),
    ("de", &[0x0407]),
    ("dk", &[0x0406]),
    ("ee", &[0x0425]),
    ("es", &[0x040a, 0x0c0a]),
    ("fi", &[0x040b]),
    ("fo", &[0x0438]),
    ("fr", &[0x040c]),
    ("gb", &[0x0809, 0x0452]),
    ("gr", &[0x0408]),
    ("hr", &[0x041a]),
    ("hu", &[0x040e]),
    ("ie", &[0x1809]),
    ("is", &[0x040f]),
    ("it", &[0x0410]),
    ("latam", &[0x080a]),
    ("lt", &[0x0427]),
    ("me", &[]),
    ("mk", &[0x042f]),
    ("mt", &[0x043a]),
    ("nl", &[0x0413]),
    ("no", &[0x0414]),
    ("pt", &[0x0816]),
    ("rs", &[0x081a, 0x0c1a]),
    ("se", &[0x041d]),
    ("si", &[0x0424]),
    ("sk", &[0x041b]),
    ("tr", &[0x041f]),
];

/// The kind of the host's keyboard.
pub fn host() -> Kind {
    imp::kind()
}

#[cfg(target_os = "macos")]
mod imp {
    use super::Kind;

    #[link(name = "Carbon", kind = "framework")]
    unsafe extern "C" {
        /// The type of the keyboard last used, as HIToolbox tracks it.
        fn LMGetKbdType() -> u8;
        /// The physical layout of keyboard type `keyboard_type`: `'ANSI'`, `'ISO '` or `'JIS '`.
        fn KBGetLayoutType(keyboard_type: i16) -> u32;
    }

    pub fn kind() -> Kind {
        // SAFETY: both take and return plain integers, and read HIToolbox's own state.
        let layout = unsafe { KBGetLayoutType(i16::from(LMGetKbdType())) };
        match &layout.to_be_bytes() {
            b"ISO " => Kind::Iso,
            b"JIS " => Kind::Jis,
            _ => Kind::Ansi,
        }
    }
}

#[cfg(windows)]
mod imp {
    use super::Kind;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetKeyboardLayoutNameW, GetKeyboardType,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::KL_NAMELENGTH;

    /// `GetKeyboardType(0)`'s answer for a Japanese keyboard.
    const JAPANESE: i32 = 7;

    pub fn kind() -> Kind {
        // SAFETY: it takes and returns plain integers.
        if unsafe { GetKeyboardType(0) } == JAPANESE {
            return Kind::Jis;
        }
        let mut name = [0u16; KL_NAMELENGTH as usize];
        // SAFETY: `name` has the KL_NAMELENGTH characters it writes.
        if unsafe { GetKeyboardLayoutNameW(name.as_mut_ptr()) } == 0 {
            return Kind::Ansi;
        }
        super::of_windows_layout(&String::from_utf16_lossy(&name))
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod imp {
    use super::Kind;
    use std::process::Command;
    use std::time::Duration;

    /// By the layout systemd's `localectl` names, which reads it where each distribution keeps it.
    pub fn kind() -> Kind {
        let mut command = Command::new("localectl");
        command.arg("status").env("LC_ALL", "C");
        crate::ask::ask_within(&mut command, Duration::from_secs(2))
            .ok()
            .and_then(|o| super::layout_named(&String::from_utf8_lossy(&o.stdout)))
            .map_or(Kind::Ansi, |l| super::of_layout(&l))
    }
}

/// The kind of keyboard a layout is typed on, by xkeyboard-config's name for it.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn of_layout(name: &str) -> Kind {
    if name == "jp" {
        Kind::Jis
    } else if ISO.iter().any(|(n, _)| *n == name) {
        Kind::Iso
    } else {
        Kind::Ansi
    }
}

/// The kind of keyboard Windows' layout `name` is typed on, eight hexadecimal digits whose last four
/// are its language identifier.
#[cfg_attr(not(windows), allow(dead_code))]
fn of_windows_layout(name: &str) -> Kind {
    let digits = name.trim_end_matches('\0');
    let language = u32::from_str_radix(digits, 16).unwrap_or_default() as u16;
    if ISO.iter().any(|(_, ids)| ids.contains(&language)) {
        Kind::Iso
    } else {
        Kind::Ansi
    }
}

/// The first layout `localectl status` names, the one a session starts with.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn layout_named(status: &str) -> Option<String> {
    let line = |l: &str| Some(l.trim().strip_prefix("X11 Layout:")?.trim().to_string());
    let layouts = status.lines().find_map(line)?;
    layouts.split(',').next().map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host's keyboard has a kind, whatever the host says of it
    #[test]
    fn the_hosts_keyboard_has_a_kind() {
        assert!(["ansi", "iso", "jis"].contains(&host().as_str()));
    }

    /// A layout's name gives the kind it is typed on
    #[test]
    fn a_layout_gives_the_kind_it_is_typed_on() {
        for (name, kind) in [
            ("us", Kind::Ansi),
            ("pl", Kind::Ansi),
            ("(unset)", Kind::Ansi),
            ("", Kind::Ansi),
            ("de", Kind::Iso),
            ("gb", Kind::Iso),
            ("latam", Kind::Iso),
            ("jp", Kind::Jis),
        ] {
            assert_eq!(of_layout(name), kind, "{name}");
        }
    }

    /// Windows' layouts give theirs by language: United States-International is ANSI too
    #[test]
    fn a_windows_layout_gives_the_kind_it_is_typed_on() {
        for (name, kind) in [
            ("00000409\0", Kind::Ansi),
            ("00020409\0", Kind::Ansi),
            ("00000407\0", Kind::Iso),
            ("00000809\0", Kind::Iso),
            ("0001040E\0", Kind::Iso),
            ("", Kind::Ansi),
        ] {
            assert_eq!(of_windows_layout(name), kind, "{name}");
        }
    }

    /// The host's first layout is the one it names of several, and a host may name none
    #[test]
    fn localectl_names_the_first_layout() {
        for (status, layout) in [
            (
                "System Locale: LANG=en_US.UTF-8\n    VC Keymap: us\n   X11 Layout: de\n    X11 Model: pc105\n",
                Some("de"),
            ),
            ("   X11 Layout: fr,us\n X11 Variant: ,\n", Some("fr")),
            (
                "    VC Keymap: de\n   X11 Layout: (unset)\n",
                Some("(unset)"),
            ),
            ("System Locale: LANG=C.UTF-8\n    VC Keymap: n/a\n", None),
            ("", None),
        ] {
            assert_eq!(layout_named(status).as_deref(), layout, "{status}");
        }
    }
}

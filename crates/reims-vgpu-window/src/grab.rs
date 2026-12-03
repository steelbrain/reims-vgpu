//! The keyboard, the release chord and the pointer: who gets a key, when a window holds the
//! keyboard, and where the host's pointer may go.
//!
//! Every key goes to the guest while the window has the keyboard, ⌘ shortcuts included: on a PC
//! keyboard the guest's ⌘ is the host's Super (the Windows key on Windows), and paste, select
//! all, quit and close are the guest's. On Linux and Windows the window holds the keyboard grab
//! whenever it has the keyboard ([`Grab::holds_keyboard`]): the compositor's shortcuts inhibitor
//! on Wayland, an X keyboard grab under X11, a low-level keyboard hook on Windows, so the shell's
//! own shortcuts (Super alone, Super+V, Alt+Tab, Alt+F4) reach the guest too. The OS takes the
//! grab only while the window has the keyboard, and gives it back when it loses it. On macOS
//! AppKit hands the application every ⌘ chord the shell leaves, and the window takes each before
//! the menu does (`native/macos/input.rs`); the system's own (⌘Tab, ⌘Space, Mission Control, the
//! screenshot keys) stay the host's, as only an undocumented call turns them off. Win+L and
//! Ctrl+Alt+Del stay Windows' own: no hook sees them.
//!
//! Nothing holds the pointer: it goes where the person moves it, one click elsewhere leaves the
//! window, and the window can always be resized. The click that focuses the window is the
//! guest's, as any other. The pointer reaches the guest over the image alone, and outside it only
//! in a drag, so the drag ends in the guest ([`pointer_outside_image`]). A game's pointer lock
//! (`crate::game`) and a drag gone on onto another display (`crate::beyond`) hold it while they
//! last.
//!
//! The release chord, ⌃⌥⌘ pressed together (the same keys, named Ctrl+Alt+Super on Linux and
//! Ctrl+Alt+Win on Windows: [`chord_name`]), gives the shell its keys back until the window next
//! gains the keyboard ([`Grab::release`]), and ends a game's pointer lock. The title names it
//! while the grab or a lock holds ([`Grab::title_suffix`]).

use crate::keys::Modifiers;

/// The host's OS: whether its windows hold the keyboard grab, and its names for the release
/// chord's keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostOs {
    /// macOS: ⌃⌥⌘, and no grab (the module doc).
    MacOs,
    /// Linux: Ctrl+Alt+Super.
    Linux,
    /// Windows: Ctrl+Alt+Win. The Windows key is SDL's GUI key there, as Super is on Linux, the
    /// key the chord holds (`native/windows.rs`).
    Windows,
}

impl HostOs {
    /// Whether a window on this OS holds the keyboard grab while it has the keyboard: on Linux
    /// and Windows, where the shell's shortcuts would otherwise take the guest's ⌘ chords.
    pub fn grabs_the_keyboard(self) -> bool {
        self != HostOs::MacOs
    }
}

/// The release chord in the names `host` gives its keys.
pub fn chord_name(host: HostOs) -> &'static str {
    match host {
        HostOs::MacOs => "\u{2303}\u{2325}\u{2318}",
        HostOs::Linux => "Ctrl+Alt+Super",
        HostOs::Windows => "Ctrl+Alt+Win",
    }
}

/// What the title says on `host` while the keyboard grab holds (`keyboard`), a game's pointer
/// lock holds (`pointer`), or both: the release chord, and what it lets go. Nothing while
/// neither holds.
///
/// Every suffix is ASCII on Linux and Windows, as the window's title before it is
/// (`handle::title`): SDL sets an X11 window's `WM_NAME` through `XmbTextListToTextProperty`, in
/// the process's locale, which is C under QEMU, so a character past ASCII, an em dash among them,
/// reaches the window manager as other bytes, or, where the locale has no such character, SDL
/// sets neither `WM_NAME` nor `_NET_WM_NAME`. macOS's ⌃⌥⌘ stay: AppKit, and SDL's window on
/// macOS, take the title as UTF-8.
pub fn held_suffix(host: HostOs, keyboard: bool, pointer: bool) -> &'static str {
    match (host, keyboard, pointer) {
        (_, false, false) => "",
        (HostOs::MacOs, true, false) => " - press \u{2303}\u{2325}\u{2318} to release the keyboard",
        (HostOs::MacOs, false, true) => " - press \u{2303}\u{2325}\u{2318} to release the pointer",
        (HostOs::MacOs, true, true) => {
            " - press \u{2303}\u{2325}\u{2318} to release the keyboard and pointer"
        }
        (HostOs::Linux, true, false) => " - press Ctrl+Alt+Super to release the keyboard",
        (HostOs::Linux, false, true) => " - press Ctrl+Alt+Super to release the pointer",
        (HostOs::Linux, true, true) => {
            " - press Ctrl+Alt+Super to release the keyboard and pointer"
        }
        (HostOs::Windows, true, false) => " - press Ctrl+Alt+Win to release the keyboard",
        (HostOs::Windows, false, true) => " - press Ctrl+Alt+Win to release the pointer",
        (HostOs::Windows, true, true) => {
            " - press Ctrl+Alt+Win to release the keyboard and pointer"
        }
    }
}

/// Whether the pointer outside the image goes to the guest, held at the image's nearest edge,
/// `dragging` whether a button the guest was told is down is still down: only in a drag, so the
/// drag ends in the guest.
pub fn pointer_outside_image(dragging: bool) -> bool {
    dragging
}

/// Whether the window holds the keyboard grab (the module doc).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grab {
    /// The release chord gave the shell its keys, until the window next gains the keyboard.
    released: bool,
}

impl Grab {
    /// The grab, held from the window's first gain of the keyboard.
    pub fn new() -> Grab {
        Grab::default()
    }

    /// Whether the window on `host` asks for the keyboard grab: where its OS takes one, until the
    /// release chord (the module doc). The OS holds it only while the window has the keyboard.
    pub fn holds_keyboard(&self, host: HostOs) -> bool {
        host.grabs_the_keyboard() && !self.released
    }

    /// The window gained the keyboard: the grab is held again after a release. Whether it was
    /// released, so that the window asks for the grab and retitles.
    pub fn focus_gained(&mut self) -> bool {
        std::mem::replace(&mut self.released, false)
    }

    /// Whether `held` is the release chord, ⌃⌥⌘ all down (Shift either way), on `host`, while it
    /// has something to let go: the keyboard grab, or a game's pointer lock (`locked`). The
    /// caller then sends the ups of the keys down ([`crate::keys::KeyState::release_all`]),
    /// releases the grab ([`Grab::release`]) and ends the lock.
    pub fn release_chord(&self, held: Modifiers, host: HostOs, locked: bool) -> bool {
        held.control && held.option && held.command && (self.holds_keyboard(host) || locked)
    }

    /// The release chord: the shell has its keys until the window next gains the keyboard.
    /// Whether the window held the grab before, so that it lets it go and retitles.
    pub fn release(&mut self) -> bool {
        !std::mem::replace(&mut self.released, true)
    }

    /// The text the window's title ends with on `host`, `locked` whether a game's pointer lock
    /// holds: the release chord while the grab or the lock holds ([`held_suffix`]), else nothing.
    pub fn title_suffix(&self, host: HostOs, locked: bool) -> &'static str {
        held_suffix(host, self.holds_keyboard(host), locked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHORD: Modifiers = Modifiers {
        control: true,
        option: true,
        command: true,
        shift: false,
    };

    const HOSTS: [HostOs; 3] = [HostOs::MacOs, HostOs::Linux, HostOs::Windows];

    /// On Linux and Windows the window asks for the keyboard grab from the start, with no click:
    /// the OS holds it while the window has the keyboard; on macOS it asks for none
    #[test]
    fn the_keyboard_grab_is_held_with_no_click_but_on_macos() {
        let grab = Grab::new();
        assert!(grab.holds_keyboard(HostOs::Linux));
        assert!(grab.holds_keyboard(HostOs::Windows));
        assert!(!grab.holds_keyboard(HostOs::MacOs));
    }

    /// ⌃⌥⌘ together, with or without Shift, gives the shell its keys until the window next
    /// gains the keyboard; fewer keys do not; once released, the chord releases nothing more
    /// but a game's lock
    #[test]
    fn the_release_chord_gives_the_shell_its_keys_until_the_next_focus() {
        for host in [HostOs::Linux, HostOs::Windows] {
            let mut grab = Grab::new();
            assert!(grab.release_chord(CHORD, host, false));
            assert!(grab.release_chord(
                Modifiers {
                    shift: true,
                    ..CHORD
                },
                host,
                false
            ));
            for held in [
                Modifiers {
                    control: false,
                    ..CHORD
                },
                Modifiers {
                    option: false,
                    ..CHORD
                },
                Modifiers {
                    command: false,
                    ..CHORD
                },
                Modifiers::default(),
            ] {
                assert!(!grab.release_chord(held, host, false), "{held:?}");
            }
            assert!(grab.release());
            assert!(!grab.holds_keyboard(host));
            assert!(!grab.release_chord(CHORD, host, false));
            assert!(grab.release_chord(CHORD, host, true), "a lock to end");
            assert!(!grab.release());
            // Losing the keyboard keeps the release; gaining it grabs again.
            assert!(grab.focus_gained());
            assert!(grab.holds_keyboard(host));
            assert!(!grab.focus_gained());
        }
    }

    /// On macOS, where nothing grabs the keyboard, the chord ends a game's pointer lock alone
    #[test]
    fn on_macos_the_chord_ends_a_lock_alone() {
        let grab = Grab::new();
        assert!(!grab.release_chord(CHORD, HostOs::MacOs, false));
        assert!(grab.release_chord(CHORD, HostOs::MacOs, true));
    }

    /// The title names the release chord in the host's names for its keys, and what it lets go,
    /// while the grab or a lock holds, and nothing while neither does
    #[test]
    fn the_title_names_the_release_chord_while_something_holds() {
        let mut grab = Grab::new();
        assert_eq!(
            grab.title_suffix(HostOs::Linux, false),
            " - press Ctrl+Alt+Super to release the keyboard"
        );
        assert_eq!(
            grab.title_suffix(HostOs::Windows, true),
            " - press Ctrl+Alt+Win to release the keyboard and pointer"
        );
        assert_eq!(grab.title_suffix(HostOs::MacOs, false), "");
        assert_eq!(
            grab.title_suffix(HostOs::MacOs, true),
            " - press \u{2303}\u{2325}\u{2318} to release the pointer"
        );
        grab.release();
        assert_eq!(grab.title_suffix(HostOs::Linux, false), "");
        assert_eq!(
            grab.title_suffix(HostOs::Linux, true),
            " - press Ctrl+Alt+Super to release the pointer"
        );
        for host in HOSTS {
            assert!(
                held_suffix(host, true, true).contains(chord_name(host)),
                "{host:?}"
            );
        }
    }

    /// Every title the window sets is ASCII on Linux and Windows, where SDL sets it: the window's
    /// title for any port, then each suffix; on macOS, only the release chord's ⌃⌥⌘ are past
    /// ASCII ([`held_suffix`])
    #[test]
    fn every_title_is_ascii_but_macos_s_chord() {
        for host in HOSTS {
            for (keyboard, pointer) in [(false, false), (true, false), (false, true), (true, true)]
            {
                for port in [0, 1, 7] {
                    let suffix = held_suffix(host, keyboard, pointer);
                    let title = format!("{}{suffix}", crate::handle::title(port));
                    let past = match host {
                        HostOs::MacOs => title.replace(chord_name(HostOs::MacOs), ""),
                        HostOs::Linux | HostOs::Windows => title.clone(),
                    };
                    assert!(past.is_ascii(), "{host:?}: {title:?}");
                }
            }
        }
    }

    /// The pointer outside the image reaches the guest only in a drag
    #[test]
    fn the_pointer_outside_the_image_is_sent_only_in_a_drag() {
        assert!(!pointer_outside_image(false));
        assert!(pointer_outside_image(true));
    }
}

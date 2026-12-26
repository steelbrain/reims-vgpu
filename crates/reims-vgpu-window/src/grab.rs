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
//!
//! While the VM or its picture stands (`crate::close`), the window holds nothing: the shell has its
//! keys, and a game's lock ends, until it goes on ([`Grab::stands`]). A person before a full screen
//! that answers nothing gets to the rest of the computer so, with no chord to know.
//!
//! The full-screen chord, Ctrl+Alt+Enter ([`full_screen_chord`]), takes the window into full
//! screen and out of it on Linux and Windows, where the grab hands the guest the shell's own keys
//! for that. macOS has the green button and ⌃⌘F.
//!
//! Each SDL window logs at info each gain and loss of the keyboard, with whether SDL then holds
//! its keyboard grab, and each ask for the grab and each letting go, with what that left and,
//! where the release chord let it go, the chord's keys as they went down ([`keyboard_line`]).
//! Each line names the window by its id and title, and the time on the monotonic clock, so the
//! lines of several windows show how the keyboard passed between them, and which keys made each
//! release chord. On Windows a window that has the keyboard also logs that a program, and not a
//! keyboard, makes keys it gets ([`ProgramKey`]), once each time it gains the keyboard and naming
//! no key. Text typed into a window that also shows in another program's, while the window's lines
//! have it hold the keyboard, was put there by a program that reads the keyboard itself: Windows
//! hands each key to one window (`native/windows.rs`, "Which window gets a key").

use reims_vgpu_vulkan::core::platform::os::MonoTime;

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

/// Whether the key `usage`, going down while the guest was told the modifiers `held` are down, is
/// the full-screen chord's: Enter, the keypad's too, with Ctrl and Alt of either side and neither
/// Shift nor Super, whose chords stay the guest's.
pub fn full_screen_chord(usage: u16, held: Modifiers) -> bool {
    const ENTER: u16 = 0x28;
    const KEYPAD_ENTER: u16 = 0x58;
    let ctrl_alt = Modifiers {
        control: true,
        option: true,
        command: false,
        shift: false,
    };
    matches!(usage, ENTER | KEYPAD_ENTER) && held == ctrl_alt
}

/// What the title says on `host` while the keyboard grab holds (`keyboard`), a game's pointer
/// lock holds (`pointer`), or both: the release chord, and what it lets go. Nothing while
/// neither holds.
///
/// Every suffix is ASCII on Linux and Windows, as the window's title before it is
/// (`handle::title`): SDL sets an X11 window's `WM_NAME` through `XmbTextListToTextProperty`, in
/// the process's locale, which is C under QEMU, so a character past ASCII, an em dash among them,
/// reaches the window manager as other bytes, or, where the locale has no such character, SDL
/// sets neither `WM_NAME` nor `_NET_WM_NAME`. macOS's ⌃⌥⌘ stay, as AppKit
/// takes the title as UTF-8.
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

/// Where a key a window got on Windows came from, where a program made it and no keyboard sent it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramKey {
    /// A program made the key for whichever window has the keyboard (`SendInput`), as one that
    /// remaps keys or expands text does.
    Made,
    /// Windows does not say what sent the key, its answer for a key a program posted to this very
    /// window.
    Posted,
}

/// A change of a window's keyboard that its info line tells ([`keyboard_line`], the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyboardChange<'a> {
    /// The window gained the keyboard, or lost it. SDL takes the keyboard grab as a window that
    /// asks for it gains the keyboard, and lets it go as it loses it.
    Focus {
        /// Gained (`true`) or lost.
        gained: bool,
        /// Whether SDL holds the window's keyboard grab after the change.
        grabbed: bool,
    },
    /// The window asked for the keyboard grab, or let it go.
    Grab {
        /// What that left, as the window says it.
        outcome: &'a str,
        /// Where the release chord let the grab go, the keys held then, by USB usage (page 0x07)
        /// in the order they went down; empty otherwise.
        chord: &'a [u16],
    },
    /// The first key since the window gained the keyboard that a program made this way.
    Program(ProgramKey),
}

/// The info line of `change` to the keyboard of window `id`, titled `title`, at `at` on the
/// monotonic clock (the module doc): `window <id> "<title>" at <seconds> s: ` and the change.
/// The time is in seconds to the microsecond; a release chord's keys are named by
/// [`key_name`].
pub fn keyboard_line(id: u64, title: &str, at: MonoTime, change: KeyboardChange<'_>) -> String {
    let nanos = at.as_nanos();
    let (seconds, micros) = (nanos / 1_000_000_000, nanos % 1_000_000_000 / 1_000);
    let head = format!("window {id} {title:?} at {seconds}.{micros:06} s");
    match change {
        KeyboardChange::Focus { gained, grabbed } => {
            let gained = if gained { "gained" } else { "lost" };
            let held = if grabbed { "its" } else { "no" };
            format!("{head}: {gained} the keyboard; SDL holds {held} keyboard grab")
        }
        KeyboardChange::Grab { outcome, chord: [] } => format!("{head}: {outcome}"),
        KeyboardChange::Grab { outcome, chord } => {
            let keys: Vec<String> = chord.iter().map(|&usage| key_name(usage)).collect();
            let keys = keys.join(", ");
            format!("{head}: {outcome}; by the release chord, its keys as they went down: {keys}")
        }
        KeyboardChange::Program(ProgramKey::Made) => {
            format!("{head}: a program on the host, not a keyboard, makes keys the window gets")
        }
        KeyboardChange::Program(ProgramKey::Posted) => {
            format!(
                "{head}: Windows does not say what sent a key the window got, as where a program \
                 posts it"
            )
        }
    }
}

/// A key for a line, by its USB usage (page 0x07): the usage in hex, and for a modifier its name
/// in the HID usage tables, `0xE0 LeftControl`; the GUI keys are the Windows keys on Windows and
/// Super on Linux.
pub fn key_name(usage: u16) -> String {
    let name = match usage {
        0xE0 => " LeftControl",
        0xE1 => " LeftShift",
        0xE2 => " LeftAlt",
        0xE3 => " LeftGUI",
        0xE4 => " RightControl",
        0xE5 => " RightShift",
        0xE6 => " RightAlt",
        0xE7 => " RightGUI",
        _ => "",
    };
    format!("{usage:#04X}{name}")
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
    /// The VM or its picture stands ([`Grab::stands`]).
    stands: bool,
}

impl Grab {
    /// The grab, held from the window's first gain of the keyboard.
    pub fn new() -> Grab {
        Grab::default()
    }

    /// Whether the window on `host` asks for the keyboard grab: where its OS takes one, until the
    /// release chord, and not while the VM or its picture stands (the module doc). The OS holds it
    /// only while the window has the keyboard.
    pub fn holds_keyboard(&self, host: HostOs) -> bool {
        host.grabs_the_keyboard() && !self.released && !self.stands
    }

    /// The VM or its picture stands (`stands`), or goes on: the grab is let go meanwhile, and a
    /// release by the chord stays one after it. Whether that changed.
    pub fn stands(&mut self, stands: bool) -> bool {
        std::mem::replace(&mut self.stands, stands) != stands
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

    /// While the VM or its picture stands the window holds no keyboard, though it gains it
    /// meanwhile, and the title names no chord; it holds it again as the VM goes on, but where the
    /// release chord let it go before
    #[test]
    fn a_vm_that_stands_leaves_the_shell_its_keys() {
        for host in [HostOs::Linux, HostOs::Windows] {
            for released in [false, true] {
                let mut grab = Grab::new();
                if released {
                    grab.release();
                }
                assert!(grab.stands(true) && !grab.stands(true));
                assert!(!grab.holds_keyboard(host));
                assert_eq!(grab.title_suffix(host, false), "");
                assert!(!grab.release_chord(CHORD, host, false), "nothing to let go");
                assert!(grab.stands(false));
                assert_eq!(grab.holds_keyboard(host), !released);
                grab.stands(true);
                grab.focus_gained();
                assert!(
                    !grab.holds_keyboard(host),
                    "{host:?}: gained while it stands"
                );
                grab.stands(false);
                assert!(grab.holds_keyboard(host));
            }
        }
    }

    /// Enter, the keypad's too, with Ctrl and Alt alone is the full-screen chord; with either
    /// missing, or Shift or Super down too, and any other key, it is not
    #[test]
    fn ctrl_alt_enter_alone_is_the_full_screen_chord() {
        let ctrl_alt = Modifiers {
            command: false,
            ..CHORD
        };
        assert!(full_screen_chord(0x28, ctrl_alt));
        assert!(full_screen_chord(0x58, ctrl_alt));
        assert!(!full_screen_chord(0x29, ctrl_alt), "Escape");
        for held in [
            Modifiers::default(),
            Modifiers {
                control: false,
                ..ctrl_alt
            },
            Modifiers {
                option: false,
                ..ctrl_alt
            },
            Modifiers {
                shift: true,
                ..ctrl_alt
            },
            CHORD,
        ] {
            assert!(!full_screen_chord(0x28, held), "{held:?}");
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

    /// A window's keyboard line names the window by id and title, the time on the monotonic clock
    /// to the microsecond, and the change: a gain or loss of the keyboard with whether SDL then
    /// holds the keyboard grab, or an ask for the grab or its letting go with what that left, and
    /// where the release chord let it go, the chord's keys as they went down, each by its usage
    /// and a modifier by its name too; or that a program makes keys, with no key named
    #[test]
    fn a_keyboard_line_names_the_window_the_change_the_chord_and_the_time() {
        fn focus(gained: bool, grabbed: bool) -> String {
            let at = MonoTime::from_nanos(12_345_678_901);
            keyboard_line(
                2,
                "Reims vGPU (port 1)",
                at,
                KeyboardChange::Focus { gained, grabbed },
            )
        }
        fn grab(outcome: &str, chord: &[u16]) -> String {
            let at = MonoTime::from_nanos(3_000_001_999);
            keyboard_line(1, "Reims vGPU", at, KeyboardChange::Grab { outcome, chord })
        }
        assert_eq!(
            focus(true, true),
            "window 2 \"Reims vGPU (port 1)\" at 12.345678 s: gained the keyboard; SDL holds its \
             keyboard grab"
        );
        assert_eq!(
            focus(true, false),
            "window 2 \"Reims vGPU (port 1)\" at 12.345678 s: gained the keyboard; SDL holds no \
             keyboard grab"
        );
        assert_eq!(
            focus(false, false),
            "window 2 \"Reims vGPU (port 1)\" at 12.345678 s: lost the keyboard; SDL holds no \
             keyboard grab"
        );
        assert_eq!(
            grab("keyboard grab let go: the shell's", &[0xE0, 0xE2, 0xE3]),
            "window 1 \"Reims vGPU\" at 3.000001 s: keyboard grab let go: the shell's; by the \
             release chord, its keys as they went down: 0xE0 LeftControl, 0xE2 LeftAlt, 0xE3 \
             LeftGUI"
        );
        assert_eq!(
            grab("let go", &[0xE7, 0xE5, 0x04, 0xE6, 0xE4, 0xE1]),
            "window 1 \"Reims vGPU\" at 3.000001 s: let go; by the release chord, its keys as \
             they went down: 0xE7 RightGUI, 0xE5 RightShift, 0x04, 0xE6 RightAlt, 0xE4 \
             RightControl, 0xE1 LeftShift"
        );
        assert_eq!(
            grab("keyboard grabbed: SDL holds the keyboard grab", &[]),
            "window 1 \"Reims vGPU\" at 3.000001 s: keyboard grabbed: SDL holds the keyboard grab"
        );
        let change = KeyboardChange::Grab {
            outcome: "x",
            chord: &[],
        };
        assert_eq!(
            keyboard_line(7, "", MonoTime::from_nanos(0), change),
            "window 7 \"\" at 0.000000 s: x"
        );
        let program = |key| {
            let at = MonoTime::from_nanos(5_000_000_000);
            keyboard_line(1, "Reims vGPU", at, KeyboardChange::Program(key))
        };
        assert_eq!(
            program(ProgramKey::Made),
            "window 1 \"Reims vGPU\" at 5.000000 s: a program on the host, not a keyboard, makes \
             keys the window gets"
        );
        assert_eq!(
            program(ProgramKey::Posted),
            "window 1 \"Reims vGPU\" at 5.000000 s: Windows does not say what sent a key the \
             window got, as where a program posts it"
        );
    }

    /// The pointer outside the image reaches the guest only in a drag
    #[test]
    fn the_pointer_outside_the_image_is_sent_only_in_a_drag() {
        assert!(!pointer_outside_image(false));
        assert!(pointer_outside_image(true));
    }
}

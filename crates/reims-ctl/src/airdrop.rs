//! AirDrop in a VM with wireless on ([`crate::wireless`]), which comes with it where this computer
//! can do it and has no switch of its own. It goes over AWDL, Apple's direct Wi-Fi link between two
//! computers, on this computer's own Wi-Fi card, beside its connection where the card's driver was
//! shown to stand that.
//!
//! Three parts make it, and reims-ctl speaks of AirDrop only where its install has all of them
//! ([`card`]): the guest's drivers, [`AWDL_KEXTS`](crate::prebuilt::AWDL_KEXTS); QEMU's Wi-Fi card,
//! whose [`PROPERTY`] names the socket of the third; and [`NAME`], a system service that has the
//! card carry the link's frames. The service is installed with the Bluetooth sharing one, by one
//! question ([`crate::bluetooth_sharing`]). Its program says whether this computer's card can do
//! it, in the sentence reims-ctl shows ([`card`]): by what the card's driver offers, and once the
//! service is installed by what it found as it tried the card, or as a VM used it. No card is told
//! by its name. A service from before it kept off a card that this computer uses is asked nothing and
//! given to no VM: on some cards its try ended the computer's connection ([`No::Older`]).
//!
//! macOS calls AirDrop ready only with Wi-Fi and Bluetooth both on, so a VM that gets one of the
//! two has none. What is missing is looked for anew at each start ([`here`]).
//!
//! An arm64 VM is given the same link by the same rule, with its own driver
//! ([`crate::prebuilt::ambrosia_bundle`]), and is told what [`ARM64`] says: no file has been sent
//! to one or from one yet.

use crate::bluetooth_sharing::{self, Files, State};
use crate::host::{Host, Os, Profile};
use crate::macos::Macos;
use crate::wireless::{Halves, WIFI_DEVICE};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// The service's program, and its units' name.
pub const NAME: &str = "reims-vgpu-awdl-radio";

/// The property of QEMU's [`WIFI_DEVICE`] that gives the guest AWDL, over the service on the socket
/// it names.
pub const PROPERTY: &str = "awdl";

/// Where it works once the VM has it: the releases the guest's driver starts on, and the one of
/// AirDrop's settings that needs no Apple Account.
const WORKS_IN: &str = "With AirDrop set to Everyone, macOS 26.7.2, 26.6.2, 15.8.5, 15.8.2 and \
                        11.7.11 send and receive files, and 14.8.10, 14.8.9, 13.7.8 and 12.7.6 \
                        receive them.";

/// The same of AirPlay, another Mac's screen in the VM, which goes over the same link. A guest asks
/// as its driver starts, and never again.
const AIRPLAY_WORKS_IN: &str = "It needs macOS 26 in the VM, with AirPlay Receiver set to \
                                Everyone. A VM looks once, as it starts: after a change, shut it \
                                down and start it again.";

/// The macOS whose AirPlay Receiver takes the link, as [`crate::macos::are_only`] has releases.
const AIRPLAY_MACOS: &str = "26";

/// What is said of an arm64 VM, whatever it is given.
const ARM64: &str = "arm64 VMs don't have it yet";

/// What the service's program says of this computer's Wi-Fi card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    /// Its sentence.
    pub says: String,
    /// Whether a VM is to be given AirDrop on it.
    pub can: bool,
    /// What it says of AirPlay for a VM that starts now.
    pub airplay: Option<String>,
}

/// Why a VM has no AirDrop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum No {
    /// The host's card can't, as its [`Card`] says.
    Card,
    /// The VM gets no Wi-Fi of the host's or no Bluetooth of its.
    NeedsBoth,
    /// The service is not installed.
    NotInstalled,
    /// It is another user's.
    AnotherUsers,
    /// It is installed, and nothing listens for a VM.
    NotListening,
    /// It is one that tries a card this computer uses ([`bluetooth_sharing::Files::airdrop_is_older`]).
    Older,
}

impl No {
    /// Whether the user can still have it, by the services' one installation.
    pub fn is_the_services(self) -> bool {
        !matches!(self, No::Card | No::NeedsBoth)
    }
}

impl std::fmt::Display for No {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let install = bluetooth_sharing::INSTALL;
        match self {
            No::Card => f.write_str("this computer's Wi-Fi card can't do it"),
            No::NeedsBoth => f.write_str(
                "it needs both this host's Wi-Fi and its Bluetooth, and the VM doesn't get both",
            ),
            No::NotInstalled => write!(
                f,
                "this computer's Wi-Fi card can do it, but its service isn't installed: {install} \
                 installs it"
            ),
            No::AnotherUsers => write!(
                f,
                "this host's AirDrop service is another user's: {install} makes it yours instead"
            ),
            No::NotListening => write!(
                f,
                "this host's AirDrop service is stopped (systemctl status {NAME} says why): \
                 {install} starts it again"
            ),
            No::Older => write!(
                f,
                "this host's AirDrop service is from an earlier version of reims-vgpu, which can cut \
                 this computer off its Wi-Fi, so no VM uses it any more: {install} renews it"
            ),
        }
    }
}

/// How AirDrop stands for a VM, where this install has it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AirDrop {
    card: Card,
    /// What of the host's the VM gets.
    halves: Halves,
    /// Whether the VM is an arm64 one.
    arm64: bool,
    /// Whether the VM is given it.
    pub given: Result<(), No>,
}

impl AirDrop {
    /// How it stands for a VM of `profile` that gets `halves` of a host with `card`, on which its
    /// service is `served`. What can't be mended comes first, but for a service that is not to be
    /// used: that is told whatever the card can.
    fn with(
        profile: Profile,
        halves: Halves,
        card: Card,
        served: &dyn Fn() -> Result<(), No>,
    ) -> AirDrop {
        let served = served();
        let given = if served == Err(No::Older) {
            served
        } else if !card.can {
            Err(No::Card)
        } else if halves.wifi.is_err() || halves.bluetooth.is_err() {
            Err(No::NeedsBoth)
        } else {
            served
        };
        AirDrop {
            card,
            halves,
            arm64: profile == Profile::VmappleArm64,
            given,
        }
    }

    /// Whether the VM has it, and why not, as `reims-ctl show` says it.
    pub fn says(&self) -> String {
        if self.arm64 {
            return ARM64.into();
        }
        match self.given {
            Ok(()) => format!("{} {WORKS_IN}", self.card.says),
            Err(No::Card) => self.card.says.clone(),
            Err(No::Older) if !self.card.can => format!("{} And {}", self.card.says, No::Older),
            Err(no) => no.to_string(),
        }
    }

    /// Whether the VM can be had for AirPlay, and why not, as `reims-ctl show` says it beneath what
    /// [`says`](Self::says) has of AirDrop, whose link AirPlay goes over. None for an arm64 VM. That
    /// its disk is known, by `held`, to hold only other macOS releases than [`AIRPLAY_MACOS`] comes
    /// before what else is missing, which would not help there.
    ///
    /// Without Bluetooth a VM of macOS 26.7.2 was not in another's AirPlay list, three times out of
    /// three, and was listed once it had an adapter (**measured**, between two VMs over simulated
    /// radios).
    pub fn airplay_says(&self, held: Option<&[Macos]>) -> Option<String> {
        let other = |held: &[Macos]| {
            let has = |m: &Macos| crate::macos::are_only(std::slice::from_ref(m), &[AIRPLAY_MACOS]);
            !held.is_empty() && !held.iter().any(has)
        };
        if self.arm64 {
            return None;
        }
        if held.is_some_and(other) {
            return Some(format!(
                "It can't: it needs macOS {AIRPLAY_MACOS} in the VM."
            ));
        }
        let no = match self.given {
            Ok(()) => {
                let says = self.card.airplay.as_deref().unwrap_or(
                    "This computer's AirDrop service doesn't say whether it can now. The AirDrop \
                     line says when the Wi-Fi card can carry AirDrop, which AirPlay needs too.",
                );
                return Some(format!("{says} {AIRPLAY_WORKS_IN}"));
            }
            Err(No::NeedsBoth) => match (self.halves.wifi, self.halves.bluetooth) {
                (Ok(()), _) => {
                    "it needs a Bluetooth adapter that this computer shares with the VM."
                }
                (_, Ok(())) => "it needs this computer's Wi-Fi, which the VM doesn't get.",
                _ => {
                    "it needs this computer's Wi-Fi and a Bluetooth adapter that this computer \
                     shares with the VM, and the VM gets neither."
                }
            },
            Err(No::Card) => {
                "it needs AirDrop's link on this computer's Wi-Fi card, which the VM doesn't get. \
                 The AirDrop line says why."
            }
            Err(No::NotInstalled) => {
                "it needs this computer's AirDrop service, which isn't installed. The AirDrop line \
                 says what to do."
            }
            Err(No::AnotherUsers) => {
                "it needs this computer's AirDrop service, which is another user's. The AirDrop line \
                 says what to do."
            }
            Err(No::NotListening) => {
                "it needs this computer's AirDrop service, which is stopped. The AirDrop line says \
                 what to do."
            }
            Err(No::Older) => {
                "it needs this computer's AirDrop service, which is from an earlier version of \
                 reims-vgpu. The AirDrop line says what to do."
            }
        };
        Some(format!("It can't: {no}"))
    }
}

/// Whether the service in `files` gives it to a VM.
fn service(files: &Files) -> Result<(), No> {
    served(files.airdrop_state(), files.airdrop_is_older())
}

/// Whether one that stands as `sharing` says does, and is `older` than what no longer tries a card
/// that this computer uses.
fn served(sharing: State, older: bool) -> Result<(), No> {
    match sharing {
        State::Ready | State::NotListening if older => Err(No::Older),
        State::Ready => Ok(()),
        State::NotInstalled | State::NoSystemd => Err(No::NotInstalled),
        State::AnotherUsers => Err(No::AnotherUsers),
        State::NotListening => Err(No::NotListening),
    }
}

/// What `reims-ctl bluetooth-sharing` says of AirDrop on a host with `card` and the services in
/// `files`, of which AirDrop's is an older install's where `old`.
pub fn service_says(card: &Card, files: &Files, old: bool) -> String {
    says_of(card, service(files), old)
}

fn says_of(card: &Card, served: Result<(), No>, old: bool) -> String {
    match served {
        Err(no) if card.can => format!("AirDrop: {no}."),
        Err(No::Older) => format!("AirDrop: {} And {}.", card.says, No::Older),
        _ if old => format!(
            "AirDrop: {} Its service is from an earlier version: {} renews it.",
            card.says,
            bluetooth_sharing::INSTALL
        ),
        _ => format!("AirDrop: {}", card.says),
    }
}

/// How AirDrop stands on `host` for a VM of `profile` on `qemu` that gets `halves` of the host's;
/// None where this install has none.
pub fn here(profile: Profile, host: Host, qemu: &Path, halves: Halves) -> Option<AirDrop> {
    with_files(&Files::host(), profile, host, qemu, halves)
}

/// [`here`], with the services in `files`.
pub(crate) fn with_files(
    files: &Files,
    profile: Profile,
    host: Host,
    qemu: &Path,
    halves: Halves,
) -> Option<AirDrop> {
    let card = card_by(files, host, qemu)?;
    Some(AirDrop::with(profile, halves, card, &|| service(files)))
}

/// What keeps AirDrop from a VM as [`here`] says, where that is its service, which the user can
/// have mended. The card is asked only where that service is not at hand, so this may be asked as
/// often as an interface draws. Of an arm64 VM nothing is said ([`ARM64`]).
pub fn lacks_the_service(profile: Profile, host: Host, qemu: &Path, halves: Halves) -> Option<No> {
    if profile == Profile::VmappleArm64 {
        return None;
    }
    program(host, qemu)?;
    if service(&Files::host()).is_ok() {
        return None;
    }
    let no = here(profile, host, qemu, halves)?.given.err()?;
    no.is_the_services().then_some(no)
}

/// The service's program, which an install of reims-vgpu puts beside `qemu`, where this install has
/// every part of AirDrop and the host the systemd it is installed for: the first asked for is a
/// file, as an install without it asks no more.
pub fn program(host: Host, qemu: &Path) -> Option<PathBuf> {
    let program = qemu.with_file_name(NAME);
    let whole = host.os == Os::Linux
        && program.is_file()
        && Files::host().on_systemd()
        && crate::prebuilt::carries_awdl()
        && crate::install::device_has_property(qemu, WIFI_DEVICE, PROPERTY) == Some(true);
    whole.then_some(program)
}

/// What this computer's Wi-Fi card can, where this install has AirDrop. An installed service is
/// started by it, and may try the card at such a question, for some seconds: so it is asked for a
/// start, or where the user asks, and never again and again ([`lacks_the_service`]), nor for a
/// report ([`by_the_driver`]), nor where it is one that would try a card this computer uses.
pub fn card(host: Host, qemu: &Path) -> Option<Card> {
    card_by(&Files::host(), host, qemu)
}

/// [`card`], with the services in `files`.
fn card_by(files: &Files, host: Host, qemu: &Path) -> Option<Card> {
    let mut check = Command::new(program(host, qemu)?);
    check.arg("--check");
    if BY_THE_DRIVER.get() || files.airdrop_is_older() {
        // No service listens at a file, and without one the program asks the driver, which changes
        // nothing.
        check.args(["--guests", "/dev/null"]);
    }
    Some(asked(&mut check))
}

thread_local! {
    /// Whether this thread has [`card`] go by the card's driver ([`by_the_driver`]).
    static BY_THE_DRIVER: Cell<bool> = const { Cell::new(false) };
}

/// What `find_out` finds out, where [`card`] goes by what the card's driver says and does not start
/// the service, whose try of a card can cost the host its connection for a moment: for a report,
/// which leaves the host as it is.
pub fn by_the_driver<T>(find_out: impl FnOnce() -> T) -> T {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            BY_THE_DRIVER.set(self.0);
        }
    }
    let _back = Back(BY_THE_DRIVER.replace(true));
    find_out()
}

/// What `check` says: a line on its standard output, and whether it ended well. A second line is of
/// AirPlay.
fn asked(check: &mut Command) -> Card {
    /// How long it may take: some milliseconds, but up to about 12 s where the service tries a card
    /// that stops under it.
    const LIMIT: Duration = Duration::from_secs(20);
    let (can, said) = match crate::ask::ask_within(check, LIMIT) {
        Ok(out) => (out.status.success(), out.stdout),
        Err(_) => (false, Vec::new()),
    };
    let said = String::from_utf8_lossy(&said);
    let mut lines = said.lines().map(str::trim);
    match lines.next() {
        Some(says) if !says.is_empty() => Card {
            says: says.into(),
            can,
            airplay: lines.next().filter(|says| !says.is_empty()).map(Into::into),
        },
        _ => Card {
            says: "This computer doesn't say whether its Wi-Fi card can do it.".into(),
            can: false,
            airplay: None,
        },
    }
}

#[cfg(test)]
mod tests;

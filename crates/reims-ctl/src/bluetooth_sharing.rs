//! The host's Bluetooth sharing service, which gives a VM's Bluetooth adapter the host's own while
//! the host goes on using it ([`crate::wireless`]), and its one installation,
//! `reims-ctl bluetooth-sharing install`.
//!
//! The service is the program [`NAME`] (`crates/reims-vgpu-bt-arbiter`), which an install of
//! reims-vgpu puts beside QEMU ([`beside_qemu`]). It takes the host's adapter whole and gives the
//! host's own Bluetooth a virtual one, which needs CAP_NET_ADMIN and /dev/vhci, so systemd runs it
//! as root: a copy of root's own (in [`PROGRAMS`]), as a service that ran the user's file would
//! give root to whatever writes there. Its socket unit listens on [`SOCKET`], the user's alone, and
//! starts it as the first VM's adapter connects; it ends by itself 5 minutes after the last one
//! left, and the host has its adapter back.
//!
//! AirDrop's service ([`crate::airdrop`]) is installed, renewed and removed with it, where this
//! computer's Wi-Fi card can do AirDrop: a program and two units of its own, which run as a user
//! systemd makes up for them, with the rights over the network a Wi-Fi card is shared by.
//!
//! Nothing here is installed unless the user asks for it: [`install`] says first what it installs
//! ([`what`]) and runs one shell script as root ([`Asks`]), and [`remove`] takes all of it out.
//! [`renew`] puts this install's programs in the place of an older install's. It takes the user's
//! password as well: root's copies could follow the user's files by themselves only by a service
//! of root's that runs what it finds there, which gives root to every program of the user's.

use crate::airdrop;
use crate::bluetooth_address::Address;
use crate::bluetooth_advertising::{self, SETS};
use crate::host::{Host, Os, Profile};
use crate::words::Words;
use anyhow::{Context, Result, anyhow, bail};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// The service's program, and its units' name.
pub const NAME: &str = "reims-vgpu-bt-arbiter";

/// Where root's copies of the programs are, which the services run.
const PROGRAMS: &str = "/usr/local/libexec";
/// Where systemd reads the units of this host's administrator.
const UNITS: &str = "/etc/systemd/system";
/// The socket a VM's adapter connects to (`reims_vgpu_wireless::bluetooth::sharing::SOCKET`).
const SOCKET: &str = "/run/reims-vgpu-bt-arbiter/guests";
/// The socket a VM's Wi-Fi card connects to for AirDrop.
pub const AIRDROP_SOCKET: &str = "/run/reims-vgpu-awdl-radio/guests";
/// The service's state: whose each paired device's key is, the host's or a VM's, which root alone
/// reads, and which adapter it took first ([`ADAPTER`]).
const STATE: &str = "/var/lib/reims-vgpu-bt-arbiter";
/// What AirDrop's service wrote down of each Wi-Fi card, root's alone to read, and the link to it,
/// as systemd places them for a service of a made-up user. A renewal keeps it, so a card that
/// cost the computer its connection, or stopped, stays off until the service is removed.
const AIRDROP_KEPT: [&str; 2] = [
    "/var/lib/private/reims-vgpu-awdl-radio",
    "/var/lib/reims-vgpu-awdl-radio",
];
/// The file in the service's state with the address of the adapter it took first, which it goes on
/// taking where the host has several, and every user may read.
const ADAPTER: &str = "adapter";
/// Linux's list of the UNIX sockets there are, by their paths.
const LISTENERS: &str = "/proc/net/unix";
/// Linux's Bluetooth controllers, and their links.
const CONTROLLERS: &str = "/sys/class/bluetooth";
/// There where systemd runs the host (sd_booted(3)).
const SYSTEMD: &str = "/run/systemd/system";

/// A line of AirDrop's service unit, which says what cards the program beside it leaves alone: one
/// that this computer uses, but where the card's driver was shown to stand that and a network
/// joined beside the link, and one of MediaTek's always. A service without it did not, and on some
/// cards that ended the computer's connection or stopped the card: reims-ctl never starts one
/// ([`Files::airdrop_is_older`]).
const KEEPS_OFF: &str = "# Keeps off a Wi-Fi card that this computer uses, unless its driver was shown \
                         to stand both and a join, and off a MediaTek card always.";

/// The command that installs the service, or renews it.
pub const INSTALL: &str = "reims-ctl bluetooth-sharing install";

/// What an install does, said before it asks: with AirDrop's service where `airdrop`.
pub fn what(airdrop: bool) -> &'static str {
    if airdrop { WHAT_WITH_AIRDROP } else { WHAT }
}

/// [`what`] with AirDrop's service.
const WHAT_WITH_AIRDROP: &str = "\
To share this host's Bluetooth with your VMs, and give them AirDrop through its Wi-Fi card,
reims-ctl installs two system services, once, with sudo:
  reims-vgpu-bt-arbiter and reims-vgpu-awdl-radio in /usr/local/libexec
  a .socket and a .service unit of each in /etc/systemd/system
They run only while they are needed. Only programs you run can reach them.
Bluetooth's runs as root and may control network and Bluetooth adapters.
AirDrop's may change this host's network settings, which it needs to share the Wi-Fi card. It
touches your Wi-Fi card only, and can read AirDrop's own radio frames and no other traffic. For now
it leaves the card alone while this host uses it for a Wi-Fi connection or a hotspot.
This host goes on using its Bluetooth and Wi-Fi. Its Bluetooth devices drop for a few seconds when a
VM starts to share them, and again when the service ends, 5 minutes after the last VM stopped.
A VM with wireless on can connect to Bluetooth devices you paired with this host, such as headphones
or a phone, without asking you again. Such a device may then reconnect to the VM while the VM runs,
and not to this host. So turn wireless on only for VMs you trust.
reims-ctl bluetooth-sharing remove takes both out again.";

/// [`what`] without it.
const WHAT: &str = "\
To share this host's Bluetooth with your VMs, reims-ctl installs a system service, once, with sudo:
  the program /usr/local/libexec/reims-vgpu-bt-arbiter
  the systemd unit /etc/systemd/system/reims-vgpu-bt-arbiter.socket
  the systemd unit /etc/systemd/system/reims-vgpu-bt-arbiter.service
The service runs as root, allowed to control network and Bluetooth adapters, and only while a VM
uses Bluetooth. Only programs you run can reach it.
This host goes on using its Bluetooth. Its Bluetooth devices drop for a few seconds when a VM starts
to share them, and again when the service ends, 5 minutes after the last VM stopped.
A VM with wireless on can connect to Bluetooth devices you paired with this host, such as headphones
or a phone, without asking you again. Such a device may then reconnect to the VM while the VM runs,
and not to this host. So turn wireless on only for VMs you trust.
reims-ctl bluetooth-sharing remove takes it out again.";

/// [`what`] in fewer words, for the window.
pub fn in_short(airdrop: bool) -> Words {
    let (services, share) = match airdrop {
        true => ("two system services that share", "Bluetooth and AirDrop"),
        false => ("a system service that shares", "Bluetooth"),
    };
    Words::new(
        format!(
            "reims-ctl installs {services} this computer's {share} with your VMs. A VM can then use \
             the Bluetooth devices you paired here without asking: turn wireless on only for VMs you \
             trust."
        ),
        "It runs as root, only while a VM uses it, and only programs you run reach it. Bluetooth \
         devices drop for some seconds as a VM starts to share them, and again when that ends. \
         reims-ctl bluetooth-sharing remove takes it out again.",
    )
}

/// The file, in reims-ctl's settings, with the version of the services whose renewal the user put
/// off ([`put_off_renewal`]).
const PUT_OFF: &str = "services-put-off";

/// What it asks then.
pub const QUESTION: &str = "Install it now with sudo?";

/// One of the two services: its units' name, and its files.
struct Service {
    name: &'static str,
    /// Root's copy of its program, which it runs.
    program: PathBuf,
    socket_unit: PathBuf,
    service_unit: PathBuf,
    /// The socket a VM's device connects to.
    socket: PathBuf,
}

impl Service {
    /// The service `name` with its program in `programs`, its units in `units` and its `socket`.
    fn new(name: &'static str, programs: &Path, units: &Path, socket: PathBuf) -> Service {
        Service {
            name,
            program: programs.join(name),
            socket_unit: units.join(format!("{name}.socket")),
            service_unit: units.join(format!("{name}.service")),
            socket,
        }
    }

    /// The shell's line that removes the folder systemd made for its socket, where that is empty.
    fn leave_run(&self) -> String {
        let folder = self.socket.parent().unwrap_or(Path::new("/"));
        format!("rmdir {} 2>/dev/null || :\n", quoted(folder))
    }

    /// Whether any of it is installed.
    fn is_there(&self) -> bool {
        [&self.program, &self.socket_unit, &self.service_unit]
            .iter()
            .any(|p| p.exists())
    }

    /// The socket unit, which says of itself what it is: the guests' socket, the user `user`'s
    /// alone.
    fn socket_text(&self, description: &str, user: u32) -> String {
        format!(
            "# Written by {INSTALL}\n\
             [Unit]\n\
             Description={description}\n\
             \n\
             [Socket]\n\
             ListenStream={}\n\
             FileDescriptorName=guests\n\
             SocketUser={user}\n\
             SocketMode=0600\n\
             RemoveOnStop=yes\n\
             \n\
             [Install]\n\
             WantedBy=sockets.target\n",
            self.socket.display()
        )
    }

    /// The service unit, whose `[Service]` has `own` after the program. A service that crashes
    /// leaves the VM's device waiting on the socket, for which systemd would start it again at once
    /// and for ever: after 5 starts in a minute it stops listening. A VM that is restarted makes no
    /// such start, as a service goes on for a while after the last one left.
    fn service_text(&self, description: &str, own: &str) -> String {
        format!(
            "# Written by {INSTALL}\n\
             [Unit]\n\
             Description={description}\n\
             StartLimitIntervalSec=60\n\
             StartLimitBurst=5\n\
             \n\
             [Service]\n\
             Type=notify\n\
             ExecStart={}\n\
             {own}",
            self.program.display()
        )
    }
}

/// A service an install puts there: its files, its units' texts, and the bytes its program has.
struct Part<'a> {
    service: &'a Service,
    socket_text: String,
    service_text: String,
    size: u64,
    /// The shell's line an install runs once these files are in place, before the service can
    /// start: empty, or a line that ends well.
    settle: String,
}

/// The files the services are made of, and what they are found by: the host's own, or a test's.
pub struct Files {
    bluetooth: Service,
    airdrop: Service,
    airdrop_kept: [PathBuf; 2],
    listeners: PathBuf,
    state: PathBuf,
    controllers: PathBuf,
    systemd: PathBuf,
}

/// Whether a VM of this user's can use the service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// It is not installed.
    NotInstalled,
    /// It is installed for another user of the host.
    AnotherUsers,
    /// It is installed, and systemd does not listen on its socket: the socket unit was stopped, or
    /// failed as the service did too often ([`Service::service_text`]), after which it stays off.
    NotListening,
    /// It is installed for this user, and starts as a VM's adapter connects. On a host without
    /// systemd, the user runs it by hand.
    Ready,
    /// The host has no systemd, and the user does not run it by hand.
    NoSystemd,
}

/// How one of the services is installed ([`Files::installed`]). Of each file, whether it is the one
/// this reims-ctl's install puts there; None where there is none, or this user can't read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Installed {
    pub name: &'static str,
    pub state: State,
    pub program: Option<bool>,
    pub socket_unit: Option<bool>,
    pub service_unit: Option<bool>,
}

/// The index of the adapter the service takes of `there`, the host's real ones, each with its address
/// where that is known: the one it wrote down, `recorded`, or else the first. The service's own rule
/// is `crates/reims-vgpu-bt-arbiter`'s, and the tests of both read its cases, `adapter-rule.txt`.
fn chosen(there: &[(u16, Option<Address>)], recorded: Option<Address>) -> Option<u16> {
    let index = |a: &(u16, Option<Address>)| a.0;
    let own = (there.iter()).filter(|(_, a)| recorded.is_some() && *a == recorded);
    (own.map(index).min()).or_else(|| there.iter().map(index).min())
}

impl Files {
    /// The host's.
    pub fn host() -> Files {
        #[cfg(not(test))]
        let root = Path::new("/");
        #[cfg(test)]
        let root = &crate::testenv::services_root();
        Files::under(root)
    }

    /// Those of a host whose files are in `root`.
    fn under(root: &Path) -> Files {
        let at = |path: &str| root.join(path.trim_start_matches('/'));
        let service = |name, socket| Service::new(name, &at(PROGRAMS), &at(UNITS), at(socket));
        Files {
            bluetooth: service(NAME, SOCKET),
            airdrop: service(airdrop::NAME, AIRDROP_SOCKET),
            airdrop_kept: AIRDROP_KEPT.map(at),
            listeners: at(LISTENERS),
            state: at(STATE),
            controllers: at(CONTROLLERS),
            systemd: at(SYSTEMD),
        }
    }

    /// Whether systemd runs the host, for which alone the services are installed.
    pub fn on_systemd(&self) -> bool {
        self.systemd.is_dir()
    }

    /// The host's Bluetooth adapters, by their indexes, the lowest first: each controller hciN of a
    /// device of its own, not a virtual one, as the service gives the host's own Bluetooth.
    fn adapters(&self) -> Vec<u16> {
        let found = std::fs::read_dir(&self.controllers);
        let mut adapters: Vec<u16> = (found.into_iter().flatten().flatten())
            .filter_map(|entry| {
                let index = entry
                    .file_name()
                    .to_str()?
                    .strip_prefix("hci")?
                    .parse()
                    .ok()?;
                let node = std::fs::canonicalize(entry.path()).ok()?;
                let real = !node.components().any(|c| c.as_os_str() == "virtual");
                real.then_some(index)
            })
            .collect();
        adapters.sort_unstable();
        adapters
    }

    /// Whether the host has a Bluetooth adapter.
    pub fn has_adapter(&self) -> bool {
        !self.adapters().is_empty()
    }

    /// The address of the adapter the service shares, or will once a VM's adapter connects, by the
    /// rule it takes one by: the one it took first of all, which it wrote down, where the host has
    /// it, or else the first by index. What an adapter's is, `address_of` its index says. None where
    /// that does not tell, as of an adapter that says none and may be the one written down.
    pub fn shared_address(&self, address_of: &dyn Fn(u16) -> Option<Address>) -> Option<Address> {
        let there: Vec<_> = (self.adapters().into_iter())
            .map(|index| (index, address_of(index)))
            .collect();
        let recorded = Address::read(&self.state.join(ADAPTER));
        let taken = chosen(&there, recorded)?;
        let address = there.iter().find(|(index, _)| *index == taken)?.1;
        let unsure = recorded.is_some() && there.iter().any(|(_, a)| a.is_none());
        address.filter(|_| address == recorded || !unsure)
    }

    /// Whether the adapter the service shares leaves advertising sets to a guest
    /// ([`crate::bluetooth_advertising`]), as the service wrote down, and the service is the one
    /// this install carries: an older one, put back, leaves the newer one's word there.
    pub fn leaves_sets(&self, address_of: &dyn Fn(u16) -> Option<Address>) -> bool {
        self.leaves_sets_with(address_of, beside_qemu().ok().as_deref(), user())
    }

    /// [`Files::leaves_sets`] with the program `carried` and the service's `user`.
    fn leaves_sets_with(
        &self,
        address_of: &dyn Fn(u16) -> Option<Address>,
        carried: Option<&Path>,
        user: u32,
    ) -> bool {
        self.is_carried(carried, user)
            && (self.shared_address(address_of))
                .and_then(|address| bluetooth_advertising::written(&self.state.join(SETS), address))
                .is_some_and(|sets| sets > 0)
    }

    /// How many advertising sets the adapter the service shares leaves a guest, as the service wrote
    /// down when it last took that adapter.
    pub fn sets_left(&self, address_of: &dyn Fn(u16) -> Option<Address>) -> Option<u8> {
        let address = self.shared_address(address_of)?;
        bluetooth_advertising::written(&self.state.join(SETS), address)
    }

    /// How each service is installed, Bluetooth's and AirDrop's, against what an install of this
    /// reims-ctl puts there.
    pub fn installed(&self) -> [Installed; 2] {
        let user = user();
        let carried = beside_qemu().ok();
        let of = |part: Part, carried: Option<PathBuf>| {
            let whole = |path: &Path| std::fs::read(path).ok();
            let unit = |path: &Path, text: &str| whole(path).map(|b| b == text.as_bytes());
            let program = whole(&part.service.program);
            Installed {
                name: part.service.name,
                state: self.state_of(part.service),
                socket_unit: unit(&part.service.socket_unit, &part.socket_text),
                service_unit: unit(&part.service.service_unit, &part.service_text),
                program: program.map(|p| carried.and_then(|c| whole(&c)) == Some(p)),
            }
        };
        let airdrop = carried.as_ref().map(|c| c.with_file_name(airdrop::NAME));
        [
            of(self.bluetooth_part(user, 0), carried),
            of(self.airdrop_part(user, 0), airdrop),
        ]
    }

    /// Whether the Bluetooth sharing service installed is the one this install carries.
    pub fn is_this_installs(&self) -> bool {
        self.is_carried(beside_qemu().ok().as_deref(), user())
    }

    /// [`Files::is_this_installs`] with the program `carried` and the service's `user`.
    fn is_carried(&self, carried: Option<&Path>, user: u32) -> bool {
        carried.is_some_and(|program| !self.stale(program, user))
    }

    /// Whether a VM of this user's can use the Bluetooth sharing service.
    pub fn state(&self) -> State {
        self.state_of(&self.bluetooth)
    }

    /// Whether it can use AirDrop's.
    pub fn airdrop_state(&self) -> State {
        self.state_of(&self.airdrop)
    }

    /// Whether AirDrop's service is installed and is one from before [`KEEPS_OFF`].
    pub fn airdrop_is_older(&self) -> bool {
        let unit = std::fs::read_to_string(&self.airdrop.service_unit).unwrap_or_default();
        self.airdrop.is_there() && !unit.lines().any(|line| line == KEEPS_OFF)
    }

    fn state_of(&self, service: &Service) -> State {
        if !self.on_systemd() {
            let there = self.listens(&service.socket) && !crate::os::is_anothers(&service.socket);
            return if there {
                State::Ready
            } else {
                State::NoSystemd
            };
        }
        if !service.socket_unit.exists() {
            State::NotInstalled
        } else if !self.listens(&service.socket) {
            State::NotListening
        } else if crate::os::is_anothers(&service.socket) {
            State::AnotherUsers
        } else {
            State::Ready
        }
    }

    /// Whether anything listens on `socket`, by Linux's list: a connection to it, which would tell
    /// too, starts the service. A failed unit can leave the socket's file.
    fn listens(&self, socket: &Path) -> bool {
        /// The flags of a socket that listens (`__SO_ACCEPTCON`, net/unix/af_unix.c).
        const LISTENS: &str = "00010000";
        let listeners = std::fs::read_to_string(&self.listeners).unwrap_or_default();
        listeners.lines().any(|line| {
            // Num RefCount Protocol Flags Type St Inode Path, which alone can hold a space
            let Some(rest) = socket.to_str().and_then(|s| line.strip_suffix(s)) else {
                return false;
            };
            let fields: Vec<_> = rest.split_whitespace().collect();
            fields.len() == 7 && fields[3] == LISTENS && rest.ends_with(' ')
        })
    }

    /// Whether what is installed of the Bluetooth sharing service is not what an install of
    /// `program` for `user` puts there, as after an update of reims-vgpu. It works on, as it did.
    fn stale(&self, program: &Path, user: u32) -> bool {
        stale(&self.bluetooth_part(user, 0), program)
    }

    /// [`Files::stale`] of AirDrop's service.
    fn airdrop_stale(&self, program: &Path, user: u32) -> bool {
        stale(&self.airdrop_part(user, 0), program)
    }

    /// Which services at hand are older than an install of `program`, with AirDrop's beside it, for
    /// `user`. None where Bluetooth's is not at hand: what is said of that comes first. One that the
    /// user runs by hand is no install's.
    fn old(&self, program: &Path, user: u32) -> Option<Old> {
        self.old_where(program, user, State::Ready)
    }

    /// [`Files::old`] of the services that stand as `at_hand`.
    fn old_where(&self, program: &Path, user: u32, at_hand: State) -> Option<Old> {
        if self.state() != at_hand || !self.on_systemd() {
            return None;
        }
        let airdrop = self.airdrop_state() == at_hand
            && self.airdrop_stale(&program.with_file_name(airdrop::NAME), user);
        match (self.stale(program, user), airdrop) {
            (true, true) => Some(Old::Both),
            (true, false) => Some(Old::Bluetooth),
            (false, true) => Some(Old::AirDrop),
            (false, false) => None,
        }
    }

    /// The services that are `old` and their programs, `program` and `airdrop`, as an install puts
    /// them there for `user`.
    fn renewed<'a>(
        &self,
        old: Old,
        program: &'a Path,
        airdrop: &'a Path,
        user: u32,
    ) -> Result<(Vec<Part<'_>>, Vec<&'a Path>)> {
        let mut parts = Vec::new();
        let mut programs = Vec::new();
        if old.bluetooth() {
            parts.push(self.bluetooth_part(user, size(program)?));
            programs.push(program);
        }
        if old.airdrop() {
            parts.push(self.airdrop_part(user, size(airdrop)?));
            programs.push(airdrop);
        }
        Ok((parts, programs))
    }

    /// The version of the services an install of `program`, with AirDrop's beside it, puts there for
    /// `user`: a hash of the programs and the units. None where `program` can't be read.
    fn version(&self, program: &Path, user: u32) -> Option<String> {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(std::fs::read(program).ok()?);
        hash.update(std::fs::read(program.with_file_name(airdrop::NAME)).unwrap_or_default());
        for part in [self.bluetooth_part(user, 0), self.airdrop_part(user, 0)] {
            hash.update(part.socket_text);
            hash.update(part.service_text);
        }
        Some(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
    }

    /// The Bluetooth sharing service for `user`, whose program has `size` bytes. It can't have a
    /// network namespace of its own: Bluetooth's sockets are the host's alone
    /// (net/bluetooth/af_bluetooth.c, `bt_sock_create`).
    ///
    /// A service from before the program's `--mend` could leave the host's own Bluetooth without
    /// the adapter as it ended, which an install does to it. The program puts that right as the
    /// install's `settle`, and after each end of the service, a crash's among them.
    fn bluetooth_part(&self, user: u32, size: u64) -> Part<'_> {
        let own = format!(
            "StateDirectory={NAME}\n\
             StateDirectoryMode=0755\n\
             CapabilityBoundingSet=CAP_NET_ADMIN\n\
             NoNewPrivileges=yes\n\
             DevicePolicy=closed\n\
             DeviceAllow=/dev/vhci rw\n\
             DeviceAllow=/dev/rfkill rw\n\
             RestrictAddressFamilies=AF_UNIX AF_BLUETOOTH\n\
             ProtectSystem=strict\n\
             ProtectHome=yes\n\
             PrivateTmp=yes\n\
             ExecStopPost=-{} --mend\n",
            self.bluetooth.program.display()
        );
        let service = &self.bluetooth;
        let settle = format!(
            "STATE_DIRECTORY={} {} --mend || :\n",
            quoted(&self.state),
            quoted(&service.program)
        );
        Part {
            socket_text: service.socket_text(
                "The Bluetooth sharing service's socket for reims-ctl's VMs",
                user,
            ),
            service_text: service.service_text(
                "Shares this host's Bluetooth adapter with reims-ctl's VMs",
                &own,
            ),
            service,
            size,
            settle,
        }
    }

    /// AirDrop's service for `user`, whose program has `size` bytes. It gives CAP_NET_RAW away
    /// itself before it listens to a VM, and holds no file but its state, and no device. The
    /// kernel's settings stay open to it, as it turns IPv6 off on the interfaces it makes.
    fn airdrop_part(&self, user: u32, size: u64) -> Part<'_> {
        let own = format!(
            "{KEEPS_OFF}\n\
             DynamicUser=yes\n\
             StateDirectory={}\n\
             AmbientCapabilities=CAP_NET_ADMIN CAP_NET_RAW\n\
             CapabilityBoundingSet=CAP_NET_ADMIN CAP_NET_RAW\n\
             NoNewPrivileges=yes\n\
             PrivateDevices=yes\n\
             RestrictAddressFamilies=AF_UNIX AF_NETLINK AF_PACKET\n\
             SystemCallFilter=@system-service\n\
             MemoryDenyWriteExecute=yes\n\
             ProtectSystem=strict\n\
             ProtectHome=yes\n\
             PrivateTmp=yes\n",
            airdrop::NAME
        );
        let service = &self.airdrop;
        Part {
            socket_text: service
                .socket_text("The AirDrop service's socket for reims-ctl's VMs", user),
            service_text: service.service_text(
                "Gives reims-ctl's VMs AirDrop through this host's Wi-Fi card",
                &own,
            ),
            service,
            size,
            settle: String::new(),
        }
    }

    /// The shell script that takes the services out, as root, those of which something is there.
    /// The sockets stop first, which would start the services again. Their units go last, by which
    /// reims-ctl knows that there is something to take out ([`Files::is_installed`]): a removal that
    /// ends half way is ended by the next.
    fn remove_script(&self) -> String {
        let mut services = vec![&self.bluetooth, &self.airdrop];
        services.retain(|s| s.is_there());
        let mut kept = vec![quoted(&self.state)];
        if self.airdrop.is_there() {
            kept.extend(self.airdrop_kept.iter().map(|p| quoted(p)));
        }
        let files: Vec<_> = (services.iter())
            .flat_map(|s| [&s.program, &s.service_unit])
            .map(|p| quoted(p))
            .collect();
        let sockets: Vec<_> = services.iter().map(|s| quoted(&s.socket_unit)).collect();
        format!(
            "set -eu\n\
             systemctl disable --now {} || :\n\
             systemctl stop {} || :\n\
             rm -rf -- {}\n\
             {}\
             rm -f -- {}\n\
             rm -f -- {}\n\
             systemctl daemon-reload || :\n",
            units(&services, &["socket"]),
            units(&services, &["service"]),
            kept.join(" "),
            services.iter().map(|s| s.leave_run()).collect::<String>(),
            files.join(" "),
            sockets.join(" "),
        )
    }

    /// Whether there is anything for a removal to take out.
    fn is_installed(&self) -> bool {
        self.state() != State::NotInstalled || self.airdrop_there().is_some()
    }

    /// AirDrop's service, where any of it is installed.
    fn airdrop_there(&self) -> Option<&Service> {
        Some(&self.airdrop).filter(|s| s.is_there())
    }
}

/// The services that are an older install's ([`Files::old`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Old {
    Bluetooth,
    AirDrop,
    Both,
}

impl Old {
    /// This host's, by this install and for the user that runs reims-ctl.
    fn here() -> Option<Old> {
        Files::host().old(&beside_qemu().ok()?, user())
    }

    /// What is told of them at a VM's start.
    fn says(self) -> String {
        let (services, them) = match self {
            Old::Bluetooth => ("Bluetooth sharing service is", "it"),
            Old::AirDrop => ("AirDrop service is", "it"),
            Old::Both => ("Bluetooth sharing and AirDrop services are", "them"),
        };
        format!(
            "this host's {services} from an earlier version of reims-vgpu: {INSTALL} renews {them}"
        )
    }

    /// [`Old::says`], to root.
    fn says_to_root(self) -> String {
        format!(
            "{}. Run that as the user who runs the VMs, without sudo",
            self.says()
        )
    }

    fn bluetooth(self) -> bool {
        self != Old::AirDrop
    }

    fn airdrop(self) -> bool {
        self != Old::Bluetooth
    }

    /// Their names, for a sentence that begins with them.
    fn names(self) -> &'static str {
        match self {
            Old::Bluetooth => "The Bluetooth sharing service is",
            Old::AirDrop => "The AirDrop service is",
            Old::Both => "The Bluetooth sharing and AirDrop services are",
        }
    }

    /// What an update says before it renews them, with what that does to the VMs that `run`.
    fn begins(self, run: &[(String, crate::wireless::Uses)]) -> String {
        let begins = format!("Updating this host's {}. {}", self.named(), self.sudo());
        let lines: Vec<_> = std::iter::once(begins).chain(self.touches(run)).collect();
        lines.join("\n")
    }

    /// What the terminal interface says as it asks whether to renew them.
    fn asked(self, run: &[(String, crate::wireless::Uses)]) -> String {
        let newer = if self == Old::Both {
            "newer ones"
        } else {
            "a newer one"
        };
        let asked = format!(
            "You installed this host's {} with an earlier version of reims-vgpu, and this version \
             brings {newer}. {}",
            self.named(),
            self.sudo()
        );
        let parts: Vec<_> = std::iter::once(asked).chain(self.touches(run)).collect();
        parts.join("\n\n")
    }

    fn named(self) -> &'static str {
        match self {
            Old::Bluetooth => "Bluetooth sharing service",
            Old::AirDrop => "AirDrop service",
            Old::Both => "Bluetooth sharing and AirDrop services",
        }
    }

    /// Why a renewal at a terminal takes a password.
    fn sudo(self) -> String {
        let programs = match self {
            Old::Both => "programs they run",
            _ => "program it runs",
        };
        format!("sudo may ask for your password, as only root can replace the {programs}.")
    }

    /// What a renewal of them does to the VMs that `run`, each with what it has of the services;
    /// None where it does nothing to any.
    ///
    /// A renewed service stops first. The link a VM's adapter has to Bluetooth's then ends, and the
    /// adapter tells macOS that it failed: macOS drops its links and resets it, and it links again,
    /// all by itself and under the same address, so that macOS keeps its pairings. After a stop of
    /// 16 s it was linked again 5 s after the service's return, and a mouse was back 1 s later
    /// (measured on macOS 26.7.2). The driver of its Wi-Fi card asks for the radio again 5 s after
    /// it lost it (guest/wlan/src/RwlnAwdl.hpp, `rwlnAwdlAgainMs`); whether macOS goes on with a
    /// file it was sending is not measured.
    fn touches(self, run: &[(String, crate::wireless::Uses)]) -> Option<String> {
        let names = |has: &dyn Fn(&crate::wireless::Uses) -> bool| {
            let names: Vec<_> = run.iter().filter(|(_, u)| has(u)).map(|(n, _)| n).collect();
            let (last, first) = names.split_last()?;
            Some(match first {
                [] => last.to_string(),
                _ => {
                    let first: Vec<_> = first.iter().map(|n| n.as_str()).collect();
                    format!("{} and {last}", first.join(", "))
                }
            })
        };
        let bluetooth = names(&|u| self.bluetooth() && u.bluetooth).map(|vms| {
            format!(
                "Bluetooth devices of {vms}, and this host's own, disconnect for some seconds. They \
                 stay paired, and Bluetooth comes back by itself."
            )
        });
        let airdrop = names(&|u| self.airdrop() && u.airdrop).map(|vms| {
            format!(
                "A file under way over AirDrop in {vms} may not arrive: send it again. AirDrop comes \
                 back by itself."
            )
        });
        let said: Vec<_> = bluetooth.into_iter().chain(airdrop).collect();
        (!said.is_empty()).then(|| said.join(" "))
    }
}

/// Whether what is installed of `part` is not what an install with the program `carried` puts
/// there.
fn stale(part: &Part, carried: &Path) -> bool {
    let same =
        |path: &Path, text: &str| std::fs::read(path).is_ok_and(|bytes| bytes == text.as_bytes());
    let copy = match (std::fs::read(&part.service.program), std::fs::read(carried)) {
        (Ok(installed), Ok(carried)) => installed == carried,
        // Nothing to renew it with.
        (_, Err(_)) => true,
        (Err(_), _) => false,
    };
    !copy
        || !same(&part.service.socket_unit, &part.socket_text)
        || !same(&part.service.service_unit, &part.service_text)
}

/// The names of `services`' units of these `kinds`, as systemctl takes them.
fn units(services: &[&Service], kinds: &[&str]) -> String {
    let names = (services.iter())
        .flat_map(|s| kinds.iter().map(move |kind| format!("{}.{kind}", s.name)))
        .collect::<Vec<_>>();
    names.join(" ")
}

/// The shell script that installs `parts`, as root, from their programs on its standard input, one
/// after the other: the user's own process reads the user's files.
///
/// Every new file is whole beside its place, and a copy of each one it replaces, before anything
/// installed is touched: a full disk ends it there. From then on whatever fails, or a Ctrl-C, has
/// it put the copies back and start the services that were there. systemd refuses to start a socket
/// whose service runs, so both stop first. A service that failed too often may start again.
fn install_script(parts: &[Part]) -> String {
    let services: Vec<_> = parts.iter().map(|p| p.service).collect();
    let folder = quoted(services[0].program.parent().unwrap_or(Path::new("/")));
    let all = format!("{}.all", quoted(&services[0].program));
    let size: u64 = parts.iter().map(|p| p.size).sum();
    let files: Vec<_> = (services.iter())
        .flat_map(|s| [&s.program, &s.socket_unit, &s.service_unit])
        .map(|p| quoted(p))
        .collect();
    let lines = |of: &dyn Fn(&String) -> String| files.iter().map(of).collect::<String>();
    let (both, sockets) = (
        units(&services, &["socket", "service"]),
        units(&services, &["socket"]),
    );
    let own = |of: &dyn Fn(&Service, String, String) -> String| {
        let line = |s: &&Service| {
            let both = units(&[*s], &["socket", "service"]);
            of(s, quoted(&s.socket_unit), both)
        };
        services.iter().map(line).collect::<String>()
    };
    // What goes back, once the first of it has gone.
    let back = [
        own(&|s, unit, _| {
            format!(
                "[ -e {unit}.old ] || systemctl disable --now {}.socket\n",
                s.name
            )
        }),
        format!("systemctl stop {both}\n"),
        lines(&|f| {
            format!("if [ -e {f}.old ]; then mv -f {f}.old {f} || kept=yes; else rm -f {f}; fi\n")
        }),
        "systemctl daemon-reload\n".into(),
        own(&|s, unit, both| {
            format!(
                "if [ -e {unit} ]; then\n\
                 systemctl reset-failed {both} 2>/dev/null\n\
                 systemctl enable --now {}.socket\n\
                 else\n\
                 {}\
                 fi\n",
                s.name,
                s.leave_run()
            )
        }),
    ]
    .concat();
    let [new, old] = ["new", "old"].map(|x| lines(&|f| format!(" {f}.{x}")));
    let mut script = format!(
        "set -eu\n\
         umask 022\n\
         copied= begun= kept=\n\
         finish() {{\n\
         r=$?\n\
         trap - EXIT\n\
         trap '' HUP INT TERM\n\
         set +e\n\
         if [ $r != 0 ] && [ -n \"$begun\" ]; then\n\
         {back}\
         if [ -n \"$kept\" ]; then\n\
         echo 'The install failed, and could not put back all that was there before. It is in:' >&2\n\
         for f in{old}; do [ ! -e \"$f\" ] || echo \"$f\" >&2; done\n\
         else\n\
         echo 'The install failed, and what was there before is back.' >&2\n\
         fi\n\
         elif [ $r != 0 ]; then\n\
         echo 'The install failed before it changed anything.' >&2\n\
         fi\n\
         [ -z \"$copied\" ] || [ -n \"$kept\" ] || rm -f{old}\n\
         rm -f {all}{new}\n\
         exit $r\n\
         }}\n\
         trap finish EXIT\n\
         trap 'exit 1' HUP INT TERM\n\
         mkdir -p {folder}\n\
         rm -f{new}\n\
         cat >{all}\n\
         [ $(wc -c <{all}) -eq {size} ]\n"
    );
    let mut first = 1;
    for p in parts {
        let s = p.service;
        let [program, socket_unit, service_unit] =
            [&s.program, &s.socket_unit, &s.service_unit].map(|p| quoted(p));
        script.push_str(&format!(
            "tail -c +{first} {all} | head -c {size} >{program}.new\n\
             [ $(wc -c <{program}.new) -eq {size} ]\n\
             chmod 755 {program}.new\n\
             printf %s {} >{socket_unit}.new\n\
             printf %s {} >{service_unit}.new\n",
            crate::qemu::quote(&p.socket_text),
            crate::qemu::quote(&p.service_text),
            size = p.size,
        ));
        first += p.size;
    }
    // The copies that are there may be the last ones of an install that couldn't put them back: they
    // stay until this one's files are whole beside them.
    script.push_str(&format!("rm -f {all}\ncopied=yes\nrm -f{old}\n"));
    script.push_str(&lines(&|f| format!("[ ! -e {f} ] || cp -p {f} {f}.old\n")));
    script.push_str("begun=yes\n");
    script.push_str(&own(&|_, unit, both| {
        format!("[ ! -e {unit} ] || systemctl stop {both} || :\n")
    }));
    script.push_str(&lines(&|f| format!("mv -f {f}.new {f}\n")));
    script.push_str(&format!(
        "! command -v restorecon >/dev/null || restorecon {}\n\
         systemctl daemon-reload\n\
         systemctl reset-failed {both} 2>/dev/null || :\n\
         {}\
         systemctl enable --now {sockets}\n",
        files.join(" "),
        parts.iter().map(|p| p.settle.as_str()).collect::<String>(),
    ));
    script
}

/// `path` as a shell's word.
fn quoted(path: &Path) -> String {
    crate::qemu::quote(&path.display().to_string())
}

/// The program an install of reims-vgpu puts beside QEMU, for the service to be installed from.
fn beside_qemu() -> Result<PathBuf> {
    let qemu = crate::install::qemu_binary(Profile::Q35X86_64)?;
    let program = qemu.with_file_name(NAME);
    if !program.is_file() {
        bail!(
            "{} is missing: {}",
            program.display(),
            crate::install::run_install_again()
        );
    }
    Ok(program)
}

/// AirDrop's program beside QEMU and what it says of this computer's Wi-Fi card, where this install
/// has AirDrop.
fn airdrop_here(host: Host) -> Option<(PathBuf, airdrop::Card)> {
    let qemu = crate::install::qemu_binary(Profile::Q35X86_64).ok()?;
    Some((airdrop::program(host, &qemu)?, airdrop::card(host, &qemu)?))
}

/// AirDrop's program, where an install on `host` puts its service there too: where this computer's
/// Wi-Fi card can do it, or it is there, to be renewed.
fn with_airdrop(host: Host) -> Option<PathBuf> {
    airdrop_here(host)
        .filter(|(_, card)| card.can || Files::host().airdrop_there().is_some())
        .map(|(program, _)| program)
}

/// What an install on `host` does ([`what`]).
pub fn what_here(host: Host) -> &'static str {
    what(with_airdrop(host).is_some())
}

/// [`in_short`] of `host`.
pub fn in_short_here(host: Host) -> Words {
    in_short(with_airdrop(host).is_some())
}

/// The user the service is installed for: whoever runs reims-ctl.
#[cfg(unix)]
fn user() -> u32 {
    crate::os::uid()
}

/// No Windows host has the service.
#[cfg(windows)]
fn user() -> u32 {
    0
}

/// What is told of the service at a VM's start where it is an older install's, or AirDrop's is;
/// None where they are this one's, or not there.
pub fn renewal() -> Option<String> {
    Old::here().map(Old::says)
}

/// What the [`renew`] of the services that [`renewal`] tells of does to the VMs that run now, in
/// whole sentences; None where none of them uses those services.
pub fn renewal_touches() -> Option<String> {
    Old::here()?.touches(&that_run())
}

/// What an update says before it has [`renew`] ask for the password at the terminal; None where
/// [`renewal`] tells of nothing.
pub fn renewal_begins() -> Option<String> {
    let begins = Old::here()?.begins(&that_run());
    Some(format!("{begins}{}", why_now("\n", &Files::host())))
}

/// What the terminal interface says as it asks whether to renew them; None where [`renewal`] tells of
/// nothing.
pub fn renewal_asked() -> Option<String> {
    let asked = Old::here()?.asked(&that_run());
    Some(format!("{asked}{}", why_now("\n\n", &Files::host())))
}

/// Why a renewal is not to wait, after `apart`, where the AirDrop service in `files` is one that no
/// VM is given ([`Files::airdrop_is_older`]); else nothing.
fn why_now(apart: &str, files: &Files) -> String {
    if !files.airdrop_is_older() {
        return String::new();
    }
    format!(
        "{apart}The earlier AirDrop service can cut this computer off its Wi-Fi. VMs \
         you start from now on don't use it, and one that runs already does until it is updated."
    )
}

/// The user's VMs, each with what it uses of the services now.
fn that_run() -> Vec<(String, crate::wireless::Uses)> {
    let vms = crate::vm::Registry::load().unwrap_or_default().vms;
    (vms.iter())
        .filter_map(|e| crate::vm::Vm::load(&e.dir).ok())
        .map(|vm| (vm.name().to_string(), crate::wireless::uses(&vm)))
        .collect()
}

/// Whether the user said "not now" to a renewal ([`put_off_renewal`]) and the services this install
/// carries are still those of then: the next ones are asked about again.
pub fn renewal_put_off() -> bool {
    let put_off = std::fs::read_to_string(put_off_file()).ok();
    put_off.is_some_and(|version| carried_version().is_some_and(|now| now == version.trim()))
}

/// Keeps that the user said "not now" to the renewal of the services this install carries.
pub fn put_off_renewal() -> Result<()> {
    let version = carried_version().context("no service to renew with")?;
    let file = put_off_file();
    if let Some(folder) = file.parent() {
        std::fs::create_dir_all(folder).with_context(|| folder.display().to_string())?;
    }
    crate::record::replace(&file, format!("{version}\n").as_bytes())
        .with_context(|| format!("write {}", file.display()))
}

fn put_off_file() -> PathBuf {
    crate::paths::config_dir().join(PUT_OFF)
}

/// [`renewal`] for root, as in `sudo reims-ctl update`, for whom no service is: of the user's whose
/// they are, who is to renew them.
pub fn renewal_told_to_root() -> Option<String> {
    let files = Files::host();
    let whose = owner(&files.bluetooth.socket).filter(|_| user() == 0)?;
    let old = files.old_where(&beside_qemu().ok()?, whose, State::AnotherUsers)?;
    Some(old.says_to_root())
}

/// The user whose the file at `path` is.
#[cfg(unix)]
fn owner(path: &Path) -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path).ok().map(|m| m.uid())
}

/// No Windows host has the service.
#[cfg(windows)]
fn owner(_: &Path) -> Option<u32> {
    None
}

/// The version of the services this install carries.
fn carried_version() -> Option<String> {
    Files::host().version(&beside_qemu().ok()?, user())
}

/// How the service stands on this host, for `reims-ctl bluetooth-sharing`.
pub fn status(host: Host) -> String {
    if host.os != Os::Linux {
        return ONLY_LINUX.into();
    }
    let files = Files::host();
    let adapter = match files.has_adapter() {
        true => "",
        false => " This host has no Bluetooth adapter now.",
    };
    let old = Old::here();
    let state = match files.state() {
        State::NotInstalled => format!("not installed: {INSTALL} installs it"),
        State::AnotherUsers => {
            format!("installed for another user: {INSTALL} makes it yours instead")
        }
        State::NotListening => format!("installed, but {NOT_LISTENING}"),
        State::NoSystemd => {
            let program = beside_qemu().map_or_else(|e| e.to_string(), |p| p.display().to_string());
            format!("not running (its program: {program}): {BY_HAND}")
        }
        State::Ready if !files.on_systemd() => {
            "running: a VM with --wireless on has this host's Bluetooth".into()
        }
        State::Ready => match old {
            Some(Old::Bluetooth | Old::Both) => {
                format!("installed, from an earlier version: {INSTALL} renews it")
            }
            Some(Old::AirDrop) | None => {
                "installed: a VM with --wireless on has this host's Bluetooth".into()
            }
        },
    };
    let airdrop = match airdrop_here(host) {
        Some((_, card)) => {
            let old = matches!(old, Some(Old::AirDrop | Old::Both));
            let says = airdrop::service_says(&card, &files, old);
            format!(" {says}")
        }
        None => String::new(),
    };
    format!("The Bluetooth sharing service is {state}.{adapter}{airdrop}")
}

/// Why nothing of this is there on another host.
const ONLY_LINUX: &str = "Bluetooth sharing is for Linux hosts";

/// What to do on a host without systemd.
pub const BY_HAND: &str = "reims-ctl installs it only where systemd runs, and \"On Linux without \
                           systemd\" in docs/wireless.md says how to run it by hand";

/// What a socket that is not there is a matter of.
pub const NOT_LISTENING: &str = "it is stopped (systemctl status reims-vgpu-bt-arbiter says why): \
                                 reims-ctl bluetooth-sharing install starts it again";

/// Whether the user, told what an install does ([`what`]), wants it: asked by `confirm`.
fn offer(airdrop: bool, confirm: &dyn Fn(&str) -> bool) -> bool {
    println!("{}", what(airdrop));
    confirm(QUESTION)
}

/// The program an [`install`] gives the service, or why the user can't install it on `host`.
pub fn installable(host: Host) -> Result<PathBuf> {
    refuse_elsewhere(host)?;
    if user() == 0 {
        bail!(
            "run {INSTALL} as the user who runs the VMs, without sudo: it asks for sudo itself, and \
             the service is that user's alone"
        );
    }
    beside_qemu()
}

/// What asks the user for the password that an install as root takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Asks {
    /// sudo, at the terminal reims-ctl runs in.
    Terminal,
    /// The desktop, in a window of its own, by polkit's pkexec.
    Window,
}

/// Puts this install's services in the place of the older ones that [`renewal`] tells of, and
/// returns what was done. It asks nothing but the password, by `asks`, and installs none that was
/// not there.
pub fn renew(asks: Asks) -> Result<String> {
    let program = installable(Host::current())?;
    let files = Files::host();
    let Some(old) = files.old(&program, user()) else {
        return Ok("The services are this version's already".into());
    };
    let airdrop = program.with_file_name(airdrop::NAME);
    let (parts, programs) = files.renewed(old, &program, &airdrop, user())?;
    put_there(&parts, &programs, asks).map_err(|e| match e.downcast::<NoDialog>() {
        Ok(e) => NoDialog(format!("Not updated: {e}")).into(),
        Err(e) => anyhow!("Not updated: {e:#}"),
    })?;
    for part in &parts {
        if files.state_of(part.service) != State::Ready {
            bail!(
                "{} is updated, but it is stopped (systemctl status {0} says why): {INSTALL} \
                 starts it again",
                part.service.name
            );
        }
    }
    Ok(format!("{} updated", old.names()))
}

/// Installs the service for the user that runs reims-ctl, or renews it, and AirDrop's with it where
/// this computer's Wi-Fi card can do it, once `confirm` said yes to what it does.
pub fn install(host: Host, confirm: &dyn Fn(&str) -> bool) -> Result<String> {
    let program = installable(host)?;
    let airdrop = with_airdrop(host);
    if !offer(airdrop.is_some(), confirm) {
        return Ok("Nothing was installed".into());
    }
    let files = Files::host();
    let mut parts = vec![files.bluetooth_part(user(), size(&program)?)];
    if let Some(airdrop) = &airdrop {
        parts.push(files.airdrop_part(user(), size(airdrop)?));
    }
    let programs = std::iter::once(&program).chain(&airdrop);
    let programs: Vec<_> = programs.map(PathBuf::as_path).collect();
    put_there(&parts, &programs, Asks::Terminal)?;
    if files.state() != State::Ready {
        bail!("the Bluetooth sharing service is installed, but {NOT_LISTENING}");
    }
    if airdrop.is_none() {
        return Ok("The Bluetooth sharing service is installed".into());
    }
    match files.airdrop_state() {
        State::Ready => {
            println!(
                "Asking about this host's Wi-Fi card for AirDrop, which can take some seconds"
            );
            // The first question to the service, while the user is there.
            let says = airdrop_here(host).map(|(_, card)| format!(". {}", card.says));
            let says = says.unwrap_or_default();
            Ok(format!(
                "The Bluetooth sharing and AirDrop services are installed{says}"
            ))
        }
        _ => bail!(
            "the Bluetooth sharing service is installed, and so is AirDrop's, but that is stopped \
             (systemctl status {} says why): {INSTALL} starts it again",
            airdrop::NAME
        ),
    }
}

/// The size of the program `program`.
fn size(program: &Path) -> Result<u64> {
    let there = std::fs::metadata(program).with_context(|| program.display().to_string());
    there.map(|m| m.len())
}

/// Runs the script that installs `parts` from their `programs`, as root.
fn put_there(parts: &[Part], programs: &[&Path], asks: Asks) -> Result<()> {
    let mut read = Command::new("cat")
        .arg("--")
        .args(programs)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .context("run cat")?;
    let from = read.stdout.take().map_or(Stdio::null(), Stdio::from);
    let script = install_script(parts);
    let done = match asks {
        Asks::Terminal => as_root(&script, from, ""),
        Asks::Window => by_the_desktop("pkexec".as_ref(), &script, from),
    };
    // It ended as its reader did.
    crate::ask::end_within(&mut read, std::time::Duration::from_secs(1));
    done
}

/// Takes the service out, and what it kept, and AirDrop's where it is there.
pub fn remove(host: Host) -> Result<String> {
    refuse_elsewhere(host)?;
    let files = Files::host();
    let airdrop = files.airdrop_there().is_some();
    if !files.is_installed() {
        return Ok("The Bluetooth sharing service is not installed".into());
    }
    if airdrop {
        println!(
            "Removing the Bluetooth sharing and AirDrop services, their programs and their units, \
             with sudo"
        );
    } else {
        println!("Removing the Bluetooth sharing service, its program and its units, with sudo");
    }
    let half = ", so it may be half done: run it again";
    as_root(&files.remove_script(), Stdio::null(), half)?;
    Ok(if airdrop {
        "The Bluetooth sharing and AirDrop services are removed: VMs have no Bluetooth of this \
         host's and no AirDrop"
    } else {
        "The Bluetooth sharing service is removed: VMs have no Bluetooth of this host's"
    }
    .into())
}

/// Refuses a host the service is not for.
fn refuse_elsewhere(host: Host) -> Result<()> {
    if host.os != Os::Linux {
        bail!("{ONLY_LINUX}");
    }
    if !Files::host().on_systemd() {
        bail!("the Bluetooth sharing service can't be installed on this host: {BY_HAND}");
    }
    Ok(())
}

/// Runs the shell script `script` as root through sudo, which asks for the user's password at
/// their terminal, with `input` as its standard input. Where it fails, the error ends with what
/// that `leaves`. Ctrl-C there ends sudo alone
/// ([`crate::os::run_in_terminal`]): the interface may be making a VM meanwhile.
fn as_root(script: &str, input: Stdio, leaves: &str) -> Result<()> {
    let mut sudo = Command::new("sudo");
    sudo.args(["sh", "-c", script]).stdin(input);
    match crate::os::run_in_terminal(sudo) {
        Err(e) if e.kind() == ErrorKind::NotFound => {
            bail!("sudo is not installed, which the Bluetooth sharing service is installed with")
        }
        Err(e) => Err(e).context("run sudo"),
        Ok(s) if !s.success() => bail!("sudo did not finish it ({s}){leaves}"),
        Ok(_) => Ok(()),
    }
}

/// Why the desktop asked for no password: it has nothing that does, as a session with no polkit
/// agent. A terminal can ask for it.
#[derive(Debug)]
pub struct NoDialog(String);

impl std::fmt::Display for NoDialog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NoDialog {}

/// What [`by_the_desktop`] has pkexec's shell run: the script it is given, any failure of which is a
/// 1, as 126 and 127 are pkexec's own.
const ITS_FAILURE: &str = "/bin/sh -c \"$0\" || exit 1";

/// The last word of what pkexec runs, which the shell ignores: the desktop's question shows the
/// command by its first 38 characters and its last 37, so it ends in this.
const WHAT_FOR: &str = "reims-ctl updates your VMs' services";

/// Runs the shell script `script` as root by polkit's `pkexec`, with `input` as its standard input:
/// the desktop asks for the password in a window of its own. pkexec never asks on the terminal this
/// was started from, which the user need not see.
#[expect(clippy::disallowed_methods, reason = "a person answers it")]
fn by_the_desktop(pkexec: &Path, script: &str, input: Stdio) -> Result<()> {
    let mut asked = Command::new(pkexec);
    asked
        .args(["--disable-internal-agent", "/bin/sh", "-c", ITS_FAILURE])
        .args([script, WHAT_FOR])
        // One that /etc/shells has not, pkexec refuses.
        .env_remove("SHELL")
        .stdin(input)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let ended = match asked.output() {
        Err(e) if e.kind() == ErrorKind::NotFound => bail!(NoDialog(format!(
            "this desktop has no pkexec to ask for your password with. Run {INSTALL} in a terminal"
        ))),
        ended => ended.context("run pkexec")?,
    };
    let said = String::from_utf8_lossy(&ended.stderr);
    match ended.status.code() {
        Some(0) => Ok(()),
        // pkexec(1), "RETURN VALUE".
        Some(126) => bail!("the question for the password was closed"),
        // pkexec's own words for a wrong password, and for a user who may not run it at all. Its 127
        // is also that nothing here could ask.
        Some(127) if said.contains("Not authorized") => {
            bail!("no administrator's password was given")
        }
        Some(127) => bail!(NoDialog(format!(
            "this desktop has nothing that asks for your password. Run {INSTALL} in a terminal, \
             which asks for it there"
        ))),
        _ => {
            let last = said.lines().rfind(|l| !l.trim().is_empty());
            bail!("{}", last.unwrap_or("the install ended early"))
        }
    }
}

#[cfg(all(test, unix))]
mod tests;

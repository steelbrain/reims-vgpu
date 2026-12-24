//! The host's Bluetooth sharing service, which gives a VM's Bluetooth adapter the host's own while
//! the host goes on using it ([`crate::wireless`]), and its one installation,
//! `reims-ctl bluetooth-sharing install`.
//!
//! The service is the program [`NAME`] (`crates/reims-vgpu-bt-arbiter`), which an install of
//! reims-vgpu puts beside QEMU ([`beside_qemu`]). It takes the host's adapter whole and gives the
//! host's own Bluetooth a virtual one, which needs CAP_NET_ADMIN and /dev/vhci, so systemd runs it
//! as root: a copy of root's own ([`PROGRAM`]), as a service that ran the user's file would give
//! root to whatever writes there. Its socket unit listens on [`SOCKET`], the user's alone, and
//! starts it as the first VM's adapter connects; it ends by itself 5 minutes after the last one
//! left, and the host has its adapter back.
//!
//! Nothing here runs unless the user asks for it: [`install`] says first what it installs
//! ([`WHAT`]) and runs one shell script through one `sudo`, and [`remove`] takes all of it out.

use crate::bluetooth_address::Address;
use crate::host::{Host, Os};
use anyhow::{Context, Result, bail};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// The service's program, and its units' name.
pub const NAME: &str = "reims-vgpu-bt-arbiter";

/// Root's copy of the program, which the service runs.
const PROGRAM: &str = "/usr/local/libexec/reims-vgpu-bt-arbiter";
/// Where systemd reads the units of this host's administrator.
const UNITS: &str = "/etc/systemd/system";
/// The socket a VM's adapter connects to (`reims_vgpu_wireless::bluetooth::sharing::SOCKET`).
const SOCKET: &str = "/run/reims-vgpu-bt-arbiter/guests";
/// The service's state: whose each paired device's key is, the host's or a VM's, which root alone
/// reads, and which adapter it took first ([`ADAPTER`]).
const STATE: &str = "/var/lib/reims-vgpu-bt-arbiter";
/// The file in the service's state with the address of the adapter it took first, which it goes on
/// taking where the host has several, and every user may read.
const ADAPTER: &str = "adapter";
/// Linux's list of the UNIX sockets there are, by their paths.
const LISTENERS: &str = "/proc/net/unix";
/// Linux's Bluetooth controllers, and their links.
const CONTROLLERS: &str = "/sys/class/bluetooth";
/// There where systemd runs the host (sd_booted(3)).
const SYSTEMD: &str = "/run/systemd/system";

/// The command that installs the service, or renews it.
pub const INSTALL: &str = "reims-ctl bluetooth-sharing install";

/// What an install does, said before it asks.
pub const WHAT: &str = "\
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

/// What it asks then.
pub const QUESTION: &str = "Install it now with sudo?";

/// The files the service is made of, and what it is found by: the host's own, or a test's.
pub struct Files {
    program: PathBuf,
    socket_unit: PathBuf,
    service_unit: PathBuf,
    socket: PathBuf,
    listeners: PathBuf,
    state: PathBuf,
    controllers: PathBuf,
}

/// Whether a VM of this user's can use the service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// It is not installed.
    NotInstalled,
    /// It is installed for another user of the host.
    AnotherUsers,
    /// It is installed, and systemd does not listen on its socket: the socket unit was stopped, or
    /// failed as the service did too often ([`Files::service_text`]), after which it stays off.
    NotListening,
    /// It is installed for this user, and starts as a VM's adapter connects.
    Ready,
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
        Files {
            program: PROGRAM.into(),
            socket_unit: Path::new(UNITS).join(format!("{NAME}.socket")),
            service_unit: Path::new(UNITS).join(format!("{NAME}.service")),
            socket: SOCKET.into(),
            listeners: LISTENERS.into(),
            state: STATE.into(),
            controllers: CONTROLLERS.into(),
        }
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

    /// Whether a VM of this user's can use the service.
    pub fn state(&self) -> State {
        if !self.socket_unit.exists() {
            State::NotInstalled
        } else if !self.listens() {
            State::NotListening
        } else if crate::os::is_anothers(&self.socket) {
            State::AnotherUsers
        } else {
            State::Ready
        }
    }

    /// Whether anything listens on the socket, by Linux's list: a connection to it, which would tell
    /// too, starts the service. A failed unit can leave the socket's file.
    fn listens(&self) -> bool {
        /// The flags of a socket that listens (`__SO_ACCEPTCON`, net/unix/af_unix.c).
        const LISTENS: &str = "00010000";
        let listeners = std::fs::read_to_string(&self.listeners).unwrap_or_default();
        listeners.lines().any(|line| {
            // Num RefCount Protocol Flags Type St Inode Path
            let mut fields = line.split_whitespace();
            fields.nth(3) == Some(LISTENS) && fields.nth(3).map(Path::new) == Some(&*self.socket)
        })
    }

    /// Whether what is installed is not what an install of `program` for `user` puts there, as
    /// after an update of reims-vgpu. It works on, as it did.
    fn stale(&self, program: &Path, user: u32) -> bool {
        let same = |path: &Path, text: &str| {
            std::fs::read(path).is_ok_and(|bytes| bytes == text.as_bytes())
        };
        let copy = match (std::fs::read(&self.program), std::fs::read(program)) {
            (Ok(installed), Ok(carried)) => installed == carried,
            // Nothing to renew it with.
            (_, Err(_)) => true,
            (Err(_), _) => false,
        };
        !copy
            || !same(&self.socket_unit, &self.socket_text(user))
            || !same(&self.service_unit, &self.service_text())
    }

    /// The socket unit: the guests' socket, the user `user`'s alone.
    fn socket_text(&self, user: u32) -> String {
        format!(
            "# Written by {INSTALL}\n\
             [Unit]\n\
             Description=The Bluetooth sharing service's socket for reims-ctl's VMs\n\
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

    /// The service unit. A service that crashes leaves the VM's adapter waiting on the socket, for
    /// which systemd would start it again at once and for ever: after 5 starts in a minute it stops
    /// listening. A VM that is restarted makes no such start, as the service goes on for 5 minutes
    /// after the last one left. The service can't have a network namespace of its own: Bluetooth's
    /// sockets are the host's alone (net/bluetooth/af_bluetooth.c, `bt_sock_create`).
    fn service_text(&self) -> String {
        format!(
            "# Written by {INSTALL}\n\
             [Unit]\n\
             Description=Shares this host's Bluetooth adapter with reims-ctl's VMs\n\
             StartLimitIntervalSec=60\n\
             StartLimitBurst=5\n\
             \n\
             [Service]\n\
             Type=notify\n\
             ExecStart={}\n\
             StateDirectory={NAME}\n\
             StateDirectoryMode=0755\n\
             CapabilityBoundingSet=CAP_NET_ADMIN\n\
             NoNewPrivileges=yes\n\
             DevicePolicy=closed\n\
             DeviceAllow=/dev/vhci rw\n\
             DeviceAllow=/dev/rfkill rw\n\
             RestrictAddressFamilies=AF_UNIX AF_BLUETOOTH\n\
             ProtectSystem=strict\n\
             ProtectHome=yes\n\
             PrivateTmp=yes\n",
            self.program.display()
        )
    }

    /// The shell script that installs the service for `user`, as root, from the program on its
    /// standard input: the user's own process reads the user's file. The new program replaces the
    /// old one whole, and systemd refuses to start a socket whose service runs, so both stop
    /// first. A service that failed too often may start again.
    fn install_script(&self, user: u32) -> String {
        let [program, socket_unit, service_unit] =
            [&self.program, &self.socket_unit, &self.service_unit].map(|p| quoted(p));
        let folder = quoted(self.program.parent().unwrap_or(Path::new("/")));
        format!(
            "set -eu\n\
             umask 022\n\
             mkdir -p {folder}\n\
             cat >{program}.new\n\
             chmod 755 {program}.new\n\
             [ ! -e {socket_unit} ] || systemctl stop {NAME}.socket {NAME}.service || :\n\
             mv -f {program}.new {program}\n\
             printf %s {} >{socket_unit}\n\
             printf %s {} >{service_unit}\n\
             ! command -v restorecon >/dev/null || restorecon {program} {socket_unit} {service_unit}\n\
             systemctl daemon-reload\n\
             systemctl reset-failed {NAME}.socket {NAME}.service || :\n\
             systemctl enable --now {NAME}.socket\n",
            crate::qemu::quote(&self.socket_text(user)),
            crate::qemu::quote(&self.service_text()),
        )
    }

    /// The shell script that takes the service out, as root. The socket stops first, which would
    /// start the service again.
    fn remove_script(&self) -> String {
        let files = [&self.socket_unit, &self.service_unit, &self.program].map(|p| quoted(p));
        format!(
            "set -eu\n\
             systemctl disable --now {NAME}.socket || :\n\
             systemctl stop {NAME}.service || :\n\
             rm -f -- {}\n\
             rm -rf -- {}\n\
             systemctl daemon-reload\n",
            files.join(" "),
            quoted(&self.state)
        )
    }
}

/// `path` as a shell's word.
fn quoted(path: &Path) -> String {
    crate::qemu::quote(&path.display().to_string())
}

/// The program an install of reims-vgpu puts beside QEMU, for the service to be installed from.
fn beside_qemu() -> Result<PathBuf> {
    let qemu = crate::install::qemu_binary(crate::host::Profile::Q35X86_64)?;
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

/// What is told of the service at a VM's start where it is an older install's; None where it is
/// this one's, or not there.
pub fn renewal() -> Option<String> {
    let files = Files::host();
    let old = files.state() == State::Ready
        && beside_qemu().is_ok_and(|program| files.stale(&program, user()));
    old.then(|| {
        format!(
            "this host's Bluetooth sharing service is from an earlier version of reims-vgpu: \
             {INSTALL} renews it"
        )
    })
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
    let state = match files.state() {
        State::NotInstalled => format!("not installed: {INSTALL} installs it"),
        State::AnotherUsers => {
            format!("installed for another user: {INSTALL} makes it yours instead")
        }
        State::NotListening => format!("installed, but {NOT_LISTENING}"),
        State::Ready => match renewal() {
            Some(_) => format!("installed, from an earlier version: {INSTALL} renews it"),
            None => "installed: a VM with --wireless on has this host's Bluetooth".into(),
        },
    };
    format!("The Bluetooth sharing service is {state}.{adapter}")
}

/// Why nothing of this is there on another host.
const ONLY_LINUX: &str = "Bluetooth sharing is for Linux hosts";

/// What a socket that is not there is a matter of.
pub const NOT_LISTENING: &str = "it is stopped (systemctl status reims-vgpu-bt-arbiter says why): \
                                 reims-ctl bluetooth-sharing install starts it again";

/// Whether the user, told what an install does ([`WHAT`]), wants it: asked by `confirm`.
fn offer(confirm: &dyn Fn(&str) -> bool) -> bool {
    println!("{WHAT}");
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

/// Installs the service for the user that runs reims-ctl, or renews it, once `confirm` said yes to
/// what it does.
pub fn install(host: Host, confirm: &dyn Fn(&str) -> bool) -> Result<String> {
    let program = installable(host)?;
    if !offer(confirm) {
        return Ok("Nothing was installed".into());
    }
    let files = Files::host();
    let from = std::fs::File::open(&program).with_context(|| program.display().to_string())?;
    as_root(&files.install_script(user()), from.into())?;
    match files.state() {
        State::Ready => Ok("The Bluetooth sharing service is installed".into()),
        _ => bail!("the Bluetooth sharing service is installed, but {NOT_LISTENING}"),
    }
}

/// Takes the service out, and what it kept.
pub fn remove(host: Host) -> Result<String> {
    refuse_elsewhere(host)?;
    let files = Files::host();
    if files.state() == State::NotInstalled {
        return Ok("The Bluetooth sharing service is not installed".into());
    }
    println!("Removing the Bluetooth sharing service, its program and its units, with sudo");
    as_root(&files.remove_script(), Stdio::null())?;
    Ok("The Bluetooth sharing service is removed: VMs have no Bluetooth of this host's".into())
}

/// Refuses a host the service is not for.
fn refuse_elsewhere(host: Host) -> Result<()> {
    if host.os != Os::Linux {
        bail!("{ONLY_LINUX}");
    }
    if !Path::new(SYSTEMD).is_dir() {
        bail!("the Bluetooth sharing service needs systemd, which this host doesn't run");
    }
    Ok(())
}

/// Runs the shell script `script` as root through sudo, which asks for the user's password at
/// their terminal, with `input` as its standard input. Ctrl-C there ends sudo alone
/// ([`crate::os::run_in_terminal`]): the interface may be making a VM meanwhile.
fn as_root(script: &str, input: Stdio) -> Result<()> {
    let mut sudo = Command::new("sudo");
    sudo.args(["sh", "-c", script]).stdin(input);
    match crate::os::run_in_terminal(sudo) {
        Err(e) if e.kind() == ErrorKind::NotFound => {
            bail!("sudo is not installed, which the Bluetooth sharing service is installed with")
        }
        Err(e) => Err(e).context("run sudo"),
        Ok(s) if !s.success() => bail!("sudo did not finish it ({s}), so it may be half done"),
        Ok(_) => Ok(()),
    }
}

#[cfg(all(test, unix))]
mod tests;

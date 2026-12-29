//! A VM on the host's own network (`--network bridged`): its network card is on a bridge of Linux's
//! that holds the host's network card, so the VM has an address of its own there, as another
//! computer has, and finds and is found by the others.
//!
//! All of it is the host's and QEMU's: the bridge is the host's own or one NetworkManager makes, and
//! each start has QEMU's `qemu-bridge-helper` put a tap device on it. `reims-ctl bridge install` sets
//! that up once, with sudo ([`install`]):
//! - root's copy of the helper that came with QEMU ([`HELPER`]), which may change the host's network
//!   (CAP_NET_ADMIN) and which the user's group alone may run. A copy of root's own, as the right on
//!   a file the user can write would be the user's;
//! - the helper's list of the bridges it may use ([`LIST`]), which holds one, and is where reims-ctl
//!   reads which one VMs go on;
//! - where the host has no bridge on its network card, one, by NetworkManager (`bridge/make.sh`). It
//!   takes the card's address, so the host stays where it was. NetworkManager takes it back by itself
//!   unless the user says that the network still works. `bridge/unmake.sh` takes it out again.
//!
//! Wired networks only. A Wi-Fi access point takes frames from the one address that joined it, and
//! Linux puts no joined Wi-Fi card on a bridge (`IFF_DONT_BRIDGE`, net/wireless/core.c). macvtap,
//! which needs no bridge, needs root at each start and keeps the host and the VM apart. A Mac and
//! Windows have no way that needs neither an approval of Apple's nor a driver of somebody else's
//! ([`for_host`]).

use crate::host::{Host, Os, Profile};
use crate::vm::Vm;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Root's copy of QEMU's helper. It reads its list beside itself, as its build has the two folders
/// (`get_relocated_path`, util/cutils.c).
pub const HELPER: &str = "/usr/local/lib/reims-ctl/libexec/qemu-bridge-helper";
/// The helper's list of the bridges it may put a VM on, in its own words: `allow NAME`.
pub const LIST: &str = "/usr/local/lib/reims-ctl/etc/qemu/bridge.conf";
/// The folder of the two, reims-ctl's alone.
const FOLDER: &str = "/usr/local/lib/reims-ctl";
/// The bridge reims-ctl has NetworkManager make.
const OURS: &str = "reimsbr0";
/// Its connection's name there, as `bridge/make.sh` gives it.
const CONNECTION: &str = "reims-ctl bridge";
/// How many seconds the user has to say that the network still works.
const SECONDS: u32 = 60;

pub const INSTALL: &str = "reims-ctl bridge install";

const MAKE: &str = include_str!("bridge/make.sh");
const UNMAKE: &str = include_str!("bridge/unmake.sh");

/// What a Mac says of a bridged VM, and what Windows says.
const ON_A_MAC: &str = "a VM on a Mac can't be bridged onto your network: macOS allows that only to \
                        root and to programs Apple has approved for it. --network true gives it the \
                        Mac's own connection";
const ON_WINDOWS: &str = "a VM on Windows can't be bridged onto your network: QEMU can do that there \
                          only with another project's network driver. --network true gives it this \
                          computer's own connection";
/// What a host on Wi-Fi alone says.
const WIRED_ONLY: &str = "this computer is on its network by Wi-Fi, and Linux can't bridge a VM onto \
                          a Wi-Fi network: connect it with a network cable";

/// Refuses a host whose VMs can't be bridged at all.
pub fn for_host(host: Host) -> Result<()> {
    match host.os {
        Os::Linux => Ok(()),
        Os::Mac => bail!("{ON_A_MAC}"),
        Os::Windows => bail!("{ON_WINDOWS}"),
        Os::Other => bail!("{}", crate::host::UNSUPPORTED),
    }
}

/// The files of the host's that this goes by: its own, or a test's.
struct Files {
    helper: PathBuf,
    list: PathBuf,
    /// Linux's network interfaces, a folder each.
    interfaces: PathBuf,
    /// Its IPv4 routes.
    routes: PathBuf,
    /// Whether bridged frames go through the host's iptables, there with `br_netfilter` alone.
    filtered: PathBuf,
}

/// What of the host's a bridge for its VMs is made of.
#[derive(Debug, PartialEq, Eq)]
enum Way {
    /// It has one: the bridge of that name, on its network card already.
    There(String),
    /// Its wired network card, to make one of.
    Make(String),
}

impl Files {
    fn host() -> Files {
        #[cfg(not(test))]
        let root = Path::new("/");
        #[cfg(test)]
        let root = &crate::testenv::services_root();
        Files::under(root)
    }

    /// Those of a host whose files are in `root`.
    fn under(root: &Path) -> Files {
        let at = |path: &str| root.join(path.trim_start_matches('/'));
        Files {
            helper: at(HELPER),
            list: at(LIST),
            interfaces: at("/sys/class/net"),
            routes: at("/proc/net/route"),
            filtered: at("/proc/sys/net/bridge/bridge-nf-call-iptables"),
        }
    }

    /// The bridge VMs go on, by the helper's list.
    fn listed(&self) -> Option<String> {
        let list = std::fs::read_to_string(&self.list).ok()?;
        let name = list.lines().find_map(|l| l.strip_prefix("allow "))?.trim();
        (!name.is_empty()).then(|| name.to_string())
    }

    fn is_bridge(&self, name: &str) -> bool {
        self.interfaces.join(name).join("bridge").is_dir()
    }

    /// The interfaces on the bridge `name`.
    fn ports(&self, name: &str) -> Vec<String> {
        names(&self.interfaces.join(name).join("brif"))
    }

    /// Whether the interface `name` is a device of the computer's, or stands on one, as a bond of
    /// two cards and a VLAN of one do.
    fn is_card(&self, name: &str) -> bool {
        let folder = self.interfaces.join(name);
        folder.join("device").exists()
            || (names(&folder).iter())
                .filter_map(|n| n.strip_prefix("lower_"))
                .any(|lower| lower != name && self.interfaces.join(lower).join("device").exists())
    }

    fn is_wifi(&self, name: &str) -> bool {
        let folder = self.interfaces.join(name);
        folder.join("wireless").exists() || folder.join("phy80211").exists()
    }

    /// Whether the bridge `name` holds a network card of the computer's: one of libvirt's or
    /// Docker's own has none, and is on no network but the host's.
    fn is_on_the_network(&self, name: &str) -> bool {
        self.ports(name).iter().any(|p| self.is_card(p))
    }

    /// Whether the interface `name` has its link: its cable is in.
    fn has_link(&self, name: &str) -> bool {
        let carrier = std::fs::read_to_string(self.interfaces.join(name).join("carrier"));
        carrier.is_ok_and(|c| c.trim() == "1")
    }

    /// The interfaces the host reaches other networks by, the one it prefers first.
    fn ways_out(&self) -> Vec<String> {
        let table = std::fs::read_to_string(&self.routes).unwrap_or_default();
        let mut ways: Vec<(u32, String)> = (table.lines().skip(1))
            .filter_map(|l| {
                // Iface Destination Gateway Flags RefCnt Use Metric Mask
                let f: Vec<_> = l.split_whitespace().collect();
                let default = f.get(1) == Some(&"00000000") && f.get(7) == Some(&"00000000");
                let metric = f.get(6)?.parse().ok()?;
                default.then(|| (metric, f[0].to_string()))
            })
            .collect();
        ways.sort();
        ways.into_iter().map(|w| w.1).collect()
    }

    /// What a bridge for the host's VMs is, or is made of: the bridge `asked` where one is named,
    /// else by the interface the host is on its network with. A VPN's is none, and what it runs over
    /// is among the others.
    fn way(&self, asked: Option<&str>) -> Result<Way> {
        if let Some(name) = asked {
            if !self.is_bridge(name) {
                bail!("this computer has no bridge {name}");
            }
            if !self.is_on_the_network(name) {
                bail!(
                    "the bridge {name} has no network card of this computer's on it, so a VM there \
                     wouldn't be on your network"
                );
            }
            return Ok(Way::There(name.into()));
        }
        let ways = self.ways_out();
        for name in &ways {
            if self.is_bridge(name) && self.is_on_the_network(name) {
                return Ok(Way::There(name.clone()));
            }
            if self.interfaces.join(name).join("device").exists() && !self.is_wifi(name) {
                return Ok(Way::Make(name.clone()));
            }
        }
        if ways.iter().any(|w| self.is_wifi(w)) {
            bail!("{WIRED_ONLY}");
        }
        if let Some(other) = ways.iter().find(|w| self.is_card(w)) {
            bail!("{}", by_hand(other));
        }
        bail!("this computer is on no wired network now: connect it with a network cable")
    }

    /// The bridge a VM's start puts it on, or why there is none.
    fn ready(&self) -> Result<String> {
        let Some(name) = self.listed().filter(|_| self.helper.exists()) else {
            bail!(
                "this computer isn't set up yet to bridge VMs onto your network: {INSTALL} does that \
                 once"
            );
        };
        if !crate::os::may_run(&self.helper) {
            bail!("bridging is set up for another user of this computer: {INSTALL} makes it yours");
        }
        if !self.is_bridge(&name) {
            bail!(
                "the bridge {name}, which connects VMs to your network, isn't there: turn it on, or \
                 have {INSTALL} set up another"
            );
        }
        if !self.is_on_the_network(&name) {
            bail!(
                "the bridge {name}, which connects VMs to your network, has no network card on it \
                 now, as when that is unplugged. Bridging takes a wired one"
            );
        }
        Ok(name)
    }

    /// What keeps a VM on the bridge `name` off the network though it starts.
    fn notes(&self, name: &str) -> Vec<String> {
        let mut notes = Vec::new();
        let ports = self.ports(name);
        if !(ports.iter()).any(|p| self.is_card(p) && self.has_link(p)) {
            notes.push(format!(
                "the bridge {name} has no connection now: plug the network cable in. Bridged VMs \
                 can't use Wi-Fi"
            ));
        }
        let filtered = std::fs::read_to_string(&self.filtered);
        if filtered.is_ok_and(|f| f.trim() == "1") {
            notes.push(filtered_note(name));
        }
        notes
    }
}

/// What is said of a host that has the frames of its bridges go through iptables. Its rules are for
/// root alone to read, so whether they drop them is told as it may be.
fn filtered_note(name: &str) -> String {
    format!(
        "this computer's firewall filters what crosses its bridges (br_netfilter), and Docker sets it \
         to drop that. If bridged VMs get no network, let {name} through: sudo iptables -I FORWARD -i \
         {name} -o {name} -j ACCEPT"
    )
}

/// What a host has to be told whose network reims-ctl doesn't change.
fn by_hand(link: &str) -> String {
    format!(
        "reims-ctl makes a bridge only of a wired network card that NetworkManager runs, and {link} \
         is none: make a bridge with {link} on it in this computer's network settings, then run \
         {INSTALL} again"
    )
}

/// The names in the folder `folder`, sorted.
fn names(folder: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    let mut names: Vec<_> = entries
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort_unstable();
    names
}

/// The bridge a bridged VM starts on, or why it can't start on `host`.
pub fn ready(host: Host) -> Result<String> {
    for_host(host)?;
    Files::host().ready()
}

/// The bridge a VM's command names: the one it starts on, or where there is none yet, the one an
/// install makes.
pub fn named() -> String {
    Files::host().listed().unwrap_or_else(|| OURS.into())
}

/// Refuses a start of `vm` that is bridged where this host can't, and where another VM with its
/// card's address is on the bridge: the network would take the two for one computer.
pub fn preflight(vm: &Vm, host: Host) -> Result<()> {
    if !vm.config.network.is_bridged() {
        return Ok(());
    }
    ready(host)
        .with_context(|| format!("{} is set to --network bridged and can't start", vm.name()))?;
    let vms = crate::vm::Registry::load().unwrap_or_default().vms;
    let mac = &vm.config.network.mac;
    let twin = (vms.iter())
        .filter(|e| e.name != vm.name())
        .filter_map(|e| Vm::load(&e.dir).ok())
        .find(|o| {
            let network = &o.config.network;
            network.is_bridged()
                && network.mac.eq_ignore_ascii_case(mac)
                && crate::runtime::running(o)
        });
    if let Some(twin) = twin {
        bail!(
            "{0} and {1}, which is running, have the same network address {mac}, and are both on \
             your network: stop {1} first, or give {0} another one with reims-ctl set {0} --mac",
            vm.name(),
            twin.name()
        );
    }
    Ok(())
}

/// Refuses to bring a suspended `vm` back where its command, `args`, has its card on another bridge
/// than the one VMs go on now: QEMU's helper would refuse it.
pub fn goes_back(vm: &Vm, host: Host, args: &[String]) -> Result<()> {
    let Some(was) = args.iter().find(|a| a.starts_with(NETDEV)) else {
        return Ok(());
    };
    let now = ready(host).with_context(|| format!("{} can't be brought back", vm.name()))?;
    if *was != crate::qemu::bridge_netdev(&now) {
        bail!(
            "{} was suspended on another bridge than {now}, the one VMs go on now: have {INSTALL} \
             set up the earlier one, and it comes back",
            vm.name()
        );
    }
    Ok(())
}

/// What a card's netdev on a bridge begins with.
const NETDEV: &str = "bridge,id=net0,";

/// Has the guest that was brought back on the command `args` look at its network anew, where that
/// is a bridge: the host may be on another network by now, or the guest's address another's. Its
/// cable goes out and back in, on which macOS asks for an address.
pub fn back_on_the_network(args: &[String], q: &mut crate::qmp::Qmp) {
    if !args.iter().any(|a| a.starts_with(NETDEV)) {
        return;
    }
    let mut cable = |up: bool| {
        q.execute(
            "set_link",
            Some(serde_json::json!({ "name": "net0", "up": up })),
        )
    };
    if cable(false).is_ok() {
        std::thread::sleep(CABLE_OUT);
    }
    let _ = cable(true);
}

/// How long the cable is out then: long enough for the guest to see it.
const CABLE_OUT: std::time::Duration = std::time::Duration::from_secs(1);

/// What is told of the forwards of a VM on `network` as it is bridged: they are kept and not made.
pub fn forwards_note(network: &crate::vm::Network) -> Option<String> {
    let has = network.ssh_port.is_some() || !network.forwards.is_empty();
    (network.is_bridged() && has).then(|| {
        "its SSH port and other forwarded ports are kept, and not used while it is bridged: reach it \
         at its own address, or by its name in System Settings, Sharing, such as ssh you@mac.local"
            .into()
    })
}

/// What is told of the bridge of `vm`, which is bridged: why it can't start, or what keeps it off
/// the network.
pub fn notes(vm: &Vm, host: Host) -> Vec<String> {
    if !vm.config.network.is_bridged() {
        return Vec::new();
    }
    match ready(host) {
        Ok(name) => Files::host().notes(&name),
        Err(e) => vec![format!("{e:#}")],
    }
}

/// `reims-ctl doctor`'s line: None where nothing is set up and no VM of `bridged` asks for it.
pub fn doctor(host: Host, bridged: bool) -> Option<(bool, String)> {
    let files = Files::host();
    if host.os != Os::Linux || (files.listed().is_none() && !bridged) {
        return None;
    }
    Some(match files.ready() {
        Err(e) => (!bridged, format!("{e:#}")),
        Ok(name) => {
            let mut said = vec![format!("VMs with --network bridged are on {name}")];
            said.extend(files.notes(&name));
            (true, said.join("; "))
        }
    })
}

/// How bridging stands on `host`, for `reims-ctl bridge`.
pub fn status(host: Host) -> String {
    let files = Files::host();
    match ready(host) {
        Err(e) => capital(&format!("{e:#}")),
        Ok(name) => {
            let cards: Vec<_> = (files.ports(&name).into_iter())
                .filter(|p| files.is_card(p))
                .collect();
            let mut said = vec![format!(
                "VMs with --network bridged are on your network through the bridge {name}, on {}.",
                cards.join(" and ")
            )];
            said.extend(files.notes(&name).iter().map(|n| capital(n) + "."));
            said.join("\n")
        }
    }
}

/// `text` as a sentence begins.
fn capital(text: &str) -> String {
    let mut chars = text.chars();
    let first = chars.next().map(|c| c.to_ascii_uppercase());
    first.into_iter().chain(chars).collect()
}

/// What an install does, said before it asks.
fn what(way: &Way) -> String {
    let helper = format!(
        "To bridge your VMs onto your network, reims-ctl installs QEMU's bridge helper once, with \
         sudo, in {FOLDER}. It may change this computer's network, only your user group can run it, \
         and it puts VMs on one bridge."
    );
    let bridge = match way {
        Way::There(name) => format!(
            "This computer has a bridge on its network card already, {name}: VMs go on it, and nothing \
             else changes."
        ),
        Way::Make(link) => format!(
            "NetworkManager then makes that bridge, {OURS}, of the network card {link}. This computer \
             keeps its address and is offline for a few seconds. If it stays offline, NetworkManager \
             undoes it within {SECONDS} seconds."
        ),
    };
    format!(
        "{helper}\n{bridge}\n\
         A bridged VM is on your network like another computer: others there can reach what it \
         shares, and this computer's firewall doesn't stand before it.\n\
         reims-ctl bridge remove takes all of it out again."
    )
}

/// Sets this host up for bridged VMs, on the bridge `asked` where one is named, once `confirm` said
/// yes to what that does.
pub fn install(host: Host, asked: Option<&str>, confirm: &dyn Fn(&str) -> bool) -> Result<String> {
    use std::io::IsTerminal;
    for_host(host)?;
    let (user, group) = user();
    if user == 0 {
        bail!("run {INSTALL} as the user who runs the VMs, without sudo: it asks for sudo itself");
    }
    let helper = beside_qemu(host)?;
    let files = Files::host();
    let way = files.way(asked)?;
    if let Way::Make(link) = &way {
        if !managed(link) {
            bail!("{}", by_hand(link));
        }
        if !std::io::stdin().is_terminal() {
            bail!("run {INSTALL} in a terminal: it asks whether the network still works");
        }
    }
    println!("{}", what(&way));
    if !confirm("Set it up now?") {
        return Ok("Nothing was changed".into());
    }
    let name = match &way {
        Way::There(name) => name.as_str(),
        Way::Make(_) => OURS,
    };
    let from = std::fs::File::open(&helper).with_context(|| helper.display().to_string())?;
    let size = from.metadata().map(|m| m.len())?;
    let (group, size) = (group.to_string(), size.to_string());
    let put = [FOLDER, HELPER, LIST, &group, &size, name];
    as_root(PUT_THERE, &put, from.into())
        .context("the bridge helper is not installed, and nothing else was changed")?;
    if let Way::Make(link) = &way {
        let seconds = SECONDS.to_string();
        let made = as_root(MAKE, &[OURS, link, &seconds], Stdio::inherit());
        if let Err(e) = made {
            let _ = as_root(TAKE_OUT, &[FOLDER], Stdio::null());
            return Err(e.context("the bridge is not made"));
        }
    }
    let name = files.ready()?;
    let mut said = vec![format!(
        "Bridging is set up, on {name}: reims-ctl set VM --network bridged puts a VM on your network \
         from its next start"
    )];
    said.extend(files.notes(&name).iter().map(|n| capital(n)));
    Ok(said.join("\n"))
}

/// Takes out what an [`install`] set up, the bridge among it where that made it.
pub fn remove(host: Host) -> Result<String> {
    use std::io::IsTerminal;
    for_host(host)?;
    let files = Files::host();
    let made = asked_nmcli(&["-g", "connection.id", "connection", "show", CONNECTION]).is_some();
    if !made && files.listed().is_none() && !files.helper.exists() {
        return Ok("Bridging is not set up".into());
    }
    let name = files.listed().unwrap_or_else(|| OURS.into());
    // A tap device has the file; a VM of another program's may be on the bridge too.
    let on_it = |p: &String| files.interfaces.join(p).join("tun_flags").exists();
    if made && files.ports(OURS).iter().any(on_it) {
        bail!("a VM is running on the bridge {OURS}: stop it first");
    }
    if made {
        if !std::io::stdin().is_terminal() {
            bail!(
                "run reims-ctl bridge remove in a terminal: it asks whether the network still works"
            );
        }
        println!(
            "Removing the bridge {OURS}, with sudo. This computer keeps its address and is offline for \
             a few seconds"
        );
        as_root(UNMAKE, &[OURS, &SECONDS.to_string()], Stdio::inherit())
            .context("the bridge stays, and VMs can go on using it")?;
    } else {
        println!("Removing the bridge helper, with sudo");
    }
    as_root(TAKE_OUT, &[FOLDER], Stdio::null())?;
    let stays = match made {
        true => String::new(),
        false => format!(". The bridge {name} stays: reims-ctl didn't make it"),
    };
    Ok(format!(
        "Bridging is removed, and VMs with --network bridged no longer start{stays}"
    ))
}

/// The helper that came with a QEMU of this host's.
fn beside_qemu(host: Host) -> Result<PathBuf> {
    let profile = *(Profile::supported_on(host).first()).context(crate::host::UNSUPPORTED)?;
    let qemu = crate::install::qemu_binary(profile)?;
    let real = std::fs::canonicalize(&qemu).unwrap_or(qemu);
    let folder = real.parent().and_then(Path::parent);
    let helper = folder.map(|f| f.join("libexec/qemu-bridge-helper"));
    match helper.filter(|h| h.is_file()) {
        Some(helper) => Ok(helper),
        None => bail!(
            "{} came without its bridge helper: {}",
            real.display(),
            crate::install::run_install_again()
        ),
    }
}

/// The user that runs reims-ctl, and their group.
#[cfg(unix)]
fn user() -> (u32, u32) {
    (crate::os::uid(), crate::os::group())
}

/// No Windows host is set up for this.
#[cfg(windows)]
fn user() -> (u32, u32) {
    (0, 0)
}

/// Whether NetworkManager runs the interface `link`, on a connection of its own: one that something
/// else set up shows as "connected (externally)".
fn managed(link: &str) -> bool {
    asked_nmcli(&["-g", "GENERAL.STATE", "device", "show", link])
        .is_some_and(|s| s.trim() == "100 (connected)")
}

/// What `nmcli` answers `args`; None where it fails or isn't there.
fn asked_nmcli(args: &[&str]) -> Option<String> {
    let mut nmcli = Command::new("nmcli");
    nmcli.args(args).env("LC_ALL", "C");
    let answer = crate::ask::ask(&mut nmcli).ok()?;
    let said = String::from_utf8_lossy(&answer.stdout).into_owned();
    answer.status.success().then_some(said)
}

/// Puts the helper $2, which comes on its input with $5 bytes, and its list $3, which allows the
/// bridge $6, in the folder $1, for the group $4 alone to run. Whole beside its place before it is
/// put there, with its right on it, as a file system may keep none.
const PUT_THERE: &str = r#"
set -eu
umask 022
PATH=$PATH:/usr/sbin:/sbin
command -v setcap >/dev/null || { echo 'setcap is missing: install libcap (Debian, Ubuntu: libcap2-bin)' >&2; exit 1; }
mkdir -p "${2%/*}" "${3%/*}"
trap 'rm -f "$2.new" "$3.new"' EXIT
cat >"$2.new"
[ "$(wc -c <"$2.new")" -eq "$5" ]
chown "0:$4" "$2.new"
chmod 750 "$2.new"
setcap cap_net_admin=ep "$2.new"
printf '# Written by reims-ctl bridge install\nallow %s\n' "$6" >"$3.new"
mv -f "$2.new" "$2"
mv -f "$3.new" "$3"
! command -v restorecon >/dev/null || restorecon -R "$1"
"#;

/// Takes the folder $1 out.
const TAKE_OUT: &str = "rm -rf -- \"$1\"";

/// Runs the shell script `script` with `args` as root through sudo, which asks for the user's
/// password at their terminal, with `input` as its standard input.
fn as_root(script: &str, args: &[&str], input: Stdio) -> Result<()> {
    let mut sudo = Command::new("sudo");
    sudo.args(["sh", "-c", script, "sh"])
        .args(args)
        .stdin(input);
    match crate::os::run_in_terminal(sudo) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => bail!("sudo is not installed"),
        Err(e) => Err(e).context("run sudo"),
        Ok(s) if !s.success() => bail!("it did not finish ({s})"),
        Ok(_) => Ok(()),
    }
}

#[cfg(all(test, unix))]
mod tests;

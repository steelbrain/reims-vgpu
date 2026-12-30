//! Sections of system.txt that each tell a fault apart that the VM's logs alone don't:
//!
//! - **the firmware** ([`firmware`]): which build of OVMF an x86-64 VM boots, by its checksum. A VM
//!   moved here from another program keeps that program's, and reims-ctl keeps no record of it;
//! - **name servers** ([`name_servers`]): what kind of address the host's are, as a guest on QEMU's
//!   own network asks them, and an installer that "could not contact the recovery server" may have
//!   asked a VPN's;
//! - **passed-through PCI devices** ([`passed_through`]): what the devices are that the VM's extra
//!   arguments give it, which their addresses there don't tell. QEMU maps the VM's whole memory for
//!   them, the GPU's memory that reims-vgpu lends the guest among it, so what they are, their IOMMU
//!   group and how much memory QEMU may lock decide whether it can;
//! - **the processor** ([`processor`]), on a Linux host: which one it is to the last digit, its
//!   microcode, what it can do and which of its cores are of which kind, as what runs an arm64 VM on
//!   an x86-64 host goes by all of them;
//! - **interrupts between a VM's processors** ([`virtual_interrupts`]), on a Linux host: whether KVM
//!   leaves them to the processor (AMD's AVIC, Intel's IPI virtualization). A VM whose QEMU
//!   emulates the interrupt controller, or whose host is itself a VM, can behave differently there;
//! - **memory** ([`memory`]), on a Linux host: whether Linux takes files out of memory, whose next
//!   read then waits for the disk and a VM with it. Linux does so where memory is short, and with
//!   gigabytes free where a program asks for a huge page there is none of and `defrag` has that wake
//!   the reclaim (`defer+madvise`, which some distributions set);
//! - **processors** ([`processors`]), on a Linux host: whether other programs keep the host's
//!   processors from the guest's, which stutters while they wait, QEMU's nice value, which some
//!   distributions raise by a rule of their own, and what sets the processors' frequency and how
//!   far it favours power over speed, plugged in or on battery ([`power`]);
//! - **the VM's disk** ([`disk`]), on a Linux host: which file system its image is on, as each writes
//!   and flushes in its own way, and a network drive's waits are the network's.
//!
//! None holds an address of the host's network, nor a path: of a name server its kind alone, of a
//! file where it lies in words.

use crate::vm::Vm;
use sha2::{Digest, Sha256};
use std::net::IpAddr;
use std::path::Path;

/// `vm`'s OVMF: of its code and its variables where the file is, in words, and its size, and of the
/// code, which nothing writes, its SHA-256 too. The variables change with every start, so theirs
/// would say nothing. None for an arm64 VM: it boots the Ambrosia whose checksum reims-ctl holds.
pub(super) fn firmware(vm: &Vm) -> Option<String> {
    let q35 = vm.config.q35.as_ref()?;
    let of = |name: &str, file: &Path, sum: bool| {
        let path = vm.path(file);
        let place = if path.starts_with(&vm.dir) {
            "in the VM's folder"
        } else if ["/usr", "/opt"].iter().any(|dir| path.starts_with(dir)) {
            "among this computer's own programs"
        } else {
            "outside the VM's folder"
        };
        let what = if sum {
            std::fs::read(&path).map(|b| {
                let sum: String = (Sha256::digest(&b).iter())
                    .map(|byte| format!("{byte:02x}"))
                    .collect();
                format!("{} bytes, SHA-256 {sum}", b.len())
            })
        } else {
            std::fs::metadata(&path).map(|m| format!("{} bytes", m.len()))
        };
        // The kind of the error alone, as its text may have the path.
        let what = what.unwrap_or_else(|e| format!("not read: {}", e.kind()));
        format!("{name}: {place}, {what}")
    };
    Some(format!(
        "{}\n{}",
        of("OVMF's code", &q35.firmware_code, true),
        of("OVMF's variables", &q35.firmware_vars, false)
    ))
}

/// What kind of address `of`, a name server's, is.
fn kind(of: IpAddr) -> &'static str {
    let of = of.to_canonical();
    match of {
        ip if ip.is_loopback() || ip.is_unspecified() => "a resolver on this computer",
        IpAddr::V4(ip) if ip.is_private() || ip.is_link_local() => {
            "a private address, as a router's"
        }
        // RFC 6598's range.
        IpAddr::V4(ip) if ip.octets()[0] == 100 && ip.octets()[1] & 0xc0 == 64 => {
            "a shared address (RFC 6598), as Tailscale's or a provider's"
        }
        IpAddr::V6(ip) if ip.is_unique_local() || ip.is_unicast_link_local() => {
            "a private IPv6 address, as a router's"
        }
        IpAddr::V4(_) => "a public address",
        IpAddr::V6(_) => "a public IPv6 address",
    }
}

/// The kinds of `servers`, addresses as a system writes them, in their order.
fn kinds<'a>(servers: impl Iterator<Item = &'a str>) -> String {
    let kinds: Vec<&str> = servers
        .map(|server| {
            // A link-local address names its interface after a `%`.
            let address = server.split('%').next().unwrap_or(server);
            (address.parse().map(kind)).unwrap_or("no IP address")
        })
        .collect();
    match kinds.is_empty() {
        true => "none".to_owned(),
        false => kinds.join(", then "),
    }
}

/// The kinds of the name servers a resolv.conf, `text`, names.
fn in_resolv_conf(text: &str) -> String {
    kinds(text.lines().filter_map(|line| {
        let mut words = line.split_whitespace();
        (words.next()? == "nameserver").then(|| words.next())?
    }))
}

/// The kinds of the name servers a Linux host or a Mac asks, under `root`: those /etc/resolv.conf
/// names, which QEMU's own network reads too, and on Linux those that systemd-resolved asks where
/// it runs, as the first are then itself.
pub(super) fn name_servers(root: &Path) -> String {
    let read = |file: &str| std::fs::read_to_string(root.join(file)).ok();
    let mut said = match read("etc/resolv.conf") {
        Some(text) => format!("/etc/resolv.conf: {}", in_resolv_conf(&text)),
        None => "/etc/resolv.conf: not there".to_owned(),
    };
    if let Some(text) = read("run/systemd/resolve/resolv.conf") {
        said += &format!("\nsystemd-resolved asks: {}", in_resolv_conf(&text));
    }
    said
}

/// How a line of what Windows PowerShell answers for the computer starts that has a network
/// adapter's name servers, with spaces between them.
pub(super) const ADAPTER: &str = "dns: ";

/// `computer`, what Windows PowerShell answered of a Windows host, without its lines of name servers
/// ([`ADAPTER`]), and the kinds of those, a line an adapter that is connected.
pub(super) fn take_name_servers(computer: &str) -> (String, String) {
    let (adapters, others): (Vec<&str>, Vec<&str>) =
        (computer.lines()).partition(|line| line.starts_with(ADAPTER.trim_end()));
    let adapters: Vec<String> = (adapters.iter())
        .map(|line| {
            let servers = line.trim_start_matches(ADAPTER.trim_end());
            format!("a connected adapter: {}", kinds(servers.split_whitespace()))
        })
        .collect();
    let adapters = match adapters.is_empty() {
        true => "not known".to_owned(),
        false => adapters.join("\n"),
    };
    (others.join("\n"), adapters)
}

/// The PCI addresses `command`, a QEMU command's text, passes devices through by (`vfio-pci`'s
/// `host=`), each once.
fn given(command: &str) -> Vec<String> {
    let mut found = Vec::new();
    for device in command.split("vfio-pci").skip(1) {
        let options = device
            .split(|c: char| c.is_whitespace() || matches!(c, '\'' | '"'))
            .next()
            .unwrap_or_default();
        let host = (options.split(',')).find_map(|option| option.strip_prefix("host="));
        let Some(address) = host.filter(|host| {
            let part = |c: char| c.is_ascii_hexdigit() || matches!(c, ':' | '.');
            !host.is_empty() && host.chars().all(part)
        }) else {
            continue;
        };
        // The PCI domain may be left out.
        let address = match address.matches(':').count() {
            1 => format!("0000:{address}"),
            _ => address.to_owned(),
        };
        if !found.contains(&address) {
            found.push(address);
        }
    }
    found
}

/// What the host, under `root`, has at the PCI address `at`: its class, vendor and device IDs and
/// its driver.
fn pci_device(root: &Path, at: &str) -> String {
    let dir = root.join("sys/bus/pci/devices").join(at);
    let word = |file: &str| {
        let text = std::fs::read_to_string(dir.join(file)).ok()?;
        Some(text.trim().trim_start_matches("0x").to_owned())
    };
    let (Some(vendor), Some(device)) = (word("vendor"), word("device")) else {
        return format!("{at}: not there");
    };
    let class = word("class").unwrap_or_default();
    let driver = std::fs::read_link(dir.join("driver")).ok();
    let driver = driver.as_deref().and_then(Path::file_name);
    let driver = driver.map_or("no driver".into(), |name| {
        format!("driver {}", name.to_string_lossy())
    });
    format!("{at}: [{vendor}:{device}], class {class}, {driver}")
}

/// What the host's PCI devices are that `commands`, texts of the VM's QEMU command, pass through to
/// the guest, under `root`, each with its IOMMU group and the group's other devices, and how much
/// memory a process may lock, which the devices' maps of the VM's memory need; None where they pass
/// none through.
pub(super) fn passed_through(root: &Path, commands: &[String]) -> Option<String> {
    let given = given(&commands.join("\n"));
    if given.is_empty() {
        return None;
    }
    let mut lines = Vec::new();
    for at in &given {
        let group = root
            .join("sys/bus/pci/devices")
            .join(at)
            .join("iommu_group");
        let mut line = pci_device(root, at);
        if let Ok(entries) = std::fs::read_dir(group.join("devices")) {
            let mut others: Vec<String> = (entries.flatten())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|other| other != at)
                .collect();
            others.sort();
            line += &format!("; {} more in its IOMMU group", others.len());
            let others = others.iter().map(|other| pci_device(root, other));
            line = std::iter::once(line)
                .chain(others.map(|other| format!("  beside {other}")))
                .collect::<Vec<_>>()
                .join("\n");
        } else {
            line += "; in no IOMMU group";
        }
        lines.push(line);
    }
    let limits = std::fs::read_to_string(root.join("proc/self/limits")).unwrap_or_default();
    let locked = (limits.lines())
        .find_map(|line| line.strip_prefix("Max locked memory"))
        .map(|rest| rest.split_whitespace().take(2).collect::<Vec<_>>());
    if let Some([soft, hard]) = locked.as_deref() {
        lines.push(format!(
            "memory a process may lock: {soft} (at most {hard}), in bytes"
        ));
    }
    Some(lines.join("\n"))
}

/// How the host under `root` gives out huge pages, its free memory, and what it has taken out of
/// memory since it started: of `/proc/vmstat` the reclaim by programs that had to wait for it
/// (`allocstall`, all zones together, and `pgsteal_direct`), that by the kernel's own thread
/// (`kswapd`), the huge pages asked for at a first touch and refused, and the files' pages read
/// again after they were taken.
pub(super) fn memory(root: &Path) -> String {
    let read = |file: &str| std::fs::read_to_string(root.join(file)).unwrap_or_default();
    // The kernel has the setting in force in brackets among the others.
    let set = |file: &str| {
        let all = read(&format!("sys/kernel/mm/transparent_hugepage/{file}"));
        let set = (all.split_once('[')).and_then(|(_, rest)| rest.split_once(']'));
        set.map_or("not said".to_owned(), |(set, _)| set.to_owned())
    };
    let meminfo = read("proc/meminfo");
    let mib = |name: &str| {
        let kib = (meminfo.lines())
            .find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))
            .and_then(|rest| rest.split_whitespace().next()?.parse::<u64>().ok());
        kib.map_or("unknown".to_owned(), |kib| format!("{} MiB", kib / 1024))
    };
    let vmstat = read("proc/vmstat");
    // allocstall has a counter a zone, which come as one.
    let counted = |name: &str| {
        let of_it = (vmstat.lines())
            .filter_map(|line| line.split_once(' '))
            .filter(|(counter, _)| {
                *counter == name || counter.starts_with("allocstall_") && name == "allocstall"
            })
            .filter_map(|(_, n)| n.trim().parse::<u64>().ok());
        match of_it.reduce(|sum, n| sum.saturating_add(n)) {
            Some(n) => format!("{name} {n}"),
            None => format!("{name} not counted"),
        }
    };
    let up = read("proc/uptime");
    let up = up.split('.').next().and_then(|s| s.parse::<u64>().ok());
    let up = up.map_or("since this host started:".to_owned(), |s| {
        format!("since this host started, {} min ago:", s / 60)
    });
    let counters = [
        "allocstall",
        "pgsteal_direct",
        "pgsteal_kswapd",
        "pgscan_kswapd",
        "thp_fault_alloc",
        "thp_fault_fallback",
        "workingset_refault_file",
    ];
    format!(
        "transparent_hugepage: enabled {}, defrag {}, shmem_enabled {}\n\
         memory: {} free and {} available of {}; swap: {} free of {}\n\
         {up}\n{}",
        set("enabled"),
        set("defrag"),
        set("shmem_enabled"),
        mib("MemFree"),
        mib("MemAvailable"),
        mib("MemTotal"),
        mib("SwapFree"),
        mib("SwapTotal"),
        counters.map(counted).join("\n")
    )
}

/// What /proc/cpuinfo says of a processor that a report has: x86-64's lines, then arm64's.
const PROCESSOR: [&str; 14] = [
    "vendor_id",
    "cpu family",
    "model",
    "model name",
    "stepping",
    "microcode",
    "flags",
    "vmx flags",
    "Features",
    "CPU implementer",
    "CPU architecture",
    "CPU variant",
    "CPU part",
    "CPU revision",
];

/// The host's processor, by the kernel under `root`: what it is ([`PROCESSOR`]) by its first core,
/// how many threads it runs, which of them are of which kind where the kernel tells the kinds apart,
/// and the host's memory.
pub(super) fn processor(root: &Path) -> String {
    let read = |file: &str| std::fs::read_to_string(root.join(file)).unwrap_or_default();
    let info = read("proc/cpuinfo");
    let is = |line: &str, key: &str| line.split(':').next().is_some_and(|k| k.trim() == key);
    let mut told: Vec<String> = (info.lines().take_while(|l| !l.trim().is_empty()))
        .filter(|l| PROCESSOR.iter().any(|key| is(l, key)))
        .map(|l| l.replace('\t', ""))
        .collect();
    let threads = info.lines().filter(|l| is(l, "processor")).count();
    told.push(format!("threads: {threads}"));
    for (kind, dir) in [
        ("performance", "cpu_core"),
        ("efficiency", "cpu_atom"),
        ("low-power efficiency", "cpu_lowpower"),
    ] {
        let cpus = read(&format!("sys/devices/{dir}/cpus"));
        if !cpus.trim().is_empty() {
            told.push(format!("{kind} threads: {}", cpus.trim()));
        }
    }
    let memory = read("proc/meminfo");
    told.extend(memory.lines().find(|l| is(l, "MemTotal")).map(String::from));
    told.join("\n")
}

/// KVM's modules' settings that say whether the processor itself carries the interrupts one of a
/// VM's processors sends another: AMD's AVIC and Intel's IPI virtualization.
const VIRTUAL_INTERRUPTS: [(&str, &str); 2] = [("kvm_amd", "avic"), ("kvm_intel", "enable_ipiv")];

/// What KVM under `root` has [`VIRTUAL_INTERRUPTS`] set to, a line each, of those there are: the
/// module that isn't loaded has none, and an arm64 host neither.
pub(super) fn virtual_interrupts(root: &Path) -> String {
    let set = |(module, name): (&str, &str)| {
        let file = root.join(format!("sys/module/{module}/parameters/{name}"));
        let set = std::fs::read_to_string(file).ok()?;
        Some(format!("{module} {name}: {}\n", set.trim()))
    };
    VIRTUAL_INTERRUPTS.into_iter().filter_map(set).collect()
}

/// How much of the running QEMU `pid`'s memory the kernel under `root` has moved to swap, and how
/// often QEMU waited for a page to be read from a drive since the VM started: what tells a guest
/// that freezes as its memory comes back from the drive from one that freezes for another reason.
/// The cgroup's part is of QEMU's own systemd scope, or says that it has none.
///
/// The guest's RAM is a shared memfd. Measured on Linux 7.3.1 with 256 MiB of one paged out:
/// `Swap` of smaps_rollup and the scope's memory.swap.current are 256 MiB, and `VmSwap` of status
/// and `SwapPss` are 0. Reading smaps_rollup takes 31 ms with 4 GiB resident in 4 KiB pages.
pub(super) fn swapped(root: &Path, pid: i32) -> String {
    let read = |file: &str| std::fs::read_to_string(root.join(file)).ok();
    let mapped = read(&format!("proc/{pid}/smaps_rollup")).unwrap_or_default();
    let swap = (mapped.lines())
        .find_map(|line| line.strip_prefix("Swap:"))
        .and_then(|rest| rest.split_whitespace().next()?.parse::<u64>().ok());
    let swap = swap.map_or("not said".to_owned(), |kib| format!("{} MiB", kib / 1024));
    // As in `processors`: field 12 of stat, the major faults, is the tenth after the name.
    let stat = read(&format!("proc/{pid}/stat")).unwrap_or_default();
    let faults = (stat.rsplit_once(')')).and_then(|(_, rest)| rest.split_whitespace().nth(9));
    let mut told = format!(
        "QEMU: {swap} in swap, {} major faults",
        faults.unwrap_or("unknown")
    );
    let cgroup = read(&format!("proc/{pid}/cgroup")).unwrap_or_default();
    let scope = (cgroup.lines())
        .find_map(|line| line.strip_prefix("0::/"))
        .filter(|path| path.ends_with(".scope") && path.contains("/reims-ctl-"));
    let Some(scope) = scope else {
        return told + "\nno systemd scope of its own";
    };
    // Bytes, or the word max, as the kernel gives them.
    let of_scope = |file: &str| read(&format!("sys/fs/cgroup/{scope}/{file}"));
    for file in [
        "memory.current",
        "memory.swap.current",
        "memory.swap.peak",
        "memory.swap.max",
        "memory.events",
        "memory.pressure",
    ] {
        let said = of_scope(file).unwrap_or("not counted".to_owned());
        let said: Vec<&str> = said.lines().collect();
        told += &format!("\n{file}: {}", said.join(", "));
    }
    // Pages read from swap and written to it, and the faults that waited for a drive.
    let stat = of_scope("memory.stat").unwrap_or_default();
    for counter in ["pswpin", "pswpout", "pgmajfault"] {
        let said = (stat.lines())
            .filter_map(|line| line.split_once(' '))
            .find_map(|(name, n)| (name == counter).then_some(n));
        told += &format!("\n{counter}: {}", said.unwrap_or("not counted"));
    }
    told
}

/// What sets the frequency of the host's processors, by the kernel under `root`: their driver,
/// their governor and, where the driver takes one, their preference between power and speed, each
/// value once, with how many processors have it where they differ; and whether the host runs on its
/// battery ([`supplied`]). No supply is named.
fn power(root: &Path) -> String {
    let under = |dir: &str| {
        let entries = std::fs::read_dir(root.join(dir));
        (entries.into_iter().flatten().flatten()).map(|entry| entry.path())
    };
    let read = |file: &Path| std::fs::read_to_string(file).ok();
    let numbered = |path: &Path| {
        let name = path.file_name().and_then(|name| name.to_str());
        (name.and_then(|name| name.strip_prefix("cpu")))
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    };
    let cpus: Vec<_> = under("sys/devices/system/cpu")
        .filter(|path| numbered(path))
        .collect();
    let set = |file: &str| {
        let mut values = std::collections::BTreeMap::<String, usize>::new();
        for cpu in &cpus {
            if let Some(value) = read(&cpu.join("cpufreq").join(file)) {
                *values.entry(value.trim().to_owned()).or_default() += 1;
            }
        }
        match values.len() {
            0 => None,
            1 => values.into_keys().next(),
            _ => {
                let each = values.iter().map(|(value, n)| format!("{value} on {n}"));
                Some(each.collect::<Vec<_>>().join(", "))
            }
        }
    };
    let mut told = format!(
        "frequency: driver {}, governor {}",
        set("scaling_driver").unwrap_or("not said".to_owned()),
        set("scaling_governor").unwrap_or("not said".to_owned())
    );
    if let Some(preference) = set("energy_performance_preference") {
        told += &format!(", preference {preference}");
    }
    told + "\npower: " + supplied(root)
}

/// Whether the host runs on its battery, by the kernel under `root`, in words. Its battery says so
/// where it has one: a laptop that takes its power over USB-C can have a supply of type `Mains`
/// that is not in use. Where no battery says, a supply that is online does. A battery or a supply
/// of scope `Device` is a mouse's or another device's, and not the host's.
fn supplied(root: &Path) -> &'static str {
    let supplies = std::fs::read_dir(root.join("sys/class/power_supply"));
    let (mut discharging, mut powered, mut online) = (false, false, false);
    for supply in supplies.into_iter().flatten().flatten() {
        let read = |file: &str| {
            let said = std::fs::read_to_string(supply.path().join(file)).unwrap_or_default();
            said.trim().to_owned()
        };
        if read("scope") == "Device" {
            continue;
        }
        match read("type").as_str() {
            "Battery" => match read("status").as_str() {
                "Discharging" => discharging = true,
                "Charging" | "Full" | "Not charging" => powered = true,
                _ => {}
            },
            kind if kind == "Mains" || kind.starts_with("USB") => {
                online |= !matches!(read("online").as_str(), "" | "0");
            }
            _ => {}
        }
    }
    if discharging {
        "on battery"
    } else if powered || online {
        "plugged in"
    } else {
        "not said"
    }
}

/// Whether a thread of QEMU's named `name` runs a processor of the guest's: `CPU <n>/` and what
/// runs it, `KVM`, `TCG` or `RS` (Rootstock).
fn runs_a_processor(name: &str) -> bool {
    let number = name.strip_prefix("CPU ").and_then(|s| s.split_once('/'));
    number.is_some_and(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The name of the one thread TCG runs all of the guest's processors in, where it does not give
/// each its own.
const ALL_PROCESSORS: &str = "ALL CPUs/TCG";

/// How the names of Rootstock's own threads begin, which run none of the guest's processors.
const ROOTSTOCK_S_OWN: &str = "rootstock-";

/// How far the host's processors are in demand, by the kernel under `root` (the share of the last
/// 10, 60 and 300 s in which a program waited for one, and the load), what sets their frequency
/// ([`power`]), and of the running QEMU `pid` its nice value and how long the guest's processors
/// ran and waited for one of the host's since the VM started, with how long Rootstock's own
/// threads ran, which translate the guest's code and keep it, where it runs the guest.
pub(super) fn processors(root: &Path, pid: Option<i32>) -> String {
    let read = |file: &str| std::fs::read_to_string(root.join(file)).unwrap_or_default();
    let pressure = read("proc/pressure/cpu");
    let pressure = (pressure.lines())
        .find_map(|line| line.strip_prefix("some "))
        .and_then(|line| line.split(" total=").next())
        .unwrap_or("not counted");
    let load = read("proc/loadavg");
    let load: Vec<&str> = load.split_whitespace().take(3).collect();
    let mut told = format!(
        "pressure: {pressure}\nload: {}\n{}",
        load.join(" "),
        power(root)
    );
    let Some(pid) = pid else {
        return told;
    };
    // A thread's name may hold spaces and brackets; what follows the last bracket is field 3 on,
    // and the nice value field 19.
    let stat = read(&format!("proc/{pid}/stat"));
    let nice = (stat.rsplit_once(')')).and_then(|(_, rest)| rest.split_whitespace().nth(16));
    let tasks = std::fs::read_dir(root.join(format!("proc/{pid}/task")));
    let mut in_one = false;
    let mut guests: Vec<[u64; 2]> = Vec::new();
    let mut own: Option<u64> = None;
    for task in tasks.into_iter().flatten().flatten() {
        let task = format!("proc/{pid}/task/{}", task.file_name().display());
        let name = read(&format!("{task}/comm"));
        let all = name.trim_end() == ALL_PROCESSORS;
        let is_own = name.starts_with(ROOTSTOCK_S_OWN);
        if !all && !is_own && !runs_a_processor(&name) {
            continue;
        }
        let times = read(&format!("{task}/schedstat"));
        let mut times = times.split_whitespace().map(|ns| ns.parse::<u64>().ok());
        if let (Some(Some(ran)), Some(Some(waited))) = (times.next(), times.next()) {
            if is_own {
                own = Some(own.unwrap_or(0) + ran);
                continue;
            }
            in_one |= all;
            guests.push([ran, waited]);
        }
    }
    let seconds = |i: usize| guests.iter().map(|times| times[i]).sum::<u64>() / 1_000_000_000;
    told += &format!("\nQEMU: nice {}", nice.unwrap_or("not said"));
    if !guests.is_empty() {
        let whose = if in_one {
            "the one thread of all the guest's processors".to_owned()
        } else {
            format!("the guest's {} processors", guests.len())
        };
        told += &format!(
            "; {whose} ran {} s and waited {} s for one of the host's",
            seconds(0),
            seconds(1)
        );
    }
    if let Some(ran) = own {
        told += &format!("; Rootstock's own threads ran {} s", ran / 1_000_000_000);
    }
    told
}

/// What a disk's image is on: `file_system`, as the host names it ([`crate::copy::file_system_of`]),
/// and whether that is a network's.
pub(super) fn disk(file_system: Option<&str>) -> String {
    let network = |name: &str| {
        ["nfs", "cifs", "smb", "9p", "ceph", "afs", "gluster"]
            .iter()
            .any(|n| name.starts_with(n))
            || ["fuse.sshfs", "fuse.glusterfs", "fuse.rclone", "fuse.ceph"].contains(&name)
    };
    match file_system {
        Some("devtmpfs") => "a drive of its own".into(),
        Some(name) if network(name) => format!("on {name}, a network drive"),
        Some(name) => format!("on {name}"),
        None => "the host does not say what it is on".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The processor is told to its microcode and flags, once, with how many threads it runs and
    /// which are of which kind.
    #[test]
    fn a_processor_is_told_once_with_its_kinds_of_cores() {
        let env = crate::testenv::Env::new("report-processor");
        let put = |file: &str, text: &str| {
            let at = env.root.join(file);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(at, text).unwrap();
        };
        let core = |n: u32| {
            format!(
                "processor\t: {n}\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 186\n\
                 model name\t: A CPU\nstepping\t: 2\nmicrocode\t: 0x6134\ncpu MHz\t\t: 3280.1\n\
                 flags\t\t: fpu waitpkg\nvmx flags\t: ept\n\n"
            )
        };
        put("proc/cpuinfo", &(core(0) + &core(1) + &core(2)));
        put("proc/meminfo", "MemTotal:       31810 kB\nMemFree:  1 kB\n");
        let cpu = "vendor_id: GenuineIntel\ncpu family: 6\nmodel: 186\nmodel name: A CPU\n\
                   stepping: 2\nmicrocode: 0x6134\nflags: fpu waitpkg\nvmx flags: ept\nthreads: 3\n";
        let memory = "MemTotal:       31810 kB";
        assert_eq!(processor(&env.root), format!("{cpu}{memory}"));
        put("sys/devices/cpu_core/cpus", "0-1\n");
        put("sys/devices/cpu_atom/cpus", "2\n");
        let kinds = "performance threads: 0-1\nefficiency threads: 2\n";
        assert_eq!(processor(&env.root), format!("{cpu}{kinds}{memory}"));
    }

    /// A host whose processor carries the interrupts between a VM's processors shows it, by the
    /// module it has.
    #[test]
    fn who_carries_a_vm_s_interrupts_is_told_where_kvm_says_it() {
        let env = crate::testenv::Env::new("report-virtual-interrupts");
        assert_eq!(virtual_interrupts(&env.root), "");
        let put = |file: &str, text: &str| {
            let at = env.root.join("sys/module").join(file);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(at, text).unwrap();
        };
        put("kvm_amd/parameters/avic", "Y\n");
        assert_eq!(virtual_interrupts(&env.root), "kvm_amd avic: Y\n");
        put("kvm_intel/parameters/enable_ipiv", "N\n");
        assert_eq!(
            virtual_interrupts(&env.root),
            "kvm_amd avic: Y\nkvm_intel enable_ipiv: N\n"
        );
    }

    #[test]
    fn a_name_server_is_told_by_its_kind_and_never_its_address() {
        let text = "# by a program\nsearch home.example\nnameserver 127.0.0.53\n\
            nameserver 192.168.7.1\nnameserver 100.100.100.100\nnameserver 9.9.9.9\n\
            nameserver fe80::1%wlan0\nnameserver fd00::53\nnameserver 2620:fe::fe\n\
            nameserver ::1\nnameserver 169.254.1.1\nnameserver ::ffff:10.1.2.3\n\
            nameserver nowhere\noptions edns0\n";
        let said = in_resolv_conf(text);
        assert_eq!(
            said.split(", then ").collect::<Vec<_>>(),
            [
                "a resolver on this computer",
                "a private address, as a router's",
                "a shared address (RFC 6598), as Tailscale's or a provider's",
                "a public address",
                "a private IPv6 address, as a router's",
                "a private IPv6 address, as a router's",
                "a public IPv6 address",
                "a resolver on this computer",
                "a private address, as a router's",
                "a private address, as a router's",
                "no IP address",
            ]
        );
        for private in [
            "127.0", "192.168", "100.100", "9.9", "fd00", "2620", "home", "wlan0",
        ] {
            assert!(!said.contains(private), "{private}: {said}");
        }
        assert_eq!(in_resolv_conf("search home.example\n"), "none");
    }

    #[test]
    fn a_host_s_name_servers_are_its_files_and_systemd_resolved_s() {
        let env = crate::testenv::Env::new("facts-dns");
        assert_eq!(name_servers(&env.root), "/etc/resolv.conf: not there");
        let write = |file: &str, text: &str| {
            let file = env.root.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, text).unwrap();
        };
        write("etc/resolv.conf", "nameserver 127.0.0.53\n");
        write(
            "run/systemd/resolve/resolv.conf",
            "nameserver 192.168.7.1\n",
        );
        assert_eq!(
            name_servers(&env.root),
            "/etc/resolv.conf: a resolver on this computer\n\
             systemd-resolved asks: a private address, as a router's"
        );
    }

    /// The settings in force are the bracketed ones, the zones' allocstall counters come as one,
    /// and what a kernel has not is said to be missing.
    #[test]
    fn a_host_s_reclaim_is_told_with_the_huge_page_settings_that_drive_it() {
        let env = crate::testenv::Env::new("facts-memory");
        let write = |file: &str, text: &str| {
            let file = env.root.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, text).unwrap();
        };
        let huge = "sys/kernel/mm/transparent_hugepage";
        write(&format!("{huge}/enabled"), "[always] madvise never\n");
        write(
            &format!("{huge}/defrag"),
            "always defer [defer+madvise] madvise never\n",
        );
        write(
            "proc/meminfo",
            "MemTotal:       32768000 kB\nMemFree:        14336000 kB\n\
             MemAvailable:   16384000 kB\nSwapTotal:             0 kB\nSwapFree:              0 kB\n",
        );
        write("proc/uptime", "7260.51 90000.12\n");
        write(
            "proc/vmstat",
            "allocstall_dma 0\nallocstall_normal 40\nallocstall_movable 2\npgsteal_kswapd 1207000\n\
             pgsteal_direct 7\npgscan_kswapd 1300000\nthp_fault_alloc 900\nthp_fault_fallback 800\n\
             thp_fault_fallback_charge 3\n",
        );
        assert_eq!(
            memory(&env.root),
            "transparent_hugepage: enabled always, defrag defer+madvise, shmem_enabled not said\n\
             memory: 14000 MiB free and 16000 MiB available of 32000 MiB; swap: 0 MiB free of 0 MiB\n\
             since this host started, 121 min ago:\n\
             allocstall 42\npgsteal_direct 7\npgsteal_kswapd 1207000\npgscan_kswapd 1300000\n\
             thp_fault_alloc 900\nthp_fault_fallback 800\nworkingset_refault_file not counted"
        );
    }

    /// A guest that stutters as other programs hold the host's processors shows it in the report:
    /// its own processors' waits, counted over its threads alone, and QEMU's nice value.
    #[test]
    fn the_guest_s_waits_for_a_processor_are_told_with_qemu_s_nice_value() {
        let env = crate::testenv::Env::new("facts-processors");
        let write = |file: &str, text: &str| {
            let file = env.root.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, text).unwrap();
        };
        let unsaid = "frequency: driver not said, governor not said\npower: not said";
        assert_eq!(
            processors(&env.root, None),
            format!("pressure: not counted\nload: \n{unsaid}")
        );
        write(
            "proc/pressure/cpu",
            "some avg10=39.35 avg60=25.00 avg300=15.67 total=148125251090\n\
             full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n",
        );
        write("proc/loadavg", "39.64 31.89 35.71 26/1707 2044391\n");
        let host = format!(
            "pressure: avg10=39.35 avg60=25.00 avg300=15.67\nload: 39.64 31.89 35.71\n{unsaid}"
        );
        assert_eq!(processors(&env.root, None), host);
        write(
            "proc/7/stat",
            "7 (qemu (a) b) S 1 7 7 0 -1 4194560 1 0 0 0 5 6 0 0 29 9 40 0 100 200 300\n",
        );
        for (task, name, times) in [
            (7, "qemu-system-x86", "900000000000 800000000000 5"),
            (8, "CPU 0/KVM", "1500000000000 60700000000 5"),
            (9, "CPU 1/KVM", "20000000000 10300000000 5"),
        ] {
            write(&format!("proc/7/task/{task}/comm"), &format!("{name}\n"));
            write(
                &format!("proc/7/task/{task}/schedstat"),
                &format!("{times}\n"),
            );
        }
        assert_eq!(
            processors(&env.root, Some(7)),
            format!(
                "{host}\nQEMU: nice 9; the guest's 2 processors ran 1520 s and waited 71 s for one \
                 of the host's"
            )
        );
        // An emulated guest's have the same names but for what runs them.
        let ran = "; the guest's 2 processors ran 1520 s and waited 71 s for one of the host's";
        for by in ["TCG", "RS"] {
            for (task, n) in [(8, 0), (9, 1)] {
                write(
                    &format!("proc/7/task/{task}/comm"),
                    &format!("CPU {n}/{by}\n"),
                );
            }
            let told = processors(&env.root, Some(7));
            assert!(told.ends_with(ran), "{told}");
        }
        // Rootstock's own threads are none of the guest's processors, and are told together.
        for (task, name) in [
            (10, "rootstock-store"),
            (11, "rootstock-ahead"),
            (12, "log-later"),
        ] {
            write(&format!("proc/7/task/{task}/comm"), &format!("{name}\n"));
            write(
                &format!("proc/7/task/{task}/schedstat"),
                "2600000000 900000000 5\n",
            );
        }
        let told = processors(&env.root, Some(7));
        let own = "; Rootstock's own threads ran 5 s";
        assert!(told.ends_with(&format!("{ran}{own}")), "{told}");
        for task in [10, 11] {
            write(&format!("proc/7/task/{task}/comm"), "IO iothread\n");
        }
        // One thread of TCG's runs them all, where it doesn't give each its own.
        write("proc/7/task/8/comm", "ALL CPUs/TCG\n");
        write("proc/7/task/9/comm", "CPU throttle\n");
        let told = processors(&env.root, Some(7));
        let ran = "; the one thread of all the guest's processors ran 1500 s and waited 60 s for \
                   one of the host's";
        assert!(told.ends_with(ran), "{told}");
    }

    /// What sets the host's processors' frequency is told once each, with how many have it where
    /// they differ.
    #[test]
    fn what_sets_the_processors_frequency_is_told_once() {
        let env = crate::testenv::Env::new("facts-power");
        let write = |file: &str, text: &str| {
            let file = env.root.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, format!("{text}\n")).unwrap();
        };
        let set = |cpu: u32, file: &str, value: &str| {
            write(
                &format!("sys/devices/system/cpu/cpu{cpu}/cpufreq/{file}"),
                value,
            );
        };
        for cpu in 0..12 {
            set(cpu, "scaling_driver", "acpi-cpufreq");
            set(cpu, "scaling_governor", "schedutil");
        }
        // Not processors.
        write("sys/devices/system/cpu/cpufreq/scaling_driver", "no");
        write(
            "sys/devices/system/cpu/cpuidle/cpufreq/scaling_driver",
            "no",
        );
        let same = "frequency: driver acpi-cpufreq, governor schedutil\npower: not said";
        assert_eq!(power(&env.root), same);

        for cpu in 0..12 {
            let governor = if cpu < 4 { "performance" } else { "powersave" };
            set(cpu, "scaling_governor", governor);
            set(cpu, "energy_performance_preference", "balance_power");
        }
        let differ = "frequency: driver acpi-cpufreq, governor performance on 4, powersave on 8, \
                      preference balance_power\npower: not said";
        assert_eq!(power(&env.root), differ);
    }

    /// The host's battery says whether the host runs on it, before a supply that is online or not:
    /// a laptop charged over USB-C has power, though its supply of type `Mains` is not in use. A
    /// mouse's battery says nothing of the host, and without a battery's word an online supply does.
    #[test]
    fn a_laptop_charged_over_usb_c_is_plugged_in_and_a_mouse_s_battery_is_not_its_own() {
        let env = crate::testenv::Env::new("facts-supplies");
        let told = |supplies: &[(&str, &[(&str, &str)])]| {
            let all = env.root.join("sys/class/power_supply");
            let _ = std::fs::remove_dir_all(&all);
            for (name, files) in supplies {
                std::fs::create_dir_all(all.join(name)).unwrap();
                for (file, text) in *files {
                    std::fs::write(all.join(name).join(file), format!("{text}\n")).unwrap();
                }
            }
            supplied(&env.root)
        };
        let battery = |status| [("type", "Battery"), ("scope", "System"), ("status", status)];
        let plain = |status| [("type", "Battery"), ("status", status)];
        let mouse = [
            ("type", "Battery"),
            ("scope", "Device"),
            ("status", "Discharging"),
            ("online", "1"),
        ];
        let (unused, used) = (
            [("type", "Mains"), ("online", "0")],
            [("type", "Mains"), ("online", "1")],
        );
        let usb_c = [("type", "USB"), ("scope", "System"), ("online", "1")];
        for (status, want) in [
            ("Charging", "plugged in"),
            ("Full", "plugged in"),
            ("Not charging", "plugged in"),
            ("Discharging", "on battery"),
        ] {
            assert_eq!(told(&[("AC", &unused), ("BAT0", &battery(status))]), want);
            assert_eq!(told(&[("AC", &used), ("BAT0", &plain(status))]), want);
        }
        let (idle, in_use) = (battery("Not charging"), plain("Discharging"));
        assert_eq!(told(&[("BAT0", &idle), ("BAT1", &in_use)]), "on battery");
        let port = ("ucsi-source-psy-1", &usb_c[..]);
        assert_eq!(told(&[("AC", &unused), port]), "plugged in");
        assert_eq!(told(&[port, ("BAT0", &plain("Unknown"))]), "plugged in");
        assert_eq!(
            told(&[("AC", &used), ("hidpp_battery_0", &mouse)]),
            "plugged in"
        );
        for none in [
            &[("hidpp_battery_0", &mouse[..])][..],
            &[("AC", &unused[..])],
            &[("BAT0", &plain("Unknown")[..])],
            &[],
        ] {
            assert_eq!(told(none), "not said");
        }
    }

    /// A guest that freezes as its memory is read back from the drive shows it in the report: what
    /// QEMU has in swap, its major faults, and what its own scope counted. The guest's RAM is shared
    /// memory, which status and `SwapPss` leave out. The scope's path, with the VM's name, stays out.
    #[test]
    fn what_a_vm_has_in_swap_is_told_with_its_waits_for_the_drive() {
        let env = crate::testenv::Env::new("facts-swapped");
        let write = |file: &str, text: &str| {
            let file = env.root.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, text).unwrap();
        };
        assert_eq!(
            swapped(&env.root, 7),
            "QEMU: not said in swap, unknown major faults\nno systemd scope of its own"
        );
        write(
            "proc/7/status",
            "Name:\tqemu\nVmRSS:\t 8192 kB\nVmSwap:\t 0 kB\n",
        );
        write(
            "proc/7/smaps_rollup",
            "5581-7ffd ---p 00000000 00:00 0    [rollup]\nRss:     8192 kB\n\
             Swap:            3145728 kB\nSwapPss:               0 kB\n",
        );
        write(
            "proc/7/stat",
            "7 (qemu (a) b) S 1 7 7 0 -1 4194560 900 0 51234 0 5 6 0 0 29 9 40 0 100 200 300\n",
        );
        let qemu = "QEMU: 3072 MiB in swap, 51234 major faults";
        // Started without a scope, QEMU is in its caller's, whose counts are not the VM's.
        write("proc/7/cgroup", "0::/user.slice/session-3.scope\n");
        assert_eq!(
            swapped(&env.root, 7),
            format!("{qemu}\nno systemd scope of its own")
        );
        let scope = "user.slice/app.slice/reims-ctl-kv-26.scope";
        write("proc/7/cgroup", &format!("0::/{scope}\n"));
        for (file, text) in [
            ("memory.current", "9000000000\n"),
            ("memory.swap.current", "3221225472\n"),
            ("memory.swap.max", "max\n"),
            ("memory.events", "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n"),
            ("memory.stat", "anon 5\npswpin 700\npgmajfault 51240\n"),
            (
                "memory.pressure",
                "some avg10=1.00 avg60=2.00 avg300=3.00 total=4\n\
                 full avg10=0.00 avg60=1.00 avg300=2.00 total=3\n",
            ),
        ] {
            write(&format!("sys/fs/cgroup/{scope}/{file}"), text);
        }
        assert_eq!(
            swapped(&env.root, 7),
            format!(
                "{qemu}\nmemory.current: 9000000000\nmemory.swap.current: 3221225472\n\
                 memory.swap.peak: not counted\nmemory.swap.max: max\n\
                 memory.events: low 0, high 0, max 0, oom 0, oom_kill 0\n\
                 memory.pressure: some avg10=1.00 avg60=2.00 avg300=3.00 total=4, \
                 full avg10=0.00 avg60=1.00 avg300=2.00 total=3\n\
                 pswpin: 700\npswpout: not counted\npgmajfault: 51240"
            )
        );
    }

    #[test]
    fn a_disk_on_the_network_is_told_from_one_of_the_host_s() {
        assert_eq!(disk(Some("btrfs")), "on btrfs");
        assert_eq!(disk(Some("nfs4")), "on nfs4, a network drive");
        assert_eq!(disk(Some("fuse.sshfs")), "on fuse.sshfs, a network drive");
        assert_eq!(disk(Some("devtmpfs")), "a drive of its own");
        assert_eq!(disk(None), "the host does not say what it is on");
    }

    #[test]
    fn windows_answer_loses_its_name_servers_addresses() {
        let answer = "Microsoft Windows 11 Pro  10.0.26200\r\ncpu: A CPU, 8 cores, 16 threads\r\n\
            dns: 192.168.7.1 1.1.1.1\r\ndns: \r\nmemory: 33554432 KiB\r\n";
        let (computer, servers) = take_name_servers(answer);
        assert_eq!(
            computer,
            "Microsoft Windows 11 Pro  10.0.26200\ncpu: A CPU, 8 cores, 16 threads\n\
             memory: 33554432 KiB"
        );
        assert_eq!(
            servers,
            "a connected adapter: a private address, as a router's, then a public address\n\
             a connected adapter: none"
        );
        let (same, unknown) = take_name_servers("powershell is not installed on this host");
        assert_eq!(same, "powershell is not installed on this host");
        assert_eq!(unknown, "not known");
    }

    #[test]
    fn the_firmware_is_told_by_its_place_and_checksum_and_never_its_path() {
        let env = crate::testenv::Env::new("facts-firmware");
        let mut vm = super::super::tests::vm_logging(&env, "");
        let q35 = |code: &Path| {
            let of = format!(
                "opencore = \"opencore.img\"\nfirmware_code = \"{}\"\nfirmware_vars = \"OVMF_VARS.fd\"",
                crate::testenv::toml_path(code)
            );
            Some(toml::from_str(&of).unwrap())
        };
        std::fs::write(vm.dir.join("OVMF_CODE.fd"), "abc").unwrap();
        vm.config.q35 = q35(Path::new("OVMF_CODE.fd"));
        assert_eq!(
            firmware(&vm).unwrap(),
            "OVMF's code: in the VM's folder, 3 bytes, SHA-256 \
             ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n\
             OVMF's variables: in the VM's folder, not read: entity not found"
        );
        let elsewhere = env.root.join("alices-files").join("CODE.fd");
        vm.config.q35 = q35(&elsewhere);
        let said = firmware(&vm).unwrap();
        assert!(
            said.starts_with("OVMF's code: outside the VM's folder, not read: "),
            "{said}"
        );
        assert!(!said.contains("alice"), "{said}");
        vm.config.q35 = None;
        assert_eq!(firmware(&vm), None);
    }

    #[test]
    fn a_command_s_passed_through_devices_are_found_once() {
        let command = "qemu-system-x86_64 -device vfio-pci,host=0000:0b:00.3 \\\n  \
            -device 'vfio-pci,id=a,host=0b:00.3,x=1' -device vfio-pci,sysfsdev=/sys/x \
            -device vfio-pci,host=../../etc -device vfio-pci,host=01:00.0";
        assert_eq!(given(command), ["0000:0b:00.3", "0000:01:00.0"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_passed_through_device_is_told_with_its_group_and_the_locked_memory() {
        let env = crate::testenv::Env::new("facts-vfio");
        let devices = env.root.join("sys/bus/pci/devices");
        let group = env.root.join("sys/kernel/iommu_groups/22/devices");
        std::fs::create_dir_all(&group).unwrap();
        for (at, [vendor, device, class], driver) in [
            ("0000:0b:00.3", ["0x1022", "0x149c", "0x0c0330"], "vfio-pci"),
            ("0000:0b:00.0", ["0x1022", "0x1485", "0x130000"], ""),
        ] {
            let dir = devices.join(at);
            std::fs::create_dir_all(&dir).unwrap();
            for (file, word) in [("vendor", vendor), ("device", device), ("class", class)] {
                std::fs::write(dir.join(file), format!("{word}\n")).unwrap();
            }
            if !driver.is_empty() {
                let driver = env.root.join("sys/bus/pci/drivers").join(driver);
                std::os::unix::fs::symlink(driver, dir.join("driver")).unwrap();
            }
            std::os::unix::fs::symlink(group.parent().unwrap(), dir.join("iommu_group")).unwrap();
            std::fs::write(group.join(at), "").unwrap();
        }
        std::fs::create_dir_all(env.root.join("proc/self")).unwrap();
        std::fs::write(
            env.root.join("proc/self/limits"),
            "Limit                     Soft Limit           Hard Limit           Units     \n\
             Max locked memory         8388608              unlimited            bytes     \n",
        )
        .unwrap();
        let commands = ["-device vfio-pci,host=0b:00.3 -device vfio-pci,host=0000:44:00.0".into()];
        assert_eq!(
            passed_through(&env.root, &commands).unwrap(),
            "0000:0b:00.3: [1022:149c], class 0c0330, driver vfio-pci; 1 more in its IOMMU group\n  \
             beside 0000:0b:00.0: [1022:1485], class 130000, no driver\n\
             0000:44:00.0: not there; in no IOMMU group\n\
             memory a process may lock: 8388608 (at most unlimited), in bytes"
        );
        assert_eq!(passed_through(&env.root, &["-device nvme".into()]), None);
    }
}

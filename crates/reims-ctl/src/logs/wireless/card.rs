//! How a Linux host holds its Wi-Fi cards: which model each is, whether it is a separate card or
//! built into the computer, and what decides whether a VM could be given one whole: the IOMMU, the
//! devices' interrupts and the card's IOMMU group. It is read from files that every user may read,
//! and no card is opened or asked. Each value is a number of a known form or a word of this
//! module's, so no name, address or serial number of the computer's gets out; what can't be read is
//! "not known".

use super::{Host, ids, what_is};
use std::path::Path;

/// Intel's vendor ID.
const INTEL: &str = "8086:";

/// The device IDs of Intel's Wi-Fi that is built into the computer's chipset or processor (CNVi),
/// with only its radio in the slot: those whose configuration in Linux 7.3's iwlwifi is
/// `integrated`.
const BUILT_IN: [u16; 28] = [
    0x02f0, 0x06f0, 0x2729, 0x30dc, 0x31dc, 0x34f0, 0x3df0, 0x43f0, 0x4d40, 0x4df0, 0x51f0, 0x51f1,
    0x54f0, 0x6e70, 0x7740, 0x7a70, 0x7af0, 0x7e40, 0x7f70, 0x9327, 0x9df0, 0xa0f0, 0xa370, 0xa840,
    0xd240, 0xd340, 0xe340, 0xe440,
];

/// The device IDs of the others iwlwifi drives, which are whole cards.
const SEPARATE: [u16; 58] = [
    0x0082, 0x0083, 0x0084, 0x0085, 0x0087, 0x0089, 0x008a, 0x008b, 0x0090, 0x0091, 0x0885, 0x0886,
    0x0887, 0x0888, 0x088e, 0x088f, 0x0890, 0x0891, 0x0892, 0x0893, 0x0894, 0x0895, 0x0896, 0x0897,
    0x08ae, 0x08af, 0x08b1, 0x08b2, 0x08b3, 0x08b4, 0x095a, 0x095b, 0x24f3, 0x24f4, 0x24f5, 0x24f6,
    0x24fb, 0x24fd, 0x2526, 0x271b, 0x271c, 0x2723, 0x2725, 0x272b, 0x3165, 0x3166, 0x422b, 0x422c,
    0x4232, 0x4235, 0x4236, 0x4237, 0x4238, 0x4239, 0x423a, 0x423b, 0x423c, 0x423d,
];

/// What the computer is, and whether it keeps its devices apart.
pub(super) fn computer(host: &Host) -> [String; 3] {
    let chassis = host.file("sys/class/dmi/id/chassis_type");
    [
        format!(
            "this computer, by its firmware: {}",
            chassis.map_or(NOT_KNOWN, |of| kind(&of))
        ),
        format!("IOMMU: {}", iommu(host)),
        format!("devices' interrupts kept apart by it: {}", interrupts(host)),
    ]
}

const NOT_KNOWN: &str = "not known";

/// What the chassis type `of` is, by SMBIOS's list of them (7.4.1).
fn kind(of: &str) -> &'static str {
    match of.parse::<u8>() {
        Ok(8..=11 | 14 | 30..=32) => "a laptop, tablet or handheld",
        Ok(3..=7 | 13 | 15 | 16 | 24 | 35 | 36) => "a desktop",
        Ok(17 | 23 | 25 | 28 | 29) => "a server",
        _ => NOT_KNOWN,
    }
}

/// Whether Linux uses an IOMMU: each one it does has a folder.
fn iommu(host: &Host) -> &'static str {
    match std::fs::read_dir(host.root.join("sys/class/iommu")) {
        Ok(mut units) => match units.next() {
            Some(Ok(_)) => "on",
            Some(Err(_)) => NOT_KNOWN,
            None => "off, or there is none",
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !host.dir("sys/class").is_empty() => {
            "off, or there is none"
        }
        Err(_) => NOT_KNOWN,
    }
}

/// Whether the IOMMU remaps the devices' interrupts, so that none can raise another's: on x86, the
/// names of the chips Linux raises them by start with `IR-` where it does.
fn interrupts(host: &Host) -> &'static str {
    let (mut remapped, mut plain, mut old) = (false, false, false);
    for irq in host.dir("sys/kernel/irq") {
        let chip = host.file(&format!("sys/kernel/irq/{irq}/chip_name"));
        let chip = chip.unwrap_or_default();
        remapped |= chip.starts_with("IR-");
        plain |= chip.starts_with("PCI-MSI");
        old |= chip.starts_with("IO-APIC");
    }
    match (remapped, plain, old) {
        (true, false, _) => "yes",
        (true, true, _) => "for some devices only",
        (false, true, _) | (false, false, true) => "no",
        (false, false, false) => NOT_KNOWN,
    }
}

/// How the computer holds the PCI card at the kernel's folder `node`; None for one on another bus,
/// and for a virtual one.
pub(super) fn place(node: &Path) -> Option<String> {
    // An SDIO card has files of the same names.
    let bus = std::fs::canonicalize(node.join("subsystem")).ok();
    let bus = bus.as_deref().and_then(Path::file_name);
    if bus.is_some_and(|bus| bus != "pci") {
        return None;
    }
    let of = ids(node, ["vendor", "device"])?;
    let subsystem = ids(node, ["subsystem_vendor", "subsystem_device"]);
    let subsystem = subsystem.unwrap_or_else(|| NOT_KNOWN.into());
    Some(format!(
        "subsystem {subsystem}, {}, {}",
        built(&of),
        group(node)
    ))
}

/// Whether the PCI card with the IDs `of` is a separate one: only Intel splits its Wi-Fi between
/// the computer and the slot.
fn built(of: &str) -> &'static str {
    let Some(device) = of.strip_prefix(INTEL) else {
        return "a separate card";
    };
    match u16::from_str_radix(device, 16) {
        Ok(device) if BUILT_IN.contains(&device) => "built into the computer (Intel CNVi)",
        Ok(device) if SEPARATE.contains(&device) => "a separate card",
        _ => "separate or built in: not known",
    }
}

/// How many devices share the IOMMU group of the one at `node`.
fn group(node: &Path) -> String {
    let group = node.join("iommu_group");
    if let Err(e) = std::fs::symlink_metadata(&group) {
        return match e.kind() {
            std::io::ErrorKind::NotFound => "in no IOMMU group".into(),
            _ => "its IOMMU group not known".into(),
        };
    }
    let devices = std::fs::read_dir(group.join("devices"));
    match devices.map(|devices| devices.flatten().count()) {
        Ok(1) => "alone in its IOMMU group".into(),
        Ok(2) => "with 1 other device in its IOMMU group".into(),
        Ok(all @ 3..) => format!("with {} other devices in its IOMMU group", all - 1),
        Ok(0) | Err(_) => "its IOMMU group not known".into(),
    }
}

/// The PCI cards of the kind Wi-Fi cards are that have none of the kernel's radios, `radios` being
/// the folders of the devices that have: one without its driver, as one given to a VM whole.
pub(super) fn without_radio(host: &Host, radios: &[impl AsRef<Path>]) -> Vec<String> {
    let mut says = Vec::new();
    for at in host.dir("sys/bus/pci/devices") {
        let at = format!("sys/bus/pci/devices/{at}");
        // "Network controller", other than Ethernet and the rest that have a number of their own.
        let class = host.file(&format!("{at}/class"));
        if !class.is_some_and(|class| class.starts_with("0x0280")) {
            continue;
        }
        let Ok(node) = std::fs::canonicalize(host.root.join(&at)) else {
            continue;
        };
        if radios.iter().any(|radio| radio.as_ref() == node) {
            continue;
        }
        says.push(format!(
            "a network card of the kind Wi-Fi cards are, which has no radio here: {}",
            what_is(&node)
        ));
        says.extend(place(&node).map(|place| format!("  {place}")));
    }
    says
}

#[cfg(all(test, unix))]
mod tests;

//! The chip's internal bus and its registers, which BAR 0 shows through two windows.
//!
//! BAR 0's first 4 KiB is window A onto the bus, at the address PCI config register
//! [`CONFIG_WINDOW_A`] holds; its second 4 KiB is window B, at [`CONFIG_WINDOW_B`]'s; its third
//! is the PCIe core's own registers. On the bus sit the chip's cores ([`CORES`]), each at its own
//! 4 KiB, with a wrapper at its own 4 KiB that holds the core's clock and reset. The chip-common
//! core sits at [`ENUM_BASE`], the first address a driver reads: its first register is the chip's
//! number and revision, and another points at the enumeration ROM ([`erom`]), which lists the
//! cores, their revisions and their addresses.
//!
//! What a register does here is what a driver needs to bring the chip up: the chip and its clocks
//! answer ready, the ARM core's RAM banks give the RAM's size ([`crate::memory`]), the OTP answers
//! [`crate::identity::otp_image`], and the ARM core's wrapper tells the device when the driver
//! halts the ARM core and when it releases it ([`Effect`]). The PCIe core holds the mailbox:
//! the device's interrupt status and mask, and the two doorbells the driver rings. It also shows
//! the chip its own PCI config registers, [`CONFIG_SPACE_SIZE`] bytes of them: a write past them
//! is dropped and counted, and reads 0. Every other register keeps what the driver writes and
//! reads it back. Every access is counted by register ([`crate::requests`]); one at an address no
//! core answers is logged at its first, while the counts tell its name apart, and past their
//! bound one more such address is logged, once for the device.
//!
//! The PCI config registers from [`CONFIG_METHOD_ARGC`] to [`CONFIG_METHOD_NAME`] are where the
//! host's ACPI tables report each call the guest makes to a method of the chip's node: the
//! argument count, up to [`CONFIG_METHOD_MAX_ARGS`] arguments, for a method that returns a value
//! that value ([`CONFIG_METHOD_RET`]), then the method's name as four ASCII bytes, whose write
//! counts the call by name, arguments and returned value ([`Backplane::methods`]).

use std::collections::BTreeMap;

use crate::identity::{Identity, otp_image};
use crate::memory::{BANK_COUNT, BANK_SIZE};
use crate::requests::Requests;

/// The PCI config register holding window A's bus address.
pub const CONFIG_WINDOW_A: u32 = 0x80;
/// The PCI config register holding window B's bus address.
pub const CONFIG_WINDOW_B: u32 = 0x70;
/// The size of the chip's PCI config space, a PCIe function's: the chip's own writes to it
/// through [`pcie::CONFIG_DATA`] are kept below it, and dropped past it.
pub const CONFIG_SPACE_SIZE: u32 = 0x1000;

/// The PCI config register an ACPI method's call writes its argument count to, first.
pub const CONFIG_METHOD_ARGC: u32 = 0xe8;
/// The first of the [`CONFIG_METHOD_MAX_ARGS`] registers the call's arguments go to, in order.
pub const CONFIG_METHOD_ARGS: u32 = 0xec;
/// The register a call that returns a value writes it to, before its name: a call that writes
/// none here returned none.
pub const CONFIG_METHOD_RET: u32 = 0xf8;
/// The register the call writes its method's name to, last: four ASCII bytes, the first lowest.
pub const CONFIG_METHOD_NAME: u32 = 0xfc;
/// How many arguments a call reports.
pub const CONFIG_METHOD_MAX_ARGS: u32 = 3;

/// Where BAR 0 shows window B.
pub const BAR0_WINDOW_B: u64 = 0x1000;
/// Where BAR 0 shows the PCIe core's registers.
pub const BAR0_PCIE_CORE: u64 = 0x2000;
/// The size of each of BAR 0's windows.
pub const WINDOW_SIZE: u64 = 0x1000;

/// The chip-common core's bus address.
pub const ENUM_BASE: u32 = 0x1800_0000;
/// The bus address of the enumeration ROM.
pub const EROM_BASE: u32 = 0x180f_f000;

/// A core on the chip's bus.
#[derive(Clone, Copy, Debug)]
pub struct Core {
    /// The core's kind, as the enumeration ROM names it.
    pub id: u16,
    /// Its name in the request log.
    pub name: &'static str,
    /// Its revision, as the enumeration ROM gives it.
    pub revision: u8,
    /// Its registers' bus address.
    pub base: u32,
    /// Its wrapper's bus address.
    pub wrapper: u32,
    /// Whether it masters the bus (its wrapper is then a master wrapper).
    pub master: bool,
}

/// The chip-common core's kind.
pub const CORE_CHIP_COMMON: u16 = 0x800;
/// The 802.11 core's kind.
pub const CORE_80211: u16 = 0x812;
/// The power-management core's kind.
pub const CORE_PMU: u16 = 0x827;
/// The PCIe core's kind.
pub const CORE_PCIE: u16 = 0x83c;
/// The ARM core's kind.
pub const CORE_ARM: u16 = 0x83e;
/// The global-control core's kind.
pub const CORE_GCI: u16 = 0x840;

/// The cores, in the enumeration ROM's order: chip-common first.
pub const CORES: [Core; 6] = [
    core(CORE_CHIP_COMMON, "chip-common", 58, 0, false),
    core(CORE_80211, "802.11", 61, 1, true),
    core(CORE_ARM, "arm", 13, 2, true),
    core(CORE_PCIE, "pcie", 24, 3, true),
    core(CORE_PMU, "pmu", 32, 4, false),
    core(CORE_GCI, "gci", 12, 5, false),
];

/// The core in slot `slot`: its registers at the `slot`th 4 KiB from [`ENUM_BASE`], its wrapper
/// at the `slot`th from 1 MiB above.
const fn core(id: u16, name: &'static str, revision: u8, slot: u32, master: bool) -> Core {
    Core {
        id,
        name,
        revision,
        base: ENUM_BASE + slot * 0x1000,
        wrapper: ENUM_BASE + 0x10_0000 + slot * 0x1000,
        master,
    }
}

/// The ARM core.
const ARM: Core = CORES[2];
/// The ARM core's wrapper's bus address: where a driver halts and releases the ARM core.
pub const ARM_WRAPPER: u32 = ARM.wrapper;
/// The PCIe core.
pub const PCIE: Core = CORES[3];

/// The chip-common core's registers.
mod chip_common {
    /// The chip's number, revision, package, core count and bus kind.
    pub const CHIP_ID: u32 = 0x000;
    /// What the chip has: a PMU among it.
    pub const CAPABILITIES: u32 = 0x004;
    /// More of what the chip has: the PMU as a core of its own among it.
    pub const CAPABILITIES_EXT: u32 = 0x0ac;
    /// The enumeration ROM's bus address.
    pub const EROM_POINTER: u32 = 0x0fc;
    /// Where the OTP's contents start.
    pub const OTP_START: u32 = 0x8c0;
    /// How many bytes of OTP the chip has.
    pub const OTP_BYTES: u32 = 0x164;
}

/// Every core's clock control and status register.
const CLOCK_STATUS: u32 = 0x1e0;
/// Its bits that say the low-power and high-throughput clocks are up.
const CLOCKS_AVAILABLE: u32 = 0x0003_0000;

/// The PMU's registers, in the chip-common core and in the PMU core alike.
mod pmu {
    /// The PMU's revision and resource count.
    pub const CAPABILITIES: u32 = 0x604;
    /// Which clocks are up.
    pub const STATUS: u32 = 0x608;
    /// Which resources are up.
    pub const RESOURCES_UP: u32 = 0x60c;
    /// The resources the driver allows up.
    pub const RESOURCES_MAX: u32 = 0x61c;
}

/// The ARM core's registers.
mod arm {
    /// How many RAM banks of each kind the core has: the first kind in bits 0-3, the second in
    /// bits 4-7.
    pub const CAPABILITIES: u32 = 0x004;
    /// Which bank [`BANK_INFO`] answers.
    pub const BANK_INDEX: u32 = 0x040;
    /// The indexed bank's size, in 8 KiB blocks less one.
    pub const BANK_INFO: u32 = 0x044;
}

/// The PCIe core's registers.
pub mod pcie {
    /// The device's interrupt status: the bits the device raised, which the driver clears by
    /// writing them.
    pub const MAILBOX_STATUS: u32 = 0x048;
    /// The bits of [`MAILBOX_STATUS`] that interrupt the host.
    pub const MAILBOX_MASK: u32 = 0x04c;
    /// The PCI config register [`CONFIG_DATA`] reads and writes.
    pub const CONFIG_ADDR: u32 = 0x120;
    /// The PCI config register at [`CONFIG_ADDR`]; past [`super::CONFIG_SPACE_SIZE`], a write is
    /// dropped and counted, and a read answers 0.
    pub const CONFIG_DATA: u32 = 0x124;
    /// The doorbell the driver rings after it writes a ring.
    pub const DOORBELL_0: u32 = 0x140;
    /// The doorbell the driver rings with mailbox data, and when it is ready.
    pub const DOORBELL_1: u32 = 0x144;
    /// The status bit the device raises after it writes a completion ring.
    pub const STATUS_RINGS: u32 = 0x0001_0000;
    /// The status bit the device raises after it writes mailbox data.
    pub const STATUS_MAILBOX_DATA: u32 = 0x0000_0100;
}

/// A wrapper's registers.
mod wrapper {
    /// The core's I/O control: its clock, and for the ARM core its halt.
    pub const IO_CONTROL: u32 = 0x408;
    /// The core's reset: bit 0 holds it in reset.
    pub const RESET_CONTROL: u32 = 0x800;
    /// The core's clock bit in [`IO_CONTROL`].
    pub const CLOCK: u32 = 0x1;
    /// The ARM core's halt bit in [`IO_CONTROL`].
    pub const CPU_HALT: u32 = 0x20;
    /// The reset bit in [`RESET_CONTROL`].
    pub const IN_RESET: u32 = 0x1;
}

/// What a register write asks of the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Nothing beyond the register.
    None,
    /// The driver released the ARM core: it runs from now on.
    ArmStarted,
    /// The driver halted the ARM core, or held it in reset.
    ArmHalted,
    /// The driver rang doorbell 0 or 1.
    Doorbell(u8),
    /// The interrupt's status or mask changed.
    Interrupt,
}

/// The bus and its registers.
#[derive(Debug)]
pub struct Backplane {
    identity: Identity,
    /// Every register's value the driver wrote, by bus address.
    written: BTreeMap<u32, u32>,
    /// The PCI config registers the chip shows to itself, by offset.
    config: BTreeMap<u32, u32>,
    erom: Vec<u32>,
    otp: Vec<u8>,
    mailbox_status: u32,
    mailbox_mask: u32,
    arm_running: bool,
    /// The register accesses, by register.
    pub accesses: Requests,
    /// The calls to the chip node's ACPI methods, by name and arguments: `DPWR called with
    /// (0x1)`.
    pub methods: Requests,
    /// Whether an address no core answers was logged past the bound of [`Backplane::accesses`].
    unmodelled_past_bound: bool,
}

impl Backplane {
    /// The bus as the chip comes out of reset: every core's clock on and none in reset, so the
    /// ARM core runs (its ROM: no firmware is loaded), both windows at [`ENUM_BASE`].
    pub fn new(identity: Identity) -> Backplane {
        let mut b = Backplane {
            identity,
            written: BTreeMap::new(),
            config: BTreeMap::new(),
            erom: erom(),
            otp: otp_image(),
            mailbox_status: 0,
            mailbox_mask: 0,
            arm_running: true,
            accesses: Requests::quiet(),
            methods: Requests::default(),
            unmodelled_past_bound: false,
        };
        for c in CORES {
            b.written
                .insert(c.wrapper + wrapper::IO_CONTROL, wrapper::CLOCK);
        }
        b.config.insert(CONFIG_WINDOW_A, ENUM_BASE);
        b.config.insert(CONFIG_WINDOW_B, ENUM_BASE);
        b
    }

    /// Takes `old`'s counts, as a reset keeps them: its register accesses, its ACPI method calls,
    /// and whether it logged an address no core answers past the accesses' bound.
    pub fn keep_counts(&mut self, old: Backplane) {
        self.accesses = old.accesses;
        self.methods = old.methods;
        self.unmodelled_past_bound = old.unmodelled_past_bound;
    }

    /// Whether the ARM core runs.
    pub fn arm_running(&self) -> bool {
        self.arm_running
    }

    /// Whether the interrupt is asserted: a raised status bit the mask lets through.
    pub fn interrupt(&self) -> bool {
        self.mailbox_status & self.mailbox_mask != 0
    }

    /// Raises `bits` in the interrupt status.
    pub fn raise(&mut self, bits: u32) {
        self.mailbox_status |= bits;
    }

    /// The bus address BAR 0's `offset` shows, or None past its windows.
    pub fn bar0_address(&self, offset: u64) -> Option<u32> {
        let low = u32::try_from(offset % WINDOW_SIZE).ok()?;
        let window = |reg: u32| self.config.get(&reg).copied().unwrap_or(ENUM_BASE) & !0xfff;
        match offset / WINDOW_SIZE {
            0 => Some(window(CONFIG_WINDOW_A).wrapping_add(low)),
            1 => Some(window(CONFIG_WINDOW_B).wrapping_add(low)),
            2 => Some(PCIE.base.wrapping_add(low)),
            _ => None,
        }
    }

    /// A PCI config write the host passes on: the windows' bases among them, and an ACPI method's
    /// call, counted at its name's write, which also ends the call: its returned value, if it
    /// wrote one, is not the next call's. A write at or past [`CONFIG_SPACE_SIZE`], where a PCI
    /// Express function's config space ends, is dropped and counted, so the registers kept are
    /// bounded whatever offsets a host passes.
    pub fn config_write(&mut self, offset: u32, value: u32, size: u32) {
        if offset >= CONFIG_SPACE_SIZE {
            self.accesses.note("config write past the config space", 0);
            return;
        }
        let dword = offset & !3;
        let old = self.config.get(&dword).copied().unwrap_or(0);
        let new = merge(old, offset & 3, value, size);
        self.config.insert(dword, new);
        if dword == CONFIG_METHOD_NAME {
            self.methods.note(&self.method_call(new), 0);
            self.config.remove(&CONFIG_METHOD_RET);
        } else if !(CONFIG_METHOD_ARGC..CONFIG_METHOD_NAME).contains(&dword)
            && dword != CONFIG_WINDOW_A
            && dword != CONFIG_WINDOW_B
        {
            self.accesses
                .note(&format!("config write 0x{dword:03x}"), 0);
        }
    }

    /// The call whose name `name` holds, with the count, arguments and returned value written
    /// before it: `DPWR called with (0x1) returned 0x1`, `DWAK called` where it reported none.
    fn method_call(&self, name: u32) -> String {
        let call = self.method_args(name);
        match self.config.get(&CONFIG_METHOD_RET) {
            Some(r) => format!("{call} returned {r:#x}"),
            None => call,
        }
    }

    /// The call's name and arguments: `DPWR called with (0x1)`, or `DWAK called`.
    fn method_args(&self, name: u32) -> String {
        let name = crate::requests::printable(&name.to_le_bytes());
        let argc = self
            .config
            .get(&CONFIG_METHOD_ARGC)
            .copied()
            .unwrap_or(0)
            .min(CONFIG_METHOD_MAX_ARGS);
        if argc == 0 {
            return format!("{name} called");
        }
        let args: Vec<String> = (0..argc)
            .map(|i| {
                let a = self.config.get(&(CONFIG_METHOD_ARGS + 4 * i));
                format!("{:#x}", a.copied().unwrap_or(0))
            })
            .collect();
        format!("{name} called with ({})", args.join(", "))
    }

    /// A read of `size` bytes at bus address `addr`.
    pub fn read(&mut self, addr: u32, size: u32) -> u32 {
        let aligned = addr & !3;
        let word = self.read_word(aligned);
        extract(word, addr & 3, size)
    }

    /// A write of `size` bytes of `value` at bus address `addr`.
    pub fn write(&mut self, addr: u32, value: u32, size: u32) -> Effect {
        let aligned = addr & !3;
        let old = self.written.get(&aligned).copied().unwrap_or(0);
        let word = merge(old, addr & 3, value, size);
        self.write_word(aligned, word)
    }

    fn read_word(&mut self, addr: u32) -> u32 {
        if let Some(i) = addr.checked_sub(EROM_BASE).filter(|o| *o < 0x1000) {
            self.accesses.note("read erom", 0);
            return self
                .erom
                .get(usize::try_from(i / 4).unwrap_or(usize::MAX))
                .copied()
                .unwrap_or(0);
        }
        let stored = self.written.get(&addr).copied().unwrap_or(0);
        let Some((c, offset, wrapper)) = locate(addr) else {
            self.unmodelled("read", addr);
            return 0;
        };
        self.note(c, "read", offset, wrapper);
        if wrapper {
            return stored;
        }
        if offset == CLOCK_STATUS {
            return stored | CLOCKS_AVAILABLE;
        }
        match c.id {
            CORE_CHIP_COMMON => self.chip_common(offset, stored),
            CORE_PMU => self.pmu(offset, stored),
            CORE_ARM => match offset {
                arm::CAPABILITIES => {
                    // Three banks of the first kind and the rest of the second.
                    let first = 3u32.min(BANK_COUNT);
                    first | ((BANK_COUNT - first) << 4)
                }
                arm::BANK_INFO => {
                    let index = self.written.get(&(ARM.base + arm::BANK_INDEX)).copied();
                    match index {
                        Some(i) if i < BANK_COUNT => BANK_SIZE / 8192 - 1,
                        None => BANK_SIZE / 8192 - 1,
                        _ => 0,
                    }
                }
                _ => stored,
            },
            CORE_PCIE => match offset {
                pcie::MAILBOX_STATUS => self.mailbox_status,
                pcie::MAILBOX_MASK => self.mailbox_mask,
                pcie::CONFIG_DATA => {
                    let reg = self.written.get(&(PCIE.base + pcie::CONFIG_ADDR));
                    self.config_seen(reg.copied().unwrap_or(0) & !3)
                }
                _ => stored,
            },
            _ => stored,
        }
    }

    fn write_word(&mut self, addr: u32, word: u32) -> Effect {
        let Some((c, offset, wrapper)) = locate(addr) else {
            self.unmodelled("write", addr);
            return Effect::None;
        };
        self.note(c, "write", offset, wrapper);
        if c.id == CORE_PCIE && !wrapper {
            match offset {
                pcie::MAILBOX_STATUS => {
                    self.mailbox_status &= !word;
                    return Effect::Interrupt;
                }
                pcie::MAILBOX_MASK => {
                    self.mailbox_mask = word;
                    return Effect::Interrupt;
                }
                pcie::CONFIG_DATA => {
                    let reg = self.written.get(&(PCIE.base + pcie::CONFIG_ADDR));
                    let reg = reg.copied().unwrap_or(0) & !3;
                    if reg < CONFIG_SPACE_SIZE {
                        self.config.insert(reg, word);
                    } else {
                        self.accesses
                            .note("config data write past the config space", 0);
                    }
                    return Effect::None;
                }
                pcie::DOORBELL_0 => return Effect::Doorbell(0),
                pcie::DOORBELL_1 => return Effect::Doorbell(1),
                _ => {}
            }
        }
        self.written.insert(addr, word);
        if wrapper && c.id == CORE_ARM {
            let control = self.written.get(&(ARM.wrapper + wrapper::IO_CONTROL));
            let reset = self.written.get(&(ARM.wrapper + wrapper::RESET_CONTROL));
            let control = control.copied().unwrap_or(0);
            let reset = reset.copied().unwrap_or(0);
            let running = reset & wrapper::IN_RESET == 0
                && control & wrapper::CPU_HALT == 0
                && control & wrapper::CLOCK != 0;
            if running != self.arm_running {
                self.arm_running = running;
                return if running {
                    Effect::ArmStarted
                } else {
                    Effect::ArmHalted
                };
            }
        }
        Effect::None
    }

    fn chip_common(&self, offset: u32, stored: u32) -> u32 {
        let id = &self.identity;
        match offset {
            chip_common::CHIP_ID => {
                let cores = u32::try_from(CORES.len()).unwrap_or(0) & 0xf;
                // The bus kind in bits 28-31: 1, the kind whose cores have wrappers.
                u32::from(id.chip_id)
                    | (u32::from(id.chip_revision & 0xf) << 16)
                    | (cores << 24)
                    | (1 << 28)
            }
            // A PMU.
            chip_common::CAPABILITIES => stored | (1 << 28),
            // The PMU as a core of its own.
            chip_common::CAPABILITIES_EXT => stored | 0x40,
            chip_common::EROM_POINTER => EROM_BASE,
            o if (0x600..0x800).contains(&o) => self.pmu(o, stored),
            o if (chip_common::OTP_START..chip_common::OTP_START + chip_common::OTP_BYTES)
                .contains(&o) =>
            {
                let at = usize::try_from(o - chip_common::OTP_START).unwrap_or(usize::MAX);
                crate::bytes::u32_at(&self.otp, at)
            }
            _ => stored,
        }
    }

    fn pmu(&self, offset: u32, stored: u32) -> u32 {
        let max = self.written.get(&(ENUM_BASE + pmu::RESOURCES_MAX)).copied();
        match offset {
            // Revision 28, 31 resources.
            pmu::CAPABILITIES => 28 | (31 << 8),
            // The high-throughput and low-power clocks up.
            pmu::STATUS => stored | 0x0c,
            pmu::RESOURCES_UP => max.unwrap_or(0x7fff_ffff),
            _ => stored,
        }
    }

    /// A PCI config register as the chip sees it: its IDs where the driver wrote none.
    fn config_seen(&self, reg: u32) -> u32 {
        let id = &self.identity;
        match (self.config.get(&reg), reg) {
            (Some(v), _) => *v,
            (None, 0x00) => {
                u32::from(crate::identity::PCI_VENDOR_ID) | (u32::from(id.pci_device_id) << 16)
            }
            (None, 0x2c) => u32::from(id.subsystem_vendor_id) | (u32::from(id.subsystem_id) << 16),
            _ => 0,
        }
    }

    fn note(&mut self, c: Core, op: &str, offset: u32, wrapper: bool) {
        let part = if wrapper { " wrapper" } else { "" };
        self.accesses
            .note(&format!("{op} {}{part}+0x{offset:03x}", c.name), 0);
    }

    /// An access at an address no core answers: counted, and logged at the first of its name;
    /// past the counts' bound, where names are no longer told apart, logged once for the device.
    fn unmodelled(&mut self, op: &str, addr: u32) {
        let name = format!("{op} unmodelled bus 0x{addr:08x}");
        if self.accesses.tells_apart(&name) {
            if self.accesses.count(&name).count == 0 {
                log::info!(target: "reims_vgpu_wireless", "wireless: no core answers a {op} at bus address 0x{addr:08x}");
            }
        } else if !self.unmodelled_past_bound {
            self.unmodelled_past_bound = true;
            log::info!(target: "reims_vgpu_wireless", "wireless: no core answers a {op} at bus address 0x{addr:08x}; the register counts tell no more names apart, so later such addresses are counted together and not logged");
        }
        self.accesses.note(&name, 0);
    }
}

/// The core whose registers or wrapper hold bus address `addr`: the core, the offset and whether
/// it is the wrapper.
fn locate(addr: u32) -> Option<(Core, u32, bool)> {
    let page = addr & !0xfff;
    CORES.iter().find_map(|c| {
        if page == c.base {
            Some((*c, addr & 0xfff, false))
        } else if page == c.wrapper {
            Some((*c, addr & 0xfff, true))
        } else {
            None
        }
    })
}

/// `size` bytes of `word` from byte `byte`.
fn extract(word: u32, byte: u32, size: u32) -> u32 {
    let shifted = word.checked_shr(byte * 8).unwrap_or(0);
    match size {
        1 => shifted & 0xff,
        2 => shifted & 0xffff,
        _ => shifted,
    }
}

/// `old` with `size` bytes of `value` written at byte `byte`.
fn merge(old: u32, byte: u32, value: u32, size: u32) -> u32 {
    let mask: u32 = match size {
        1 => 0xff,
        2 => 0xffff,
        _ => u32::MAX,
    };
    let shift = byte * 8;
    let mask = mask.checked_shl(shift).unwrap_or(0);
    (old & !mask) | (value.checked_shl(shift).unwrap_or(0) & mask)
}

/// The enumeration ROM: for each core, its two identity entries, a master-port entry where it
/// masters the bus, its registers' address entry and its wrapper's; then the end entry.
///
/// Entry kinds sit in bits 1-3 with bit 0 set on every valid entry: a component's identity
/// (kind 0, two entries: the designer, kind and class, then the revision and port counts), a
/// master port (kind 1), an address (kind 2: the 4 KiB page, the port in bits 8-11 and in bits
/// 6-7 whether it is the core's registers, 0, or a slave or master wrapper, 2 or 3), and the end
/// (all of bits 0-3).
pub fn erom() -> Vec<u32> {
    /// The designer the components name.
    const DESIGNER: u32 = 0x4bf;
    let mut out = Vec::new();
    for c in CORES {
        out.push((DESIGNER << 20) | (u32::from(c.id) << 8) | 1);
        let (masters, master_wrappers, slave_wrappers) =
            if c.master { (1, 1, 0) } else { (0, 0, 1) };
        out.push(
            (u32::from(c.revision) << 24)
                | (slave_wrappers << 19)
                | (master_wrappers << 14)
                | (1 << 9)
                | (masters << 4)
                | 1,
        );
        if c.master {
            out.push(0x3);
        }
        out.push(c.base | 0x5);
        out.push(c.wrapper | if c.master { 0xc5 } else { 0x85 });
    }
    out.push(0xf);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> Identity {
        Identity {
            pci_device_id: 0x1234,
            subsystem_vendor_id: 0x1111,
            subsystem_id: 0x2222,
            chip_id: 0x5678,
            chip_revision: 4,
        }
    }

    /// Chip-common at the enumeration base answers the chip's number and revision, its cores and
    /// the enumeration ROM's address, through window A as the chip comes out of reset
    #[test]
    fn chip_id_and_erom_pointer_through_window_a() {
        let mut b = Backplane::new(identity());
        let addr = b.bar0_address(0).unwrap();
        let id = b.read(addr, 4);
        assert_eq!(id & 0xffff, 0x5678);
        assert_eq!((id >> 16) & 0xf, 4);
        assert_eq!((id >> 24) & 0xf, 6);
        assert_eq!(id >> 28, 1);
        assert_eq!(b.read(b.bar0_address(0xfc).unwrap(), 4), EROM_BASE);
    }

    /// The ROM lists every core with its registers' page first and its wrapper's second, and ends
    #[test]
    fn erom_lists_each_core_and_its_wrapper() {
        let e = erom();
        assert_eq!(*e.last().unwrap(), 0xf);
        for c in CORES {
            let at = e
                .iter()
                .position(|&x| x & 0xffff_ff00 == (0x4bf << 20) | (u32::from(c.id) << 8))
                .unwrap();
            let addresses: Vec<u32> = e[at..]
                .iter()
                .copied()
                .filter(|x| x & 0xf == 0x5)
                .take(2)
                .collect();
            assert_eq!(addresses[0] & !0xfff, c.base);
            assert_eq!(addresses[1] & !0xfff, c.wrapper);
            assert_eq!(addresses[1] & 0xc0, if c.master { 0xc0 } else { 0x80 });
        }
    }

    /// Window B and the PCIe core's page land where their config register and the core say
    #[test]
    fn windows_follow_their_config_registers() {
        let mut b = Backplane::new(identity());
        b.config_write(CONFIG_WINDOW_A, ARM.wrapper, 4);
        b.config_write(CONFIG_WINDOW_B + 2, 0x1810, 2);
        assert_eq!(b.bar0_address(0x408), Some(ARM.wrapper + 0x408));
        assert_eq!(b.bar0_address(0x1004), Some(0x1810_0004));
        assert_eq!(b.bar0_address(0x2048), Some(PCIE.base + 0x48));
        assert_eq!(b.bar0_address(0x3000), None);
    }

    /// Halting the ARM core through its wrapper and releasing it again, as a driver's download
    /// does, says so once each
    #[test]
    fn arm_wrapper_reports_halt_and_release() {
        let mut b = Backplane::new(identity());
        assert!(b.arm_running());
        let io = ARM.wrapper + wrapper::IO_CONTROL;
        let reset = ARM.wrapper + wrapper::RESET_CONTROL;
        assert_eq!(b.write(io, 0x23, 4), Effect::ArmHalted);
        assert_eq!(b.write(reset, 1, 4), Effect::None);
        assert_eq!(b.write(io, 0x3, 4), Effect::None);
        assert_eq!(b.write(reset, 0, 4), Effect::ArmStarted);
        assert_eq!(b.write(io, 0x1, 4), Effect::None);
        assert!(b.arm_running());
    }

    /// The RAM banks add up to the RAM's size
    #[test]
    fn arm_banks_give_the_ram_size() {
        let mut b = Backplane::new(identity());
        let caps = b.read(ARM.base + arm::CAPABILITIES, 4);
        let banks = (caps & 0xf) + ((caps >> 4) & 0xf);
        let mut total = 0;
        for i in 0..banks {
            b.write(ARM.base + arm::BANK_INDEX, i, 4);
            total += ((b.read(ARM.base + arm::BANK_INFO, 4) & 0x3f) + 1) * 8192;
        }
        assert_eq!(total, crate::memory::RAM_SIZE);
    }

    /// The mailbox's status bits clear where the driver writes them; the mask gates the interrupt
    #[test]
    fn mailbox_status_clears_by_write_and_mask_gates_it() {
        let mut b = Backplane::new(identity());
        b.raise(pcie::STATUS_RINGS);
        assert!(!b.interrupt());
        assert_eq!(
            b.write(PCIE.base + pcie::MAILBOX_MASK, 0xff_0300, 4),
            Effect::Interrupt
        );
        assert!(b.interrupt());
        assert_eq!(
            b.read(PCIE.base + pcie::MAILBOX_STATUS, 4),
            pcie::STATUS_RINGS
        );
        b.write(PCIE.base + pcie::MAILBOX_STATUS, pcie::STATUS_RINGS, 4);
        assert!(!b.interrupt());
        assert_eq!(
            b.write(PCIE.base + pcie::DOORBELL_0, 1, 4),
            Effect::Doorbell(0)
        );
        assert_eq!(
            b.write(PCIE.base + pcie::DOORBELL_1, 1, 4),
            Effect::Doorbell(1)
        );
    }

    /// The OTP's contents read through chip-common, a byte or a word at a time
    #[test]
    fn otp_reads_through_chip_common() {
        let mut b = Backplane::new(identity());
        let otp = otp_image();
        let base = ENUM_BASE + chip_common::OTP_START;
        assert_eq!(b.read(base, 1), u32::from(otp[0]));
        assert_eq!(
            b.read(base + 6, 2),
            u32::from(u16::from_le_bytes([otp[6], otp[7]]))
        );
    }

    /// The chip reads its own config space through the PCIe core: its IDs, and what was written
    #[test]
    fn config_through_the_pcie_core() {
        let mut b = Backplane::new(identity());
        b.write(PCIE.base + pcie::CONFIG_ADDR, 0, 4);
        assert_eq!(b.read(PCIE.base + pcie::CONFIG_DATA, 4), 0x1234_14e4);
        b.write(PCIE.base + pcie::CONFIG_ADDR, 0x4c, 4);
        b.write(PCIE.base + pcie::CONFIG_DATA, 0x8, 4);
        assert_eq!(b.read(PCIE.base + pcie::CONFIG_DATA, 4), 0x8);
    }

    /// The chip's writes to its own config registers past its 4 KiB of config space are dropped
    /// and counted, and read 0: a driver that walks the config address keeps at most the config
    /// space's registers
    #[test]
    fn config_writes_past_the_config_space_are_dropped() {
        let mut b = Backplane::new(identity());
        for i in 0..4096u32 {
            b.write(PCIE.base + pcie::CONFIG_ADDR, 0x1000 + i * 4, 4);
            b.write(PCIE.base + pcie::CONFIG_DATA, i + 1, 4);
        }
        b.write(PCIE.base + pcie::CONFIG_ADDR, 0x1004, 4);
        assert_eq!(b.read(PCIE.base + pcie::CONFIG_DATA, 4), 0);
        b.write(PCIE.base + pcie::CONFIG_ADDR, 0xffc, 4);
        b.write(PCIE.base + pcie::CONFIG_DATA, 0x77, 4);
        assert_eq!(b.read(PCIE.base + pcie::CONFIG_DATA, 4), 0x77);
        assert!(b.config.len() <= 1024);
        let name = "config data write past the config space";
        assert_eq!(b.accesses.count(name).count, 4096);
    }

    /// The host's config writes at or past the config space's end are dropped and counted, so the
    /// registers kept stay bounded whatever offsets the host passes
    #[test]
    fn host_config_writes_past_the_config_space_are_dropped() {
        let mut b = Backplane::new(identity());
        for i in 0..4096u32 {
            b.config_write(CONFIG_SPACE_SIZE + i * 4, i + 1, 4);
        }
        b.config_write(CONFIG_SPACE_SIZE - 4, 0x77, 4);
        assert!(b.config.len() <= 1024);
        assert!(!b.config.contains_key(&CONFIG_SPACE_SIZE));
        assert_eq!(b.config.get(&(CONFIG_SPACE_SIZE - 4)), Some(&0x77));
        let name = "config write past the config space";
        assert_eq!(b.accesses.count(name).count, 4096);
    }

    /// An ACPI method's call reports its count, arguments and name through the config registers,
    /// and is counted by name and arguments at the name's write, not as a register access
    #[test]
    fn method_calls_count_by_name_and_arguments() {
        let mut b = Backplane::new(identity());
        let name = u32::from_le_bytes(*b"DPWR");
        b.config_write(CONFIG_METHOD_ARGC, 1, 4);
        b.config_write(CONFIG_METHOD_ARGS, 1, 4);
        b.config_write(CONFIG_METHOD_NAME, name, 4);
        b.config_write(CONFIG_METHOD_ARGC, 1, 4);
        b.config_write(CONFIG_METHOD_ARGS, 1, 4);
        b.config_write(CONFIG_METHOD_NAME, name, 4);
        b.config_write(CONFIG_METHOD_ARGC, 1, 4);
        b.config_write(CONFIG_METHOD_ARGS, 0, 4);
        b.config_write(CONFIG_METHOD_NAME, name, 4);
        b.config_write(CONFIG_METHOD_ARGC, 0, 4);
        b.config_write(CONFIG_METHOD_NAME, u32::from_le_bytes(*b"_RST"), 4);
        assert_eq!(b.methods.count("DPWR called with (0x1)").count, 2);
        assert_eq!(b.methods.count("DPWR called with (0x0)").count, 1);
        assert_eq!(b.methods.count("_RST called").count, 1);
        assert_eq!(b.accesses.all().count(), 0);
    }

    /// A call that writes a returned value is counted with it, and the next call that writes none
    /// is counted without it
    #[test]
    fn a_returned_value_counts_with_its_call_only() {
        let mut b = Backplane::new(identity());
        b.config_write(CONFIG_METHOD_ARGC, 1, 4);
        b.config_write(CONFIG_METHOD_ARGS, 1, 4);
        b.config_write(CONFIG_METHOD_RET, 1, 4);
        b.config_write(CONFIG_METHOD_NAME, u32::from_le_bytes(*b"DPWR"), 4);
        b.config_write(CONFIG_METHOD_ARGC, 0, 4);
        b.config_write(CONFIG_METHOD_NAME, u32::from_le_bytes(*b"DWAK"), 4);
        assert_eq!(
            b.methods.count("DPWR called with (0x1) returned 0x1").count,
            1
        );
        assert_eq!(b.methods.count("DWAK called").count, 1);
        assert_eq!(b.accesses.all().count(), 0);
    }

    /// An address no core holds reads zero and is counted
    #[test]
    fn unmodelled_addresses_read_zero_and_count() {
        let mut b = Backplane::new(identity());
        assert_eq!(b.read(0x1900_0000, 4), 0);
        assert_eq!(b.accesses.count("read unmodelled bus 0x19000000").count, 1);
    }

    /// Each new address no core holds is logged at its first access while the register counts
    /// tell names apart; past their bound, one more line is logged, not one per access
    #[test]
    fn unmodelled_addresses_past_the_names_bound_log_once() {
        crate::test_log::start();
        let mut b = Backplane::new(identity());
        let names = u32::try_from(crate::requests::MAX_NAMES).unwrap();
        for i in 0..names + 100 {
            b.read(0x1900_0000 + i * 4, 4);
            b.read(0x1900_0000 + i * 4, 4);
        }
        let lines = crate::test_log::lines();
        let logged = lines
            .iter()
            .filter(|l| l.contains("no core answers"))
            .count();
        assert_eq!(logged, crate::requests::MAX_NAMES + 1);
    }
}

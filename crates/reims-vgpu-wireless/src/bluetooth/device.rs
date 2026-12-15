//! The device: the H4 framer, the controller and the bytes waiting for the guest, behind one
//! lock, with the counts the host has the device log.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use parking_lot::Mutex;

use super::commands::{self, Controller, Effect};
use super::h4::{self, Framer, Packet};
use crate::backplane::{
    CONFIG_METHOD_ARGC, CONFIG_METHOD_ARGS, CONFIG_METHOD_MAX_ARGS, CONFIG_METHOD_NAME,
    CONFIG_METHOD_RET,
};
use crate::requests::{Requests, printable};

/// The most bytes the controller keeps waiting for the guest. Past it, a new answer is dropped
/// whole and counted, so a guest that stops reading cannot grow the device without bound.
pub const MAX_PENDING: usize = 0x1_0000;

/// The name of the ACPI method whose call resets the controller: the power line's reset.
const RESET_METHOD: &str = "BTRS";

/// What the device is made with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The controller's address, which it answers until the host writes another, and goes back
    /// to at a restart.
    pub address: [u8; 6],
}

/// The device.
pub struct Device {
    inner: Mutex<Inner>,
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device").finish_non_exhaustive()
    }
}

/// The counts the device logs, each by name.
#[derive(Debug, Default)]
struct Counts {
    /// Every command, by opcode: `command 0x0c03`.
    commands: Requests,
    /// The vendor commands acknowledged without acting on them, by opcode, with the bytes of
    /// their parameters: `vendor 0xfc18`.
    acknowledged: Requests,
    /// The patch's blocks, with their bytes, and the controller's restarts and resets.
    patch: Requests,
    /// Everything else the host sent that the model drops: data packets by kind, bytes that name
    /// no kind, answers dropped for want of room.
    other: Requests,
    /// The calls to the port's ACPI methods, by name and arguments.
    methods: Requests,
}

/// The device's state.
#[derive(Debug)]
struct Inner {
    config: Config,
    framer: Framer,
    controller: Controller,
    /// The controller's bytes the guest has not read yet.
    pending: VecDeque<u8>,
    counts: Counts,
    /// The method registers' last writes, by dword offset.
    method_registers: BTreeMap<u32, u32>,
    /// The vendor commands answered with the status alone so far, each logged at its first.
    status_only: BTreeSet<u16>,
}

impl Device {
    /// A device as the controller comes out of power-on.
    pub fn new(config: Config) -> Device {
        Device {
            inner: Mutex::new(Inner {
                config,
                framer: Framer::default(),
                controller: Controller::new(config.address),
                pending: VecDeque::new(),
                counts: Counts::default(),
                method_registers: BTreeMap::new(),
                status_only: BTreeSet::new(),
            }),
        }
    }

    /// The bytes the guest's driver sent on the line, in order. The controller's answers to the
    /// packets they end wait for [`Device::read`].
    pub fn write(&self, bytes: &[u8]) {
        let mut inner = self.inner.lock();
        let packets = inner.framer.feed(bytes);
        for packet in packets {
            inner.packet(packet);
        }
    }

    /// Takes up to `buf.len()` of the controller's bytes for the guest, oldest first; how many.
    pub fn read(&self, buf: &mut [u8]) -> usize {
        let mut inner = self.inner.lock();
        let n = buf.len().min(inner.pending.len());
        for (slot, b) in buf.iter_mut().zip(inner.pending.drain(..n)) {
            *slot = b;
        }
        n
    }

    /// How many of the controller's bytes wait for the guest.
    pub fn pending(&self) -> usize {
        self.inner.lock().pending.len()
    }

    /// A PCI config write the host passes on: an ACPI method's call among them, counted at its
    /// name's write, which also ends the call (as the Wi-Fi chip's are). A call of BTRS resets
    /// the controller to its state at power-on.
    pub fn config_write(&self, offset: u32, value: u32, size: u32) {
        let mut inner = self.inner.lock();
        let dword = offset & !3;
        let old = inner.method_registers.get(&dword).copied().unwrap_or(0);
        let new = merge(old, offset & 3, value, size);
        if !(CONFIG_METHOD_ARGC..=CONFIG_METHOD_NAME).contains(&dword) {
            inner
                .counts
                .other
                .note(&format!("config write 0x{dword:03x}"), 0);
            return;
        }
        inner.method_registers.insert(dword, new);
        if dword == CONFIG_METHOD_NAME {
            let call = inner.method_call(new);
            inner.counts.methods.note(&call, 0);
            inner.method_registers.remove(&CONFIG_METHOD_RET);
            if printable(&new.to_le_bytes()) == RESET_METHOD {
                inner.power_on();
            }
        }
    }

    /// The machine's reset: the controller back to its state at power-on, its counts kept.
    pub fn reset(&self) {
        let mut inner = self.inner.lock();
        inner.power_on();
        inner.method_registers.clear();
    }

    /// Writes the counts to the log, those that changed since the last time.
    pub fn write_counts(&self) {
        let mut inner = self.inner.lock();
        let c = &mut inner.counts;
        for (requests, label) in [
            (&mut c.commands, "bluetooth commands"),
            (
                &mut c.acknowledged,
                "bluetooth vendor commands acknowledged without acting",
            ),
            (&mut c.patch, "bluetooth patch and restarts"),
            (&mut c.methods, "bluetooth ACPI methods"),
            (&mut c.other, "bluetooth dropped"),
        ] {
            if let Some(line) = requests.summary(label) {
                log::info!(target: "reims_vgpu_wireless", "{line}");
            }
        }
    }

    /// Every count so far by name, under its log's label, sorted by label and name.
    pub fn counts(&self) -> Vec<(&'static str, String, u64, u64)> {
        let inner = self.inner.lock();
        let c = &inner.counts;
        let mut out = Vec::new();
        for (requests, label) in [
            (&c.commands, "commands"),
            (&c.acknowledged, "acknowledged"),
            (&c.patch, "patch"),
            (&c.methods, "methods"),
            (&c.other, "other"),
        ] {
            for (name, count) in requests.all() {
                out.push((label, name.to_owned(), count.count, count.bytes));
            }
        }
        out
    }

    /// The address the controller answers now.
    pub fn address(&self) -> [u8; 6] {
        self.inner.lock().controller.address
    }

    /// Sets how many zero bytes follow the status in the controller's answer to
    /// [`commands::VENDOR_FCFE`] from its next answer on, kept across resets and restarts: a
    /// probe of how many the guest's stack reads. [`commands::FCFE_WALK`] makes the answers
    /// walk [`commands::FCFE_WALK_RETURNS`] from its first length, each logged. False, and
    /// nothing set, past [`commands::MAX_RETURNS_AFTER_STATUS`].
    pub fn set_fcfe_returns(&self, count: usize) -> bool {
        if count > commands::MAX_RETURNS_AFTER_STATUS {
            return false;
        }
        let mut inner = self.inner.lock();
        inner.controller.fcfe_returns = count;
        inner.controller.fcfe_walked = 0;
        true
    }
}

impl Inner {
    /// Answers one packet the host sent.
    fn packet(&mut self, packet: Packet) {
        match packet {
            Packet::Command { opcode, params } => self.command(opcode, &params),
            Packet::Skipped { kind, len } => {
                let name = match kind {
                    h4::ACL => "ACL data from the host".to_owned(),
                    h4::SCO => "SCO data from the host".to_owned(),
                    h4::ISO => "ISO data from the host".to_owned(),
                    h4::EVENT => "an event from the host".to_owned(),
                    k => format!("packet kind 0x{k:02x}"),
                };
                self.counts.other.note(&name, len);
            }
            Packet::Unframed(b) => {
                self.counts
                    .other
                    .note(&format!("unframed byte 0x{b:02x}"), 1);
            }
        }
    }

    /// Answers one command, counts it, and does what answering it did.
    fn command(&mut self, opcode: u16, params: &[u8]) {
        self.counts
            .commands
            .note(&format!("command 0x{opcode:04x}"), params.len());
        let (returns, effect) = self.controller.command(opcode, params);
        self.answer(&commands::complete(opcode, &returns));
        match effect {
            Effect::None | Effect::Unknown => {}
            Effect::Reset => self.counts.patch.note("HCI Reset", 0),
            Effect::Restarted => {
                self.counts
                    .patch
                    .note("restart after the patch's launch", 0);
                self.controller.restart();
            }
            Effect::Acknowledged => {
                self.counts
                    .acknowledged
                    .note(&format!("vendor 0x{opcode:04x}"), params.len());
                if returns.len() == 1 && self.status_only.insert(opcode) {
                    log::info!(
                        target: "reims_vgpu_wireless",
                        "wireless: bluetooth vendor command 0x{opcode:04x} answered with its status alone"
                    );
                }
            }
            Effect::Walked { step, asked } => {
                self.counts
                    .acknowledged
                    .note(&format!("vendor 0x{opcode:04x}"), params.len());
                let asked = match asked {
                    Some(a) => format!("0x{a:02x}"),
                    None => "nothing".to_owned(),
                };
                let past = returns.len().saturating_sub(1);
                log::info!(
                    target: "reims_vgpu_wireless",
                    "wireless: bluetooth vendor 0x{opcode:04x} walk answer {}: asked {asked}; answered it echoed and {} zero bytes, {past} past the status",
                    step.saturating_add(1),
                    past.saturating_sub(1)
                );
            }
            Effect::PatchBlock(n) => {
                self.counts
                    .acknowledged
                    .note(&format!("vendor 0x{opcode:04x}"), params.len());
                self.counts.patch.note("patch block", n);
            }
        }
    }

    /// Queues `bytes` for the guest, or drops them whole where they do not fit.
    fn answer(&mut self, bytes: &[u8]) {
        if self.pending.len().saturating_add(bytes.len()) > MAX_PENDING {
            self.counts
                .other
                .note("answer dropped: the guest did not read", bytes.len());
            return;
        }
        self.pending.extend(bytes.iter().copied());
    }

    /// The controller back to its state at power-on: no bytes waiting, none half-framed, its
    /// configured address; the number of bytes the answer to [`commands::VENDOR_FCFE`] carries,
    /// and the walk's place, kept. Counted.
    fn power_on(&mut self) {
        let fcfe_returns = self.controller.fcfe_returns;
        let fcfe_walked = self.controller.fcfe_walked;
        self.controller = Controller::new(self.config.address);
        self.controller.fcfe_returns = fcfe_returns;
        self.controller.fcfe_walked = fcfe_walked;
        self.framer = Framer::default();
        self.pending.clear();
        self.counts.patch.note("power-on reset", 0);
    }

    /// The call whose name `name` holds, with the count, arguments and returned value written
    /// before it: `BTRB called with (0x1) returned 0x1`, `BTRS called` where it reported none.
    fn method_call(&self, name: u32) -> String {
        let name = printable(&name.to_le_bytes());
        let argc = self
            .method_registers
            .get(&CONFIG_METHOD_ARGC)
            .copied()
            .unwrap_or(0)
            .min(CONFIG_METHOD_MAX_ARGS);
        let mut call = if argc == 0 {
            format!("{name} called")
        } else {
            let args: Vec<String> = (0..argc)
                .map(|i| {
                    let a = self.method_registers.get(&(CONFIG_METHOD_ARGS + 4 * i));
                    format!("{:#x}", a.copied().unwrap_or(0))
                })
                .collect();
            format!("{name} called with ({})", args.join(", "))
        };
        if let Some(r) = self.method_registers.get(&CONFIG_METHOD_RET) {
            call.push_str(&format!(" returned {r:#x}"));
        }
        call
    }
}

/// `old` with `size` bytes of `value` written at byte `at` of it.
fn merge(old: u32, at: u32, value: u32, size: u32) -> u32 {
    let bits = size.saturating_mul(8);
    let mask = if bits >= 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    };
    let shift = at.saturating_mul(8).min(31);
    (old & !(mask << shift)) | ((value & mask) << shift)
}

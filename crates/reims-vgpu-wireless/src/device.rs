//! The device: the chip's registers, RAM and rings behind one lock, over the host's DMA and
//! interrupt ([`Host`]).
//!
//! What the device holds for the driver is bounded by what it announces, so a driver that posts
//! and never takes grows none of it past that:
//! - the answer buffers and the event buffers the driver posts, at most
//!   [`rings::MAX_RECEIVE_BUFFERS`] of each (no event is sent yet, so event buffers are only
//!   held);
//! - the answers waiting for an answer buffer, at most as many as the answer buffers it holds;
//! - the completions waiting for room in their ring, at most as many as the ring's items, as the
//!   driver described it, once the device has written into the ring what fits. A doorbell's walk
//!   queues every completion it makes before that write, so for the walk's length the queue can
//!   hold more, bounded by the rings the walk takes items from.
//!
//! Past its bound, a buffer, answer or completion is dropped and counted in the request log, as
//! `answer buffer dropped`, `event buffer dropped`, `answer dropped` or `completion dropped on
//! the control complete ring` (and the other two rings' names): a dropped buffer is never
//! written, a dropped answer's request is accepted and never answered, and a dropped completion
//! is never written into its ring.

use std::collections::{BTreeMap, VecDeque};

use parking_lot::Mutex;

use crate::backplane::{Backplane, Effect, pcie};
use crate::bytes::{put, put_u16, put_u32, u8_at, u16_at, u32_at, u64_at};
use crate::firmware::{BAD_ARGUMENT, Firmware};
use crate::identity::Identity;
use crate::memory::{LAST_WORD, Memory};
use crate::messages::{Kind, completion, field};
use crate::rings::{self, CommonRing, Ring};

/// What the device asks of its host. Every call comes on the thread that called the device,
/// inside that call, with the device's lock held: a call back into the device from one of these
/// deadlocks.
pub trait Host: Send + Sync {
    /// Reads guest memory at `address` into `buf`, as the device's DMA; false where the guest
    /// memory refused (the device then reads zeros).
    fn dma_read(&self, address: u64, buf: &mut [u8]) -> bool;
    /// Writes `data` into guest memory at `address`, as the device's DMA; false where the guest
    /// memory refused.
    fn dma_write(&self, address: u64, data: &[u8]) -> bool;
    /// The interrupt's new level: asserted while a raised status bit is unmasked. Called only
    /// where the level changes.
    fn set_interrupt(&self, asserted: bool);
}

/// The device's BARs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar {
    /// BAR 0, the registers.
    Registers,
    /// BAR 2, the RAM.
    Memory,
}

/// What the device is made with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The identity it presents.
    pub identity: Identity,
    /// Its MAC, which the firmware answers.
    pub mac: [u8; 6],
}

/// The device.
pub struct Device {
    chip: Mutex<Chip>,
    host: Box<dyn Host>,
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device").finish_non_exhaustive()
    }
}

impl Device {
    /// A device as the chip comes out of reset, over `host`.
    pub fn new(config: Config, host: Box<dyn Host>) -> Device {
        Device {
            chip: Mutex::new(Chip::new(config)),
            host,
        }
    }

    /// A read of `size` bytes (1, 2, 4 or 8) at `offset` in `bar`.
    pub fn read(&self, bar: Bar, offset: u64, size: u32) -> u64 {
        let mut chip = self.chip.lock();
        match bar {
            Bar::Registers => match chip.backplane.bar0_address(offset) {
                Some(addr) => {
                    let low = chip.backplane.read(addr, size.min(4));
                    let high = if size == 8 {
                        chip.backplane.read(addr.wrapping_add(4), 4)
                    } else {
                        0
                    };
                    u64::from(low) | (u64::from(high) << 32)
                }
                None => {
                    chip.backplane
                        .accesses
                        .note(&format!("read bar0+0x{offset:04x}"), 0);
                    0
                }
            },
            Bar::Memory => match u32::try_from(offset) {
                Ok(o) => chip.memory.read(o, size),
                Err(_) => 0,
            },
        }
    }

    /// A write of `size` bytes (1, 2, 4 or 8) of `value` at `offset` in `bar`.
    pub fn write(&self, bar: Bar, offset: u64, value: u64, size: u32) {
        let mut chip = self.chip.lock();
        let host = self.host.as_ref();
        match bar {
            Bar::Registers => {
                let Some(addr) = chip.backplane.bar0_address(offset) else {
                    chip.backplane
                        .accesses
                        .note(&format!("write bar0+0x{offset:04x}"), 0);
                    return;
                };
                let words: Vec<(u32, u32, u32)> = if size == 8 {
                    vec![
                        (addr, low_u32(value), 4),
                        (addr.wrapping_add(4), low_u32(value >> 32), 4),
                    ]
                } else {
                    vec![(addr, low_u32(value), size)]
                };
                for (a, v, s) in words {
                    let effect = chip.backplane.write(a, v, s);
                    chip.effect(effect, host);
                }
            }
            Bar::Memory => {
                let Ok(o) = u32::try_from(offset) else { return };
                chip.memory.write(o, &crate::bytes::sized(value, size));
                if chip.pending() {
                    chip.flush(host);
                }
            }
        }
        chip.update_interrupt(host);
    }

    /// A PCI config write at `offset` the host passes on (the windows' bases among them).
    pub fn config_write(&self, offset: u32, value: u32, size: u32) {
        self.chip.lock().backplane.config_write(offset, value, size);
    }

    /// The chip's reset: back to how it came out of reset, its counts kept.
    pub fn reset(&self) {
        let mut chip = self.chip.lock();
        chip.reset();
        chip.update_interrupt(self.host.as_ref());
    }

    /// Writes the requests' and register accesses' counts, where any came since the last time.
    pub fn write_counts(&self) {
        let mut chip = self.chip.lock();
        if let Some(line) = chip.firmware.requests.summary("requests") {
            log::info!(target: "reims_vgpu_wireless", "{line}");
        }
        if let Some(line) = chip.backplane.accesses.summary("registers") {
            log::info!(target: "reims_vgpu_wireless", "{line}");
        }
        if let Some(line) = chip.backplane.methods.summary("ACPI methods") {
            log::info!(target: "reims_vgpu_wireless", "{line}");
        }
        if chip.memory.dropped_reads > 0 || chip.memory.late_writes > 0 {
            log::info!(
                target: "reims_vgpu_wireless",
                "wireless: RAM: {} reads of dropped bytes (the first at 0x{:06x}), {} writes outside the firmware's area once up",
                chip.memory.dropped_reads,
                chip.memory.first_dropped_read.unwrap_or(0),
                chip.memory.late_writes
            );
        }
    }

    /// The requests counted so far, by name, with their counts.
    pub fn requests(&self) -> Vec<(String, u64)> {
        let chip = self.chip.lock();
        chip.firmware
            .requests
            .all()
            .map(|(n, c)| (n.to_owned(), c.count))
            .collect()
    }

    /// Whether the firmware is up.
    pub fn firmware_up(&self) -> bool {
        self.chip.lock().up
    }
}

/// A buffer the driver posted for the device's answers or events.
#[derive(Clone, Copy, Debug)]
struct Posted {
    request: u32,
    address: u64,
    length: u16,
}

/// The chip's state.
struct Chip {
    config: Config,
    backplane: Backplane,
    memory: Memory,
    firmware: Firmware,
    /// Whether the firmware is up.
    up: bool,
    /// The interrupt's level the host was last told.
    asserted: bool,
    /// The device's read index of each submission ring, by ID.
    read: BTreeMap<u16, u16>,
    /// The device's write index of each completion ring.
    written: [u16; 3],
    /// Completions waiting for room in their ring.
    waiting: [VecDeque<Vec<u8>>; 3],
    /// The flow rings, by ID.
    flows: BTreeMap<u16, Ring>,
    /// The answer buffers the driver posted, at most [`rings::MAX_RECEIVE_BUFFERS`].
    answer_buffers: VecDeque<Posted>,
    /// The event buffers the driver posted, at most [`rings::MAX_RECEIVE_BUFFERS`].
    event_buffers: VecDeque<Posted>,
    /// Answers waiting for an answer buffer: the request's interface, transaction and command,
    /// and the answer; at most [`rings::MAX_RECEIVE_BUFFERS`].
    unanswered: VecDeque<(u8, u16, u32, crate::firmware::Answer)>,
    /// Host DMA refusals.
    dma_refusals: u64,
}

/// The completion rings, in their index order.
const COMPLETIONS: [CommonRing; 3] = [
    CommonRing::ControlComplete,
    CommonRing::SentComplete,
    CommonRing::ReceivedComplete,
];

impl Chip {
    fn new(config: Config) -> Chip {
        Chip {
            config,
            backplane: Backplane::new(config.identity),
            memory: Memory::default(),
            firmware: Firmware::new(config.identity, config.mac),
            up: false,
            asserted: false,
            read: BTreeMap::new(),
            written: [0; 3],
            waiting: Default::default(),
            flows: BTreeMap::new(),
            answer_buffers: VecDeque::new(),
            event_buffers: VecDeque::new(),
            unanswered: VecDeque::new(),
            dma_refusals: 0,
        }
    }

    fn reset(&mut self) {
        let config = self.config;
        let old = std::mem::replace(self, Chip::new(config));
        self.firmware.requests = old.firmware.requests;
        self.backplane.keep_counts(old.backplane);
        // The level the host was last told stays, so the update after a reset lowers an
        // asserted interrupt.
        self.asserted = old.asserted;
    }

    /// Forgets the rings: the firmware stopped or restarted.
    fn rings_down(&mut self) {
        self.read.clear();
        self.written = [0; 3];
        self.waiting = Default::default();
        self.flows.clear();
        self.answer_buffers.clear();
        self.event_buffers.clear();
        self.unanswered.clear();
    }

    fn effect(&mut self, effect: Effect, host: &dyn Host) {
        match effect {
            Effect::None | Effect::Interrupt => {}
            Effect::ArmHalted => {
                if self.up {
                    log::info!(target: "reims_vgpu_wireless", "wireless: firmware stopped: the driver halted the ARM core");
                }
                self.up = false;
                self.rings_down();
                self.memory.firmware_down();
                self.firmware.restart();
            }
            Effect::ArmStarted => self.start(),
            Effect::Doorbell(0) => {
                self.firmware.requests.note("doorbell 0", 0);
                self.drain(host);
                self.flush(host);
            }
            Effect::Doorbell(_) => self.mailbox_data(),
        }
    }

    /// The driver released the ARM core: the firmware comes up where it downloaded anything.
    fn start(&mut self) {
        let download = self.memory.download().clone();
        if download.bytes == 0 {
            log::info!(target: "reims_vgpu_wireless", "wireless: the driver released the ARM core with nothing downloaded");
            return;
        }
        let top = download.top();
        let download = self.memory.firmware_up();
        rings::lay_out(&mut self.memory);
        // Where the download ended short of RAM's end, the driver's idea of RAM's last word is
        // that end's word: the shared structure's address goes there too.
        let their_last = top.saturating_sub(4) & !3;
        if top != 0 && their_last != LAST_WORD {
            self.memory.keep_word(their_last, rings::SHARED);
        }
        self.up = true;
        log::info!(
            target: "reims_vgpu_wireless",
            "wireless: firmware download: {} bytes in {} ranges ({}); the last written word 0x{:06x}, RAM's 0x{:06x}",
            download.bytes,
            download.ranges.len(),
            download.describe(),
            their_last,
            LAST_WORD
        );
        log::info!(
            target: "reims_vgpu_wireless",
            "wireless: firmware up: shared structure at 0x{:06x}, protocol {}",
            rings::SHARED,
            rings::PROTOCOL_VERSION
        );
    }

    /// The driver rang doorbell 1: its mailbox data, if any, or its ready.
    fn mailbox_data(&mut self) {
        let data = self.memory.area_u32(rings::HOST_MAILBOX_DATA);
        if data == 0 {
            self.firmware.requests.note("doorbell 1", 0);
            return;
        }
        self.firmware
            .requests
            .note(&format!("mailbox data 0x{data:x}"), 0);
        self.memory
            .area_put(rings::HOST_MAILBOX_DATA, &0u32.to_le_bytes());
        // The driver tells the device it enters D3: the device acknowledges in its own word.
        if data & 0x1 != 0 {
            self.memory
                .area_put(rings::DEVICE_MAILBOX_DATA, &1u32.to_le_bytes());
            self.backplane.raise(pcie::STATUS_MAILBOX_DATA);
        }
    }

    /// Takes every new item of every submission ring.
    fn drain(&mut self, host: &dyn Host) {
        if !self.up {
            self.firmware
                .requests
                .note("doorbell before firmware up", 0);
            return;
        }
        let mut ids: Vec<u16> = vec![0, 1];
        ids.extend(self.flows.keys().copied());
        for id in ids {
            let ring = match id {
                0 => rings::common(&self.memory, CommonRing::Control),
                1 => rings::common(&self.memory, CommonRing::ReceiveBuffers),
                _ => match self.flows.get(&id) {
                    Some(r) => *r,
                    None => continue,
                },
            };
            if !ring.ready() {
                continue;
            }
            let write_slot = rings::submission_slot(rings::SUBMISSION_WRITE, id);
            let read_slot = rings::submission_slot(rings::SUBMISSION_READ, id);
            let write = self.memory.area_u16(write_slot);
            if write >= ring.max_items {
                self.firmware
                    .requests
                    .note("submission write index past its ring", 0);
                continue;
            }
            let mut read = self.read.get(&id).copied().unwrap_or(0);
            let mut taken = 0u16;
            while read != write && taken < ring.max_items {
                let mut item = vec![0u8; usize::from(ring.item_size)];
                if !host.dma_read(ring.item(read), &mut item) {
                    self.dma_refused("read");
                }
                read = (read + 1) % ring.max_items;
                taken += 1;
                self.memory
                    .area_put(read_slot, &u32::from(read).to_le_bytes());
                self.read.insert(id, read);
                self.take(id, &item, host);
            }
        }
    }

    /// Takes one item from submission ring `id`.
    fn take(&mut self, id: u16, item: &[u8], host: &dyn Host) {
        let raw = u8_at(item, field::KIND);
        let interface = u8_at(item, field::INTERFACE);
        let request = u32_at(item, field::REQUEST);
        let Ok(kind) = Kind::try_from(raw) else {
            self.firmware
                .requests
                .note(&format!("message 0x{raw:02x} on ring {id}"), 0);
            return;
        };
        match kind {
            Kind::ControlRequest => self.control(interface, request, item, host),
            Kind::AnswerBuffer => {
                self.firmware.requests.note(kind.name(), 0);
                if self.answer_buffers.len() < most_held() {
                    self.answer_buffers.push_back(posted(request, item));
                    self.answer(host);
                } else {
                    self.firmware.requests.note("answer buffer dropped", 0);
                }
            }
            Kind::EventBuffer => {
                self.firmware.requests.note(kind.name(), 0);
                if self.event_buffers.len() < most_held() {
                    self.event_buffers.push_back(posted(request, item));
                } else {
                    self.firmware.requests.note("event buffer dropped", 0);
                }
            }
            Kind::ReceiveBuffer => self.firmware.requests.note(kind.name(), 0),
            Kind::FlowRingCreate => {
                let flow = u16_at(item, field::FLOW_RING);
                let class = u8_at(item, field::FLOW_PRIORITY_CLASS);
                self.firmware.requests.note(
                    &format!("flow ring create (interface {interface}, class {class})"),
                    0,
                );
                let ring = Ring {
                    address: u64_at(item, field::FLOW_ADDRESS),
                    max_items: u16_at(item, field::FLOW_MAX_ITEMS),
                    item_size: u16_at(item, field::FLOW_ITEM_SIZE),
                };
                let flows = rings::COMMON_SUBMISSION_RINGS
                    ..rings::COMMON_SUBMISSION_RINGS + rings::MAX_FLOW_RINGS;
                let ok = flows.contains(&flow) && ring.ready();
                if ok {
                    self.flows.insert(flow, ring);
                    self.read.insert(flow, 0);
                }
                let status = if ok { 0 } else { BAD_ARGUMENT };
                let done = completion(Kind::FlowRingCreated, interface, request, status, flow);
                self.post(CommonRing::ControlComplete, done);
            }
            Kind::FlowRingDelete | Kind::FlowRingFlush => {
                let flow = u16_at(item, field::FLOW_RING_DROPPED);
                self.firmware.requests.note(kind.name(), 0);
                let done = if kind == Kind::FlowRingDelete {
                    self.flows.remove(&flow);
                    self.read.remove(&flow);
                    Kind::FlowRingDeleted
                } else {
                    Kind::FlowRingFlushed
                };
                self.post(
                    CommonRing::ControlComplete,
                    completion(done, interface, request, 0, flow),
                );
            }
            Kind::FrameSend => {
                let ethertype = u16::from_be_bytes([
                    u8_at(item, field::FRAME_TYPE),
                    u8_at(item, field::FRAME_TYPE + 1),
                ]);
                let length = usize::from(u16_at(item, field::FRAME_LENGTH));
                self.firmware.requests.note(
                    &format!("frame send type 0x{ethertype:04x} (interface {interface})"),
                    length,
                );
                // No link carries it yet: it is reported sent, and dropped.
                let mut done = completion(Kind::FrameSent, interface, request, 0, id);
                done.extend_from_slice(&[0; 4]);
                self.post(CommonRing::SentComplete, done);
            }
            other => self
                .firmware
                .requests
                .note(&format!("{} from the driver", other.name()), 0),
        }
    }

    /// A control request: its input read by DMA, answered, accepted at once and answered into the
    /// next answer buffer.
    fn control(&mut self, interface: u8, request: u32, item: &[u8], host: &dyn Host) {
        let command = u32_at(item, field::COMMAND);
        let transaction = u16_at(item, field::TRANSACTION);
        let input_length = usize::from(u16_at(item, field::INPUT_LENGTH));
        let room = usize::from(u16_at(item, field::OUTPUT_LENGTH));
        let buffer = u64_at(item, field::BUFFER);
        let mut input = vec![0u8; input_length];
        if input_length > 0 && !host.dma_read(buffer, &mut input) {
            self.dma_refused("read");
        }
        let answer = self
            .firmware
            .control(command, &input, room.max(input_length));
        let mut accepted = completion(Kind::ControlAccepted, interface, request, 0, 0);
        put_u32(&mut accepted, field::ANSWER_COMMAND, command);
        accepted.resize(24, 0);
        self.post(CommonRing::ControlComplete, accepted);
        if self.unanswered.len() < most_held() {
            self.unanswered
                .push_back((interface, transaction, command, answer));
        } else {
            self.firmware.requests.note("answer dropped", 0);
        }
        self.answer(host);
    }

    /// Answers waiting control requests into the answer buffers the driver posted.
    fn answer(&mut self, host: &dyn Host) {
        while !self.unanswered.is_empty() && !self.answer_buffers.is_empty() {
            let (Some((interface, transaction, command, answer)), Some(buffer)) =
                (self.unanswered.pop_front(), self.answer_buffers.pop_front())
            else {
                break;
            };
            let length = answer.data.len().min(usize::from(buffer.length));
            let data = answer.data.get(..length).unwrap_or_default();
            if !data.is_empty() && !host.dma_write(buffer.address, data) {
                self.dma_refused("write");
            }
            let mut done = completion(
                Kind::ControlAnswered,
                interface,
                buffer.request,
                answer.status,
                0,
            );
            done.resize(24, 0);
            put_u16(
                &mut done,
                field::ANSWER_LENGTH,
                u16::try_from(length).unwrap_or(u16::MAX),
            );
            put_u16(&mut done, field::ANSWER_TRANSACTION, transaction);
            put_u32(&mut done, field::ANSWER_COMMAND, command);
            self.post(CommonRing::ControlComplete, done);
        }
    }

    /// Queues a completion on `ring`; [`Chip::flush`] writes it, and drops what still waits past
    /// the ring's items.
    fn post(&mut self, ring: CommonRing, item: Vec<u8>) {
        if let Some(i) = COMPLETIONS.iter().position(|r| *r == ring)
            && let Some(q) = self.waiting.get_mut(i)
        {
            q.push_back(item);
        }
    }

    /// Drops what waits for completion ring `i`, `ring`, past `room` items, the newest first, and
    /// counts each.
    fn drop_waiting_past(&mut self, i: usize, ring: CommonRing, room: usize) {
        let Some(q) = self.waiting.get_mut(i) else {
            return;
        };
        let name = format!("completion dropped on the {} ring", ring.name());
        while q.len() > room {
            q.pop_back();
            self.firmware.requests.note(&name, 0);
        }
    }

    fn pending(&self) -> bool {
        self.waiting.iter().any(|q| !q.is_empty())
    }

    /// Writes the waiting completions where their rings have room, and raises the interrupt's
    /// ring bit where it wrote any; then drops what still waits past each ring's items.
    fn flush(&mut self, host: &dyn Host) {
        if !self.up {
            return;
        }
        let mut wrote = false;
        for (i, which) in COMPLETIONS.iter().enumerate() {
            let ring = rings::common(&self.memory, *which);
            if !ring.ready() {
                self.drop_waiting_past(i, *which, usize::from(ring.max_items));
                continue;
            }
            let read_slot = rings::completion_slot(rings::COMPLETION_READ, *which);
            let write_slot = rings::completion_slot(rings::COMPLETION_WRITE, *which);
            while let Some(written) = self.written.get(i).copied() {
                let read = self.memory.area_u16(read_slot) % ring.max_items;
                let next = (written + 1) % ring.max_items;
                if next == read {
                    break;
                }
                let Some(item) = self.waiting.get_mut(i).and_then(VecDeque::pop_front) else {
                    break;
                };
                let mut bytes = vec![0u8; usize::from(ring.item_size)];
                put(&mut bytes, 0, &item);
                if !host.dma_write(ring.item(written), &bytes) {
                    self.dma_refused("write");
                }
                if let Some(w) = self.written.get_mut(i) {
                    *w = next;
                }
                self.memory
                    .area_put(write_slot, &u32::from(next).to_le_bytes());
                wrote = true;
            }
            self.drop_waiting_past(i, *which, usize::from(ring.max_items));
        }
        if wrote {
            self.backplane.raise(pcie::STATUS_RINGS);
        }
    }

    fn update_interrupt(&mut self, host: &dyn Host) {
        let level = self.backplane.interrupt();
        if level != self.asserted {
            self.asserted = level;
            host.set_interrupt(level);
        }
    }

    fn dma_refused(&mut self, what: &str) {
        if self.dma_refusals == 0 {
            log::warn!(target: "reims_vgpu_wireless", "wireless: the guest's memory refused a DMA {what}");
        }
        self.dma_refusals = self.dma_refusals.saturating_add(1);
    }
}

/// The most answer buffers, event buffers and waiting answers the device holds: the most receive
/// buffers it announces.
fn most_held() -> usize {
    usize::from(rings::MAX_RECEIVE_BUFFERS)
}

/// A buffer post's buffer.
fn posted(request: u32, item: &[u8]) -> Posted {
    Posted {
        request,
        address: u64_at(item, field::POSTED_ADDRESS),
        length: u16_at(item, field::POSTED_LENGTH),
    }
}

/// `v`'s low 32 bits.
fn low_u32(v: u64) -> u32 {
    u32::try_from(v & 0xffff_ffff).unwrap_or(0)
}

#[cfg(test)]
mod tests;

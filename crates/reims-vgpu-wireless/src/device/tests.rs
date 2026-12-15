//! The device driven as a driver drives it: the halt, the download, the release, the rings set up
//! in guest memory, and control requests answered by DMA with the interrupt raised.

use std::sync::Arc;

use parking_lot::Mutex;

use super::*;
use crate::backplane::{ARM_WRAPPER, CONFIG_WINDOW_A, PCIE};
use crate::memory::{RAM_BASE, RAM_END};
use crate::rings::{DESCRIPTOR_SIZE, DESCRIPTORS, SUBMISSION_WRITE};

/// Guest memory at [`GUEST`], and the interrupt's level changes.
#[derive(Default)]
struct Guest {
    ram: Mutex<Vec<u8>>,
    levels: Mutex<Vec<bool>>,
}

const GUEST: u64 = 0x1000_0000;
const GUEST_SIZE: usize = 0x10_0000;

#[derive(Clone)]
struct FakeHost(Arc<Guest>);

impl Host for FakeHost {
    fn dma_read(&self, address: u64, buf: &mut [u8]) -> bool {
        let ram = self.0.ram.lock();
        let Some(at) = address
            .checked_sub(GUEST)
            .and_then(|a| usize::try_from(a).ok())
        else {
            return false;
        };
        match ram.get(at..at + buf.len()) {
            Some(src) => {
                buf.copy_from_slice(src);
                true
            }
            None => false,
        }
    }

    fn dma_write(&self, address: u64, data: &[u8]) -> bool {
        let mut ram = self.0.ram.lock();
        let Some(at) = address
            .checked_sub(GUEST)
            .and_then(|a| usize::try_from(a).ok())
        else {
            return false;
        };
        match ram.get_mut(at..at + data.len()) {
            Some(dst) => {
                dst.copy_from_slice(data);
                true
            }
            None => false,
        }
    }

    fn set_interrupt(&self, asserted: bool) {
        self.0.levels.lock().push(asserted);
    }
}

impl FakeHost {
    fn put(&self, address: u64, data: &[u8]) {
        assert!(self.dma_write(address, data));
    }

    fn get(&self, address: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0; len];
        assert!(self.dma_read(address, &mut out));
        out
    }
}

fn identity() -> Identity {
    Identity {
        pci_device_id: 0x1234,
        subsystem_vendor_id: 0x1111,
        subsystem_id: 0x2222,
        chip_id: 0x5678,
        chip_revision: 4,
    }
}

const MAC: [u8; 6] = [0x02, 0x52, 0x45, 0x49, 0x4d, 0x53];

fn device() -> (Device, FakeHost) {
    let guest = Arc::new(Guest::default());
    guest.ram.lock().resize(GUEST_SIZE, 0);
    let host = FakeHost(guest);
    let d = Device::new(
        Config {
            identity: identity(),
            mac: MAC,
        },
        Box::new(host.clone()),
    );
    (d, host)
}

/// The guest addresses of the five common rings, each 16 items, and of two buffers.
const RINGS: [(u64, u16); 5] = [
    (GUEST, 40),
    (GUEST + 0x1000, 32),
    (GUEST + 0x2000, 24),
    (GUEST + 0x3000, 24),
    (GUEST + 0x4000, 40),
];
const ITEMS: u16 = 16;
const REQUEST_BUFFER: u64 = GUEST + 0x8000;
const ANSWER_BUFFER: u64 = GUEST + 0x9000;

/// Halts the ARM core, downloads `image` bytes and a settings word at RAM's end, and releases it,
/// as a driver does; answers the shared structure's address the device then wrote.
fn bring_up(d: &Device, image: u32) -> u32 {
    d.config_write(CONFIG_WINDOW_A, ARM_WRAPPER, 4);
    d.write(Bar::Registers, 0x408, 0x23, 4);
    d.write(Bar::Registers, 0x800, 1, 4);
    for i in 0..image / 4 {
        d.write(Bar::Memory, u64::from(RAM_BASE + i * 4), 0xdead_beef, 4);
    }
    d.write(Bar::Memory, u64::from(RAM_END - 4), 0xffff_0000, 4);
    assert_eq!(d.read(Bar::Memory, u64::from(RAM_END - 4), 4), 0xffff_0000);
    assert!(!d.firmware_up());
    d.write(Bar::Registers, 0x408, 0x3, 4);
    d.write(Bar::Registers, 0x800, 0, 4);
    d.write(Bar::Registers, 0x408, 0x1, 4);
    assert!(d.firmware_up());
    u32::try_from(d.read(Bar::Memory, u64::from(RAM_END - 4), 4)).unwrap()
}

/// Describes the five common rings in the device's descriptors, and unmasks the interrupt.
fn set_up_rings(d: &Device) {
    for (i, (address, size)) in RINGS.iter().enumerate() {
        let at = u64::from(DESCRIPTORS + u32::try_from(i).unwrap() * DESCRIPTOR_SIZE);
        d.write(Bar::Memory, at + 4, u64::from(ITEMS), 2);
        d.write(Bar::Memory, at + 6, u64::from(*size), 2);
        d.write(Bar::Memory, at + 8, *address, 8);
    }
    d.write(Bar::Registers, 0x2000 + 0x4c, 0x00ff_0300, 4);
}

/// Writes `item` into the control ring's slot `slot`.
fn submit(host: &FakeHost, slot: u16, item: &[u8]) {
    host.put(RINGS[0].0 + u64::from(slot) * 40, item);
}

fn answer_buffer_post(request: u32) -> Vec<u8> {
    let mut item = vec![0u8; 40];
    item[0] = 0x0b;
    put_u32(&mut item, 4, request);
    put_u16(&mut item, 8, 512);
    crate::bytes::put_u64(&mut item, 16, ANSWER_BUFFER);
    item
}

fn control_request(request: u32, command: u32, transaction: u16, input: &[u8]) -> Vec<u8> {
    let mut item = vec![0u8; 40];
    item[0] = 0x09;
    put_u32(&mut item, 4, request);
    put_u32(&mut item, 8, command);
    put_u16(&mut item, 12, transaction);
    put_u16(&mut item, 14, u16::try_from(input.len()).unwrap());
    put_u16(&mut item, 16, 64);
    crate::bytes::put_u64(&mut item, 24, REQUEST_BUFFER);
    item
}

/// The control-complete ring's item `i`.
fn completed(host: &FakeHost, i: u64) -> Vec<u8> {
    host.get(RINGS[2].0 + i * 24, 24)
}

/// The download is counted and the firmware comes up at the release, pointing RAM's last word at
/// a shared structure inside RAM that announces the protocol and the rings
#[test]
fn release_after_download_brings_the_firmware_up() {
    let (d, _host) = device();
    assert_eq!(d.read(Bar::Registers, 0, 4) & 0xffff, 0x5678);
    let shared = bring_up(&d, 4096);
    assert!((RAM_BASE..RAM_END).contains(&shared));
    assert_eq!(d.read(Bar::Memory, u64::from(shared), 4) & 0xff, 7);
    // The image's bytes were not kept.
    assert_eq!(d.read(Bar::Memory, u64::from(RAM_BASE), 4), 0);
}

/// Releasing the ARM core with nothing downloaded brings nothing up
#[test]
fn release_without_download_stays_down() {
    let (d, _host) = device();
    d.config_write(CONFIG_WINDOW_A, ARM_WRAPPER, 4);
    d.write(Bar::Registers, 0x408, 0x21, 4);
    d.write(Bar::Registers, 0x408, 0x1, 4);
    assert!(!d.firmware_up());
}

/// A variable's get is accepted, then answered into the answer buffer the driver posted, with
/// the interrupt raised and the completions' write index moved; clearing the status drops it
#[test]
fn control_request_is_answered_by_dma_with_an_interrupt() {
    let (d, host) = device();
    bring_up(&d, 4096);
    set_up_rings(&d);
    host.put(REQUEST_BUFFER, b"cur_etheraddr\0");
    submit(&host, 0, &answer_buffer_post(77));
    submit(&host, 1, &control_request(5, 262, 3, b"cur_etheraddr\0"));
    d.write(Bar::Memory, u64::from(SUBMISSION_WRITE), 2, 4);
    d.write(Bar::Registers, 0x2000 + 0x140, 1, 4);

    let accepted = completed(&host, 0);
    assert_eq!((accepted[0], u32_at(&accepted, 4)), (0x0a, 5));
    let answered = completed(&host, 1);
    assert_eq!(answered[0], 0x0c);
    assert_eq!(u32_at(&answered, 4), 77);
    assert_eq!(u16_at(&answered, 8), 0);
    assert_eq!(u16_at(&answered, 12), 6);
    assert_eq!(u16_at(&answered, 14), 3);
    assert_eq!(u32_at(&answered, 16), 262);
    assert_eq!(host.get(ANSWER_BUFFER, 6), MAC);

    assert_eq!(*host.0.levels.lock(), vec![true]);
    let status = d.read(Bar::Registers, 0x2000 + 0x48, 4);
    assert_eq!(status, u64::from(pcie::STATUS_RINGS));
    assert_eq!(
        d.read(Bar::Memory, u64::from(rings::COMPLETION_WRITE), 2),
        2
    );
    assert_eq!(d.read(Bar::Memory, u64::from(rings::SUBMISSION_READ), 2), 2);
    d.write(Bar::Registers, 0x2000 + 0x48, status, 4);
    assert_eq!(*host.0.levels.lock(), vec![true, false]);

    let requests = d.requests();
    assert!(requests.contains(&("iovar get cur_etheraddr".to_owned(), 1)));
    assert!(requests.contains(&("answer buffer".to_owned(), 1)));
}

/// An answer waits for an answer buffer, and goes out when the driver posts one
#[test]
fn answers_wait_for_an_answer_buffer() {
    let (d, host) = device();
    bring_up(&d, 64);
    set_up_rings(&d);
    host.put(REQUEST_BUFFER, b"ver\0");
    submit(&host, 0, &control_request(1, 262, 9, b"ver\0"));
    d.write(Bar::Memory, u64::from(SUBMISSION_WRITE), 1, 4);
    d.write(Bar::Registers, 0x2000 + 0x140, 1, 4);
    assert_eq!(
        d.read(Bar::Memory, u64::from(rings::COMPLETION_WRITE), 2),
        1
    );
    submit(&host, 1, &answer_buffer_post(2));
    d.write(Bar::Memory, u64::from(SUBMISSION_WRITE), 2, 4);
    d.write(Bar::Registers, 0x2000 + 0x140, 1, 4);
    assert_eq!(
        d.read(Bar::Memory, u64::from(rings::COMPLETION_WRITE), 2),
        2
    );
    let answered = completed(&host, 1);
    assert_eq!((answered[0], u16_at(&answered, 14)), (0x0c, 9));
    assert!(host.get(ANSWER_BUFFER, 4).starts_with(b"wl0:"));
}

/// Completions wait while their ring is full, and go out as the driver moves its read index
#[test]
fn completions_wait_for_room() {
    let (d, host) = device();
    bring_up(&d, 64);
    set_up_rings(&d);
    // Fifteen answer buffers, then ten requests: twenty completions for a 16-item ring.
    for i in 0..15u16 {
        submit(&host, i, &answer_buffer_post(100 + u32::from(i)));
    }
    d.write(Bar::Memory, u64::from(SUBMISSION_WRITE), 15, 4);
    d.write(Bar::Registers, 0x2000 + 0x140, 1, 4);
    host.put(REQUEST_BUFFER, b"cap\0");
    for i in 0..10u16 {
        submit(
            &host,
            (15 + i) % ITEMS,
            &control_request(u32::from(i), 262, i, b"cap\0"),
        );
    }
    d.write(
        Bar::Memory,
        u64::from(SUBMISSION_WRITE),
        u64::from(25 % ITEMS),
        4,
    );
    d.write(Bar::Registers, 0x2000 + 0x140, 1, 4);
    // Fifteen fit: one slot stays empty to tell a full ring from an empty one.
    assert_eq!(
        d.read(Bar::Memory, u64::from(rings::COMPLETION_WRITE), 2),
        15
    );
    // The driver reads ten; the last five of the twenty go out.
    d.write(Bar::Memory, u64::from(rings::COMPLETION_READ), 10, 4);
    assert_eq!(
        d.read(Bar::Memory, u64::from(rings::COMPLETION_WRITE), 2),
        20 % 16
    );
}

/// A flow ring is made, its frames are counted by Ethernet type and reported sent, and it goes
#[test]
fn flow_rings_take_frames_and_count_them_by_type() {
    let (d, host) = device();
    bring_up(&d, 64);
    set_up_rings(&d);
    let flow_ring = GUEST + 0x6000;
    let mut create = vec![0u8; 40];
    create[0] = 0x03;
    put_u32(&mut create, 4, 11);
    put_u16(&mut create, 22, 2);
    put_u16(&mut create, 28, 8);
    put_u16(&mut create, 30, 48);
    crate::bytes::put_u64(&mut create, 32, flow_ring);
    submit(&host, 0, &create);
    d.write(Bar::Memory, u64::from(SUBMISSION_WRITE), 1, 4);
    d.write(Bar::Registers, 0x2000 + 0x140, 1, 4);
    let created = completed(&host, 0);
    assert_eq!(
        (created[0], u16_at(&created, 8), u16_at(&created, 10)),
        (0x04, 0, 2)
    );

    let mut frame = vec![0u8; 48];
    frame[0] = 0x0f;
    put_u32(&mut frame, 4, 99);
    frame[20] = 0x88;
    frame[21] = 0x8e;
    put_u16(&mut frame, 42, 121);
    host.put(flow_ring, &frame);
    d.write(
        Bar::Memory,
        u64::from(rings::submission_slot(SUBMISSION_WRITE, 2)),
        1,
        4,
    );
    d.write(Bar::Registers, 0x2000 + 0x140, 1, 4);
    let sent = host.get(RINGS[3].0, 24);
    assert_eq!(
        (sent[0], u32_at(&sent, 4), u16_at(&sent, 10)),
        (0x10, 99, 2)
    );
    let requests = d.requests();
    assert!(requests.contains(&("frame send type 0x888e (interface 0)".to_owned(), 1)));
}

/// Halting the ARM core takes the firmware down; a new download brings it up again
#[test]
fn halt_takes_the_firmware_down_and_a_new_download_restarts_it() {
    let (d, _host) = device();
    bring_up(&d, 64);
    d.write(Bar::Registers, 0x408, 0x23, 4);
    assert!(!d.firmware_up());
    d.write(Bar::Registers, 0x800, 1, 4);
    d.write(Bar::Memory, u64::from(RAM_BASE), 1, 4);
    d.write(Bar::Registers, 0x408, 0x3, 4);
    d.write(Bar::Registers, 0x800, 0, 4);
    assert!(d.firmware_up());
    d.write_counts();
}

/// The driver's mailbox data of D3 is acknowledged in the device's word, with its status bit
#[test]
fn d3_mailbox_data_is_acknowledged() {
    let (d, _host) = device();
    bring_up(&d, 64);
    d.write(Bar::Memory, u64::from(rings::HOST_MAILBOX_DATA), 1, 4);
    d.write(Bar::Registers, 0x2000 + 0x144, 1, 4);
    assert_eq!(
        d.read(Bar::Memory, u64::from(rings::DEVICE_MAILBOX_DATA), 4),
        1
    );
    assert_eq!(
        d.read(Bar::Memory, u64::from(rings::HOST_MAILBOX_DATA), 4),
        0
    );
    let status = d.read(Bar::Registers, 0x2000 + 0x48, 4);
    assert_eq!(status, u64::from(pcie::STATUS_MAILBOX_DATA));
    let _ = PCIE;
}

/// A reset keeps the counts and brings the chip back as it came out of reset
#[test]
fn reset_keeps_the_counts() {
    let (d, _host) = device();
    bring_up(&d, 64);
    d.write(Bar::Registers, 0x2000 + 0x144, 1, 4);
    d.reset();
    assert!(!d.firmware_up());
    assert!(d.requests().contains(&("doorbell 1".to_owned(), 1)));
}

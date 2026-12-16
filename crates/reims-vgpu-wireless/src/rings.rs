//! The firmware's area in RAM: the shared structure the driver finds through RAM's last word,
//! and the ring information it points at.
//!
//! The area's layout is the device's own; the driver follows its pointers:
//! - the shared structure ([`SHARED`]): the protocol version, the console's and the mailbox
//!   data's addresses, the most receive buffers the device takes, and the ring information's
//!   address. The driver writes its own fields into it too (its scratch buffers), which the area
//!   keeps;
//! - the ring information ([`RING_INFO`]): the ring descriptors' address, the four index arrays'
//!   addresses and how many rings of each kind the device has;
//! - the descriptors ([`DESCRIPTORS`]), one for each of the five common rings, which the driver
//!   fills with each ring's guest address, item count and item size;
//! - the index arrays: the write and read index of each submission ring (the driver's to send,
//!   the two common ones then the flow rings by their ID) and of each completion ring.
//!
//! A ring is `max items` items of `item size` bytes at its guest address. The writer of a ring
//! moves its write index past the items it wrote; the reader moves the read index past the ones
//! it read. Each index is a 16-bit value in a 4-byte slot.

use crate::memory::{AREA_BASE, LAST_WORD, Memory};

/// The protocol version the shared structure announces.
pub const PROTOCOL_VERSION: u32 = 7;
/// How many flow rings the device takes.
pub const MAX_FLOW_RINGS: u16 = 40;
/// The common submission rings: the control ring and the receive-buffer ring.
pub const COMMON_SUBMISSION_RINGS: u16 = 2;
/// The completion rings: control, sent frames and received frames.
pub const COMPLETION_RINGS: u16 = 3;
/// The most receive buffers the device takes.
pub const MAX_RECEIVE_BUFFERS: u16 = 255;

/// The shared structure's address.
pub const SHARED: u32 = AREA_BASE;
/// The console's address: a buffer the firmware would write its lines into.
pub const CONSOLE: u32 = AREA_BASE + 0x80;
/// The console's buffer.
pub const CONSOLE_BUFFER: u32 = AREA_BASE + 0xc0;
/// The console buffer's size.
pub const CONSOLE_BUFFER_SIZE: u32 = 0x40;
/// The word the driver writes its mailbox data into.
pub const HOST_MAILBOX_DATA: u32 = AREA_BASE + 0xa0;
/// The word the device writes its mailbox data into.
pub const DEVICE_MAILBOX_DATA: u32 = AREA_BASE + 0xa4;
/// The ring information's address.
pub const RING_INFO: u32 = AREA_BASE + 0x100;
/// The common rings' descriptors.
pub const DESCRIPTORS: u32 = AREA_BASE + 0x200;
/// The submission rings' write indices, the driver's.
pub const SUBMISSION_WRITE: u32 = AREA_BASE + 0x300;
/// The submission rings' read indices, the device's.
pub const SUBMISSION_READ: u32 = AREA_BASE + 0x400;
/// The completion rings' write indices, the device's.
pub const COMPLETION_WRITE: u32 = AREA_BASE + 0x500;
/// The completion rings' read indices, the driver's.
pub const COMPLETION_READ: u32 = AREA_BASE + 0x580;
/// The distance between two index slots.
pub const INDEX_STRIDE: u32 = 4;
/// A descriptor's size.
pub const DESCRIPTOR_SIZE: u32 = 16;

/// The shared structure's fields.
pub mod shared {
    /// The protocol version, in bits 0-7, and the protocol's options (none).
    pub const FLAGS: u32 = 0x00;
    /// The console's address.
    pub const CONSOLE: u32 = 0x14;
    /// The most receive buffers the device takes (u16).
    pub const MAX_RECEIVE_BUFFERS: u32 = 0x22;
    /// The driver's mailbox data word's address.
    pub const HOST_MAILBOX_DATA: u32 = 0x28;
    /// The device's mailbox data word's address.
    pub const DEVICE_MAILBOX_DATA: u32 = 0x2c;
    /// The ring information's address.
    pub const RING_INFO: u32 = 0x30;
}

/// The ring information's fields.
pub mod ring_info {
    /// The descriptors' address.
    pub const DESCRIPTORS: u32 = 0x00;
    /// The submission rings' write indices' address.
    pub const SUBMISSION_WRITE: u32 = 0x04;
    /// The submission rings' read indices' address.
    pub const SUBMISSION_READ: u32 = 0x08;
    /// The completion rings' write indices' address.
    pub const COMPLETION_WRITE: u32 = 0x0c;
    /// The completion rings' read indices' address.
    pub const COMPLETION_READ: u32 = 0x10;
    /// Where the driver would give the indices' guest addresses (four u64s), had the device
    /// asked for its indices in guest memory; it does not.
    pub const GUEST_INDICES: u32 = 0x14;
    /// How many flow rings (u16).
    pub const MAX_FLOW_RINGS: u32 = 0x34;
    /// How many submission rings (u16).
    pub const SUBMISSION_RINGS: u32 = 0x36;
    /// How many completion rings (u16).
    pub const COMPLETION_RINGS: u32 = 0x38;
}

/// A descriptor's fields.
mod descriptor {
    /// The ring's index among the common rings (u16).
    pub const INDEX: u32 = 0x00;
    /// How many items (u16).
    pub const MAX_ITEMS: u32 = 0x04;
    /// Each item's size (u16).
    pub const ITEM_SIZE: u32 = 0x06;
    /// The ring's guest address (u64).
    pub const ADDRESS: u32 = 0x08;
}

/// The common rings, in the descriptors' order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommonRing {
    /// The driver's control requests and buffer posts.
    Control,
    /// The driver's receive buffers.
    ReceiveBuffers,
    /// The device's control completions and events.
    ControlComplete,
    /// The device's sent-frame completions.
    SentComplete,
    /// The device's received frames.
    ReceivedComplete,
}

impl CommonRing {
    /// The five, in order.
    pub const ALL: [CommonRing; 5] = [
        CommonRing::Control,
        CommonRing::ReceiveBuffers,
        CommonRing::ControlComplete,
        CommonRing::SentComplete,
        CommonRing::ReceivedComplete,
    ];

    /// Its name in the request log.
    pub fn name(self) -> &'static str {
        match self {
            CommonRing::Control => "control",
            CommonRing::ReceiveBuffers => "receive buffers",
            CommonRing::ControlComplete => "control complete",
            CommonRing::SentComplete => "sent complete",
            CommonRing::ReceivedComplete => "received complete",
        }
    }

    fn index(self) -> u32 {
        match self {
            CommonRing::Control => 0,
            CommonRing::ReceiveBuffers => 1,
            CommonRing::ControlComplete => 2,
            CommonRing::SentComplete => 3,
            CommonRing::ReceivedComplete => 4,
        }
    }
}

/// A ring's place in guest memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ring {
    /// Its guest address.
    pub address: u64,
    /// How many items.
    pub max_items: u16,
    /// Each item's size.
    pub item_size: u16,
}

impl Ring {
    /// Whether the driver has set it up.
    pub fn ready(&self) -> bool {
        self.address != 0 && self.max_items != 0 && self.item_size != 0
    }

    /// Item `i`'s guest address.
    pub fn item(&self, i: u16) -> u64 {
        self.address
            .wrapping_add(u64::from(i).wrapping_mul(u64::from(self.item_size)))
    }
}

/// Lays out the shared structure, the console and the ring information in the area, which
/// [`Memory::firmware_up`] made, and points RAM's last word at the shared structure.
pub fn lay_out(m: &mut Memory) {
    let s = |m: &mut Memory, field: u32, v: u32| m.area_put(SHARED + field, &v.to_le_bytes());
    s(m, shared::FLAGS, PROTOCOL_VERSION);
    s(m, shared::CONSOLE, CONSOLE);
    m.area_put(
        SHARED + shared::MAX_RECEIVE_BUFFERS,
        &MAX_RECEIVE_BUFFERS.to_le_bytes(),
    );
    s(m, shared::HOST_MAILBOX_DATA, HOST_MAILBOX_DATA);
    s(m, shared::DEVICE_MAILBOX_DATA, DEVICE_MAILBOX_DATA);
    s(m, shared::RING_INFO, RING_INFO);

    // The console: its buffer's address and size at 8 and 12, the write index at 16.
    m.area_put(CONSOLE + 8, &CONSOLE_BUFFER.to_le_bytes());
    m.area_put(CONSOLE + 12, &CONSOLE_BUFFER_SIZE.to_le_bytes());

    let r = |m: &mut Memory, field: u32, v: u32| m.area_put(RING_INFO + field, &v.to_le_bytes());
    r(m, ring_info::DESCRIPTORS, DESCRIPTORS);
    r(m, ring_info::SUBMISSION_WRITE, SUBMISSION_WRITE);
    r(m, ring_info::SUBMISSION_READ, SUBMISSION_READ);
    r(m, ring_info::COMPLETION_WRITE, COMPLETION_WRITE);
    r(m, ring_info::COMPLETION_READ, COMPLETION_READ);
    let h = |m: &mut Memory, field: u32, v: u16| m.area_put(RING_INFO + field, &v.to_le_bytes());
    h(m, ring_info::MAX_FLOW_RINGS, MAX_FLOW_RINGS);
    h(
        m,
        ring_info::SUBMISSION_RINGS,
        MAX_FLOW_RINGS + COMMON_SUBMISSION_RINGS,
    );
    h(m, ring_info::COMPLETION_RINGS, COMPLETION_RINGS);
    for ring in CommonRing::ALL {
        let at = DESCRIPTORS + ring.index() * DESCRIPTOR_SIZE + descriptor::INDEX;
        m.area_put(at, &u16::try_from(ring.index()).unwrap_or(0).to_le_bytes());
    }
    m.keep_word(LAST_WORD, SHARED);
}

/// A common ring as the driver described it.
pub fn common(m: &Memory, ring: CommonRing) -> Ring {
    let at = DESCRIPTORS + ring.index() * DESCRIPTOR_SIZE;
    Ring {
        address: m.area_u64(at + descriptor::ADDRESS),
        max_items: m.area_u16(at + descriptor::MAX_ITEMS),
        item_size: m.area_u16(at + descriptor::ITEM_SIZE),
    }
}

/// The index slot of submission ring `id` (0 and 1 the common ones, then the flow rings by ID)
/// in the array at `array`.
pub fn submission_slot(array: u32, id: u16) -> u32 {
    array + u32::from(id) * INDEX_STRIDE
}

/// The index slot of completion ring `ring` in the array at `array`.
pub fn completion_slot(array: u32, ring: CommonRing) -> u32 {
    array + (ring.index() - 2) * INDEX_STRIDE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::RAM_BASE;

    /// The last word points at the shared structure, which points at the ring information, whose
    /// arrays and descriptors lie inside the area
    #[test]
    fn layout_is_reachable_from_the_last_word() {
        let mut m = Memory::default();
        m.firmware_up();
        lay_out(&mut m);
        let shared = u32::try_from(m.read(LAST_WORD, 4)).unwrap();
        assert!(shared >= RAM_BASE);
        assert_eq!(m.read(shared, 4) & 0xff, u64::from(PROTOCOL_VERSION));
        let info = u32::try_from(m.read(shared + shared::RING_INFO, 4)).unwrap();
        assert_eq!(info, RING_INFO);
        assert_eq!(
            m.read(info + ring_info::DESCRIPTORS, 4),
            u64::from(DESCRIPTORS)
        );
        assert_eq!(m.read(info + ring_info::SUBMISSION_RINGS, 2), 42);
        assert_eq!(m.read(info + ring_info::COMPLETION_RINGS, 2), 3);
        // The submission index arrays hold every ring before the next array starts.
        assert!(submission_slot(SUBMISSION_WRITE, 41) < SUBMISSION_READ);
        assert!(submission_slot(SUBMISSION_READ, 41) < COMPLETION_WRITE);
        assert_eq!(
            completion_slot(COMPLETION_READ, CommonRing::ReceivedComplete),
            COMPLETION_READ + 8
        );
    }

    /// A descriptor the driver wrote reads back as its ring
    #[test]
    fn descriptors_read_back_as_rings() {
        let mut m = Memory::default();
        m.firmware_up();
        lay_out(&mut m);
        let at = DESCRIPTORS + 2 * DESCRIPTOR_SIZE;
        m.write(at + 4, &64u16.to_le_bytes());
        m.write(at + 6, &24u16.to_le_bytes());
        m.write(at + 8, &0x1_2345_6000u64.to_le_bytes());
        let r = common(&m, CommonRing::ControlComplete);
        assert_eq!(
            r,
            Ring {
                address: 0x1_2345_6000,
                max_items: 64,
                item_size: 24
            }
        );
        assert!(r.ready());
        assert_eq!(r.item(2), 0x1_2345_6030);
        assert!(!common(&m, CommonRing::Control).ready());
    }
}

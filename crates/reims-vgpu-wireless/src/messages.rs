//! The items of the rings: their kinds and fields, and the completions the device builds.
//!
//! Every item starts with a header: its kind (byte 0), the interface it is for (byte 1) and a
//! request ID (bytes 4-7) the driver picks, which the completion of a request carries back. A
//! completion adds its status (bytes 8-9, the firmware's error number, 0 for success) and the
//! ring it is about (bytes 10-11). The fields past those are each kind's, at the offsets below.

/// What an item is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The driver asks the device to make a ring for sending frames.
    FlowRingCreate,
    /// The device made a sending ring.
    FlowRingCreated,
    /// The driver asks the device to drop a sending ring.
    FlowRingDelete,
    /// The device dropped a sending ring.
    FlowRingDeleted,
    /// The driver asks the device to drop the frames queued on a sending ring.
    FlowRingFlush,
    /// The device dropped them.
    FlowRingFlushed,
    /// A control request: a command, with its input and room for its answer in one buffer.
    ControlRequest,
    /// The device took a control request.
    ControlAccepted,
    /// A buffer the driver gives the device for a control request's answer.
    AnswerBuffer,
    /// The device answered a control request, in an answer buffer.
    ControlAnswered,
    /// A buffer the driver gives the device for an event.
    EventBuffer,
    /// The device posted an event, in an event buffer.
    Event,
    /// A frame to send.
    FrameSend,
    /// The device sent a frame.
    FrameSent,
    /// A buffer the driver gives the device for a frame it receives.
    ReceiveBuffer,
    /// The device received a frame, into a receive buffer.
    FrameReceived,
}

impl TryFrom<u8> for Kind {
    type Error = u8;

    fn try_from(raw: u8) -> Result<Kind, u8> {
        Ok(match raw {
            0x03 => Kind::FlowRingCreate,
            0x04 => Kind::FlowRingCreated,
            0x05 => Kind::FlowRingDelete,
            0x06 => Kind::FlowRingDeleted,
            0x07 => Kind::FlowRingFlush,
            0x08 => Kind::FlowRingFlushed,
            0x09 => Kind::ControlRequest,
            0x0a => Kind::ControlAccepted,
            0x0b => Kind::AnswerBuffer,
            0x0c => Kind::ControlAnswered,
            0x0d => Kind::EventBuffer,
            0x0e => Kind::Event,
            0x0f => Kind::FrameSend,
            0x10 => Kind::FrameSent,
            0x11 => Kind::ReceiveBuffer,
            0x12 => Kind::FrameReceived,
            other => return Err(other),
        })
    }
}

impl Kind {
    /// The kind's byte.
    pub fn raw(self) -> u8 {
        match self {
            Kind::FlowRingCreate => 0x03,
            Kind::FlowRingCreated => 0x04,
            Kind::FlowRingDelete => 0x05,
            Kind::FlowRingDeleted => 0x06,
            Kind::FlowRingFlush => 0x07,
            Kind::FlowRingFlushed => 0x08,
            Kind::ControlRequest => 0x09,
            Kind::ControlAccepted => 0x0a,
            Kind::AnswerBuffer => 0x0b,
            Kind::ControlAnswered => 0x0c,
            Kind::EventBuffer => 0x0d,
            Kind::Event => 0x0e,
            Kind::FrameSend => 0x0f,
            Kind::FrameSent => 0x10,
            Kind::ReceiveBuffer => 0x11,
            Kind::FrameReceived => 0x12,
        }
    }

    /// The kind's name in the request log.
    pub fn name(self) -> &'static str {
        match self {
            Kind::FlowRingCreate => "flow ring create",
            Kind::FlowRingCreated => "flow ring created",
            Kind::FlowRingDelete => "flow ring delete",
            Kind::FlowRingDeleted => "flow ring deleted",
            Kind::FlowRingFlush => "flow ring flush",
            Kind::FlowRingFlushed => "flow ring flushed",
            Kind::ControlRequest => "control request",
            Kind::ControlAccepted => "control accepted",
            Kind::AnswerBuffer => "answer buffer",
            Kind::ControlAnswered => "control answered",
            Kind::EventBuffer => "event buffer",
            Kind::Event => "event",
            Kind::FrameSend => "frame send",
            Kind::FrameSent => "frame sent",
            Kind::ReceiveBuffer => "receive buffer",
            Kind::FrameReceived => "frame received",
        }
    }
}

/// Where each item's fields sit.
pub mod field {
    /// The item's kind.
    pub const KIND: usize = 0;
    /// The interface the item is for.
    pub const INTERFACE: usize = 1;
    /// The request ID (u32).
    pub const REQUEST: usize = 4;
    /// A completion's status (u16, the firmware's error number).
    pub const STATUS: usize = 8;
    /// A completion's ring (u16).
    pub const RING: usize = 10;

    /// A control request's command (u32).
    pub const COMMAND: usize = 8;
    /// A control request's transaction number (u16), which its answer carries back.
    pub const TRANSACTION: usize = 12;
    /// A control request's input length (u16).
    pub const INPUT_LENGTH: usize = 14;
    /// The room for a control request's answer (u16).
    pub const OUTPUT_LENGTH: usize = 16;
    /// A control request's buffer (u64).
    pub const BUFFER: usize = 24;

    /// A buffer post's length (u16).
    pub const POSTED_LENGTH: usize = 8;
    /// A buffer post's address (u64).
    pub const POSTED_ADDRESS: usize = 16;

    /// A control answer's length (u16).
    pub const ANSWER_LENGTH: usize = 12;
    /// A control answer's transaction number (u16).
    pub const ANSWER_TRANSACTION: usize = 14;
    /// A control answer's command (u32).
    pub const ANSWER_COMMAND: usize = 16;

    /// A flow ring create's priority class (u8).
    pub const FLOW_PRIORITY_CLASS: usize = 20;
    /// A flow ring create's or delete's ring (u16).
    pub const FLOW_RING: usize = 22;
    /// A flow ring delete's or flush's ring (u16).
    pub const FLOW_RING_DROPPED: usize = 8;
    /// A flow ring create's item count (u16).
    pub const FLOW_MAX_ITEMS: usize = 28;
    /// A flow ring create's item size (u16).
    pub const FLOW_ITEM_SIZE: usize = 30;
    /// A flow ring create's ring address (u64).
    pub const FLOW_ADDRESS: usize = 32;

    /// A frame send's Ethernet type (u16, big-endian, the frame's own).
    pub const FRAME_TYPE: usize = 20;
    /// A frame send's data length (u16).
    pub const FRAME_LENGTH: usize = 42;
}

/// A completion's first twelve bytes: its kind, interface and request, its status and ring.
pub fn completion(kind: Kind, interface: u8, request: u32, status: i32, ring: u16) -> Vec<u8> {
    use crate::bytes::{put_u16, put_u32};
    let mut item = vec![0u8; 12];
    item[field::KIND] = kind.raw();
    item[field::INTERFACE] = interface;
    put_u32(&mut item, field::REQUEST, request);
    // The status's low 16 bits: the firmware's error numbers are small negative numbers.
    let [low, high, ..] = status.to_le_bytes();
    put_u16(&mut item, field::STATUS, u16::from_le_bytes([low, high]));
    put_u16(&mut item, field::RING, ring);
    item
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kind's byte reads back as the kind, and a byte no kind has is kept as it came
    #[test]
    fn kinds_round_trip_and_unknown_bytes_stay_raw() {
        for raw in 0..=0xffu8 {
            if let Ok(k) = Kind::try_from(raw) {
                assert_eq!(k.raw(), raw);
            }
        }
        assert_eq!(Kind::try_from(0x55), Err(0x55));
    }

    /// A completion carries its request back, and a negative status as its low 16 bits
    #[test]
    fn completions_carry_request_and_status() {
        let c = completion(Kind::ControlAnswered, 2, 0xdead_beef, -23, 7);
        assert_eq!(c[0], 0x0c);
        assert_eq!(c[1], 2);
        assert_eq!(crate::bytes::u32_at(&c, 4), 0xdead_beef);
        assert_eq!(crate::bytes::u16_at(&c, 8), 0xffe9);
        assert_eq!(crate::bytes::u16_at(&c, 10), 7);
    }
}

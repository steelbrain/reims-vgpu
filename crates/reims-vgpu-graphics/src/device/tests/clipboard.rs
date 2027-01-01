//! Ring 0 as the clipboard client drives it. No desktop clipboard or GPU needed.

use std::sync::Arc;

use parking_lot::Mutex;
use zerocopy::{FromBytes, IntoBytes};

use super::Rig;
use crate::clipboard::{Guest, Invalid, Link, Receiver, Stamp};
use crate::device::Host;
use crate::wire::*;

type Mail = Arc<Mutex<Vec<(Guest, Link)>>>;

struct Offers(Mail);

impl Host for Offers {
    fn raise_interrupt(&self, _vector: u32) {}

    fn features_ext(&self) -> u32 {
        RGFX_FEATURE_EXT_CLIPBOARD
    }

    fn clipboard(&self, incoming: crate::clipboard::Incoming<'_>) -> bool {
        self.0.lock().push(incoming.accept().unwrap());
        true
    }
}

fn client(take: bool) -> (Rig, Mail) {
    let mail = Mail::default();
    let rig = Rig::with_host(Box::new(Offers(mail.clone())));
    if take {
        rig.device.mmio_write(
            RGFX_REG_DRIVER_FEATURES_EXT.into(),
            RGFX_FEATURE_EXT_CLIPBOARD,
        );
    }
    rig.start();
    (rig, mail)
}

fn send(rig: &mut Rig, mut command: RgfxClipboard, status: u32) {
    command.header.r#type = RGFX_CMD_CLIPBOARD;
    command.version = RGFX_CLIPBOARD_VERSION;
    let id = rig.send(command.as_bytes().to_vec());
    assert_eq!(rig.complete(), (id, status));
}

fn ready() -> RgfxClipboard {
    RgfxClipboard {
        operation: RGFX_CLIPBOARD_READY,
        ..Default::default()
    }
}

fn event(rig: &mut Rig) -> RgfxClipboard {
    let event = RgfxClipboard::read_from_bytes(&rig.event().unwrap()).unwrap();
    assert_eq!(event.header.r#type, RGFX_EVT_CLIPBOARD);
    assert_eq!(event.version, RGFX_CLIPBOARD_VERSION);
    event
}

/// Old drivers cannot open a link. A reconnect, close or reset invalidates queued posts.
#[test]
fn negotiated_connection() {
    let (mut old, mail) = client(false);
    send(&mut old, ready(), RGFX_STATUS_UNKNOWN_COMMAND);
    assert!(mail.lock().is_empty());

    let (mut rig, mail) = client(true);
    send(&mut rig, ready(), RGFX_STATUS_OK);
    let (_, first) = mail.lock().pop().unwrap();
    assert!(first.active(Stamp::default(), true));
    assert_eq!(event(&mut rig).active, 1);
    assert_eq!(first.set(Stamp::default(), 1, 0, &[0; 4]), Some(4));
    assert_ne!(event(&mut rig).sequence, 0);
    send(&mut rig, ready(), RGFX_STATUS_OK);
    assert!(!first.live());
    assert_eq!(
        rig.region().load_u64(RGFX_CLIPBOARD_SEQUENCE_OFFSET),
        Some(0)
    );
    assert!(first.set(Stamp::default(), 2, 0, &[0; 4]).is_none());
    let (_, second) = mail.lock().pop().unwrap();
    send(
        &mut rig,
        RgfxClipboard {
            operation: RGFX_CLIPBOARD_CLOSED,
            ..Default::default()
        },
        RGFX_STATUS_OK,
    );
    assert!(!second.live());
    send(&mut rig, ready(), RGFX_STATUS_OK);
    let (_, third) = mail.lock().pop().unwrap();
    rig.device.reset();
    assert!(!third.active(Stamp::default(), true));
}

fn assert_cleared(rig: &Rig, offset: u64, len: usize) {
    let bytes = rig.region().read(offset, len).unwrap();
    assert!(bytes.iter().all(|&b| b == 0));
}

/// A single item crosses both spans. Only the last chunk yields an item. The guest can
/// distinguish a cancelled chunk from another that reused its staging address.
#[test]
fn complete_items_only() {
    let (mut rig, mail) = client(true);
    send(&mut rig, ready(), RGFX_STATUS_OK);
    let (_, link) = mail.lock().pop().unwrap();
    let stamp = Stamp {
        session: 3,
        set_epoch: 7,
    };
    let mut item = [1u32, RGFX_CLIPBOARD_TEXT, RGFX_CLIPBOARD_CHUNK]
        .as_bytes()
        .to_vec();
    item.resize(item.len() + RGFX_CLIPBOARD_CHUNK as usize, b'a');
    let mut receiver = Receiver::default();
    let mut offset = 0;
    let mut sequence = 0;
    while offset < item.len() as u32 {
        let end = link.set(stamp, 1, offset, &item).unwrap();
        let set = event(&mut rig);
        assert_ne!(sequence, set.sequence);
        sequence = set.sequence;
        assert_eq!(
            rig.region().load_u64(RGFX_CLIPBOARD_SEQUENCE_OFFSET),
            Some(sequence)
        );
        let bytes = rig
            .region()
            .read(RGFX_CLIPBOARD_SET_OFFSET, set.length as usize)
            .unwrap();
        assert_eq!(bytes, item[offset as usize..end as usize]);
        send(
            &mut rig,
            RgfxClipboard {
                operation: RGFX_CLIPBOARD_ACK,
                session: stamp.session,
                set_epoch: stamp.set_epoch,
                offset: end,
                transfer: 1,
                ..Default::default()
            },
            RGFX_STATUS_OK,
        );
        assert!(matches!(mail.lock().pop().unwrap().0, Guest::Ack { end: n, .. } if n == end));
        assert_cleared(&rig, RGFX_CLIPBOARD_SET_OFFSET, bytes.len());
        assert!(rig.region().write(RGFX_CLIPBOARD_PUSH_OFFSET, &bytes));
        send(
            &mut rig,
            RgfxClipboard {
                operation: RGFX_CLIPBOARD_PUSH,
                sequence: 0,
                ..set
            },
            RGFX_STATUS_OK,
        );
        let result = receiver.push(mail.lock().pop().unwrap().0).unwrap();
        assert_cleared(&rig, RGFX_CLIPBOARD_PUSH_OFFSET, bytes.len());
        assert_eq!(result.as_ref(), (end == set.total).then_some(&item));
        offset = end;
    }
}

#[test]
fn only_the_current_ack_can_release_a_reused_slot() {
    let (mut rig, mail) = client(true);
    send(&mut rig, ready(), RGFX_STATUS_OK);
    let (_, link) = mail.lock().pop().unwrap();
    let stamp = Stamp {
        session: 1,
        set_epoch: 2,
    };
    // Replace a longer item before its ACK. Its suffix must also be gone.
    let old = [1u32, RGFX_CLIPBOARD_TEXT, 8, 0x61626364, 0x65666768];
    link.set(
        Stamp {
            set_epoch: 1,
            ..stamp
        },
        1,
        0,
        old.as_bytes(),
    )
    .unwrap();
    let previous = event(&mut rig);
    let words = [1u32, RGFX_CLIPBOARD_TEXT, 4, 0x61626364];
    let bytes = words.as_bytes();
    let end = link.set(stamp, 2, 0, bytes).unwrap();
    let sequence = event(&mut rig).sequence;
    assert_cleared(
        &rig,
        RGFX_CLIPBOARD_SET_OFFSET + u64::from(end),
        old.as_bytes().len() - bytes.len(),
    );
    let ack = RgfxClipboard {
        operation: RGFX_CLIPBOARD_ACK,
        session: stamp.session,
        set_epoch: stamp.set_epoch,
        transfer: 2,
        offset: end,
        ..Default::default()
    };
    for stale in [
        RgfxClipboard {
            transfer: previous.transfer,
            set_epoch: previous.set_epoch,
            offset: previous.length,
            ..ack
        },
        RgfxClipboard { session: 0, ..ack },
        RgfxClipboard {
            set_epoch: 1,
            ..ack
        },
        RgfxClipboard { transfer: 1, ..ack },
        RgfxClipboard {
            offset: end - 1,
            ..ack
        },
    ] {
        send(&mut rig, stale, RGFX_STATUS_OK);
        assert_eq!(
            rig.region().load_u64(RGFX_CLIPBOARD_SEQUENCE_OFFSET),
            Some(sequence)
        );
        assert!(
            rig.region()
                .read(RGFX_CLIPBOARD_SET_OFFSET, bytes.len())
                .unwrap()
                == bytes
        );
    }
    send(&mut rig, ack, RGFX_STATUS_OK);
    assert_eq!(
        rig.region().load_u64(RGFX_CLIPBOARD_SEQUENCE_OFFSET),
        Some(0)
    );
    assert_cleared(&rig, RGFX_CLIPBOARD_SET_OFFSET, bytes.len());
}

#[test]
fn cancellation_and_reset_release_the_entire_previous_chunk() {
    let (mut rig, mail) = client(true);
    send(&mut rig, ready(), RGFX_STATUS_OK);
    let (_, link) = mail.lock().pop().unwrap();
    let stamp = Stamp {
        session: 1,
        set_epoch: 1,
    };
    let words = [1u32, RGFX_CLIPBOARD_TEXT, 4, 0x61626364];
    for reset in [false, true] {
        let bytes = words.as_bytes();
        link.set(stamp, 1, 0, bytes).unwrap();
        assert_ne!(event(&mut rig).sequence, 0);
        if reset {
            rig.device.reset();
        } else {
            assert!(link.active(stamp, false));
            assert_eq!(event(&mut rig).operation, RGFX_CLIPBOARD_ACTIVE);
        }
        assert_eq!(
            rig.region().load_u64(RGFX_CLIPBOARD_SEQUENCE_OFFSET),
            Some(0)
        );
        assert_cleared(&rig, RGFX_CLIPBOARD_SET_OFFSET, bytes.len());
    }
}

/// Refuse out-of-range chunks before reading memory. Refuse mixed or malformed items
/// before publication, even with valid framing on the last chunk.
#[test]
fn invalid_chunks_and_items() {
    let (mut rig, mail) = client(true);
    let push = RgfxClipboard {
        operation: RGFX_CLIPBOARD_PUSH,
        transfer: 1,
        total: RGFX_CLIPBOARD_ITEM_MAX,
        length: 1,
        ..Default::default()
    };
    for bad in [
        RgfxClipboard { length: 0, ..push },
        RgfxClipboard {
            offset: u32::MAX,
            ..push
        },
        RgfxClipboard {
            length: RGFX_CLIPBOARD_CHUNK + 1,
            ..push
        },
        RgfxClipboard {
            total: RGFX_CLIPBOARD_ITEM_MAX + 1,
            ..push
        },
    ] {
        send(&mut rig, bad, RGFX_STATUS_INVALID_ARGUMENT);
    }
    assert!(mail.lock().is_empty());

    let chunk = |offset, set_epoch| Guest::Push {
        stamp: Stamp {
            session: 1,
            set_epoch,
        },
        transfer: 1,
        offset,
        total: 4,
        bytes: vec![0; 2],
    };
    let mut receiver = Receiver::default();
    assert_eq!(receiver.push(chunk(0, 1)), Ok(None));
    assert_eq!(receiver.push(chunk(2, 2)), Err(Invalid));
    assert_eq!(receiver.push(chunk(2, 1)), Err(Invalid));
    assert_eq!(receiver.push(chunk(0, 2)), Ok(None));
    assert_eq!(receiver.push(chunk(2, 2)), Ok(Some(vec![0; 4])));
    for words in [&[1u32, 6, 0][..], &[1, 1, 10], &[0, 0], &[2, 1, 0, 1, 0]] {
        assert_eq!(
            receiver.push(Guest::Push {
                stamp: Stamp::default(),
                transfer: 1,
                offset: 0,
                total: words.as_bytes().len() as u32,
                bytes: words.as_bytes().to_vec(),
            }),
            Err(Invalid)
        );
    }
}

#[test]
fn revoke_and_restore_scrub_set_without_destroying_guest_push() {
    let (mut rig, mail) = client(true);
    send(&mut rig, ready(), RGFX_STATUS_OK);
    let (_, link) = mail.lock().pop().unwrap();
    let stamp = Stamp {
        session: 1,
        set_epoch: 1,
    };
    let words = [1u32, RGFX_CLIPBOARD_TEXT, 4, 0x61626364];
    let bytes = words.as_bytes();
    assert!(link.set_if(stamp, 1, 0, bytes, || false).is_none());
    assert_cleared(&rig, RGFX_CLIPBOARD_SET_OFFSET, bytes.len());
    link.set(stamp, 1, 0, bytes).unwrap();
    event(&mut rig);
    link.revoke();
    assert_cleared(&rig, RGFX_CLIPBOARD_SET_OFFSET, bytes.len());
    link.set(stamp, 1, 0, bytes).unwrap();
    event(&mut rig);
    rig.device.quiesce().unwrap();
    assert_cleared(&rig, RGFX_CLIPBOARD_SET_OFFSET, bytes.len());
    assert_eq!(
        rig.region().load_u64(RGFX_CLIPBOARD_SEQUENCE_OFFSET),
        Some(0)
    );
    // Model an older save with no corresponding host staging record.
    assert!(rig.region().write(RGFX_CLIPBOARD_SET_OFFSET, bytes));
    assert!(rig.region().write(RGFX_CLIPBOARD_PUSH_OFFSET, bytes));
    assert!(
        rig.region()
            .write(RGFX_CLIPBOARD_SEQUENCE_OFFSET, &42u64.to_le_bytes())
    );
    let mut loader = Rig::with_host(Box::new(Offers(mail)));
    super::load(&rig, &mut loader);
    assert_eq!(event(&mut loader).operation, RGFX_CLIPBOARD_RECONNECT);
    assert_eq!(
        loader.region().load_u64(RGFX_CLIPBOARD_SEQUENCE_OFFSET),
        Some(0)
    );
    assert_cleared(&loader, RGFX_CLIPBOARD_SET_OFFSET, bytes.len());
    assert_eq!(
        loader
            .region()
            .read(RGFX_CLIPBOARD_PUSH_OFFSET, bytes.len())
            .unwrap(),
        bytes
    );
    rig.device.unquiesce();
    assert_eq!(event(&mut rig).operation, RGFX_CLIPBOARD_RECONNECT);
}

#[test]
fn rejected_handover_and_ack_leave_the_old_link_and_chunk_intact() {
    struct Refuse(Mail);
    impl Host for Refuse {
        fn raise_interrupt(&self, _: u32) {}
        fn features_ext(&self) -> u32 {
            RGFX_FEATURE_EXT_CLIPBOARD
        }
        fn clipboard(&self, incoming: crate::clipboard::Incoming<'_>) -> bool {
            let mut mail = self.0.lock();
            if !mail.is_empty() {
                return false;
            }
            mail.push(incoming.accept().unwrap());
            true
        }
    }
    let mail = Mail::default();
    let mut rig = Rig::with_host(Box::new(Refuse(mail.clone())));
    rig.device.mmio_write(
        RGFX_REG_DRIVER_FEATURES_EXT.into(),
        RGFX_FEATURE_EXT_CLIPBOARD,
    );
    rig.start();
    send(&mut rig, ready(), RGFX_STATUS_OK);
    let link = mail.lock()[0].1.clone();
    link.set(Stamp::default(), 1, 0, &[0; 4]).unwrap();
    let sequence = event(&mut rig).sequence;
    for cmd in [
        ready(),
        RgfxClipboard {
            operation: RGFX_CLIPBOARD_CLOSED,
            ..Default::default()
        },
        RgfxClipboard {
            operation: RGFX_CLIPBOARD_ACK,
            transfer: 1,
            offset: 4,
            ..Default::default()
        },
    ] {
        send(&mut rig, cmd, RGFX_STATUS_REFUSED);
        assert!(link.live());
        assert_eq!(
            rig.region().load_u64(RGFX_CLIPBOARD_SEQUENCE_OFFSET),
            Some(sequence)
        );
    }
}

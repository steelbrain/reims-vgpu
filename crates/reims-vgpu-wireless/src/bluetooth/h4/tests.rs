use super::{ACL, COMMAND, EVENT, ISO, Limits, SCO, Split, Splitter, packet};

/// The splitter keeps whole packets of every kind, however the bytes are split, and drops a
/// byte that names no kind.
#[test]
fn splitter_keeps_whole_packets_of_every_kind() {
    let mut s = Splitter::new(Limits::SPEC);
    let mut bytes = vec![COMMAND, 0x03, 0x0c, 0x00];
    bytes.extend_from_slice(&[ACL, 0x01, 0x20, 0x03, 0x00, 7, 8, 9]);
    bytes.push(0x77);
    bytes.extend_from_slice(&[EVENT, 0x0e, 0x01, 0x05]);
    bytes.extend_from_slice(&[ISO, 0x01, 0x00, 0x02, 0xc0, 1, 2]);
    bytes.extend_from_slice(&[SCO, 0x01, 0x00, 0x01, 4]);
    let mut out = Vec::new();
    for chunk in bytes.chunks(3) {
        out.extend(s.feed(chunk));
    }
    assert_eq!(
        out,
        vec![
            Split::Packet {
                kind: COMMAND,
                bytes: vec![0x03, 0x0c, 0x00],
            },
            Split::Packet {
                kind: ACL,
                bytes: vec![0x01, 0x20, 0x03, 0x00, 7, 8, 9],
            },
            Split::Unframed(0x77),
            Split::Packet {
                kind: EVENT,
                bytes: vec![0x0e, 0x01, 0x05],
            },
            Split::Packet {
                kind: ISO,
                bytes: vec![0x01, 0x00, 0x02, 0xc0, 1, 2],
            },
            Split::Packet {
                kind: SCO,
                bytes: vec![0x01, 0x00, 0x01, 4],
            },
        ]
    );
    assert!(s.idle());
}

/// A packet whose payload is past its kind's limit is skipped whole by its header's length and
/// reported, none of it kept; the next packet is framed as usual.
#[test]
fn splitter_skips_a_packet_past_its_cap() {
    let mut s = Splitter::new(Limits {
        acl: 4,
        ..Limits::SPEC
    });
    let mut bytes = vec![ACL, 0x01, 0x00, 0x05, 0x00, 1, 2, 3, 4, 5];
    bytes.extend_from_slice(&[ACL, 0x01, 0x00, 0x04, 0x00, 1, 2, 3, 4]);
    let out = s.feed(&bytes);
    assert_eq!(
        out,
        vec![
            Split::Oversize { kind: ACL, len: 5 },
            Split::Packet {
                kind: ACL,
                bytes: vec![0x01, 0x00, 0x04, 0x00, 1, 2, 3, 4],
            },
        ]
    );
    assert!(s.idle());
}

/// The longest ACL header the stream can carry asks for 65535 bytes: past a smaller limit the
/// splitter holds none of them.
#[test]
fn splitter_holds_nothing_of_an_oversize_payload() {
    let mut s = Splitter::new(Limits {
        acl: 1021,
        ..Limits::SPEC
    });
    assert!(s.feed(&[ACL, 0x01, 0x00, 0xff, 0xff]).is_empty());
    assert!(s.feed(&[0u8; 0xfffe]).is_empty());
    assert_eq!(
        s.feed(&[0]),
        vec![Split::Oversize {
            kind: ACL,
            len: 0xffff
        }]
    );
    assert!(s.idle());
}

/// A packet's H4 bytes are its kind byte, then its header and payload.
#[test]
fn packets_are_framed() {
    assert_eq!(packet(EVENT, &[0x0e, 1, 2]), vec![EVENT, 0x0e, 1, 2]);
}

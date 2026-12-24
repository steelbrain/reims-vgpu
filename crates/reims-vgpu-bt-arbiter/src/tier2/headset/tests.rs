use super::{AVDTP, Headset, PAGE_EVERY, SDP, SIGNALLING, element, frame, search, unframe};
use crate::arbiter::Stack;
use crate::hci;
use crate::rig::{Rig, answers, returns};
use crate::tier2::{guest, peers};

/// The file the headset keeps its key in, removed with it.
struct Kept(std::path::PathBuf);

impl Drop for Kept {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The radio of a virtual machine's with the scripted peers on its air, and the guest, which
/// speaks to the headset through the arbiter.
struct Central {
    rig: Rig,
    headset: Headset,
}

impl Central {
    /// `n` rounds of the radio, as its thread does them: the packets the guest gets.
    fn rounds(&mut self, n: u32) -> Vec<Vec<u8>> {
        for _ in 0..n {
            while let Some((handle, packet)) = self.rig.r.data.pop_front() {
                assert!(self.headset.has(handle));
                self.headset.data(&mut self.rig.r, handle, &packet);
            }
            self.rig.tick();
            self.headset.round(&mut self.rig.r);
            self.headset.look(&self.rig.r);
            self.rig.settle();
        }
        self.rig.take_all(Stack::Guest)
    }

    /// Sends a command, which must succeed: what the guest gets within three rounds of the radio.
    fn command(&mut self, opcode: u16, params: &[u8]) -> Vec<Vec<u8>> {
        self.rig.put(Stack::Guest, &guest::command(opcode, params));
        let heard = self.rounds(3);
        let answer = heard
            .iter()
            .find(|p| answers(p) == Some(opcode))
            .unwrap_or_else(|| panic!("no answer to {opcode:#06x}: {heard:02x?}"));
        assert_eq!(returns(answer)[0], 0, "{opcode:#06x}");
        heard
    }

    /// Sends `pdu` on the headset's channel `cid`: what it answers, by the guest's channel.
    fn ask(&mut self, handle: u16, cid: u16, pdu: &[u8]) -> Vec<(u16, Vec<u8>)> {
        let whole = guest::acl(handle, &frame(cid, pdu));
        self.rig.put(Stack::Guest, &whole);
        let heard = self.rounds(3);
        let data = heard.iter().filter(|p| p[0] == hci::ACL);
        data.filter_map(|p| unframe(&p[5..]))
            .map(|(cid, pdu)| (cid, pdu.to_vec()))
            .collect()
    }

    /// Opens a channel of the guest's number `mine` to the service `psm`, configured both ways:
    /// the headset's number of it.
    fn open(&mut self, handle: u16, psm: u16, mine: u16) -> u16 {
        let ([p0, p1], [m0, m1]) = (psm.to_le_bytes(), mine.to_le_bytes());
        let got = self.ask(handle, SIGNALLING, &[0x02, 9, 4, 0, p0, p1, m0, m1]);
        assert_eq!(got.len(), 2, "{got:02x?}");
        let theirs = u16::from_le_bytes([got[0].1[4], got[0].1[5]]);
        let [t0, t1] = theirs.to_le_bytes();
        let taken = vec![0x03, 9, 8, 0, t0, t1, m0, m1, 0, 0, 0, 0];
        assert_eq!(got[0], (SIGNALLING, taken));
        assert_eq!(got[1], (SIGNALLING, vec![0x04, 1, 4, 0, m0, m1, 0, 0]));
        let answered = [0x05, 1, 6, 0, t0, t1, 0, 0, 0, 0];
        assert!(self.ask(handle, SIGNALLING, &answered).is_empty());
        let configure = [0x04, 10, 8, 0, t0, t1, 0, 0, 1, 2, 0xa0, 2];
        let agreed = vec![0x05, 10, 6, 0, m0, m1, 0, 0, 0, 0];
        let got = self.ask(handle, SIGNALLING, &configure);
        assert_eq!(got, [(SIGNALLING, agreed)]);
        theirs
    }
}

/// The parameters of the first event `code` among `heard`.
fn event(heard: &[Vec<u8>], code: u8) -> Vec<u8> {
    let found = heard.iter().find(|p| p[..2] == [hci::EVENT, code]);
    found.unwrap_or_else(|| panic!("no event {code:#04x}: {heard:02x?}"))[3..].to_vec()
}

/// Through the arbiter, a guest links to the headset, has every command a classic link takes
/// answered, with its event where it brings one, pairs with it and encrypts the link, finds its
/// service and opens and starts its stream; and the headset, turned off and on, comes back by the
/// key it kept. The controller answers nothing Unknown on the way.
#[test]
fn a_guest_pairs_the_headset_and_starts_its_stream() {
    let name = format!("rvg-bt-headset-{}", std::process::id());
    let kept = Kept(std::env::temp_dir().join(name));
    let mut rig = Rig::new(peers::machine_caps());
    (rig.r.air.peers, rig.r.air.classic) = peers::named();
    rig.settle();
    // What a host's stack turns on in its adapter.
    assert_eq!(rig.host(0x0c56, &[1]), [0]);
    assert_eq!(rig.host(0x0c7a, &[1]), [0]);
    let mut c = Central {
        rig,
        headset: Headset::new(peers::SINK, kept.0.clone()),
    };
    // The guest's name, by which the arbiter knows whose key a device's is.
    c.rig.a.attach_guest();
    c.rig.put(Stack::Guest, &guest::hello(peers::IDENTITY));
    let events = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x3f];
    c.command(0x0c01, &events);
    c.command(0x0c56, &[1]);
    c.command(0x0c7a, &[1]);
    c.command(0x0c1a, &[2]);
    let mut create = peers::SINK.to_vec();
    create.extend_from_slice(&[0x18, 0xcc, 1, 0, 0, 0, 1]);
    let made = event(&c.command(0x0405, &create), hci::CONNECTION_COMPLETE);
    assert_eq!(made[0], 0);
    let handle = u16::from_le_bytes([made[1], made[2]]);
    let [lo, hi] = handle.to_le_bytes();

    // Each command on the link, its parameters after the handle, and the event it brings.
    let commands: &[(u16, &[u8], Option<u8>)] = &[
        (0x040f, &[0x18, 0xcc], Some(hci::PACKET_TYPE_CHANGED)),
        (0x041b, &[], Some(hci::READ_REMOTE_FEATURES_COMPLETE)),
        (0x041c, &[1], Some(hci::REMOTE_EXTENDED_FEATURES_COMPLETE)),
        (0x041d, &[], Some(hci::READ_REMOTE_VERSION_COMPLETE)),
        (0x041f, &[], Some(hci::CLOCK_OFFSET_COMPLETE)),
        (0x0807, &[0; 18], Some(hci::QOS_SETUP_COMPLETE)),
        (0x0810, &[0; 19], Some(hci::FLOW_SPECIFICATION_COMPLETE)),
        (0x0809, &[], None),
        (0x080c, &[], None),
        (0x080d, &[5, 0], None),
        (0x0811, &[0, 8, 2, 0, 2, 0], None),
        (0x0c27, &[], None),
        (0x0c28, &[0, 0], None),
        (0x0c36, &[], None),
        (0x0c37, &[0, 0x7d], None),
        (0x0c2d, &[0], None),
        (0x1403, &[], None),
        (0x1405, &[], None),
    ];
    for (opcode, more, brings) in commands {
        let params = [&[lo, hi][..], *more].concat();
        let heard = c.command(*opcode, &params);
        if let Some(code) = brings {
            let e = event(&heard, *code);
            assert_eq!(e[..3], [0, lo, hi], "{opcode:#06x}");
        }
    }
    let mut named = peers::SINK.to_vec();
    named.extend_from_slice(&[1, 0, 0, 0]);
    let answered = event(&c.command(0x0419, &named), 0x07);
    assert!(answered[7..].starts_with(peers::HEADSET_NAME));

    // The pairing, with no number to compare, and the encryption.
    let heard = c.command(0x0411, &[lo, hi]);
    assert_eq!(event(&heard, hci::LINK_KEY_REQUEST), peers::SINK);
    let heard = c.command(0x040c, &peers::SINK);
    assert_eq!(event(&heard, hci::IO_CAPABILITY_REQUEST), peers::SINK);
    let io = [&peers::SINK[..], &[1, 0, 5]].concat();
    let heard = c.command(0x042b, &io);
    event(&heard, hci::USER_CONFIRMATION_REQUEST);
    let heard = c.command(0x042c, &peers::SINK);
    let key = event(&heard, hci::LINK_KEY_NOTIFICATION)[6..22].to_vec();
    assert_eq!(event(&heard, 0x06), [0, lo, hi]);
    let told = c.headset.told();
    assert_eq!(told, ["linked", "PAIRED: it holds a new key"]);
    let heard = c.command(0x0413, &[lo, hi, 1]);
    assert_eq!(event(&heard, hci::ENCRYPTION_CHANGE), [0, lo, hi, 2]);
    c.command(0x1408, &[lo, hi]);
    let heard = c.command(0x0c53, &[lo, hi]);
    event(&heard, hci::ENCRYPTION_KEY_REFRESH_COMPLETE);

    // What L2CAP asks first, and a service it has not.
    let features = vec![0x0b, 1, 8, 0, 2, 0, 0, 0, 0x80, 0, 0, 0];
    let got = c.ask(handle, SIGNALLING, &[0x0a, 1, 2, 0, 2, 0]);
    assert_eq!(got, [(SIGNALLING, features)]);
    let refused = vec![0x03, 2, 8, 0, 0, 0, 0x50, 0, 2, 0, 0, 0];
    let got = c.ask(handle, SIGNALLING, &[0x02, 2, 4, 0, 0x17, 0, 0x50, 0]);
    assert_eq!(got, [(SIGNALLING, refused)]);

    // The search for an audio sink gives its protocols.
    let sdp = c.open(handle, SDP, 0x0051);
    let sink = [0x35, 3, 0x19, 0x11, 0x0b, 2, 0];
    let all = [0x35, 5, 0x0a, 0, 0, 0xff, 0xff, 0];
    let ask = [&[0x06, 0, 1, 0, 15][..], &sink, &all].concat();
    let got = c.ask(handle, sdp, &ask);
    assert_eq!((got.len(), got[0].0, got[0].1[0]), (1, 0x0051, 0x07));
    let stream = [0x35, 6, 0x19, 1, 0, 0x09, 0, 0x19];
    assert!(got[0].1.windows(8).any(|w| w == stream), "{got:02x?}");

    // Its stream, from its discovery to its first packet.
    let signalling = c.open(handle, AVDTP, 0x0052);
    let sbc = [0x22, 0x02, 1, 0, 7, 6, 0, 0, 0xff, 0xff, 2, 53];
    let chosen = [0x30, 0x03, 4, 4, 1, 0, 7, 6, 0, 0, 0x21, 0x15, 2, 53];
    let steps: [(&[u8], &[u8]); 5] = [
        (&[0x10, 0x01], &[0x12, 0x01, 0x04, 0x08]),
        (&[0x20, 0x02, 0x04], &sbc),
        (&chosen, &[0x32, 0x03]),
        (&[0x40, 0x06, 0x04], &[0x42, 0x06]),
        (&[0x50, 0x3f], &[0x51, 0x3f]),
    ];
    for (asked, answer) in steps {
        let got = c.ask(handle, signalling, asked);
        assert_eq!(got, [(0x0052, answer.to_vec())]);
    }
    let media = c.open(handle, AVDTP, 0x0053);
    let got = c.ask(handle, signalling, &[0x60, 0x07, 0x04]);
    assert_eq!(got, [(0x0052, vec![0x62, 0x07])]);
    assert!(c.ask(handle, media, &[0x80; 600]).is_empty());
    assert_eq!(c.headset.media, 1);
    assert!(c.rig.r.unknown.is_empty(), "{:04x?}", c.rig.r.unknown);
    assert!(c.rig.r.violations.is_empty(), "{:?}", c.rig.r.violations);

    // Off and on: it pages the guest, which has its key.
    c.rig.r.peer_disconnects(handle);
    event(&c.rounds(1), hci::DISCONNECTION_COMPLETE);
    c.headset = Headset::new(peers::SINK, kept.0.clone());
    let heard = c.rounds(PAGE_EVERY + 2);
    assert_eq!(c.headset.told(), ["it pages its host"]);
    let asked = event(&heard, hci::CONNECTION_REQUEST);
    assert_eq!(asked[..6], peers::SINK);
    let accept = [&peers::SINK[..], &[1]].concat();
    let heard = c.command(0x0409, &accept);
    let made = event(&heard, hci::CONNECTION_COMPLETE);
    let handle = u16::from_le_bytes([made[1], made[2]]);
    // It asks for the key, turns encryption on and opens its stream's signalling, which the
    // guest then speaks on.
    assert_eq!(event(&heard, hci::LINK_KEY_REQUEST), peers::SINK);
    let reply = [&peers::SINK[..], &key].concat();
    let heard = c.command(0x040b, &reply);
    let on = [0, made[1], made[2], 1];
    assert_eq!(event(&heard, hci::ENCRYPTION_CHANGE), on);
    let asks = frame(SIGNALLING, &[0x02, 1, 4, 0, 0x19, 0, 0x40, 0]);
    assert!(heard.iter().any(|p| p.ends_with(&asks)), "{heard:02x?}");
    let taken = [0x03, 1, 8, 0, 0x60, 0, 0x40, 0, 0, 0, 0, 0];
    let got = c.ask(handle, SIGNALLING, &taken);
    assert_eq!(got, [(SIGNALLING, vec![0x04, 2, 4, 0, 0x60, 0, 0, 0])]);
    let got = c.ask(handle, 0x0040, &[0x10, 0x01]);
    assert_eq!(got, [(0x0060, vec![0x12, 0x01, 0x04, 0x08])]);
    let told = c.headset.told();
    let steps = [
        "linked",
        "THE HOST HAS ITS KEY",
        "the host takes its signalling",
    ];
    assert_eq!(told[..3], steps);
}

/// A search's answer longer than the host takes comes in parts, each asked for with the state the
/// last one gave, and the parts are the whole answer.
#[test]
fn a_long_service_answer_comes_in_parts() {
    let ask = |most: u8, state: &[u8]| {
        let mut p = vec![0x35, 3, 0x19, 0x10, 0x02, 0, most];
        p.extend_from_slice(&[0x35, 5, 0x0a, 0, 0, 0xff, 0xff]);
        p.push(u8::try_from(state.len()).unwrap());
        p.extend_from_slice(state);
        let mut out = vec![0x06, 0, 7, 0, u8::try_from(p.len()).unwrap()];
        out.extend_from_slice(&p);
        let got = search(&out).unwrap();
        assert_eq!(got[..3], [0x07, 0, 7]);
        let len = usize::from(u16::from_be_bytes([got[5], got[6]]));
        let (part, state) = got[7..].split_at(len);
        assert_eq!(state.len(), usize::from(state[0]) + 1);
        (part.to_vec(), state[1..].to_vec())
    };
    let (whole, _) = ask(0xff, &[]);
    let (mut parts, mut state) = ask(40, &[]);
    assert!(!state.is_empty());
    while !state.is_empty() {
        let (part, next) = ask(40, &state);
        assert!(part.len() <= 40);
        parts.extend_from_slice(&part);
        state = next;
    }
    assert!(parts.starts_with(&whole));
    // Both records, each a sequence, in one.
    let (_, lists, after) = element(&parts).unwrap();
    let (_, _, second) = element(lists).unwrap();
    let (_, _, end) = element(second).unwrap();
    assert!(after.is_empty() && end.is_empty());
    assert_eq!(search(&[0x01, 0, 1, 0, 2, 0, 3]), None);
}

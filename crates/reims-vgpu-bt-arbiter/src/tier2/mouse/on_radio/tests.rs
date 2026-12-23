use super::{OnRadio, Soft};
use crate::arbiter::Stack;
use crate::hci;
use crate::rig::{Rig, event};
use crate::tier2::mouse::{
    ATT, Block, Chip, Pairing, REPORT_MAP, SECURITY, SIGNALLING, blocks, frame, unframe, xor,
};
use crate::tier2::{guest, peers};

/// The radio of a virtual machine's with the scripted peers on its air and their mouse, and the
/// central's host, a guest that speaks to it through the arbiter and asks for the events macOS
/// asks for.
struct Central {
    rig: Rig,
    mouse: OnRadio,
}

impl Central {
    fn new(kept: &Kept) -> Central {
        let mut rig = Rig::new(peers::machine_caps());
        (rig.r.air.peers, rig.r.air.classic) = peers::named();
        rig.settle();
        let events = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x3f];
        assert_eq!(rig.send(Stack::Guest, 0x0c01, &events), [0]);
        assert_eq!(rig.send(Stack::Guest, 0x2001, &guest::LE_MASK), [0]);
        rig.take_all(Stack::Guest);
        Central {
            rig,
            mouse: OnRadio::new(peers::MOUSE, kept.0.clone()),
        }
    }

    /// `n` rounds of the radio, as its thread does them: the packets the guest gets.
    fn rounds(&mut self, n: u32) -> Vec<Vec<u8>> {
        for _ in 0..n {
            while let Some((handle, packet)) = self.rig.r.data.pop_front() {
                assert!(self.mouse.has(handle));
                self.mouse.data(&mut self.rig.r, handle, &packet);
            }
            self.mouse.encrypt(&mut self.rig.r);
            self.rig.tick();
            self.mouse.round(&mut self.rig.r);
            self.mouse.look(&mut self.rig.r);
            self.rig.settle();
        }
        self.rig.take_all(Stack::Guest)
    }

    fn command(&mut self, opcode: u16, params: &[u8]) -> Vec<Vec<u8>> {
        self.rig.put(Stack::Guest, &guest::command(opcode, params));
        self.rounds(1)
    }

    /// Links to the mouse: the link's handle.
    fn link(&mut self) -> u16 {
        let mut p = vec![0x60, 0, 0x60, 0, 0, 1];
        p.extend_from_slice(&peers::MOUSE);
        p.push(0);
        p.extend_from_slice(&[0x18, 0, 0x28, 0, 0, 0, 0x48, 0, 0, 0, 0, 0]);
        let heard = self.command(0x200d, &p);
        let handle = *self.rig.r.links.keys().next().unwrap();
        let [lo, hi] = handle.to_le_bytes();
        let linked = [hci::EVENT, hci::LE_META, 19, 0x01, 0, lo, hi, 0];
        assert!(heard.iter().any(|p| p.starts_with(&linked)), "{heard:02x?}");
        handle
    }

    /// Sends `pdu` on channel `cid`: the PDUs the mouse answers there.
    fn ask(&mut self, handle: u16, cid: u16, pdu: &[u8]) -> Vec<Vec<u8>> {
        let whole = guest::acl(handle, &frame(cid, pdu));
        self.rig.put(Stack::Guest, &whole);
        let heard = self.rounds(1);
        let [lo, hi] = handle.to_le_bytes();
        let done = event(hci::NUMBER_OF_COMPLETED_PACKETS, &[1, lo, hi, 1, 0]);
        assert!(heard.contains(&done), "its room comes back: {heard:02x?}");
        on(cid, &heard)
    }

    /// Has the link encrypted with `key`: the PDUs of the security manager's that come after, and
    /// the Encryption Change's status.
    fn encrypt(&mut self, handle: u16, name: [u8; 10], key: Block) -> (u8, Vec<Vec<u8>>) {
        let params = [&handle.to_le_bytes()[..], &name, &key].concat();
        let got = self.command(0x2019, &params);
        let change = got
            .iter()
            .position(|p| p[..2] == [hci::EVENT, hci::ENCRYPTION_CHANGE])
            .unwrap();
        (got[change][3], on(SECURITY, &got[change..]))
    }
}

/// The file the mouse keeps its pairing in, removed with it.
struct Kept(std::path::PathBuf);

impl Drop for Kept {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The PDUs on channel `cid` among `packets`.
fn on(cid: u16, packets: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let data = packets.iter().filter(|p| p[0] == hci::ACL);
    data.filter_map(|p| unframe(&p[5..]))
        .filter(|(c, _)| *c == cid)
        .map(|(_, pdu)| pdu.to_vec())
        .collect()
}

/// Through the arbiter, with macOS's event masks, a central finds the mouse, hears its version and
/// features, pairs with it under the controller's public address, reads what a mouse is, gets the
/// reports it asks for, and comes back by the key; with another key the link is not encrypted.
/// Between its links the mouse advertises, and it knows the key after its radio's end too.
///
/// Every event the central waits for comes, as each step takes it. Of what the mouse has, the
/// central's own adapter has no feature whose events it would wait for in vain.
#[test]
fn a_central_pairs_the_mouse_over_the_radio() {
    let name = format!("rvg-bt-mouse-{}", std::process::id());
    let kept = Kept(std::env::temp_dir().join(name));
    let mut c = Central::new(&kept);
    c.rounds(1);
    let handle = c.link();
    let [lo, hi] = handle.to_le_bytes();
    let version = c.command(0x041d, &[lo, hi]);
    let heard = [hci::EVENT, hci::READ_REMOTE_VERSION_COMPLETE, 8, 0, lo, hi];
    assert!(
        version.iter().any(|p| p.starts_with(&heard)),
        "{version:02x?}"
    );
    let features = c.command(0x2016, &[lo, hi]);
    let heard = event(hci::LE_META, &[0x04, 0, lo, hi, 0x61, 0, 0, 0, 0, 0, 0, 0]);
    assert!(features.contains(&heard), "{features:02x?}");
    let own = c.rig.send(Stack::Guest, 0x2003, &[]);
    assert_eq!(own[1] & 0x61, 0x41, "encryption and privacy alone in both");
    let advertises = |c: &Central| {
        let mouse = c.rig.r.air.peers.iter().find(|p| p.keyed).unwrap();
        mouse.advertising
    };
    assert!(!advertises(&c));
    assert_eq!(c.mouse.told(), ["the mouse is linked"]);
    assert_eq!(c.ask(handle, ATT, &[0x02, 0xf7, 0]), [[0x03, 23, 0]]);
    // The same request in two packets, as a stack may send any frame.
    let whole = frame(ATT, &[0x02, 0xf7, 0]);
    c.rig.put(Stack::Guest, &guest::acl(handle, &whole[..5]));
    let rest = [&[hci::ACL, lo, hi | 0x10, 2, 0][..], &whole[5..]].concat();
    c.rig.put(Stack::Guest, &rest);
    assert_eq!(on(ATT, &c.rounds(1)), [[0x03, 23, 0]]);
    let barred = c.ask(handle, ATT, &[0x08, 1, 0, 0xff, 0xff, 0x4b, 0x2a]);
    assert_eq!(
        (barred[0][0], barred[0][4]),
        (0x01, 0x05),
        "before it pairs"
    );
    let update = c.ask(
        handle,
        SIGNALLING,
        &[0x12, 7, 8, 0, 6, 0, 6, 0, 0, 0, 72, 0],
    );
    assert_eq!(update, [[0x01, 7, 2, 0, 0, 0]]);
    let request = [0x01, 0x04, 0, 0x01, 16, 0x03, 0x03];
    let response = c.ask(handle, SECURITY, &request).remove(0);
    let p = Pairing {
        request,
        response: response.try_into().unwrap(),
        ..Pairing::default()
    };
    let (first, second) = blocks(&p, (0, peers::R_PUBLIC), (1, peers::MOUSE));
    let check = |random: Block| {
        let once = Soft.encrypt(&[0; 16], &xor(random, first)).unwrap();
        Soft.encrypt(&[0; 16], &xor(once, second)).unwrap()
    };
    let mine = [7; 16];
    let confirm = [&[0x03][..], &check(mine)].concat();
    let theirs = c.ask(handle, SECURITY, &confirm).remove(0);
    let random = c.ask(handle, SECURITY, &[&[0x04][..], &mine].concat());
    let random: Block = random[0][1..].try_into().unwrap();
    assert_eq!(theirs[1..], check(random));
    let text: Block = [&mine[..8], &random[..8]].concat().try_into().unwrap();
    let short = Soft.encrypt(&[0; 16], &text).unwrap();
    let (status, keys) = c.encrypt(handle, [0; 10], short);
    assert_eq!((status, keys.len()), (0, 2));
    let long: Block = keys[0][1..].try_into().unwrap();
    let (ediv, rand) = keys[1][1..].split_at(2);
    let name: [u8; 10] = [rand, ediv].concat().try_into().unwrap();
    let told = c.mouse.told();
    assert_eq!(told.last().unwrap(), "PAIRED", "{told:?}");
    // What the mouse is: its report map, whole, in the reads a central makes for its length.
    let map = c.ask(handle, ATT, &[0x08, 1, 0, 0xff, 0xff, 0x4b, 0x2a]);
    let [map_lo, map_hi] = [map[0][2], map[0][3]];
    let mut whole = Vec::new();
    loop {
        let at = u8::try_from(whole.len()).unwrap();
        let part = c.ask(handle, ATT, &[0x0c, map_lo, map_hi, at, 0]).remove(0);
        assert_eq!(part[0], 0x0d);
        whole.extend_from_slice(&part[1..]);
        if part.len() < 23 {
            break;
        }
    }
    assert_eq!(whole, REPORT_MAP);
    // A packet of the peer's as long as the central's LE buffers, more than one packet on the air
    // carries on such a link, comes whole.
    let longest = frame(ATT, &[0x1b; 247]);
    assert!(c.rig.r.peer_sends(handle, &longest));
    assert_eq!(on(ATT, &c.rounds(1)), [[0x1b; 247]]);
    // The report's configuration is the attribute after the report.
    let find = c.ask(handle, ATT, &[0x08, 1, 0, 0xff, 0xff, 0x4d, 0x2a]);
    let [lo, hi] = (u16::from_le_bytes([find[0][2], find[0][3]]) + 1).to_le_bytes();
    assert_eq!(on(ATT, &c.rounds(1001)), Vec::<Vec<u8>>::new());
    // The answer comes first; a movement due in the same round comes after it.
    let asked = c.ask(handle, ATT, &[0x12, lo, hi, 1, 0]);
    assert_eq!(asked[0], [0x13]);
    assert!(asked[1..].iter().all(|p| p[0] == 0x1b), "{asked:02x?}");
    let before = u32::try_from(asked.len()).unwrap() - 1;
    assert_eq!(c.mouse.moves, before);
    assert_eq!(on(ATT, &c.rounds(1000)).len(), 40);
    assert_eq!(c.mouse.moves, before + 40);
    assert!(c.rig.r.violations.is_empty(), "{:?}", c.rig.r.violations);
    let [lo, hi] = handle.to_le_bytes();
    c.command(0x0406, &[lo, hi, 0x13]);
    c.rounds(1);
    assert!(advertises(&c));
    c.mouse.told();
    let mut c = Central::new(&kept);
    let handle = c.link();
    assert_eq!(c.encrypt(handle, name, [9; 16]), (0x06, vec![]));
    assert_eq!(c.encrypt(handle, name, long), (0, vec![]));
    assert_eq!(on(ATT, &c.rounds(1000)).len(), 40, "still asked for");
}

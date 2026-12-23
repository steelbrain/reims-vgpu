use super::{OnRadio, Soft};
use crate::hci;
use crate::tier2::mouse::{
    ATT, Block, Chip, Pairing, SECURITY, SIGNALLING, blocks, frame, unframe, xor,
};
use crate::tier2::{guest, peers};
use crate::virt::Virt;

/// The controller with the scripted peers on its air, their mouse, and the central's host, which
/// speaks to the controller itself.
struct Central {
    virt: Virt,
    mouse: OnRadio,
}

impl Central {
    fn new(kept: &Kept) -> Central {
        let mut virt = Virt::new(peers::caps());
        (virt.air.peers, virt.air.classic) = peers::named();
        Central {
            virt,
            mouse: OnRadio::new(peers::MOUSE, kept.0.clone()),
        }
    }

    /// `n` rounds of the radio, as its thread does them: the packets the host gets.
    fn rounds(&mut self, n: u32) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for _ in 0..n {
            while let Some((handle, whole)) = self.virt.data.pop_front() {
                assert!(self.mouse.has(handle));
                self.mouse.data(&mut self.virt, handle, &whole);
            }
            self.mouse.encrypt(&mut self.virt);
            self.virt.tick();
            self.mouse.round(&mut self.virt);
            self.mouse.look(&mut self.virt);
            out.extend(std::iter::from_fn(|| self.virt.next_packet()));
        }
        out
    }

    fn command(&mut self, opcode: u16, params: &[u8]) -> Vec<Vec<u8>> {
        self.virt.input(&guest::command(opcode, params));
        self.rounds(1)
    }

    /// Links to the mouse: the link's handle.
    fn link(&mut self) -> u16 {
        let mut p = vec![0x60, 0, 0x60, 0, 0, 1];
        p.extend_from_slice(&peers::MOUSE);
        p.push(0);
        p.extend_from_slice(&[0x18, 0, 0x28, 0, 0, 0, 0x48, 0, 0, 0, 0, 0]);
        self.command(0x200d, &p);
        *self.virt.links.keys().next().unwrap()
    }

    /// Sends `pdu` on channel `cid`: the PDUs the mouse answers there.
    fn ask(&mut self, handle: u16, cid: u16, pdu: &[u8]) -> Vec<Vec<u8>> {
        self.virt.input(&guest::acl(handle, &frame(cid, pdu)));
        on(cid, &self.rounds(1))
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

/// A central finds the mouse, pairs with it under the controller's public address, gets the
/// reports it asks for, and comes back by the key; with another key the link is not encrypted.
/// Between its links the mouse advertises, and it knows the key after its radio's end too.
#[test]
fn a_central_pairs_the_mouse_over_the_radio() {
    let name = format!("rvg-bt-mouse-{}", std::process::id());
    let kept = Kept(std::env::temp_dir().join(name));
    let mut c = Central::new(&kept);
    c.rounds(1);
    let handle = c.link();
    let advertises = |c: &Central| {
        let mouse = c.virt.air.peers.iter().find(|p| p.keyed).unwrap();
        mouse.advertising
    };
    assert!(!advertises(&c));
    assert_eq!(c.mouse.told(), ["the mouse is linked"]);
    assert_eq!(c.ask(handle, ATT, &[0x02, 0xf7, 0]), [[0x03, 23, 0]]);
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
    // The report's configuration is the attribute after the report.
    let find = c.ask(handle, ATT, &[0x08, 1, 0, 0xff, 0xff, 0x4d, 0x2a]);
    let [lo, hi] = (u16::from_le_bytes([find[0][2], find[0][3]]) + 1).to_le_bytes();
    assert_eq!(on(ATT, &c.rounds(1001)), Vec::<Vec<u8>>::new());
    assert_eq!(c.ask(handle, ATT, &[0x12, lo, hi, 1, 0]), [[0x13]]);
    let moved = on(ATT, &c.rounds(1000));
    assert_eq!(moved.len(), 40);
    assert_eq!(c.mouse.moves, 40);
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

use super::{
    ATT, Block, Chip, MTU, Mouse, NAME, Pairing, REPORT_MAP, advertising, blocks, frame, movement,
    unframe, xor,
};

const MOUSE: [u8; 6] = [1, 2, 3, 4, 5, 0xc6];
const CENTRAL: [u8; 6] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66];

/// A cipher that mixes a key and a text, no more; its random blocks count up.
struct Toy(u8);

impl Chip for Toy {
    fn encrypt(&mut self, key: &Block, text: &Block) -> Result<Block, String> {
        let mut out = *text;
        let mut last = 0x5a_u8;
        for _ in 0..3 {
            for (x, k) in out.iter_mut().zip(key) {
                last = (*x ^ k ^ last).rotate_left(3).wrapping_mul(29);
                *x = last;
            }
        }
        Ok(out)
    }

    fn random(&mut self) -> Result<Block, String> {
        self.0 += 1;
        Ok([self.0; 16])
    }
}

/// The attribute values the mouse gives to a read, whole.
fn value(m: &mut Mouse, handle: u16) -> Result<Vec<u8>, u8> {
    let [lo, hi] = handle.to_le_bytes();
    let mut out = Vec::new();
    loop {
        let [at, up] = u16::try_from(out.len()).unwrap().to_le_bytes();
        let got = m.attribute(&[0x0c, lo, hi, at, up]).unwrap();
        if got[0] == 0x01 {
            return Err(got[4]);
        }
        assert_eq!(got[0], 0x0d);
        out.extend_from_slice(&got[1..]);
        if got.len() < MTU {
            return Ok(out);
        }
    }
}

/// Every item `op` finds from handle 1 on, of `size` bytes each, as a central walks a table.
fn walk(m: &mut Mouse, op: u8, what: &[u8], next: usize) -> Vec<Vec<u8>> {
    let mut found = Vec::new();
    let mut from = 1u16;
    loop {
        let [lo, hi] = from.to_le_bytes();
        let got = m
            .attribute(&[&[op, lo, hi, 0xff, 0xff][..], what].concat())
            .unwrap();
        if got[0] == 0x01 {
            assert_eq!(got[4], super::NOT_FOUND);
            return found;
        }
        assert!(got.len() <= MTU, "{got:02x?}");
        let size = match op {
            0x04 => 4,
            _ => usize::from(got[1]),
        };
        for item in got[2..].chunks(size) {
            found.push(item.to_vec());
            from = u16::from_le_bytes([item[next], item[next + 1]]) + 1;
        }
    }
}

/// The specification's own example of c1's blocks (volume 3, part H, 2.2.3).
#[test]
fn the_check_values_blocks_are_the_specifications() {
    let p = Pairing {
        request: [0x01, 0x01, 0x00, 0x00, 0x10, 0x07, 0x07],
        response: [0x02, 0x03, 0x00, 0x00, 0x08, 0x00, 0x05],
        ..Pairing::default()
    };
    let central = (1, [0xa6, 0xa5, 0xa4, 0xa3, 0xa2, 0xa1]);
    let peripheral = (0, [0xb6, 0xb5, 0xb4, 0xb3, 0xb2, 0xb1]);
    let (first, second) = blocks(&p, central, peripheral);
    let want = 0x0500_0800_0003_0207_0710_0000_0101_0001_u128;
    assert_eq!(u128::from_le_bytes(first), want);
    let want = 0x0000_0000_a1a2_a3a4_a5a6_b1b2_b3b4_b5b6_u128;
    assert_eq!(u128::from_le_bytes(second), want);
}

/// A central's part of a pairing whose host knows its address as `kind` and [`CENTRAL`]: what
/// the mouse answers its random number with.
fn pair(m: &mut Mouse, chip: &mut Toy, kind: u8) -> Vec<u8> {
    let request = [0x01, 0x04, 0, 0x01, 16, 0x03, 0x03];
    let response = m.pair(&request, chip).unwrap().remove(0);
    assert_eq!(response, [0x02, 3, 0, 1, 16, 0x02, 0x01]);
    let p = Pairing {
        request,
        response: response.try_into().unwrap(),
        ..Pairing::default()
    };
    let mine = [7; 16];
    let (first, second) = blocks(&p, (kind, CENTRAL), (1, MOUSE));
    let mut check = |random| {
        let once = chip.encrypt(&[0; 16], &xor(random, first)).unwrap();
        chip.encrypt(&[0; 16], &xor(once, second)).unwrap()
    };
    let ours = check(mine);
    let theirs = m
        .pair(&[&[0x03][..], &ours].concat(), chip)
        .unwrap()
        .remove(0);
    let answer = m
        .pair(&[&[0x04][..], &mine].concat(), chip)
        .unwrap()
        .remove(0);
    if answer[0] == 0x04 {
        let random: Block = answer[1..].try_into().unwrap();
        let mut check = |random| {
            let once = chip.encrypt(&[0; 16], &xor(random, first)).unwrap();
            chip.encrypt(&[0; 16], &xor(once, second)).unwrap()
        };
        assert_eq!(theirs[1..], check(random), "the mouse's own check value");
    }
    answer
}

/// A central pairs, reads the report map and asks for reports, which none can before; and a
/// later link is encrypted by the key the pairing told, the reports still asked for.
#[test]
fn a_central_pairs_and_comes_back_by_the_key() {
    let (mut m, mut chip) = (Mouse::new(MOUSE), Toy(0));
    m.linked(0, CENTRAL);
    let (report, configuration) = (m.report, m.configuration);
    assert_eq!(value(&mut m, report), Err(super::NOT_AUTHENTICATED));
    let [lo, hi] = configuration.to_le_bytes();
    let ask = [0x12, lo, hi, 1, 0];
    assert_eq!(m.attribute(&ask), Some(vec![0x01, 0x12, lo, hi, 0x05]));
    assert_eq!(pair(&mut m, &mut chip, 0)[0], 0x04);
    assert_eq!(m.moved((4, 2)), None);
    let short = m.key([0; 10]).unwrap();
    assert_eq!(m.key([9; 10]), None);
    let keys = m.encrypted(&mut chip).unwrap();
    assert_eq!((keys[0][0], keys[1][0]), (0x06, 0x07));
    let long: Block = keys[0][1..].try_into().unwrap();
    assert_ne!(long, short);
    let (ediv, rand) = keys[1][1..].split_at(2);
    let name: [u8; 10] = [rand, ediv].concat().try_into().unwrap();
    assert_eq!(m.attribute(&ask), Some(vec![0x13]));
    let moved = m.moved((4, -2)).unwrap();
    let [at, up] = report.to_le_bytes();
    assert_eq!(moved, frame(ATT, &[0x1b, at, up, 0, 4, 0xfe, 0]));
    // The link ends, and the central comes back.
    m.linked(0, CENTRAL);
    assert_eq!(m.moved((4, 2)), None, "not encrypted yet");
    assert_eq!(value(&mut m, report), Err(super::NOT_ENCRYPTED));
    assert_eq!(m.key([0; 10]), None);
    assert_eq!(m.key(name), Some(long));
    assert!(m.encrypted(&mut chip).unwrap().is_empty());
    assert!(m.moved((4, 2)).is_some());
}

/// A central that is on the air under a type of address its host does not know as its own does
/// not pair, and the mouse says why.
#[test]
fn a_central_under_another_address_does_not_pair() {
    let (mut m, mut chip) = (Mouse::new(MOUSE), Toy(0));
    m.linked(1, CENTRAL);
    assert_eq!(pair(&mut m, &mut chip, 0), [0x05, 0x04]);
    let told = m.told.last().unwrap();
    assert!(told.contains("the same one of the other type"), "{told}");
    assert!(!m.paired() && m.key([0; 10]).is_none());
}

/// A central's discovery finds the five services, each characteristic and descriptor, and reads
/// the report map whole once the link is encrypted.
#[test]
fn a_central_discovers_the_mouse() {
    let mut m = Mouse::new(MOUSE);
    m.linked(0, CENTRAL);
    let services = walk(&mut m, 0x10, &[0x00, 0x28], 2);
    let uuids: Vec<u16> = services
        .iter()
        .map(|s| u16::from_le_bytes([s[4], s[5]]))
        .collect();
    assert_eq!(uuids, [0x1800, 0x1801, 0x180a, 0x180f, 0x1812]);
    let hid = &services[4];
    let by_value = m.attribute(&[0x06, 1, 0, 0xff, 0xff, 0x00, 0x28, 0x12, 0x18]);
    assert_eq!(by_value, Some([&[0x07][..], &hid[..4]].concat()));
    let all = walk(&mut m, 0x04, &[], 0);
    assert_eq!(all.len(), m.table.0.len());
    let characteristics = walk(&mut m, 0x08, &[0x03, 0x28], 0);
    let kinds: Vec<u16> = characteristics
        .iter()
        .map(|c| u16::from_le_bytes([c[5], c[6]]))
        .collect();
    let want = [
        0x2a00, 0x2a01, 0x2a50, 0x2a19, 0x2a4e, 0x2a4a, 0x2a4c, 0x2a4b, 0x2a4d,
    ];
    assert_eq!(kinds, want);
    let at = |i: usize| u16::from_le_bytes([characteristics[i][3], characteristics[i][4]]);
    assert_eq!(value(&mut m, at(0)).unwrap(), NAME);
    assert_eq!(value(&mut m, at(7)), Err(super::NOT_AUTHENTICATED));
    m.encrypted = true;
    assert_eq!(value(&mut m, at(7)).unwrap(), REPORT_MAP);
    assert_eq!(m.attribute(&[0x02, 0xf7, 0]), Some(vec![0x03, 23, 0]));
    assert_eq!(m.attribute(&[0x0e, 1, 0]), Some(vec![0x01, 0x0e, 1, 0, 6]));
    assert_eq!(m.attribute(&[0x1e]), None);
}

/// The advertising data fits its PDU and is made of whole elements; the movements come back to
/// where they began.
#[test]
fn the_mouse_advertises_and_moves() {
    let data = advertising();
    assert_eq!(data.len(), 32);
    let mut rest = &data[1..=usize::from(data[0])];
    while let Some((&len, tail)) = rest.split_first() {
        rest = &tail[usize::from(len)..];
    }
    let moves: Vec<(i8, i8)> = (0..100).filter_map(movement).collect();
    assert_eq!(moves.len(), 40);
    let far = |f: fn(&(i8, i8)) -> i8| moves.iter().map(|m| i32::from(f(m))).sum::<i32>();
    assert_eq!((far(|m| m.0), far(|m| m.1)), (0, 0));
    assert_eq!(unframe(&frame(ATT, &[1, 2])), Some((ATT, &[1, 2][..])));
    assert_eq!(unframe(&[9, 0, 4, 0, 1]), None);
}

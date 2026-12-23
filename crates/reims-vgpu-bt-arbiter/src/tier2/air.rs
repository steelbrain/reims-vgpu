//! Tier 3's plain parts: the arbiter over a real adapter, with the adapter of a second machine
//! as the devices around it. The Linux side is `tier2::linux::air`, and the devices' is
//! `tier2::linux::peer`.
//!
//! The two sides know each other by a [`Token`] of the run's own, never by an adapter's address:
//! the host's device advertises under a random address made from it, and the guest's device
//! answers inquiries on an access code of its own ([`IAC`]) with the token in its answer. So
//! neither side takes a stranger's device for its own, and no address needs telling or printing.

use super::peers;
use crate::hci::{self, Event, u8_at, u16_at};

/// The inquiry access code the guest's device answers, 0x9E8B2A, as an Inquiry's parameters
/// begin: a reserved one (Assigned Numbers: 0x9E8B00 to 0x9E8B3F), so a phone's or a computer's
/// search, which uses the general one, does not find it, and its own finds nothing else.
pub const IAC: [u8; 3] = [0x2a, 0x8b, 0x9e];

/// The L2CAP channel the numbered frames on the BR/EDR link name.
const CHANNEL: u16 = 0x0040;

/// A link key.
pub type Key = [u8; 16];

/// The run's own number, from which each side knows the other's devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token([u8; 8]);

impl Token {
    /// The token `text` gives in 16 hex digits.
    pub fn parse(text: &str) -> Option<Token> {
        if text.len() != 16 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let n = u64::from_str_radix(text, 16).ok()?;
        Some(Token(n.to_le_bytes()))
    }

    /// The host's device's LE address: a static random one, its two top bits set.
    pub fn address(self) -> [u8; 6] {
        let [a, b, c, d, e, f, _, _] = self.0;
        [a, b, c, d, e, f | 0xc0]
    }

    /// The guest's mouse's LE address: another static random one.
    pub fn mouse(self) -> [u8; 6] {
        let [a, b, c, d, _, _, g, h] = self.0;
        [h, g, d, c, b, a | 0xc0]
    }

    /// Write Extended Inquiry Response's parameters, the token as manufacturer data of the
    /// company number kept for tests (0xFFFF).
    pub fn eir(self) -> Vec<u8> {
        let mut p = vec![0, 11, 0xff, 0xff, 0xff];
        p.extend_from_slice(&self.0);
        p.resize(241, 0);
        p
    }

    /// Whether the extended inquiry response `eir` carries the token.
    fn in_eir(self, eir: &[u8]) -> bool {
        let mut rest = eir;
        while let Some((&len, tail)) = rest.split_first() {
            let len = usize::from(len);
            let Some(element) = tail.get(..len) else {
                return false;
            };
            if len == 0 {
                return false;
            }
            if element.strip_prefix(&[0xff, 0xff, 0xff]) == Some(self.0.as_slice()) {
                return true;
            }
            rest = tail.get(len..).unwrap_or(&[]);
        }
        false
    }

    /// The numbered frame `seq` for the BR/EDR link: 16 bytes in all, which the smallest packet
    /// carries whole, so no controller cuts it in two.
    pub fn frame(self, seq: u32) -> Vec<u8> {
        let mut f = vec![12, 0];
        f.extend_from_slice(&CHANNEL.to_le_bytes());
        f.extend_from_slice(&self.0);
        f.extend_from_slice(&seq.to_le_bytes());
        f
    }

    /// The number of a frame of this run's.
    pub fn number(self, frame: &[u8]) -> Option<u32> {
        let seq = frame.get(12..16)?.try_into().ok()?;
        let n = u32::from_le_bytes(seq);
        (frame == self.frame(n)).then_some(n)
    }
}

/// The guest's device as an inquiry found it: what a create to it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    /// Its address.
    pub peer: [u8; 6],
    /// Its page scan repetition mode.
    repetition: u8,
    /// Its clock offset.
    clock: u16,
}

impl Found {
    /// The device in `event`, where that is an Extended Inquiry Result (volume 4, part E,
    /// 7.7.38) carrying `token`.
    pub fn read(event: &Event, token: Token) -> Option<Found> {
        let p = &event.params;
        if event.code != 0x2f || !token.in_eir(p.get(15..)?) {
            return None;
        }
        Some(Found {
            peer: hci::peer_at(p, 1),
            repetition: u8_at(p, 7),
            clock: u16_at(p, 12),
        })
    }

    /// Create Connection's parameters to it: every basic-rate packet, its clock offset valid, no
    /// role switch.
    pub fn create(&self) -> Vec<u8> {
        let mut p = self.peer.to_vec();
        p.extend_from_slice(&[0x18, 0xcc, self.repetition, 0]);
        p.extend_from_slice(&(self.clock | 0x8000).to_le_bytes());
        p.push(0);
        p
    }
}

/// The link key a Link Key Notification gives.
pub fn new_key(event: &Event) -> Option<Key> {
    if event.code != hci::LINK_KEY_NOTIFICATION {
        return None;
    }
    event.params.get(6..22)?.try_into().ok()
}

/// What a side answers `event` with while it links and pairs, as a device with no screen and no
/// keys does: its key where it has one, else a pairing it accepts without a number shown. A side
/// that takes links (`takes`) accepts a BR/EDR data link asked of it; no side takes a voice link.
pub fn reply(event: &Event, key: Option<&Key>, takes: bool) -> Option<(u16, Vec<u8>)> {
    let mut p = hci::peer_at(&event.params, 0).to_vec();
    let opcode = match event.code {
        hci::CONNECTION_REQUEST if takes && u8_at(&event.params, 9) == 1 => {
            // It stays the link's peripheral.
            p.push(1);
            0x0409
        }
        hci::CONNECTION_REQUEST => {
            p.push(0x0d);
            0x040a
        }
        hci::LINK_KEY_REQUEST => match key {
            Some(key) => {
                p.extend_from_slice(key);
                0x040b
            }
            None => 0x040c,
        },
        hci::PIN_CODE_REQUEST => 0x040e,
        hci::IO_CAPABILITY_REQUEST => {
            // No input and no output, no out-of-band data, bonding without a check of the other.
            p.extend_from_slice(&[3, 0, 2]);
            0x042b
        }
        hci::USER_CONFIRMATION_REQUEST => 0x042c,
        _ => return None,
    };
    Some((opcode, p))
}

/// The H4 bytes of ACL data on link `handle` carrying `frame`, one packet that starts it and is
/// never flushed: the one start LE and BR/EDR links both take (volume 4, part E, 5.4.2).
pub fn acl(handle: u16, frame: &[u8]) -> Vec<u8> {
    let len = u16::try_from(frame.len()).unwrap_or(u16::MAX);
    let mut out = vec![hci::ACL];
    out.extend_from_slice(&handle.to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(frame);
    out
}

/// The number of one of the host's device's reports, an ATT PDU as the kernel's ATT socket gives
/// it.
pub fn report_number(pdu: &[u8]) -> Option<u32> {
    peers::numbered(&peers::frame(pdu), peers::NOTIFY, peers::REPORT_HANDLE)
}

/// The host's device's reports over a stretch of time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reports {
    /// How many came.
    pub came: usize,
    /// How many numbers between the first and the last did not.
    pub lost: usize,
    /// The longest time with none, the stretch's ends counted, in nanoseconds.
    pub quiet: u64,
}

/// The reports of `got`, each with when it came, between `from` and `to`.
pub fn reports(got: &[(u64, u32)], from: u64, to: u64) -> Reports {
    let within = got.iter().filter(|(at, _)| (from..=to).contains(at));
    let mut s = Reports::default();
    let (mut last_at, mut last_seq) = (from, None);
    for &(at, seq) in within {
        s.came = s.came.saturating_add(1);
        s.quiet = s.quiet.max(at.saturating_sub(last_at));
        if let Some(last) = last_seq {
            let skipped = seq.wrapping_sub(last).wrapping_sub(1);
            s.lost = s
                .lost
                .saturating_add(usize::try_from(skipped).unwrap_or(usize::MAX));
        }
        (last_at, last_seq) = (at, Some(seq));
    }
    s.quiet = s.quiet.max(to.saturating_sub(last_at));
    s
}

/// `line` with each Bluetooth address in it hidden: six pairs of hex digits, one mark between
/// each two.
pub fn hide(line: &str) -> String {
    let is_address = |w: &[char]| {
        w.iter().enumerate().all(|(i, c)| match i % 3 {
            2 => matches!(c, ':' | '-' | '_'),
            _ => c.is_ascii_hexdigit(),
        })
    };
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::new();
    let mut at = 0usize;
    while let Some(c) = chars.get(at) {
        let end = at.saturating_add(17);
        if chars.get(at..end).is_some_and(is_address) {
            out.push_str("(an address)");
            at = end;
        } else {
            out.push(*c);
            at = at.saturating_add(1);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &str = "0123456789abcdef";

    /// The two sides know each other by the token alone: its inquiry response names the device,
    /// in whatever place, and another run's, a stranger's or a cut one does not.
    #[test]
    fn an_inquiry_finds_this_runs_device_alone() {
        let ours = Token::parse(TOKEN).unwrap();
        let other = Token::parse("0123456789abcdee").unwrap();
        let (host, mouse) = (ours.address(), ours.mouse());
        assert_ne!(host, mouse);
        assert_eq!((host[5] & 0xc0, mouse[5] & 0xc0), (0xc0, 0xc0));
        let result = |eir: &[u8]| {
            let mut params = vec![1, 1, 2, 3, 4, 5, 6, 1, 0, 0, 0, 0, 0x34, 0x12, 0xc0];
            params.extend_from_slice(eir);
            Event { code: 0x2f, params }
        };
        let eir = ours.eir();
        assert_eq!(eir.len(), 241);
        let found = Found::read(&result(&eir[1..]), ours).unwrap();
        assert_eq!(found.peer, [1, 2, 3, 4, 5, 6]);
        assert_eq!(
            found.create(),
            [1, 2, 3, 4, 5, 6, 0x18, 0xcc, 1, 0, 0x34, 0x92, 0]
        );
        let mut named = vec![3, 0x09, b'a', b'b'];
        named.extend_from_slice(&eir[1..]);
        assert!(Found::read(&result(&named), ours).is_some());
        assert_eq!(Found::read(&result(&eir[1..]), other), None);
        assert_eq!(Found::read(&result(&eir[1..9]), ours), None);
        assert_eq!(Found::read(&result(&[0; 240]), ours), None);
    }

    #[test]
    fn a_token_is_sixteen_hex_digits_and_makes_a_static_random_address() {
        let t = Token::parse(TOKEN).unwrap();
        assert_eq!(t.address(), [0xef, 0xcd, 0xab, 0x89, 0x67, 0xc5]);
        assert_eq!(Token::parse("0123"), None);
        assert_eq!(Token::parse("+123456789abcdef"), None);
    }

    #[test]
    fn a_numbered_frame_is_read_back_by_its_own_run_alone() {
        let t = Token::parse(TOKEN).unwrap();
        assert_eq!(t.frame(7).len(), 16);
        assert_eq!(t.number(&t.frame(7)), Some(7));
        assert_eq!(Token([0; 8]).number(&t.frame(7)), None);
        assert_eq!(t.number(&t.frame(7)[..15]), None);
        assert_eq!(acl(0x0042, &[9]), [hci::ACL, 0x42, 0, 1, 0, 9]);
    }

    /// Pairing's answers: the key once there is one, a pairing with no number shown before, and
    /// links accepted only by the side that takes them, a voice link by neither.
    #[test]
    fn each_side_answers_a_pairing_as_a_device_with_no_screen() {
        let event = |code, tail: &[u8]| {
            let mut params = vec![1, 2, 3, 4, 5, 6];
            params.extend_from_slice(tail);
            Event { code, params }
        };
        let peer = [1, 2, 3, 4, 5, 6];
        let said = |e: &Event, key: Option<&Key>, takes| {
            reply(e, key, takes).map(|(op, p)| (op, p[6..].to_vec(), p[..6] == peer))
        };
        let ask = event(hci::LINK_KEY_REQUEST, &[]);
        let key = [7; 16];
        assert_eq!(said(&ask, None, true), Some((0x040c, vec![], true)));
        let with = Some((0x040b, key.to_vec(), true));
        assert_eq!(said(&ask, Some(&key), true), with);
        let io = event(hci::IO_CAPABILITY_REQUEST, &[]);
        assert_eq!(said(&io, None, false), Some((0x042b, vec![3, 0, 2], true)));
        let data = event(hci::CONNECTION_REQUEST, &[0, 0, 0, 1]);
        assert_eq!(said(&data, None, true), Some((0x0409, vec![1], true)));
        assert_eq!(said(&data, None, false), Some((0x040a, vec![0x0d], true)));
        let voice = event(hci::CONNECTION_REQUEST, &[0, 0, 0, 2]);
        assert_eq!(said(&voice, None, true), Some((0x040a, vec![0x0d], true)));
        let mut given = key.to_vec();
        given.push(4);
        assert_eq!(
            new_key(&event(hci::LINK_KEY_NOTIFICATION, &given)),
            Some(key)
        );
        assert_eq!(new_key(&ask), None);
        assert_eq!(said(&event(hci::ENCRYPTION_CHANGE, &[]), None, true), None);
    }

    #[test]
    fn a_stream_counts_what_came_what_did_not_and_the_longest_quiet() {
        let got = [(5, 0), (10, 1), (20, 2), (50, 5), (60, 6), (90, 7)];
        let all = Reports {
            came: 4,
            lost: 2,
            quiet: 30,
        };
        assert_eq!(reports(&got, 10, 60), all);
        let none = Reports {
            came: 0,
            lost: 0,
            quiet: 100,
        };
        assert_eq!(reports(&got, 100, 200), none);
        assert_eq!(reports(&got, 5, 200).quiet, 110);
        let pdu = peers::pdu(peers::NOTIFY, peers::REPORT_HANDLE, 9, 11);
        assert_eq!(report_number(&pdu), Some(9));
        assert_eq!(report_number(&[0x1b, 0x10]), None);
    }

    #[test]
    fn a_line_keeps_everything_but_its_addresses() {
        assert_eq!(
            hide("hci0: link 01:23:45:67:89:AB lost (dev_01_23_45_67_89_ab), é"),
            "hci0: link (an address) lost (dev_(an address)), é"
        );
        assert_eq!(hide("took 01:23:45"), "took 01:23:45");
    }
}

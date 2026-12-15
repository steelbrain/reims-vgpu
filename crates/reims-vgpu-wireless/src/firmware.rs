//! The firmware side's answers to control requests.
//!
//! A control request is a command number with an input buffer and room for an answer. Most of a
//! full-MAC chip's control goes through two commands, a variable's get and set, whose input
//! starts with the variable's name and a NUL. The answers here are the device's own values:
//! - the commands [`Command`] names, answered as the comment of each says;
//! - the variables [`Firmware::get`] names, answered from the device's identity and its own
//!   values;
//! - a variable the driver set is kept, by name, and a later get of it answers what was set, as
//!   a chip's firmware keeps its settings;
//! - anything else is refused with [`UNSUPPORTED`], the firmware's own error for a request it
//!   does not know.
//!
//! Every request is counted by name in [`Firmware::requests`]: `ioctl N` for a command,
//! `iovar get NAME` and `iovar set NAME` for a variable, with the bytes a set carried. Nothing of
//! a request's input is logged or kept but a set variable's value, which the next get answers.

use std::collections::BTreeMap;

use crate::identity::{Identity, PCI_VENDOR_ID};
use crate::requests::{Requests, printable};

/// The firmware's error for a request it does not know.
pub const UNSUPPORTED: i32 = -23;
/// The firmware's error for a malformed request.
pub const BAD_ARGUMENT: i32 = -2;

/// The most variables the firmware keeps set values of; past them a set is still accepted, and
/// its value dropped.
const MAX_KEPT: usize = 256;
/// The longest value kept.
const MAX_VALUE: usize = 4096;

/// The control commands the firmware answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    /// The firmware's magic number.
    GetMagic,
    /// The control interface's version.
    GetVersion,
    /// The radio up.
    Up,
    /// The radio down.
    Down,
    /// The chip's and board's revisions.
    GetRevisions,
    /// A variable's value.
    GetVariable,
    /// A variable's new value.
    SetVariable,
}

impl TryFrom<u32> for Command {
    type Error = u32;

    fn try_from(raw: u32) -> Result<Command, u32> {
        Ok(match raw {
            0 => Command::GetMagic,
            1 => Command::GetVersion,
            2 => Command::Up,
            3 => Command::Down,
            98 => Command::GetRevisions,
            262 => Command::GetVariable,
            263 => Command::SetVariable,
            other => return Err(other),
        })
    }
}

/// A control request's answer: the status (0, or the firmware's error) and the answer's bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    /// 0, or the firmware's error number.
    pub status: i32,
    /// The answer's bytes, at most the room the request gave.
    pub data: Vec<u8>,
}

impl Answer {
    fn ok(data: Vec<u8>) -> Answer {
        Answer { status: 0, data }
    }

    fn refused(status: i32) -> Answer {
        Answer {
            status,
            data: Vec::new(),
        }
    }
}

/// The firmware's state: its identity, its MAC and the variables the driver set.
#[derive(Debug)]
pub struct Firmware {
    identity: Identity,
    mac: [u8; 6],
    kept: BTreeMap<String, Vec<u8>>,
    /// Every request, by name.
    pub requests: Requests,
}

impl Firmware {
    /// The firmware of a chip of `identity` whose MAC is `mac`.
    pub fn new(identity: Identity, mac: [u8; 6]) -> Firmware {
        Firmware {
            identity,
            mac,
            kept: BTreeMap::new(),
            requests: Requests::default(),
        }
    }

    /// Forgets what the driver set: the firmware restarted.
    pub fn restart(&mut self) {
        self.kept.clear();
    }

    /// Answers command `command` with `input`, in at most `room` bytes.
    pub fn control(&mut self, command: u32, input: &[u8], room: usize) -> Answer {
        let mut answer = match Command::try_from(command) {
            Ok(Command::GetVariable) => self.get_variable(input),
            Ok(Command::SetVariable) => self.set_variable(input),
            Ok(c) => {
                self.requests.note(&format!("ioctl {command}"), 0);
                self.command(c)
            }
            Err(_) => {
                self.requests.note(&format!("ioctl {command}"), 0);
                Answer::refused(UNSUPPORTED)
            }
        };
        answer.data.truncate(room);
        answer
    }

    fn command(&self, c: Command) -> Answer {
        let word = |v: u32| Answer::ok(v.to_le_bytes().to_vec());
        match c {
            Command::GetMagic => word(0x14e4_6c77),
            Command::GetVersion => word(2),
            Command::Up | Command::Down => Answer::ok(Vec::new()),
            Command::GetRevisions => {
                let id = &self.identity;
                let fields: [u32; 16] = [
                    u32::from(PCI_VENDOR_ID),
                    u32::from(id.pci_device_id),
                    0,
                    u32::from(id.chip_id),
                    u32::from(id.chip_revision),
                    0,
                    u32::from(id.subsystem_vendor_id),
                    u32::from(id.subsystem_id),
                    0,
                    0,
                    // The bus: PCI.
                    1,
                    0,
                    0,
                    0,
                    0,
                    u32::from(id.chip_id),
                ];
                Answer::ok(fields.iter().flat_map(|f| f.to_le_bytes()).collect())
            }
            Command::GetVariable | Command::SetVariable => Answer::refused(BAD_ARGUMENT),
        }
    }

    fn get_variable(&mut self, input: &[u8]) -> Answer {
        let name = printable(input);
        self.requests.note(&format!("iovar get {name}"), 0);
        if let Some(v) = self.get(&name) {
            return Answer::ok(v);
        }
        match self.kept.get(&name) {
            Some(v) => Answer::ok(v.clone()),
            None => Answer::refused(UNSUPPORTED),
        }
    }

    fn set_variable(&mut self, input: &[u8]) -> Answer {
        let name = printable(input);
        let value = input
            .get(name.len().saturating_add(1)..)
            .unwrap_or_default();
        self.requests
            .note(&format!("iovar set {name}"), value.len());
        if self.kept.contains_key(&name) || self.kept.len() < MAX_KEPT {
            let mut v = value.to_vec();
            v.truncate(MAX_VALUE);
            self.kept.insert(name, v);
        }
        Answer::ok(Vec::new())
    }

    /// The device's own answer to a get of variable `name`, where it has one.
    pub fn get(&self, name: &str) -> Option<Vec<u8>> {
        let text = |s: &str| {
            let mut v = s.as_bytes().to_vec();
            v.push(0);
            Some(v)
        };
        match name {
            "ver" => text("wl0: reims-vgpu wireless model version 1.0.0.0 FWID 01-00000000"),
            "clmver" => text("API: 1.0 Data: reims-vgpu wireless model"),
            "cur_etheraddr" => Some(self.mac.to_vec()),
            "cap" => text(CAPABILITIES),
            "country" => {
                // The abbreviation, the revision and the code.
                let mut v = b"US\0\0".to_vec();
                v.extend_from_slice(&0i32.to_le_bytes());
                v.extend_from_slice(b"US\0\0");
                Some(v)
            }
            "chanspecs" => Some(channels()),
            _ => None,
        }
    }
}

/// The capabilities the firmware answers, by their names: the peer-to-peer ones among them, so
/// the driver asks for its peer-to-peer link and the request log names what it asks.
pub const CAPABILITIES: &str = "ap sta wme 802.11d 802.11h rm cqa cac dualband ampdu ampdu_tx \
                                ampdu_rx amsdurx tdls p2p awdl mfp wnm bsstrans";

/// The channels the firmware answers: their count, then each as a 32-bit channel specification
/// (the channel's number in bits 0-7, its 20 MHz width in bits 11-13, its band in bits 14-15).
pub fn channels() -> Vec<u8> {
    let band_2g = (1u16..=13).map(|c| 0x1000 | c);
    let band_5g = (36u16..=64)
        .step_by(4)
        .chain((100..=144).step_by(4))
        .chain((149..=165).step_by(4))
        .map(|c| 0xd000 | c);
    let all: Vec<u32> = band_2g.chain(band_5g).map(u32::from).collect();
    let mut out = u32::try_from(all.len()).unwrap_or(0).to_le_bytes().to_vec();
    for c in all {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn firmware() -> Firmware {
        Firmware::new(
            Identity {
                pci_device_id: 0x1234,
                subsystem_vendor_id: 0,
                subsystem_id: 0,
                chip_id: 0x5678,
                chip_revision: 4,
            },
            [2, 0, 0, 0, 0, 1],
        )
    }

    /// A get of a variable the device knows answers its value, cut to the room given
    #[test]
    fn known_variables_answer_the_devices_values() {
        let mut f = firmware();
        let a = f.control(262, b"cur_etheraddr\0", 64);
        assert_eq!(a, Answer::ok(vec![2, 0, 0, 0, 0, 1]));
        let a = f.control(262, b"ver\0", 4);
        assert_eq!((a.status, a.data.len()), (0, 4));
        assert_eq!(f.requests.count("iovar get ver").count, 1);
    }

    /// A variable the driver set answers its value to a later get; one never set is unsupported
    #[test]
    fn set_variables_read_back_and_unknown_ones_are_unsupported() {
        let mut f = firmware();
        assert_eq!(f.control(262, b"mpc\0", 4).status, UNSUPPORTED);
        assert_eq!(f.control(263, b"mpc\0\x01\0\0\0", 0).status, 0);
        assert_eq!(f.control(262, b"mpc\0", 4), Answer::ok(vec![1, 0, 0, 0]));
        assert_eq!(f.requests.count("iovar set mpc").bytes, 4);
        f.restart();
        assert_eq!(f.control(262, b"mpc\0", 4).status, UNSUPPORTED);
    }

    /// Commands the firmware does not know are refused and counted by number
    #[test]
    fn unknown_commands_are_unsupported() {
        let mut f = firmware();
        assert_eq!(f.control(9999, &[], 4).status, UNSUPPORTED);
        assert_eq!(f.requests.count("ioctl 9999").count, 1);
        assert_eq!(f.control(1, &[], 4), Answer::ok(vec![2, 0, 0, 0]));
        let rev = f.control(98, &[], 256);
        assert_eq!(crate::bytes::u32_at(&rev.data, 12), 0x5678);
    }

    /// The channel list's count matches its entries, 2.4 GHz first
    #[test]
    fn channel_list_counts_its_entries() {
        let c = channels();
        let n = crate::bytes::u32_at(&c, 0);
        assert_eq!(c.len(), 4 + 4 * usize::try_from(n).unwrap());
        assert_eq!(crate::bytes::u32_at(&c, 4), 0x1001);
    }
}

//! The mouse on the virtual controller's air, for a virtual machine to pair with no real adapter:
//! it advertises while it is not linked, answers what the central sends it, has a link encrypted
//! with the key it knows alone, and moves while its reports are asked for.

use std::fs::File;
use std::io::Read;

use super::{Block, Chip, Mouse, SECURITY, frame, movement};
use crate::runner::RANDOM_SOURCE;
use crate::virt::{Frame, Virt, aes};

/// The radio's rounds between two movements, of 10 ms each.
const ROUNDS: u64 = 10;

/// AES-128 done here, and the machine's random numbers.
struct Soft;

impl Chip for Soft {
    fn encrypt(&mut self, key: &Block, text: &Block) -> Result<Block, String> {
        Ok(aes::encrypt(key, text))
    }

    fn random(&mut self) -> Result<Block, String> {
        let mut out = [0; 16];
        File::open(RANDOM_SOURCE)
            .and_then(|mut f| f.read_exact(&mut out))
            .map_err(|e| format!("{RANDOM_SOURCE}: {e}"))?;
        Ok(out)
    }
}

/// The mouse as a peer of the virtual controller's.
#[derive(Debug)]
pub struct OnRadio {
    address: [u8; 6],
    mouse: Mouse,
    /// Its link's handle.
    link: Option<u16>,
    rounds: u64,
    /// The movements it sent.
    pub moves: u32,
}

impl OnRadio {
    /// The mouse at `address`, which has paired with no one.
    pub fn new(address: [u8; 6]) -> OnRadio {
        OnRadio {
            address,
            mouse: Mouse::new(address),
            link: None,
            rounds: 0,
            moves: 0,
        }
    }

    /// Whether `handle` is its link's.
    pub fn has(&self, handle: u16) -> bool {
        self.link == Some(handle)
    }

    /// Sees whether it is linked, after anything the controller did: a new link's central is the
    /// address of the last connection request to it, and a mouse with no link advertises.
    pub fn look(&mut self, virt: &mut Virt) {
        let mine = |(h, l): (&u16, &crate::virt::Link)| (l.peer == self.address).then_some(*h);
        let link = virt.links.iter().find_map(mine);
        if link == self.link {
            return;
        }
        self.link = link;
        let said = if link.is_some() {
            let asked = virt.air.log.iter().rev().find_map(|f| match f {
                Frame::Connect { initiator, peer } if *peer == self.address => Some(*initiator),
                _ => None,
            });
            let central = asked.unwrap_or_default();
            self.mouse
                .linked(u8::from(central != virt.caps().public), central);
            "the mouse is linked"
        } else {
            "the mouse's link ended"
        };
        self.mouse.told.push(said.to_owned());
        for peer in &mut virt.air.peers {
            if peer.address == self.address {
                peer.advertising = link.is_none();
            }
        }
    }

    /// Answers `whole`, a frame of the central's.
    pub fn data(&mut self, virt: &mut Virt, handle: u16, whole: &[u8]) {
        match self.mouse.take(whole, &mut Soft) {
            Ok(answers) => {
                for answer in answers {
                    virt.peer_sends(handle, &answer);
                }
            }
            Err(why) => self.mouse.told.push(why),
        }
    }

    /// Has its link encrypted where the central gave the key the mouse knows, then tells the keys
    /// a pairing's end tells.
    pub fn encrypt(&mut self, virt: &mut Virt) {
        while let Some(asked) = virt.encrypting.pop_front() {
            let right = self.mouse.key(asked.name) == Some(asked.key);
            virt.encrypts(asked.handle, right);
            if !right {
                let why = "ENCRYPTION FAILED: the guest's key is not the mouse's";
                self.mouse.told.push(why.to_owned());
                continue;
            }
            match self.mouse.encrypted(&mut Soft) {
                Ok(keys) => {
                    for key in keys {
                        virt.peer_sends(asked.handle, &frame(SECURITY, &key));
                    }
                }
                Err(why) => self.mouse.told.push(why),
            }
        }
    }

    /// One round of the radio: a movement where one is due and asked for.
    pub fn round(&mut self, virt: &mut Virt) {
        self.rounds = self.rounds.wrapping_add(1);
        if self.rounds.checked_rem(ROUNDS) != Some(0) {
            return;
        }
        let due = movement(self.rounds.checked_div(ROUNDS).unwrap_or(0));
        if let Some(handle) = self.link
            && let Some(moved) = due.and_then(|m| self.mouse.moved(m))
            && virt.peer_sends(handle, &moved)
        {
            self.moves = self.moves.saturating_add(1);
        }
    }

    /// What happened since the last time, in words.
    pub fn told(&mut self) -> Vec<String> {
        std::mem::take(&mut self.mouse.told)
    }
}

#[cfg(test)]
mod tests;

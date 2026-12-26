//! A node that asks for a block-acknowledgement session, so that it may send many frames in a row
//! that are acknowledged at once. The kernel answers no such request of the link's: it takes one
//! for a group owner only where the frame's third address is the owner's own (net/mac80211/rx.c,
//! `ieee80211_accept_frame`), and has no session with a node it has no entry for. A sender may hold
//! back its data until it has an answer, as Linux does for a second. So the service declines at
//! once, and the node goes on without one.

use reims_vgpu_awdl::Address;
use reims_vgpu_awdl::frame::NETWORK;

/// An action frame.
pub const ACTION: u8 = 0xd0;
/// Its category of block acknowledgement (IEEE 802.11, 9.4.1.11), and there a request and an answer.
pub const CATEGORY: u8 = 3;
const REQUEST: u8 = 0;
const ANSWER: u8 = 1;
/// "The request has been declined" (IEEE 802.11, table 9-50).
const DECLINED: u16 = 37;

/// Whether a frame is of that category, a request or not. Nothing of it is the guest's.
pub fn is(frame: &[u8]) -> bool {
    frame.first() == Some(&ACTION) && frame.get(24) == Some(&CATEGORY)
}

/// How a request is answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Asked {
    /// Whether its third address was the link's network, as in every other frame of the link.
    pub by_network: bool,
    /// The class of traffic it is for.
    pub class: u8,
    /// The request's own number, which one that is sent again has too.
    pub number: u8,
    /// The answer, None where the kernel gives one itself.
    pub answer: Option<Vec<u8>>,
}

/// The request in `frame`, where it is a whole one from one node to the guest at `own`.
pub fn asked(frame: &[u8], own: Address) -> Option<Asked> {
    let (head, body) = frame.split_at_checked(24)?;
    let address = |at: usize| {
        let bytes = head.get(at..)?.first_chunk()?;
        Some(Address(*bytes))
    };
    let (to, from, network) = (address(4)?, address(10)?, address(16)?);
    // The dialogue's number, what is asked for, and how long it is to last; then a first number.
    let &[CATEGORY, REQUEST, dialogue, a, b, c, d, _, _, ..] = body else {
        return None;
    };
    // Neither to nor from an access point, and not encrypted.
    let plain = head.first() == Some(&ACTION) && head.get(1)? & 0b0100_0111 == 0;
    if !plain || to != own || !from.is_one_node() || from == own {
        return None;
    }
    let mut answer = vec![ACTION, 0, 0, 0];
    for address in [from, own, network] {
        answer.extend(address.0);
    }
    answer.extend([0, 0, CATEGORY, ANSWER, dialogue]);
    answer.extend(DECLINED.to_le_bytes());
    answer.extend([a, b, c, d]);
    Some(Asked {
        by_network: network == NETWORK,
        // After whether frames may be joined and how they are acknowledged.
        class: a >> 2 & 0x0f,
        number: dialogue,
        answer: (network != own).then_some(answer),
    })
}

/// How often it was asked for, and declined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// By frames with the link's network as their third address.
    pub network: u64,
    /// By others.
    pub others: u64,
    /// Those the service declined: not one that the kernel answers, or past the most in a while.
    pub declined: u64,
}

impl Counts {
    /// Takes in one that was `asked`.
    pub fn add(&mut self, asked: &Asked) {
        let of = if asked.by_network {
            &mut self.network
        } else {
            &mut self.others
        };
        *of = of.saturating_add(1);
    }
}

impl std::fmt::Display for Counts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let all = self.network.saturating_add(self.others);
        let (others, declined) = (self.others, self.declined);
        write!(
            f,
            "{all} times, {others} of them by another network's address, {declined} declined"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ME: Address = Address([2, 0, 0, 0, 0, 1]);
    const PEER: Address = Address([2, 0, 0, 0, 0, 2]);

    /// PEER's request to ME: dialogue 9, priority 5, 64 frames, from number 0x123 on.
    fn request(network: Address) -> Vec<u8> {
        let mut f = vec![ACTION, 0, 0, 0];
        for address in [ME, PEER, network] {
            f.extend(address.0);
        }
        f.extend([0x10, 0, CATEGORY, REQUEST, 9, 0x16, 0x10, 0x20, 0x03]);
        f.extend([0x30, 0x12]);
        f
    }

    #[test]
    fn a_request_is_declined_in_its_own_terms() {
        for network in [NETWORK, PEER] {
            let asked = asked(&request(network), ME).unwrap();
            assert_eq!(asked.by_network, network == NETWORK);
            assert_eq!((asked.class, asked.number), (5, 9));
            let answer = asked.answer.unwrap();
            assert_eq!(answer[..4], [ACTION, 0, 0, 0]);
            assert_eq!(answer[4..10], PEER.0);
            assert_eq!(answer[10..16], ME.0);
            assert_eq!(answer[16..22], network.0);
            assert_eq!(answer[22..], [0, 0, 3, 1, 9, 37, 0, 0x16, 0x10, 0x20, 0x03]);
            assert!(is(&answer));
        }
    }

    #[test]
    fn the_kernel_answers_one_with_the_guest_s_address_as_the_third() {
        assert_eq!(asked(&request(ME), ME).unwrap().answer, None);
    }

    #[test]
    fn nothing_else_is_answered() {
        let good = request(NETWORK);
        for len in 0..good.len() {
            assert_eq!(asked(&good[..len], ME), None, "{len}");
        }
        assert_eq!(asked(&good, PEER), None);
        // For a group, from a group, from the guest itself, encrypted, an answer, an end, another
        // category and data.
        let to_and_from = [(4, 3), (10, 3), (15, 1)];
        let kinds = [(1, 0x40), (25, 1), (25, 2), (24, 4), (0, 0x88)];
        for (at, value) in to_and_from.into_iter().chain(kinds) {
            let mut f = good.clone();
            f[at] = value;
            assert_eq!(asked(&f, ME), None, "byte {at}");
        }
    }
}

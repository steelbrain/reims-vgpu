//! The key bridge: one link key for a peer that the guest and the host both use, so that a VM
//! connects to the classic devices the host paired as if it were the host, while no key of the
//! host's ever reaches the guest.
//!
//! - **When it is made.** Only on the guest's own link to a peer, made by its own create:
//!   where R's Link Key Request for the link went to the guest, H's key for the peer probed
//!   ([`super::pairing`]), and the guest answers with the Negative Reply, holding no key for the
//!   peer, while H holds one. A link the guest accepted, a link of the host's, and the arbiter
//!   on its own never make one; the arbiter starts no link itself.
//! - **What it does.** The arbiter answers R's request with H's key in place of the guest's
//!   Negative Reply, which it answers itself with a Command Complete of success, as R answers
//!   one: the peer authenticates with the key it holds, and the host's bond stays. At R's
//!   Authentication Complete of success, or an Encryption Change turning encryption on, the
//!   guest hears a Link Key Notification of a stand-in for the key ahead of it: 16 of the
//!   runner's random bytes ([`Arbiter::give_random`]), never all zeros (the host's kernel drops
//!   a zero key) and never the key itself, of the type H's own pairing with the peer showed,
//!   else an Unauthenticated Combination Key from P-192, so that it claims no more security
//!   than the arbiter knows. The records keep the shared key with its stand-in
//!   ([`crate::records`]).
//! - **A refused key.** Where the peer refuses H's key (an Authentication Complete of
//!   Authentication Failure or PIN or Key Missing: it dropped the key), the arbiter takes that
//!   completion and asks R for the link's authentication again itself. R's next Link Key
//!   Request goes to the guest as before, and its Negative Reply to R, so that the guest's own
//!   pairing runs, the guest seeing one authentication. The peer had dropped H's key, so no
//!   host bond is lost.
//! - **The stand-in's use.** The guest's Link Key Request Reply with the stand-in goes to R
//!   with the shared key in its place: H's key as the probe just gave it, where H holds another
//!   than when the key was last H's, so that the stand-in follows the host's new pairing; else
//!   the key kept, also where H holds none now, is down or did not answer. A guest pairing
//!   refused for H's silence goes on where the guest holds a stand-in, and is refused only
//!   where the guest then answers with the Negative Reply.
//! - **A bridged link**, one whose key is shared: the guest's Change Connection Link Key is
//!   refused with Command Disallowed, since a new key would end the host's bond; a Link Key
//!   Notification of the peer's own new key is kept as the shared key, and the guest hears
//!   nothing, its stand-in naming the new key.
//! - **Inbound.** R's Connection Request from a peer whose key is shared goes, with no probe,
//!   to the side that last held a link to the peer where that side is here (the guest whose
//!   key it is, attached and connectable; H, not down), and else to the other side.

use reims_vgpu_wireless::bluetooth::h4;

use super::pairing::{LINK_KEY_NEGATIVE, LINK_KEY_REPLY, Pending};
use super::{Arbiter, End, Stack, Step, Then};
use crate::hci::{self, Command, Event};
use crate::records::{LinkKey, Shared};

/// How many of the runner's random bytes the arbiter keeps: four stand-ins' (INFERRED: the
/// runner gives more at each turn of its loop, and a guest's bridges come one at a time).
const RANDOM_BYTES: usize = 64;

/// Authentication Requested.
const AUTHENTICATION_REQUESTED: u16 = 0x0411;
/// Change Connection Link Key.
const CHANGE_LINK_KEY: u16 = 0x0415;

/// Link Key Notification's key type Unauthenticated Combination Key generated from P-192.
const UNAUTHENTICATED_P192: u8 = 0x04;

/// The status Authentication Failure.
const AUTHENTICATION_FAILURE: u8 = 0x05;
/// The status PIN or Key Missing.
const KEY_MISSING: u8 = 0x06;

/// The kind counted for each bridge not made because the runner gave too few random bytes.
const RANDOM_SHORT: &str = "a key bridge not made: too few random bytes for its stand-in";
/// The kind counted for each bridge not made because the guest named no identity.
const UNNAMED: &str = "a key bridge not made: the guest named no identity";
/// The kind counted for each of the bridge's link key replies R refused.
const REPLY_REFUSED: &str = "the key bridge's link key reply, refused by R";
/// The kind counted for each of the bridge's authentication requests R refused.
const AGAIN_REFUSED: &str =
    "the key bridge's authentication request after a refused key, refused by R";
/// The kind counted for each of the guest's link key changes on a bridged link, refused.
const CHANGE_REFUSED: &str = "a link key change from G on a bridged link, refused";

/// What the bridge keeps besides the records: the runner's random bytes, for stand-ins. Its
/// debug form shows only how many.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Bridge {
    /// The random bytes not yet used.
    random: Vec<u8>,
}

impl Bridge {
    /// No random bytes.
    pub(super) fn new() -> Bridge {
        Bridge { random: Vec::new() }
    }
}

impl std::fmt::Debug for Bridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let random = self.random.len();
        f.debug_struct("Bridge").field("random", &random).finish()
    }
}

impl Arbiter {
    /// How many random bytes the arbiter wants for the bridge's stand-ins, which the runner
    /// gives it from the service's random source ([`Arbiter::give_random`]), as it gives the
    /// time.
    pub fn random_wanted(&self) -> usize {
        RANDOM_BYTES.saturating_sub(self.bridge.random.len())
    }

    /// Takes `bytes` from the service's random source, as many as it wants
    /// ([`Arbiter::random_wanted`]).
    pub fn give_random(&mut self, bytes: &[u8]) {
        let wanted = self.random_wanted();
        self.bridge.random.extend(bytes.iter().take(wanted));
    }

    /// A stand-in for `key`: the next 16 random bytes, made other than all zeros and other
    /// than the key; none where fewer are kept.
    fn stand_in(&mut self, key: LinkKey) -> Option<LinkKey> {
        let (first, rest) = self.bridge.random.split_first_chunk::<16>()?;
        let mut s = *first;
        self.bridge.random = rest.to_vec();
        // A step off all zeros may land on the key, or off the key on all zeros; a second
        // step lands on neither.
        for _ in 0..2 {
            if s == [0; 16] || s == key.0 {
                let [b, ..] = &mut s;
                *b = b.wrapping_add(1);
            }
        }
        Some(LinkKey(s))
    }

    /// The guest's Negative Reply for `peer`, where R's Link Key Request on its own link went
    /// to it with H's `key` for the peer, whose hash is `host_key`: the bridge answers R with
    /// the key in its place, and the guest with a Command Complete of success, the stand-in
    /// waiting for the authentication's success. True where it did; else the reply goes to R.
    pub(super) fn bridge_made(&mut self, peer: [u8; 6], key: LinkKey, host_key: u64) -> bool {
        if self.identity().is_none() {
            self.counts.note(UNNAMED);
            return false;
        }
        let Some(stand_in) = self.stand_in(key) else {
            self.counts.note(RANDOM_SHORT);
            return false;
        };
        let key_type = self.pairing.records.host_key_type(peer);
        let shared = Shared {
            stand_in: Some(stand_in),
            key,
            key_type: key_type.unwrap_or(UNAUTHENTICATED_P192),
            host_key,
            last: Stack::Guest,
            order: 0,
        };
        let mut returns = vec![hci::SUCCESS];
        returns.extend_from_slice(&peer);
        let answer = hci::command_complete(LINK_KEY_NEGATIVE, &returns);
        self.send(End::Guest, answer);
        let mut params = peer.to_vec();
        params.extend_from_slice(&key.0);
        let reply = Command {
            opcode: LINK_KEY_REPLY,
            params,
        };
        self.own_step(Step::new(reply, Then::Quiet(REPLY_REFUSED)));
        self.keep_pending(peer, Pending::Bridging(shared));
        true
    }

    /// The guest's Link Key Request Reply `c` for `peer`: where its key is the stand-in it
    /// holds for the peer's shared key, the shared key goes to R in its place, and the link is
    /// bridged. That is `host`, H's key as the probe just gave it with its hash, where H holds
    /// another than when the key was last H's, the shared key then being it; else the key
    /// kept. True where it was.
    pub(super) fn bridge_swapped(
        &mut self,
        peer: [u8; 6],
        c: &mut Command,
        host: Option<(u64, LinkKey)>,
    ) -> bool {
        let Some(identity) = self.identity() else {
            return false;
        };
        let Some(shared) = self.pairing.records.shared(identity, peer) else {
            return false;
        };
        let given = c.params.get(6..).and_then(|k| k.first_chunk::<16>());
        if shared.stand_in.is_none_or(|s| given != Some(&s.0)) {
            return false;
        }
        let key = match host {
            Some((hash, key)) if hash != shared.host_key => {
                // The host paired the peer again.
                self.pairing.records.rekey(identity, peer, key, Some(hash));
                key
            }
            _ => shared.key,
        };
        let at = c.params.get_mut(6..);
        if let Some(k) = at.and_then(|k| k.first_chunk_mut::<16>()) {
            *k = key.0;
        }
        self.bridge_link(peer);
        true
    }

    /// R's Authentication Complete `event` for the guest's link on `handle`, where the bridge
    /// answered R's Link Key Request: at its success, the guest hears the stand-in's Link Key
    /// Notification ahead of it; where the peer refused H's key, it is taken, and R asked for
    /// the link's authentication again, for the guest's own pairing. True where it was taken.
    pub(super) fn bridge_authenticated(&mut self, event: &Event, handle: Option<u16>) -> bool {
        let Some(handle) = handle else {
            return false;
        };
        let Some(peer) = self.peer_by_handle(handle) else {
            return false;
        };
        let pending = self.pairing.pending.get(&peer);
        if !matches!(pending, Some(Pending::Bridging(_))) {
            return false;
        }
        match hci::u8_at(&event.params, 0) {
            hci::SUCCESS => self.stand_in_given(peer),
            AUTHENTICATION_FAILURE | KEY_MISSING => {
                self.keep_pending(peer, Pending::Unbridged);
                let again = Command {
                    opcode: AUTHENTICATION_REQUESTED,
                    params: handle.to_le_bytes().to_vec(),
                };
                self.own_step(Step::new(again, Then::Quiet(AGAIN_REFUSED)));
                return true;
            }
            _ => {
                self.pairing.pending.remove(&peer);
            }
        }
        false
    }

    /// R's Encryption Change `event` for the guest's link on `handle`: where it turned
    /// encryption on with the key the bridge answered R with, the guest hears the stand-in's
    /// Link Key Notification ahead of it, as at an authentication's success (INFERRED: a peer
    /// that authenticates the link itself ends in no Authentication Complete of R's).
    pub(super) fn bridge_encrypted(&mut self, event: &Event, handle: Option<u16>) {
        let p = &event.params;
        let on = hci::u8_at(p, 0) == hci::SUCCESS && hci::u8_at(p, 3) != 0;
        if let Some(peer) = handle.and_then(|h| self.peer_by_handle(h)).filter(|_| on) {
            self.stand_in_given(peer);
        }
    }

    /// The authentication the bridge answered for succeeded on the guest's link to `peer`: the
    /// guest hears the stand-in's Link Key Notification, the records keep the shared key, and
    /// the link is bridged. Nothing where the bridge answered for none.
    fn stand_in_given(&mut self, peer: [u8; 6]) {
        let pending = self.pairing.pending.get(&peer).copied();
        let Some(Pending::Bridging(shared)) = pending else {
            return;
        };
        self.pairing.pending.remove(&peer);
        let mut params = peer.to_vec();
        params.extend_from_slice(&shared.stand_in.map_or([0; 16], |s| s.0));
        params.push(shared.key_type);
        self.send(End::Guest, h4::event(hci::LINK_KEY_NOTIFICATION, &params));
        if let Some(identity) = self.identity() {
            self.pairing.records.share(identity, peer, shared);
        }
        self.bridge_link(peer);
    }

    /// R's Link Key Notification `event` for the guest's link to `peer`, where its key is
    /// shared or the bridge answered for it: the peer's own new key, kept as the shared key,
    /// of which the guest hears nothing, its stand-in naming the new key. True where it was
    /// taken.
    pub(super) fn bridge_rekeyed(&mut self, peer: [u8; 6], event: &Event) -> bool {
        let at = event.params.get(6..).and_then(|k| k.first_chunk::<16>());
        let key = at.map(|k| LinkKey(*k));
        if let Some(Pending::Bridging(shared)) = self.pairing.pending.get_mut(&peer) {
            shared.key = key.unwrap_or(shared.key);
            return true;
        }
        if !self.peer_bridged(peer) {
            return false;
        }
        if let (Some(identity), Some(key)) = (self.identity(), key) {
            self.pairing.records.rekey(identity, peer, key, None);
        }
        true
    }

    /// Why `stack`'s command `c` is refused for the bridge, if it is: the guest's Change
    /// Connection Link Key on a bridged link, with Command Disallowed, as a new key would end
    /// the host's bond.
    pub(super) fn bridge_refusal(&self, stack: Stack, c: &Command) -> Option<(u8, &'static str)> {
        if stack != Stack::Guest || c.opcode != CHANGE_LINK_KEY {
            return None;
        }
        let peer = self.peer_by_handle(hci::handle_at(&c.params, 0))?;
        if !self.peer_bridged(peer) {
            return None;
        }
        Some((hci::COMMAND_DISALLOWED, CHANGE_REFUSED))
    }

    /// Where R's Connection Request from `peer` goes where its key is shared: to the side that
    /// last held a link to it, where that side is here (the guest whose key it is, attached and
    /// connectable; H, not down), and else to the other; to the host where neither is. None
    /// where its key is not shared.
    pub(super) fn bridged_to(&self, peer: [u8; 6]) -> Option<Stack> {
        let (id, shared) = self.pairing.records.shared_peer(peer)?;
        let guest = self.guest_is(id) && self.connectable(Stack::Guest);
        let host = !self.pairing.host_down;
        if guest && (shared.last == Stack::Guest || !host) {
            Some(Stack::Guest)
        } else {
            Some(Stack::Host)
        }
    }

    /// `stack` holds a link to `peer`: the side that last held one, where its key is shared.
    pub(super) fn link_held(&mut self, peer: [u8; 6], stack: Stack) {
        self.pairing.records.held(peer, stack);
    }
}

#[cfg(test)]
mod tests;

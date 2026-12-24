//! The key bridge: one link key for a peer that the guest and the host both use, so that a VM
//! connects to the classic devices the host paired as if it were the host, and the host to the
//! ones only the guest paired, while no key of the host's ever reaches the guest, and none of
//! the guest's ever takes the place of one of the host's.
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
//!   pairing runs, the guest seeing one authentication. H keeps its key and hears nothing: a
//!   peer that refuses it may be the host's own device, put into pairing mode for the VM, or
//!   another that took its address.
//! - **The stand-in's use.** The guest's Link Key Request Reply with the stand-in goes to R
//!   with the shared key in its place: H's key as the probe just gave it, where H holds another
//!   than when the key was last H's, so that the stand-in follows the host's new pairing; else
//!   the key kept, also where H holds none now, is down or did not answer. A guest pairing
//!   refused for H's silence goes on where the guest holds a stand-in, and is refused only
//!   where the guest then answers with the Negative Reply.
//! - **A bridged link**, one whose key is shared: the guest's Change Connection Link Key is
//!   refused with Command Disallowed, since a new key would end the host's bond; a Link Key
//!   Notification of the peer's own new key is kept as the shared key, for the guest alone
//!   where H holds the old one, and the guest hears nothing, its stand-in naming the new key.
//! - **The guest's key for the host.** Only where H holds no key for the peer, and only on a
//!   link H's own create made: there H's Link Key Request Negative Reply goes to R as the
//!   peer's current key, a guest's that its claim keeps ([`crate::records`]) or a shared one,
//!   and H is answered with a Command Complete of success, as R answers one. At R's
//!   Authentication Complete of success, or an Encryption Change turning encryption on, H hears
//!   a Link Key Notification of the key ahead of it, of the type the guest's notification gave,
//!   else an Unauthenticated Combination Key from P-192: H's kernel takes one on a link it has
//!   and stores the key (read-from-code: net/bluetooth/hci_event.c, hci_link_key_notify_evt).
//!   A guest's key is then shared, the guest's own key standing in for it. Where the peer
//!   refuses the key, the arbiter takes that completion and asks R for the link's
//!   authentication again, and H's own answer to R's next request goes to R.
//! - **The host's own key** goes to R as H gave it, whatever key a guest holds for the peer,
//!   and the peer's refusal of it goes to H, as with no VM: H's key is replaced only by H's own
//!   pairing. Otherwise a device in range that names itself by the address of one the host
//!   paired, refuses the host's key and pairs with the guest would become the host's trusted
//!   device. So a device put into pairing mode and paired anew in a VM has to be paired with
//!   the host again. A link that comes in gets H's own answer too: H's user did not ask for it.
//! - **Inbound.** R's Connection Request from a peer whose key is shared goes, with no probe,
//!   to the side that last held a link to the peer where that side is here (the guest whose
//!   key it is, attached and connectable; H, not down), and else to the other side.
//! - **SMP over BR/EDR.** On a bridged link, the arbiter answers SMP on L2CAP's fixed channel
//!   0x0007 itself, both ways, with Pairing Failed, Pairing Not Supported, and the packet
//!   reaches neither end: a stack derives LE keys from the link key there (cross-transport key
//!   derivation, INFERRED from the specification), and keys derived from the stand-in would not
//!   match the peer's. A Pairing Failed is dropped unanswered. The guest's packet is answered
//!   with a Number Of Completed Packets for it, giving its room back. The answer to R's packet
//!   takes a packet's room of the guest's share of R's buffers (it is not sent, counted, where
//!   none is free), its completion is kept from the guest, and a packet of the guest's that R
//!   then has no room for waits for that completion instead of being refused. An SMP packet
//!   fills one ACL fragment (INFERRED: 65 bytes at most, under every BR/EDR buffer), so only a
//!   packet's first fragment is read.

use reims_vgpu_wireless::bluetooth::h4;

use super::pairing::{LINK_KEY_NEGATIVE, LINK_KEY_REPLY, Pending};
use super::{Arbiter, End, Stack, Step, Then};
use crate::bounded::{Fifo, Table};
use crate::buffers::Refusal;
use crate::connects::Ending;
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

/// The most of the bridge's own packets on R at once (INFERRED: a peer starts SMP over BR/EDR
/// once a link, and the guest has a link or two).
const MAX_ANSWERS: usize = 4;

/// The most host links the bridge answers R's Link Key Request for at once (INFERRED: R holds
/// at most 7 ACL links as a piconet's central, and a host has a handful).
const MAX_GIVEN: usize = 8;

/// L2CAP's fixed channel for SMP over BR/EDR.
const SMP_BREDR: u16 = 0x0007;
/// SMP's Pairing Failed.
const PAIRING_FAILED: u8 = 0x05;
/// SMP's reason Pairing Not Supported.
const NOT_SUPPORTED: u8 = 0x05;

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
/// The kind counted for each guest key not given for a host link: the links given keys are
/// past the room kept.
const GIVEN_FULL: &str = "a guest's key not given for a host link: past the links kept";
/// The kind counted for each of the bridge's authentication requests R refused.
const AGAIN_REFUSED: &str =
    "the key bridge's authentication request after a refused key, refused by R";
/// The kind counted for each of the guest's link key changes on a bridged link, refused.
const CHANGE_REFUSED: &str = "a link key change from G on a bridged link, refused";
/// The kind counted for each SMP packet over BR/EDR on a bridged link, answered not supported.
const SMP_ANSWERED: &str = "an SMP packet over BR/EDR on a bridged link, answered not supported";
/// The kind counted for each of R's SMP packets on a bridged link left unanswered, the guest's
/// share of R's buffers having no room for the answer.
const SMP_UNANSWERED: &str = "an SMP packet from R on a bridged link, unanswered: no room on R";
/// The kind counted for each of the guest's packets that waited for the bridge's answer and
/// whose link was gone by then.
const WAITED_GONE: &str = "ACL data from G that waited for the bridge's answer, its link gone";

/// What the bridge keeps besides the records: the runner's random bytes, for stand-ins, and
/// its own packets on R. Its debug form shows how many random bytes it holds, not which.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Bridge {
    /// The random bytes not yet used.
    random: Vec<u8>,
    /// The bridge's own ACL packets on R, by handle, at most [`MAX_ANSWERS`] in all.
    answers: Table<u16, u16>,
    /// The guest's ACL packets R had no room for while the bridge's own were on R, oldest
    /// first: at most as many as those.
    waiting: Fifo<Vec<u8>>,
    /// What the bridge did for the host's links, by handle: at most [`MAX_GIVEN`].
    given: Table<u16, Given>,
    /// Whether a guest was given a stand-in since the runner last asked
    /// ([`Arbiter::take_stand_in_given`]).
    stand_in_given: bool,
}

/// What the bridge did for a host link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Given {
    /// It answered R's Link Key Request with a guest's key, or a shared key, of this type: H
    /// hears the key's Link Key Notification at the authentication's success.
    Key(LinkKey, u8),
    /// The peer refused that key: H's own answer to R's next request goes to R.
    Refused,
}

impl Bridge {
    /// No random bytes, and no packet on R.
    pub(super) fn new() -> Bridge {
        Bridge {
            random: Vec::new(),
            answers: Table::new(MAX_ANSWERS),
            waiting: Fifo::new(MAX_ANSWERS),
            given: Table::new(MAX_GIVEN),
            stand_in_given: false,
        }
    }

    /// How many of the bridge's own packets are on R.
    fn on_r(&self) -> usize {
        let all = self.answers.iter().map(|(_, n)| usize::from(*n));
        all.fold(0, usize::saturating_add)
    }
}

impl std::fmt::Debug for Bridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bridge")
            .field("random", &self.random.len())
            .field("answers", &self.answers)
            .field("waiting", &self.waiting.len())
            .field("given", &self.given)
            .field("stand_in_given", &self.stand_in_given)
            .finish()
    }
}

/// The SMP code ACL `bytes` carry, where they start an L2CAP packet on SMP's BR/EDR channel:
/// a first fragment (packet boundary flag other than a continuation's, volume 4, part E,
/// 5.4.2), whose basic L2CAP header names the channel (volume 3, part A, 3.1).
fn smp_code(bytes: &[u8]) -> Option<u8> {
    let first = hci::u8_at(bytes, 1) & 0x30 != 0x10;
    let smp = hci::u16_at(bytes, 6) == SMP_BREDR;
    (first && smp).then(|| hci::u8_at(bytes, 8))
}

/// The ACL bytes of SMP's Pairing Failed, Pairing Not Supported, on `handle`: a first
/// automatically flushable fragment.
fn pairing_failed(handle: u16) -> Vec<u8> {
    let mut p = (handle | 0x2000).to_le_bytes().to_vec();
    p.extend_from_slice(&[6, 0, 2, 0, 0x07, 0x00, PAIRING_FAILED, NOT_SUPPORTED]);
    p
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

    /// Whether a guest was given a stand-in since the last call, which clears it. What it stands
    /// for is in the records alone, so the runner lets the guest hear it once they are saved.
    pub fn take_stand_in_given(&mut self) -> bool {
        std::mem::take(&mut self.bridge.stand_in_given)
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
            status @ (AUTHENTICATION_FAILURE | KEY_MISSING) => {
                self.guest_ended(Ending::KeyRefused, status);
                self.keep_pending(peer, Pending::Unbridged);
                self.authenticate_again(handle);
                return true;
            }
            _ => {
                self.pairing.pending.remove(&peer);
            }
        }
        false
    }

    /// Asks R for the authentication of the link on `handle` again, after the peer refused the
    /// key the bridge gave R.
    fn authenticate_again(&mut self, handle: u16) {
        let again = Command {
            opcode: AUTHENTICATION_REQUESTED,
            params: handle.to_le_bytes().to_vec(),
        };
        self.own_step(Step::new(again, Then::Quiet(AGAIN_REFUSED)));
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
            self.bridge.stand_in_given = true;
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

    /// H's command `c`, going to R, or none where the bridge took it: H's Link Key Request
    /// Negative Reply on a link of its own create, to a peer whose current key is a guest's or
    /// a shared one, goes to R as that key, and H is answered with a Command Complete of
    /// success, as R answers one; where the peer refused that key, H's next goes. H's own key,
    /// and its answer on a link that came in, go to R as they are.
    pub(super) fn host_replied(&mut self, c: Command) -> Option<Command> {
        if c.opcode != LINK_KEY_NEGATIVE {
            return Some(c);
        }
        let peer = hci::peer_at(&c.params, 0);
        let created = self.created_by(peer, Stack::Host);
        let Some(handle) = self.host_link(peer).filter(|_| created) else {
            return Some(c);
        };
        if self.bridge.given.get(&handle) == Some(&Given::Refused) {
            self.bridge.given.remove(&handle);
            return Some(c);
        }
        let Some((key, key_type)) = self.guests_key(peer) else {
            return Some(c);
        };
        let given = &self.bridge.given;
        if !given.contains_key(&handle) && given.len() >= given.capacity() {
            self.counts.note(GIVEN_FULL);
            return Some(c);
        }
        let _ = self.bridge.given.insert(handle, Given::Key(key, key_type));
        let mut returns = vec![hci::SUCCESS];
        returns.extend_from_slice(&peer);
        self.send(End::Host, hci::command_complete(c.opcode, &returns));
        let mut params = peer.to_vec();
        params.extend_from_slice(&key.0);
        let reply = Command {
            opcode: LINK_KEY_REPLY,
            params,
        };
        self.own_step(Step::new(reply, Then::Quiet(REPLY_REFUSED)));
        None
    }

    /// The key a link of H's own create to `peer` uses where H holds none, with its type: the
    /// shared key, or a guest's own, which its claim keeps. None where the peer has neither.
    fn guests_key(&self, peer: [u8; 6]) -> Option<(LinkKey, u8)> {
        let records = &self.pairing.records;
        let (key, key_type) = match records.shared_peer(peer) {
            Some((_, s)) => (s.key, Some(s.key_type)),
            None => {
                let (_, claim) = records.claim(peer)?;
                (claim.key?, claim.key_type)
            }
        };
        Some((key, key_type.unwrap_or(UNAUTHENTICATED_P192)))
    }

    /// R's Authentication Complete `event` for the host's link on `handle`, where the bridge
    /// answered R's Link Key Request for it: at its success, H hears the key's Link Key
    /// Notification ahead of it; where the peer refused the key, it is taken, and R asked for
    /// the link's authentication again, H's own answer then going to R. True where it was
    /// taken.
    pub(super) fn given_authenticated(&mut self, event: &Event, handle: Option<u16>) -> bool {
        let Some(handle) = handle else {
            return false;
        };
        let given = self.bridge.given.get(&handle);
        if !matches!(given, Some(Given::Key(..))) {
            return false;
        }
        match hci::u8_at(&event.params, 0) {
            hci::SUCCESS => self.key_given(handle),
            AUTHENTICATION_FAILURE | KEY_MISSING => {
                let _ = self.bridge.given.insert(handle, Given::Refused);
                self.authenticate_again(handle);
                return true;
            }
            _ => {
                self.bridge.given.remove(&handle);
            }
        }
        false
    }

    /// R's Encryption Change `event` for the host's link on `handle`: where it turned
    /// encryption on with the key the bridge answered R with, H hears the key's Link Key
    /// Notification ahead of it, as at an authentication's success.
    pub(super) fn given_encrypted(&mut self, event: &Event, handle: Option<u16>) {
        let p = &event.params;
        let on = hci::u8_at(p, 0) == hci::SUCCESS && hci::u8_at(p, 3) != 0;
        if let Some(handle) = handle.filter(|_| on) {
            self.key_given(handle);
        }
    }

    /// The authentication the bridge answered for succeeded on the host's link on `handle`: H
    /// hears the key's Link Key Notification, and the records keep the key as H's, shared with
    /// the guest whose it was. Nothing where the bridge gave the link no key.
    fn key_given(&mut self, handle: u16) {
        let given = self.bridge.given.get(&handle).copied();
        let Some(Given::Key(key, key_type)) = given else {
            return;
        };
        self.bridge.given.remove(&handle);
        let Some(peer) = self.peer_by_handle(handle) else {
            return;
        };
        let mut params = peer.to_vec();
        params.extend_from_slice(&key.0);
        params.push(key_type);
        self.send(End::Host, h4::event(hci::LINK_KEY_NOTIFICATION, &params));
        self.pairing.records.host_given(peer, key, key_type);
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

    /// Whether the guest's link on `handle` is bridged.
    fn handle_bridged(&self, handle: u16) -> bool {
        self.peer_by_handle(handle)
            .is_some_and(|peer| self.peer_bridged(peer))
    }

    /// The guest's ACL `bytes` on `handle`, a link of its own: SMP on a bridged link is
    /// answered with Pairing Failed and a Number Of Completed Packets for it, and never reaches
    /// R. True where they were taken.
    pub(super) fn smp_from_guest(&mut self, handle: u16, bytes: &[u8]) -> bool {
        let Some(code) = smp_code(bytes) else {
            return false;
        };
        if !self.handle_bridged(handle) {
            return false;
        }
        self.counts.note(SMP_ANSWERED);
        let [lo, hi] = handle.to_le_bytes();
        let done = h4::event(hci::NUMBER_OF_COMPLETED_PACKETS, &[1, lo, hi, 1, 0]);
        self.send(End::Guest, done);
        if code != PAIRING_FAILED {
            self.send(End::Guest, h4::packet(hci::ACL, &pairing_failed(handle)));
        }
        true
    }

    /// R's ACL `bytes` on `handle`, a link of the guest's: SMP on a bridged link is answered on
    /// R with Pairing Failed, in a packet's room of the guest's share whose completion is kept
    /// from the guest, and never reaches the guest. True where they were taken.
    pub(super) fn smp_from_r(&mut self, handle: u16, bytes: &[u8]) -> bool {
        let Some(code) = smp_code(bytes) else {
            return false;
        };
        if !self.handle_bridged(handle) {
            return false;
        }
        self.counts.note(SMP_ANSWERED);
        if code == PAIRING_FAILED {
            return true;
        }
        if self.bridge.on_r() >= MAX_ANSWERS {
            self.counts.note(SMP_UNANSWERED);
            return true;
        }
        let room = self.buffers.send(&self.owners, Stack::Guest, handle);
        if room.is_err() {
            self.counts.note(SMP_UNANSWERED);
            return true;
        }
        if !self.send(End::Real, h4::packet(hci::ACL, &pairing_failed(handle))) {
            self.buffers.completed(handle, 1);
            return true;
        }
        let on_r = self.bridge.answers.get(&handle).copied().unwrap_or(0);
        let _ = self.bridge.answers.insert(handle, on_r.saturating_add(1));
        true
    }

    /// R completed `count` packets on `handle`: how many of them are the owner's, the bridge's
    /// own counted first.
    pub(super) fn answers_completed(&mut self, handle: u16, count: u16) -> u16 {
        let Some(on_r) = self.bridge.answers.get_mut(&handle) else {
            return count;
        };
        let ours = count.min(*on_r);
        *on_r = on_r.saturating_sub(ours);
        if *on_r == 0 {
            self.bridge.answers.remove(&handle);
        }
        count.saturating_sub(ours)
    }

    /// The guest's ACL `bytes`, where packets of its wait for the bridge's answers: they wait
    /// behind them, or are refused past them, counted. True where they were taken.
    pub(super) fn guest_data_waits(&mut self, bytes: &[u8]) -> bool {
        if self.bridge.waiting.is_empty() {
            return false;
        }
        self.wait_for_answers(bytes);
        true
    }

    /// Whether the bridge's own packets are on R, taking room of the guest's share.
    pub(super) fn bridge_on_r(&self) -> bool {
        self.bridge.on_r() > 0
    }

    /// Keeps the guest's ACL `bytes`, which R has no room for while the bridge's own packets
    /// are on R, until those complete: at most as many as those; past them, refused as a
    /// packet past the guest's share is.
    pub(super) fn wait_for_answers(&mut self, bytes: &[u8]) {
        let room = self.bridge.waiting.len() < self.bridge.on_r();
        if !room || self.bridge.waiting.push(bytes.to_vec()).is_err() {
            self.counts
                .note("ACL data from G past its share of R's buffers, dropped");
        }
    }

    /// The guest's packets that waited for the bridge's answers go to R as it has room, oldest
    /// first; one whose link is gone goes nowhere, counted.
    pub(super) fn release_waiting(&mut self) {
        loop {
            let first = self.bridge.waiting.front();
            let Some(handle) = first.map(|p| hci::handle_at(p, 0)) else {
                return;
            };
            let sent = self.buffers.send(&self.owners, Stack::Guest, handle);
            if sent == Err(Refusal::Full) {
                return;
            }
            let Some(packet) = self.bridge.waiting.pop() else {
                return;
            };
            match sent {
                Ok(()) => self.data_to_r(handle, &packet),
                Err(_) => self.counts.note(WAITED_GONE),
            }
        }
    }

    /// R's link on `handle` ended: the bridge's packets on it, and what it did for it, are gone
    /// with it.
    pub(super) fn bridge_closed(&mut self, handle: u16) {
        self.bridge.answers.remove(&handle);
        self.bridge.given.remove(&handle);
    }

    /// `stack`'s Reset, as it starts: the guest's packets waiting for the bridge's answers go,
    /// as a controller's Reset flushes them; the host's forgets what the bridge did for its
    /// links.
    pub(super) fn bridge_reset(&mut self, stack: Stack) {
        match stack {
            Stack::Guest => self.bridge.waiting.clear(),
            Stack::Host => self.bridge.given.clear(),
        }
    }
}

#[cfg(test)]
mod tests;

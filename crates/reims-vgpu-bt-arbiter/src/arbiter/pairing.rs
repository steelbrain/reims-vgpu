//! Who an inbound classic connection is for, and who holds each peer's link key.
//!
//! - **The probe.** The host's kernel answers a controller's Link Key Request from the keys its
//!   stack loaded into it, and where it has no link to the peer it does nothing else
//!   (read-from-code: net/bluetooth/hci_event.c, hci_link_key_request_evt). So the arbiter asks
//!   H for its key for a peer by sending H a Link Key Request, and takes H's Link Key Request
//!   Reply or Negative Reply for itself: it never reaches R, and H is answered with a Command
//!   Complete of success, as R answers one. Of a key, the arbiter keeps only its keyed hash
//!   ([`crate::records`]), and the key itself only while the guest's pairing it was probed for
//!   lasts, for the bridge, which keeps the one key it shares ([`super::bridge`]). A probe waits
//!   [`PROBE_MS`] for H's answer, asks once more, and waits as long again; at most
//!   [`MAX_PROBES`] run at once.
//! - **The liveness probe.** Once each of H's Resets ends, the arbiter probes the all-zero
//!   address, for which no key exists: a kernel under mgmt answers it with the Negative Reply
//!   (INFERRED), and one without mgmt answers no probe (read-from-code: the same function), and
//!   holds no key either, keys reaching it only through mgmt. So a probe H does not answer
//!   means H holds no key, but where H answered the liveness probe. Where H answered none and
//!   none runs, as before H's first Reset since the arbiter began, no probe goes: H is taken
//!   to hold no key.
//! - **H down.** The runner tells the arbiter when a write to H fails because H is down
//!   ([`Arbiter::host_down`]): every probe then ends without H's answer, until H's next Reset.
//! - **The inbound decision.** R's Connection Request from a peer no stack has a link or pending
//!   link to ([`super::classic`] routes the rest) goes:
//!   - where the peer's key is shared, to the side that last held a link to it, with no probe
//!     ([`super::bridge`]);
//!   - where a guest claims the peer's key ([`crate::records`]) and H's key for the peer is
//!     absent or the one it had at the claim: to that guest, where it is here; where it is
//!     away, to the host where H holds that key, the peer being one the host's user paired
//!     too, or where the host is the discoverable stack, its user waiting for a device to come
//!     in; and else it is rejected, the peer being a VM's alone;
//!   - where a guest claims the key and H holds another now: to the host, whose newer pairing
//!     ends the claim;
//!   - where a guest claims the key and H, under mgmt, does not answer, or H is down and was
//!     seen to hold another key since the claim: rejected, this time;
//!   - where no guest claims the key: to the host where H holds a key or does not answer, and
//!     else to the discoverable stack, or the host where neither is. Where the guest is not the
//!     discoverable stack, such a request goes to the host at once, with no probe.
//!
//!   A request for the guest is rejected where the guest wants no page scan. A reject is the
//!   arbiter's own Reject Connection Request with reason Limited Resources, so that the peer
//!   sees a computer that is away and never lands on a stack without its key; its retry is
//!   decided again, and the reject's Connection Complete goes to no stack.
//! - **A guest gone for good.** No one tells the arbiter that a VM was deleted, and it needs no
//!   word: a guest that never comes back is one that is away. The host has the peers its user
//!   paired too, as above, by the host's own key: a peer that took a guest's key since refuses
//!   it, and its user pairs it again. The host's own create to a peer it holds no key for, by
//!   its user's connect or pairing, ends the claim, with the guest's key given to it
//!   ([`super::bridge`]) or with its own new one.
//! - **A guest's pairing.** R's Link Key Request for a guest's link waits on a probe of H. It
//!   then goes to the guest, but where H, under mgmt, did not answer, or H is down and was seen
//!   to hold a key for the peer: there the pairing is refused, the arbiter answering R's request
//!   with the Negative Reply and R's IO Capability Request or PIN Code Request for the peer
//!   that follows with its own negative reply, IO Capability's with reason Pairing Not Allowed.
//!   The guest hears R's failed Simple Pairing Complete and Authentication Complete, and its
//!   next try probes again. Where the guest holds a shared key's stand-in for the peer, the
//!   request goes to it all the same, and the pairing is refused so only where the guest
//!   answers it with the Negative Reply. The guest's answer may make the bridge, or be
//!   carried by it ([`super::bridge`]).
//! - **The records.** A guest's Link Key Notification, and its own Link Key Request Reply that
//!   an Authentication Complete of success follows, make its claim on the peer's key, with the
//!   host's key its probe saw and the guest's key, of the type a notification gave, for the
//!   bridge ([`super::bridge`]); its Negative Reply ends its claim; the host's Link Key
//!   Notification makes the host's key current and ends every claim on the peer; and each of
//!   H's answers to a probe keeps H's key for the peer, or that it holds none.

use reims_vgpu_wireless::bluetooth::h4;

use super::classic::REJECT_CONNECTION;
use super::{Arbiter, End, Stack, Step, Then};
use crate::bounded::Table;
use crate::connects::Ending;
use crate::hci::{self, Command, Event};
use crate::records::{Claim, LinkKey, Records, Shared};

/// How long a probe waits for H's answer before it asks again, and again before it ends: 1 s
/// (INFERRED: H's kernel answers behind at most the one command it has in flight, which R
/// answers in milliseconds, its own command timeout being 2 s). Both waits end well inside R's
/// Connection Accept Timeout, about 20 s, as [`super::classic`]'s offers do.
pub(super) const PROBE_MS: u64 = 1000;

/// How many times a probe asks H.
const PROBE_TRIES: u8 = 2;

/// The most probes at once (INFERRED: a peer pages R once at a time, and [`super::classic`]
/// keeps at most 8 requests offered).
const MAX_PROBES: usize = 8;

/// The most guest pairings kept between R's events (INFERRED: as [`MAX_PROBES`]). Past it, one
/// kept is dropped, its claim then not made.
const MAX_PENDING: usize = 8;

/// The liveness probe's address, for which no key exists.
const NOWHERE: [u8; 6] = [0; 6];

/// Link Key Request Reply.
pub(super) const LINK_KEY_REPLY: u16 = 0x040b;
/// Link Key Request Negative Reply.
pub(super) const LINK_KEY_NEGATIVE: u16 = 0x040c;
/// PIN Code Request Negative Reply.
const PIN_NEGATIVE: u16 = 0x040e;
/// IO Capability Request Negative Reply.
const IO_CAPABILITY_NEGATIVE: u16 = 0x0434;

/// The status Limited Resources, the arbiter's reason for a reject (INFERRED: a busy or absent
/// computer's).
const LIMITED_RESOURCES: u8 = 0x0d;
/// The status Pairing Not Allowed.
const PAIRING_NOT_ALLOWED: u8 = 0x18;

/// The kind counted for each request from a guest's peer rejected because that guest is away.
const GUEST_AWAY: &str = "a connection request from a peer of a guest that is away, rejected";
/// The kind counted for each request from a guest's peer rejected because H did not answer.
const UNANSWERED: &str =
    "a connection request from a guest's peer, rejected: H did not answer its key probe";
/// The kind counted for each request for the guest rejected because it wants no page scan.
const NOT_CONNECTABLE: &str = "a connection request for a guest that wants no page scan, rejected";
/// The kind counted for each guest pairing refused because H did not answer.
pub(super) const PAIRING_REFUSED: &str =
    "a guest pairing refused: the host did not say whether it holds a key for the peer";
/// The kind counted for each probe past the probes kept, which ends at once with no answer.
const PROBES_FULL: &str = "a host key probe past the probes kept, taken as unanswered";
/// The kind counted for each guest key not recorded because the guest named no identity.
const UNRECORDED: &str = "a guest's key for a peer not recorded: the guest named no identity";
/// The kind counted for each of the arbiter's rejects R refused.
const REJECT_REFUSED: &str = "the arbiter's reject of a connection request, refused by R";
/// The kind counted for each of the arbiter's negative replies for a refused pairing R refused.
const NEGATIVE_REFUSED: &str = "the arbiter's negative reply for a refused pairing, refused by R";

/// The link key `params` carry at `at`, where they are long enough.
fn key_at(params: &[u8], at: usize) -> Option<LinkKey> {
    let key = params.get(at..).and_then(|k| k.first_chunk::<16>());
    key.map(|k| LinkKey(*k))
}

/// What H's answer to a probe said.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Answer {
    /// H holds a key for the peer: its hash, and the key, for the bridge.
    Key(u64, LinkKey),
    /// H holds no key for the peer, or answers no probe at all.
    NoKey,
    /// H, under mgmt, did not answer.
    Unanswered,
    /// H is down.
    Down,
}

/// What a probe is for.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Purpose {
    /// Whether H answers probes at all.
    Liveness,
    /// R's Connection Request from the peer, held until the probe ends.
    Inbound(Event),
    /// R's Link Key Request for a guest's link to the peer, held until the probe ends.
    Pairing(Event),
}

/// A probe H has not answered.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Probe {
    /// What it is for.
    purpose: Purpose,
    /// When it last asked H.
    since: u64,
    /// How many times it asked H.
    tries: u8,
}

impl Probe {
    /// When it next needs the time: [`PROBE_MS`] after it last asked H.
    fn due(&self) -> u64 {
        self.since.saturating_add(PROBE_MS)
    }
}

/// What the arbiter keeps of a guest's pairing between R's events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pending {
    /// R's Link Key Request went to the guest, after its probe.
    Let(Probed),
    /// The guest answered with its own key, H's key then as above, and that key: the claim
    /// waits on success.
    Replied(Option<u64>, Option<LinkKey>),
    /// The pairing is refused: R's next IO Capability or PIN Code Request for the peer too.
    Refused,
    /// The bridge answered R with H's key: the guest is given the stand-in for it at the
    /// authentication's success, and the records keep the shared key ([`super::bridge`]).
    Bridging(Shared),
    /// The peer refused the bridge's key: R's next Link Key Request for it goes to the guest,
    /// whose own pairing runs.
    Unbridged,
}

/// What R's Link Key Request for a guest's link found, which went to the guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Probed {
    /// The hash of H's key for the peer then, if it held one.
    host_key: Option<u64>,
    /// That key, for the bridge.
    host: Option<LinkKey>,
    /// Whether the pairing is refused where the guest answers with the Negative Reply: H,
    /// under mgmt, did not answer, or H is down and was seen to hold a key for the peer, the
    /// request having gone to the guest as it holds a stand-in for the peer.
    refuse: bool,
    /// Whether the bridge may answer for the guest: its own create made the link, and the
    /// peer did not refuse the bridge's key on it ([`Pending::Unbridged`]).
    bridge: bool,
}

/// The probes, the guests' pairings, and the records of whose each peer's key is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Pairing {
    /// The probes H has not answered, by peer.
    probes: Table<[u8; 6], Probe>,
    /// The guests' pairings, by peer.
    pub(super) pending: Table<[u8; 6], Pending>,
    /// Whether H answers probes (it is under mgmt), from the liveness probe since its last
    /// Reset; not known until that probe ends.
    mgmt: Option<bool>,
    /// Whether the liveness probe goes once H's Reset ends.
    liveness_due: bool,
    /// Whether H is down, by the runner's word, until its next Reset.
    pub(super) host_down: bool,
    /// Whose each peer's key is.
    pub(super) records: Records,
}

impl Pairing {
    /// No probes and no pairings, with empty records under an all-zero key until the runner
    /// loads its own ([`Arbiter::load_records`]).
    pub(super) fn new() -> Pairing {
        Pairing {
            probes: Table::new(MAX_PROBES),
            pending: Table::new(MAX_PENDING),
            mgmt: None,
            liveness_due: false,
            host_down: false,
            records: Records::new([0; 16]),
        }
    }
}

impl Arbiter {
    /// Takes the records of whose each peer's key is ([`crate::records`]), which the runner
    /// loads at its start: from the service's state file, or new from random bytes where it has
    /// none.
    pub fn load_records(&mut self, records: Records) {
        self.pairing.records = records;
    }

    /// The records' bytes where they changed since the last call, for the runner to save.
    pub fn records_to_save(&mut self) -> Option<Vec<u8>> {
        let records = &mut self.pairing.records;
        records.take_changed().then(|| records.to_bytes())
    }

    /// The records of whose each peer's key is.
    pub fn records(&self) -> &Records {
        &self.pairing.records
    }

    /// A write to H failed because H is down (its index neither up nor initialising): every
    /// probe ends without H's answer, now and until H's next Reset.
    pub fn host_down(&mut self) {
        self.pairing.host_down = true;
        let peers: Vec<[u8; 6]> = self.pairing.probes.iter().map(|(p, _)| *p).collect();
        for peer in peers {
            if let Some(probe) = self.pairing.probes.remove(&peer) {
                self.probe_ended(peer, probe.purpose, Answer::Down);
            }
        }
        self.pump();
    }

    /// `stack`'s Reset, as it starts. The host's powers its stack on again: H is up, and
    /// whether it answers probes is asked again once its Reset ends. The guest's ends the
    /// pairings kept for its links.
    pub(super) fn pairing_reset(&mut self, stack: Stack) {
        match stack {
            Stack::Host => {
                self.pairing.host_down = false;
                self.pairing.mgmt = None;
                self.pairing.liveness_due = true;
                self.pairing.probes.remove(&NOWHERE);
            }
            Stack::Guest => self.pairing.pending.clear(),
        }
    }

    /// Asks H for its key for `peer`, for `purpose`: Ok where the probe went, else the answer
    /// there is at once (H down; no key where H answers no probe, or has not reset since the
    /// arbiter began, the liveness probe not yet sent; no answer where the probes are full).
    fn probe(&mut self, peer: [u8; 6], purpose: Purpose) -> Result<(), (Purpose, Answer)> {
        if self.pairing.host_down {
            return Err((purpose, Answer::Down));
        }
        let live = self.pairing.probes.contains_key(&NOWHERE);
        let liveness = matches!(purpose, Purpose::Liveness);
        if self.pairing.mgmt != Some(true) && !live && !liveness {
            return Err((purpose, Answer::NoKey));
        }
        let probes = &self.pairing.probes;
        if probes.contains_key(&peer) || probes.len() >= probes.capacity() {
            self.counts.note(PROBES_FULL);
            return Err((purpose, self.unanswered()));
        }
        let probe = Probe {
            purpose,
            since: self.now,
            tries: 1,
        };
        let _ = self.pairing.probes.insert(peer, probe);
        self.send(End::Host, h4::event(hci::LINK_KEY_REQUEST, &peer));
        Ok(())
    }

    /// What a probe H did not answer says: that H did not, where H answered the liveness
    /// probe, and else that it holds no key.
    fn unanswered(&self) -> Answer {
        if self.pairing.mgmt == Some(true) {
            Answer::Unanswered
        } else {
            Answer::NoKey
        }
    }

    /// H's Link Key Request Reply or Negative Reply `c`, where it answers a probe: taken here,
    /// H's key for the peer kept, and H answered with a Command Complete of success, as R
    /// answers one. True where it was; R never sees it.
    pub(super) fn probe_answered(&mut self, c: &Command) -> bool {
        let key = match c.opcode {
            LINK_KEY_REPLY => c.params.get(6..).and_then(|k| k.first_chunk::<16>()),
            LINK_KEY_NEGATIVE => None,
            _ => return false,
        };
        let peer = hci::peer_at(&c.params, 0);
        let Some(probe) = self.pairing.probes.remove(&peer) else {
            return false;
        };
        let mut returns = vec![hci::SUCCESS];
        returns.extend_from_slice(&peer);
        self.send(End::Host, hci::command_complete(c.opcode, &returns));
        let answer = match key {
            Some(key) => Answer::Key(self.pairing.records.hash(key), LinkKey(*key)),
            None => Answer::NoKey,
        };
        if probe.purpose == Purpose::Liveness {
            self.pairing.mgmt = Some(true);
            return true;
        }
        match answer {
            Answer::Key(key, _) => self.pairing.records.host_keyed(peer, key, false),
            _ => self.pairing.records.host_unkeyed(peer),
        }
        self.probe_ended(peer, probe.purpose, answer);
        true
    }

    /// When a probe next needs [`Arbiter::at`]: [`PROBE_MS`] after it last asked H.
    pub(super) fn pairing_deadline(&self) -> Option<u64> {
        self.pairing.probes.iter().map(|(_, p)| p.due()).min()
    }

    /// What the probes do now, where there is something: the liveness probe once H's Reset has
    /// ended, or a probe H has not answered for [`PROBE_MS`] asked again, or ended without an
    /// answer. True where one was done.
    pub(super) fn pairing_due(&mut self) -> bool {
        if self.pairing.liveness_due && !self.resetting(Stack::Host) {
            self.pairing.liveness_due = false;
            if let Err((purpose, answer)) = self.probe(NOWHERE, Purpose::Liveness) {
                self.probe_ended(NOWHERE, purpose, answer);
            }
            return true;
        }
        let now = self.now;
        let due = self.pairing.probes.iter().find(|(_, p)| now >= p.due());
        let Some(peer) = due.map(|(peer, _)| *peer) else {
            return false;
        };
        let probes = &mut self.pairing.probes;
        if let Some(p) = probes.get_mut(&peer).filter(|p| p.tries < PROBE_TRIES) {
            p.tries = p.tries.saturating_add(1);
            p.since = now;
            self.send(End::Host, h4::event(hci::LINK_KEY_REQUEST, &peer));
            return true;
        }
        let Some(probe) = probes.remove(&peer) else {
            return true;
        };
        if probe.purpose == Purpose::Liveness {
            // A kernel without mgmt answers no probe, and holds no key.
            self.pairing.mgmt = Some(false);
            return true;
        }
        let answer = self.unanswered();
        self.probe_ended(peer, probe.purpose, answer);
        true
    }

    /// `peer`'s probe ended with `answer`: what it was for goes on.
    fn probe_ended(&mut self, peer: [u8; 6], purpose: Purpose, answer: Answer) {
        match purpose {
            Purpose::Liveness => {}
            Purpose::Inbound(event) => self.decide(peer, event, answer),
            Purpose::Pairing(event) => self.pairing_probed(peer, event, answer),
        }
    }

    /// R's Connection Request `event` from `peer`, which no stack has a link or pending link to:
    /// where the peer's key is shared, to the side the bridge names, and else to the host at
    /// once where no guest claims the peer's key and the guest is not discoverable; else
    /// decided once H's key for the peer is probed.
    pub(super) fn inbound(&mut self, event: Event, peer: [u8; 6]) {
        if let Some(to) = self.bridged_to(peer) {
            return self.offer_to(to, peer, event);
        }
        let claimed = self.pairing.records.claim(peer).is_some();
        if !claimed && self.discoverable() != Some(Stack::Guest) {
            return self.offer_to(Stack::Host, peer, event);
        }
        if let Err((purpose, answer)) = self.probe(peer, Purpose::Inbound(event)) {
            self.probe_ended(peer, purpose, answer);
        }
    }

    /// The inbound decision for R's Connection Request `event` from `peer`, with H's `answer`.
    fn decide(&mut self, peer: [u8; 6], event: Event, answer: Answer) {
        if self.peer_owner(peer).is_some() {
            // A link or pending link to the peer came meanwhile: the request is its stack's.
            return self.classic_requested(event);
        }
        let to = match self.pairing.records.claim(peer) {
            Some((id, claim)) => match answer {
                Answer::Key(key, _) if claim.host_key != Some(key) => {
                    // The host paired the peer again since the guest's claim.
                    self.pairing.records.host_keyed(peer, key, true);
                    Stack::Host
                }
                Answer::Unanswered => return self.reject(peer, UNANSWERED),
                Answer::Down if self.rekeyed(peer, claim) => return self.reject(peer, UNANSWERED),
                _ if self.guest_is(id) => Stack::Guest,
                Answer::Key(..) => Stack::Host,
                Answer::NoKey if self.discoverable() == Some(Stack::Host) => Stack::Host,
                _ => return self.reject(peer, GUEST_AWAY),
            },
            None => match answer {
                Answer::Key(..) | Answer::Unanswered => Stack::Host,
                Answer::NoKey | Answer::Down => self.discoverable().unwrap_or(Stack::Host),
            },
        };
        if to == Stack::Guest && !self.connectable(Stack::Guest) {
            return self.reject(peer, NOT_CONNECTABLE);
        }
        self.offer_to(to, peer, event);
    }

    /// Whether H was seen to hold a key for `peer` other than the one it held at `claim`.
    fn rekeyed(&self, peer: [u8; 6], claim: Claim) -> bool {
        let held = self.pairing.records.host_key(peer);
        held.is_some_and(|key| claim.host_key != Some(key))
    }

    /// Whether the guest here is the one whose identity hashes to `id`.
    pub(super) fn guest_is(&self, id: u64) -> bool {
        let Some(identity) = self.identity().filter(|_| !self.detached) else {
            return false;
        };
        self.pairing.records.hash(&identity) == id
    }

    /// Rejects R's Connection Request from `peer` with Limited Resources, counting `kind`: the
    /// reject's Connection Complete goes to no stack.
    pub(super) fn reject(&mut self, peer: [u8; 6], kind: &'static str) {
        self.counts.note(kind);
        self.refuse_peer(peer);
        let mut params = peer.to_vec();
        params.push(LIMITED_RESOURCES);
        let reject = Command {
            opcode: REJECT_CONNECTION,
            params,
        };
        self.own_step(Step::new(reject, Then::Quiet(REJECT_REFUSED)));
    }

    /// R's Link Key Request `event` for the guest's link to `peer`, with H's `answer`: to the
    /// guest, but refused where H, under mgmt, did not answer, or H is down and was seen to
    /// hold a key for the peer, and the guest holds no stand-in for the peer.
    fn pairing_probed(&mut self, peer: [u8; 6], event: Event, answer: Answer) {
        if self.peer_event_to(peer) != Some(Stack::Guest) {
            // The guest's link went meanwhile, or its Reset forgot it.
            return;
        }
        let refuse = match answer {
            Answer::Unanswered => true,
            Answer::Down => self.pairing.records.host_key(peer).is_some(),
            Answer::Key(..) | Answer::NoKey => false,
        };
        let records = &self.pairing.records;
        let shared = self.identity().and_then(|id| records.shared(id, peer));
        if refuse && shared.is_none() {
            self.counts.note(PAIRING_REFUSED);
            self.keep_pending(peer, Pending::Refused);
            let negative = Command {
                opcode: LINK_KEY_NEGATIVE,
                params: peer.to_vec(),
            };
            self.own_step(Step::new(negative, Then::Quiet(NEGATIVE_REFUSED)));
            return;
        }
        let (host_key, host) = match answer {
            Answer::Key(hash, key) => (Some(hash), Some(key)),
            _ => (None, None),
        };
        let unbridged = self.pairing.pending.get(&peer) == Some(&Pending::Unbridged);
        let probed = Probed {
            host_key,
            host,
            refuse,
            bridge: self.created_by(peer, Stack::Guest) && !unbridged,
        };
        self.keep_pending(peer, Pending::Let(probed));
        self.send(End::Guest, event.h4());
    }

    /// Keeps `pending` for the guest's pairing with `peer`, dropping another past the room.
    pub(super) fn keep_pending(&mut self, peer: [u8; 6], pending: Pending) {
        let kept = &mut self.pairing.pending;
        if !kept.contains_key(&peer) && kept.len() >= kept.capacity() {
            let first = kept.iter().next().map(|(p, _)| *p);
            if let Some(first) = first {
                kept.remove(&first);
            }
        }
        let _ = kept.insert(peer, pending);
    }

    /// R's `event`, about the link on `handle` or the peer it names, going to `to`, where it is
    /// a guest's pairing's or a key's. R's Link Key Request for a guest's link waits on a probe;
    /// R's IO Capability or PIN Code Request for a guest pairing refused is refused; a Link Key
    /// Notification, or an Authentication Complete of success, updates the records; and the
    /// bridge hears a guest's Link Key Notification, Authentication Complete and Encryption
    /// Change first, and the host's Authentication Complete and Encryption Change
    /// ([`super::bridge`]). The guest's Authentication Complete and Encryption Change end what its
    /// pairing pauses ([`super::inquiry`]). True where the event was taken, going to no stack.
    pub(super) fn pairing_event(
        &mut self,
        event: &Event,
        handle: Option<u16>,
        to: Option<Stack>,
    ) -> bool {
        let peer = hci::peer_at(&event.params, 0);
        let guests = to == Some(Stack::Guest);
        let hosts = to == Some(Stack::Host);
        let refused = self.pairing.pending.get(&peer) == Some(&Pending::Refused);
        match event.code {
            hci::LINK_KEY_REQUEST if guests => {
                let purpose = Purpose::Pairing(event.clone());
                if let Err((purpose, answer)) = self.probe(peer, purpose) {
                    self.probe_ended(peer, purpose, answer);
                }
                true
            }
            hci::IO_CAPABILITY_REQUEST | hci::PIN_CODE_REQUEST if guests && refused => {
                self.pairing.pending.remove(&peer);
                let mut params = peer.to_vec();
                let opcode = if event.code == hci::PIN_CODE_REQUEST {
                    PIN_NEGATIVE
                } else {
                    params.push(PAIRING_NOT_ALLOWED);
                    IO_CAPABILITY_NEGATIVE
                };
                let refusal = Command { opcode, params };
                self.own_step(Step::new(refusal, Then::Quiet(NEGATIVE_REFUSED)));
                true
            }
            hci::LINK_KEY_NOTIFICATION => {
                if guests && self.bridge_rekeyed(peer, event) {
                    return true;
                }
                self.key_notified(peer, event, to);
                false
            }
            hci::AUTHENTICATION_COMPLETE if guests => {
                if self.bridge_authenticated(event, handle) {
                    return true;
                }
                self.authenticated(event, handle);
                self.inquiry_pairing_ended(handle);
                false
            }
            hci::ENCRYPTION_CHANGE | hci::ENCRYPTION_CHANGE_V2 if guests => {
                self.bridge_encrypted(event, handle);
                self.inquiry_pairing_ended(handle);
                false
            }
            hci::AUTHENTICATION_COMPLETE if hosts => self.given_authenticated(event, handle),
            hci::ENCRYPTION_CHANGE | hci::ENCRYPTION_CHANGE_V2 if hosts => {
                self.given_encrypted(event, handle);
                false
            }
            _ => false,
        }
    }

    /// R's Link Key Notification `event` for `peer`, going to `to`: the host's makes its key
    /// current, of the type it gives, ending every claim on the peer, and is every shared key
    /// of the peer's now; the guest's makes the guest's claim.
    fn key_notified(&mut self, peer: [u8; 6], event: &Event, to: Option<Stack>) {
        let Some(key) = event.params.get(6..).and_then(|k| k.first_chunk::<16>()) else {
            return;
        };
        match to {
            Some(Stack::Host) => {
                let key_type = hci::u8_at(&event.params, 22);
                let records = &mut self.pairing.records;
                records.host_paired(peer, LinkKey(*key), key_type);
            }
            Some(Stack::Guest) => {
                let host_key = match self.pairing.pending.remove(&peer) {
                    Some(Pending::Let(p)) => p.host_key,
                    Some(Pending::Replied(host_key, _)) => host_key,
                    _ => self.pairing.records.host_key(peer),
                };
                let key_type = hci::u8_at(&event.params, 22);
                self.guest_claims(peer, host_key, Some(LinkKey(*key)), Some(key_type));
            }
            None => {}
        }
    }

    /// R's Authentication Complete `event` for the guest's link on `handle`: where it succeeded
    /// after the guest answered with its own key, the guest's claim is made.
    fn authenticated(&mut self, event: &Event, handle: Option<u16>) {
        let Some(peer) = handle.and_then(|h| self.peer_by_handle(h)) else {
            return;
        };
        let pending = self.pairing.pending.remove(&peer);
        let status = hci::u8_at(&event.params, 0);
        if status != hci::SUCCESS {
            self.guest_ended(Ending::PairingFailed, status);
            return;
        }
        if let Some(Pending::Replied(host_key, key)) = pending {
            self.guest_claims(peer, host_key, key, None);
        }
    }

    /// The guest here holds `peer`'s current key, `key` of `key_type` where they are known, H's
    /// key then being `host_key`.
    fn guest_claims(
        &mut self,
        peer: [u8; 6],
        host_key: Option<u64>,
        key: Option<LinkKey>,
        key_type: Option<u8>,
    ) {
        let Some(identity) = self.identity() else {
            self.counts.note(UNRECORDED);
            return;
        };
        let records = &mut self.pairing.records;
        records.guest_paired(identity, peer, host_key);
        if let Some(key) = key {
            records.guest_key(identity, peer, key, key_type);
        }
    }

    /// The guest's command `c`, going to R, or none where the bridge took it. Its Link Key
    /// Request Reply goes with the shared key in place of a stand-in ([`super::bridge`]); one
    /// with its own key for its pairing waits on the pairing's success to make its claim. Its
    /// Negative Reply ends its claim, and makes the bridge where it may; else it refuses the
    /// pairing where H's silence does.
    pub(super) fn guest_replied(&mut self, mut c: Command) -> Option<Command> {
        let peer = hci::peer_at(&c.params, 0);
        let pending = self.pairing.pending.get(&peer).copied();
        match c.opcode {
            LINK_KEY_REPLY => {
                let host = match pending {
                    Some(Pending::Let(p)) => p.host_key.zip(p.host),
                    _ => None,
                };
                if self.bridge_swapped(peer, &mut c, host) {
                    // The shared key goes: the guest makes no claim.
                    self.pairing.pending.remove(&peer);
                } else if let Some(Pending::Let(p)) = pending {
                    let replied = Pending::Replied(p.host_key, key_at(&c.params, 6));
                    let _ = self.pairing.pending.insert(peer, replied);
                }
            }
            LINK_KEY_NEGATIVE => {
                if let Some(identity) = self.identity() {
                    self.pairing.records.guest_forgot(identity, peer);
                }
                let Some(Pending::Let(p)) = pending else {
                    return Some(c);
                };
                if let Some((hash, key)) = p.host_key.zip(p.host).filter(|_| p.bridge)
                    && self.bridge_made(peer, key, hash)
                {
                    return None;
                }
                if p.refuse {
                    // H's silence refuses a new pairing, the guest holding no key now.
                    self.counts.note(PAIRING_REFUSED);
                    self.keep_pending(peer, Pending::Refused);
                }
            }
            _ => {}
        }
        Some(c)
    }
}

#[cfg(test)]
mod tests;

//! BR/EDR's ACL links: whose each is, from the create or accept that made it.
//!
//! - **The peers table.** For each peer with a link or a pending link, its owner: the stack
//!   whose create or accept made it or is making it, or that R's request from the peer is
//!   offered to, or the host for a link R made with neither (the host's suspend filter's own
//!   accept). The guest's links' handles are given to it through [`crate::owners`], as its LE
//!   links' are, so every command, event and packet naming one goes by its owner; a link's
//!   Disconnection Complete frees its peer's entry. The entry also says whether the link came
//!   from its owner's own create, and whether it uses a key the guest and the host share
//!   ([`super::bridge`]).
//! - **Creates.** A stack's Create Connection is answered with Command Status at once and waits
//!   for R, which has one classic create at a time, the host's first. R's Connection Complete
//!   for it goes to the stack that made it, the link then being that stack's; R's refusal of
//!   the create ends it with a failed Connection Complete. The guest's create on R yields to
//!   the host's waiting behind it after [`super::Config::preempt_ms`]: the arbiter cancels it
//!   on R, its failed completion goes to no stack, and it is made again after the host's. A
//!   stack's cancel of its create still waiting ends it here, as R would.
//! - **Peers.** A command naming a peer reaches R only from the stack whose link or pending link
//!   to the peer it is. A peer no stack has one to is the host's, and the guest may name it only
//!   to create a link to it, or to ask its name or cancel that. The other stack's create toward
//!   the peer is answered ACL Connection Already Exists, as R answers a create toward a peer it
//!   is linked to.
//! - **Pairing and roles.** R's events naming a peer by its address ([`peer_of`]: the pairing
//!   requests and their results, Role Change, the remote host's features) go where an event
//!   naming the peer's link's handle goes: to the stack whose link or pending link to the peer
//!   it is ([`Arbiter::peer_event_to`]). So the stack making a link makes its key, and the
//!   replies naming the peer are taken from that stack alone, as every command naming the
//!   peer is.
//! - **Accepts.** R's Connection Request from a peer goes where an event about the peer goes,
//!   to the stack whose link or pending link to it is; one from a peer no stack has either to
//!   goes to the stack whose key the peer's is, or is rejected ([`super::pairing`]). It is
//!   offered to that stack: the stack's accept or reject goes to R, the other stack's is
//!   refused, and R's Connection Complete for it goes to that stack, the link its accept made
//!   then being the stack's. An accept ends the stack's create toward the peer still waiting,
//!   whose completion is the accept's. At most [`MAX_OFFERS`] requests are kept offered or
//!   accepted at once; one for the host past them goes to it untracked, as every request did
//!   before, and one for the guest is rejected, as the guest's accept of it would name a peer
//!   it has nothing to.
//! - **Rejects.** A request the arbiter rejects keeps its peer's entry, the host's, until R's
//!   Connection Complete for it, which goes to no stack, nor does any event about the peer
//!   meanwhile: so a create toward the peer meanwhile is answered ACL Connection Already
//!   Exists, as R would.
//!
//! A create or accept goes onto R after the steps the BR/EDR state modules put ahead of it
//! ([`Arbiter::before_link`]), and those modules hear of each create's or accept's end
//! ([`Arbiter::link_completed`]). A stack's Reset ends its create: one still waiting ends at
//! once, unheard, and one on R is cancelled, its completion going to neither stack and a link
//! it made being forgotten ([`super::reset`]).
//!
//! BR/EDR's other modules read the peers table through [`Arbiter::peer_owner`], whose link or
//! pending link to a peer it is, and [`Arbiter::peer_event_to`], where an event about a peer
//! goes.

use reims_vgpu_wireless::bluetooth::h4;

use super::{Arbiter, End, HOST_STATE, PREEMPTED, PerStack, Stack, Step, Then};
use crate::bounded::Table;
use crate::connects::{Beside, Ending};
use crate::hci::{self, Command, Event};

/// Create Connection, BR/EDR's.
const CREATE_CONNECTION: u16 = 0x0405;
/// Create Connection Cancel.
const CREATE_CONNECTION_CANCEL: u16 = 0x0408;
/// Accept Connection Request.
const ACCEPT_CONNECTION: u16 = 0x0409;
/// Reject Connection Request.
pub(super) const REJECT_CONNECTION: u16 = 0x040a;
/// Remote Name Request.
const REMOTE_NAME_REQUEST: u16 = 0x0419;
/// Remote Name Request Cancel.
const REMOTE_NAME_REQUEST_CANCEL: u16 = 0x041a;

/// Connection Complete's link type of an ACL link (volume 4, part E, 7.7.3).
const ACL_LINK: u8 = 0x01;
/// Connection Complete's link type of a SCO link.
const SCO_LINK: u8 = 0x00;

/// The most requests of R's kept offered or accepted at once (INFERRED: a peer pages R at most
/// once at a time, and R's Connection Accept Timeout ends each within about 20 s).
const MAX_OFFERS: usize = 8;

/// The kind counted for each classic create refused because the peers table was full.
const PEERS_FULL: &str = "a classic create past the peers table, refused";
/// The kind counted for each classic link R made that the peers table had no room for.
const LINK_NOT_KEPT: &str = "a classic link past the peers table, not kept";
/// The kind counted where a guest's classic link's handle could not be given to it.
const HANDLE_NOT_GIVEN: &str = "a classic link's handle past the owners table, not given";
/// The kind counted for each of the host's creates toward a peer the guest has a link or
/// pending link to, answered ACL Connection Already Exists.
const HOST_CREATE_TO_GUESTS: &str =
    "a classic create from H toward a peer of G's, answered already exists";
/// The kind counted for each of the guest's creates toward a peer the host has a link or
/// pending link to, answered ACL Connection Already Exists.
const GUEST_CREATE_TO_HOSTS: &str =
    "a classic create from G toward a peer of H's, answered already exists";
/// The kind counted for each of the host's other commands naming a peer the guest has a link
/// or pending link to, refused with Unknown Connection Identifier.
const HOST_NAMES_GUESTS: &str = "a command from H naming a peer of G's, refused";
/// The kind counted for each of the guest's other commands naming a peer the host has a link
/// or pending link to, refused with Unknown Connection Identifier.
const GUEST_NAMES_HOSTS: &str = "a command from G naming a peer of H's, refused";
/// The kind counted for each of the guest's commands naming a peer it has no link to, but a
/// create, a name request or its cancel, refused with Unknown Connection Identifier.
const GUEST_NAMES_NONE: &str = "a command from G naming a peer it has no link to, refused";
/// The kind counted for each Connection Request of R's past the offers kept, sent to the host
/// untracked.
const OFFERS_FULL: &str = "a classic connection request past the offers kept, untracked";
/// The kind counted for each Connection Request of R's for the guest past the offers kept,
/// rejected.
const GUEST_OFFERS_FULL: &str = "a classic connection request for G past the offers kept, rejected";

/// Whether the guest may send `opcode`, one of BR/EDR's naming a peer or a link's handle
/// ([`crate::classify`]): its creates and their cancels, its answers to the requests offered
/// to it, the commands on a link of its own that need no synchronous link, and its replies to
/// the pairing on a link of its own.
pub(super) fn guest_may(opcode: u16) -> bool {
    matches!(
        opcode,
        CREATE_CONNECTION
            | CREATE_CONNECTION_CANCEL
            | ACCEPT_CONNECTION
            | REJECT_CONNECTION
            | 0x040b // Link Key Request Reply
            | 0x040c // Link Key Request Negative Reply
            | 0x040d // PIN Code Request Reply
            | 0x040e // PIN Code Request Negative Reply
            | 0x040f // Change Connection Packet Type
            | 0x0411 // Authentication Requested
            | 0x0413 // Set Connection Encryption
            | 0x0415 // Change Connection Link Key
            | 0x041b // Read Remote Supported Features
            | 0x041c // Read Remote Extended Features
            | 0x041f // Read Clock Offset
            | 0x042b // IO Capability Request Reply
            | 0x042c // User Confirmation Request Reply
            | 0x042d // User Confirmation Request Negative Reply
            | 0x042e // User Passkey Request Reply
            | 0x042f // User Passkey Request Negative Reply
            | 0x0430 // Remote OOB Data Request Reply
            | 0x0433 // Remote OOB Data Request Negative Reply
            | 0x0434 // IO Capability Request Negative Reply
            | 0x0445 // Remote OOB Extended Data Request Reply
            | 0x0801 // Hold Mode
            | 0x0803 // Sniff Mode
            | 0x0804 // Exit Sniff Mode
            | 0x0805 // Park State
            | 0x0806 // Exit Park State
            | 0x0807 // QoS Setup
            | 0x0809 // Role Discovery
            | 0x080b // Switch Role
            | 0x080c // Read Link Policy Settings
            | 0x080d // Write Link Policy Settings
            | 0x0810 // Flow Specification
            | 0x0811 // Sniff Subrating
            | 0x0c08 // Flush
            | 0x0c27 // Read Automatic Flush Timeout
            | 0x0c28 // Write Automatic Flush Timeout
            | 0x0c36 // Read Link Supervision Timeout
            | 0x0c37 // Write Link Supervision Timeout
            | 0x0c53 // Refresh Encryption Key
            | 0x0c5f // Enhanced Flush
            | 0x0c60 // Send Keypress Notification
            | 0x1401 // Read Failed Contact Counter
            | 0x1402 // Reset Failed Contact Counter
            | 0x1403 // Read Link Quality
            | 0x1406 // Read AFH Channel Map
            | 0x1407 // Read Clock
    )
}

/// A peer's link or pending link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Peer {
    /// Whose it is.
    owner: Stack,
    /// What it is.
    link: Link,
    /// Whether its link came from its owner's own create.
    created: bool,
    /// Whether its link uses a key the guest and the host share ([`super::bridge`]).
    bridged: bool,
}

impl Peer {
    /// `owner`'s `link`, from no create of its own and on no shared key.
    fn new(owner: Stack, link: Link) -> Peer {
        Peer {
            owner,
            link,
            created: false,
            bridged: false,
        }
    }

    /// Whether it is R's ACL link.
    fn linked(self) -> bool {
        matches!(self.link, Link::Linked(_))
    }
}

/// A peer's link, or what makes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Link {
    /// Its owner's create, waiting for R or on R.
    Creating,
    /// R's Connection Request from the peer, offered to its owner.
    Offered,
    /// Its owner's accept of that request, sent to R.
    Accepting,
    /// The arbiter's reject of R's request from the peer, until R's Connection Complete for it.
    Refused,
    /// R's ACL link, on this handle.
    Linked(u16),
}

impl Link {
    /// Whether it is R's request from the peer, offered or accepted.
    fn offer(self) -> bool {
        matches!(self, Link::Offered | Link::Accepting)
    }
}

/// The classic create R has or is about to have.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Create {
    /// Whose it is.
    stack: Stack,
    /// The peer it pages.
    peer: [u8; 6],
    /// The stack's own command.
    command: Command,
    /// Whether R took it (its Command Status of success came).
    on_r: bool,
    /// Whether the arbiter cancelled it for the host's.
    cancelling: bool,
    /// Whether the stack cancelled it while the arbiter's cancel ran.
    dropped: bool,
    /// Whether its stack's Reset cancelled it: its completion goes to neither stack.
    reset: bool,
    /// What the adapter did beside it as it began.
    beside: Beside,
}

/// What the arbiter keeps of the stacks' classic links and creates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Classic {
    /// Each peer's link or pending link, by its address: at most [`super::Config::owners`]
    /// peers, R having a handle for each link, and each stack one create.
    peers: Table<[u8; 6], Peer>,
    /// The classic create R has or is about to have: one at a time.
    creating: Option<Create>,
    /// Each stack's create that waits for R's: one at most.
    waiting: PerStack<Option<Command>>,
    /// Since when the host's create has waited behind the guest's.
    host_since: Option<u64>,
}

impl Classic {
    /// No links or creates, with room for `capacity` peers.
    pub(super) fn new(capacity: usize) -> Classic {
        Classic {
            peers: Table::new(capacity),
            creating: None,
            waiting: PerStack::both(None),
            host_since: None,
        }
    }
}

/// R's Connection Complete for a classic create toward `peer` that ended with `status` and no
/// link (volume 4, part E, 7.7.3), as a controller sends it.
fn failed_completion(status: u8, peer: [u8; 6]) -> Vec<u8> {
    let mut p = vec![status, 0, 0];
    p.extend_from_slice(&peer);
    p.extend_from_slice(&[ACL_LINK, 0]);
    h4::event(hci::CONNECTION_COMPLETE, &p)
}

/// The peer an event of R's is about, where it names one by its address (volume 4, part E,
/// 7.7: each event's parameters): the pairing on a link to it, its role and its host's
/// features. Role Change and Simple Pairing Complete give their status first.
pub(super) fn peer_of(event: &Event) -> Option<[u8; 6]> {
    let at = match event.code {
        hci::ROLE_CHANGE | hci::SIMPLE_PAIRING_COMPLETE => 1,
        hci::PIN_CODE_REQUEST
        | hci::LINK_KEY_REQUEST
        | hci::LINK_KEY_NOTIFICATION
        | hci::IO_CAPABILITY_REQUEST
        | hci::IO_CAPABILITY_RESPONSE
        | hci::USER_CONFIRMATION_REQUEST
        | hci::USER_PASSKEY_REQUEST
        | hci::REMOTE_OOB_DATA_REQUEST
        | hci::USER_PASSKEY_NOTIFICATION
        | hci::KEYPRESS_NOTIFICATION
        | hci::REMOTE_HOST_FEATURES => 0,
        _ => return None,
    };
    Some(hci::peer_at(&event.params, at))
}

impl Arbiter {
    /// The stack whose link or pending link to `peer` it is, if any.
    pub(super) fn peer_owner(&self, peer: [u8; 6]) -> Option<Stack> {
        self.classic.peers.get(&peer).map(|p| p.owner)
    }

    /// Where R's event about `peer` goes ([`peer_of`]): to the stack whose link or pending link
    /// to the peer it is, as an event naming the link's handle goes; to neither where that
    /// stack's Reset forgot the link or cancelled the create, or where the arbiter rejected
    /// R's request from the peer; to the host where no stack has one.
    pub(super) fn peer_event_to(&self, peer: [u8; 6]) -> Option<Stack> {
        let Some(p) = self.classic.peers.get(&peer) else {
            return Some(Stack::Host);
        };
        match p.link {
            Link::Linked(handle) => self.to_of(handle),
            Link::Offered | Link::Accepting => Some(p.owner),
            Link::Refused => None,
            Link::Creating => {
                let creating = self.classic.creating.as_ref();
                let cancelled = creating.is_some_and(|k| k.peer == peer && k.reset);
                (!cancelled).then_some(p.owner)
            }
        }
    }

    /// Why `stack`'s `opcode`, naming `peer`, is refused before it is queued, if it is: the
    /// status it is answered with and the kind counted. A create or accept is also refused
    /// where a BR/EDR module refuses its link ([`Arbiter::link_refusal`]).
    pub(super) fn peer_refusal(
        &self,
        stack: Stack,
        opcode: u16,
        peer: [u8; 6],
    ) -> Option<(u8, &'static str)> {
        if stack == Stack::Guest && !super::guest_may_bredr(opcode) {
            return Some((hci::COMMAND_DISALLOWED, HOST_STATE));
        }
        if matches!(opcode, CREATE_CONNECTION | ACCEPT_CONNECTION)
            && let Some(refusal) = self.link_refusal(stack, opcode)
        {
            return Some(refusal);
        }
        let owner = self.peer_owner(peer);
        if owner == Some(stack) {
            return None;
        }
        if owner.is_some() && opcode == CREATE_CONNECTION {
            let kind = match stack {
                Stack::Host => HOST_CREATE_TO_GUESTS,
                Stack::Guest => GUEST_CREATE_TO_HOSTS,
            };
            return Some((hci::ACL_EXISTS, kind));
        }
        if owner.is_some() {
            let kind = match stack {
                Stack::Host => HOST_NAMES_GUESTS,
                Stack::Guest => GUEST_NAMES_HOSTS,
            };
            return Some((hci::UNKNOWN_CONNECTION, kind));
        }
        let anyones = matches!(
            opcode,
            CREATE_CONNECTION | REMOTE_NAME_REQUEST | REMOTE_NAME_REQUEST_CANCEL
        );
        if stack == Stack::Host || anyones {
            return None;
        }
        Some((hci::UNKNOWN_CONNECTION, GUEST_NAMES_NONE))
    }

    /// Plans `stack`'s Create Connection, Create Connection Cancel or Accept Connection Request:
    /// true where `c` is one the arbiter plans itself.
    pub(super) fn plan_classic(&mut self, stack: Stack, c: &Command) -> bool {
        match c.opcode {
            CREATE_CONNECTION => self.classic_create(stack, c),
            CREATE_CONNECTION_CANCEL => return self.classic_cancel(stack, c),
            ACCEPT_CONNECTION => {
                let peer = hci::peer_at(&c.params, 0);
                self.classic_accept(stack, peer);
                let mut steps = self.before_link(stack, c.opcode, peer);
                steps.push(Step::new(c.clone(), Then::Answer(stack)));
                self.steps(stack, c.opcode, steps);
            }
            _ => return false,
        }
        true
    }

    /// Notes that `stack`'s command `c` was refused with `status` before it reached R, where it is
    /// the guest's Create Connection: for the host's link or connect to the peer, or else.
    pub(super) fn connect_refused(&mut self, stack: Stack, c: &Command, status: u8) {
        if stack != Stack::Guest || c.opcode != CREATE_CONNECTION {
            return;
        }
        let peer = self.classic.peers.get(&hci::peer_at(&c.params, 0));
        let ending = match peer.filter(|p| p.owner == Stack::Host) {
            Some(p) if p.link == Link::Creating => Ending::HostConnects,
            Some(_) => Ending::HostHas,
            None => Ending::Refused,
        };
        self.guest_ended(ending, status);
    }

    /// Whose classic create R has or is about to have.
    fn classic_creating_of(&self) -> Option<Stack> {
        self.classic.creating.as_ref().map(|k| k.stack)
    }

    /// A stack's Create Connection: refused where it has one already, or a link or pending link
    /// to the peer, as R would; else answered with Command Status at once, and kept until R is
    /// free for it.
    fn classic_create(&mut self, stack: Stack, c: &Command) {
        let op = c.opcode;
        let peer = hci::peer_at(&c.params, 0);
        let creating = self.classic.creating.as_ref();
        let busy =
            self.classic.waiting.get(stack).is_some() || creating.is_some_and(|k| k.stack == stack);
        if busy {
            self.connect_refused(stack, c, hci::COMMAND_DISALLOWED);
            return self.reply(stack, op, hci::COMMAND_DISALLOWED);
        }
        if self.peer_owner(peer).is_some() {
            self.connect_refused(stack, c, hci::ACL_EXISTS);
            return self.reply(stack, op, hci::ACL_EXISTS);
        }
        let entry = Peer::new(stack, Link::Creating);
        if self.classic.peers.insert(peer, entry).is_err() {
            self.connect_refused(stack, c, hci::COMMAND_DISALLOWED);
            return self.refuse(stack, op, hci::COMMAND_DISALLOWED, PEERS_FULL);
        }
        self.reply(stack, op, hci::SUCCESS);
        *self.classic.waiting.get_mut(stack) = Some(c.clone());
        if stack == Stack::Host && self.classic_creating_of() == Some(Stack::Guest) {
            self.classic.host_since = Some(self.now);
        }
    }

    /// A stack's Create Connection Cancel, where the arbiter answers it: its create still
    /// waiting ends here, with R's answers to a cancel; where the arbiter's own cancel of its
    /// create runs, that cancel's failed completion is the stack's. True where it did; else
    /// the cancel goes to R.
    fn classic_cancel(&mut self, stack: Stack, c: &Command) -> bool {
        let peer = hci::peer_at(&c.params, 0);
        let waits = self.classic.waiting.get(stack).as_ref();
        if waits.is_some_and(|w| hci::peer_at(&w.params, 0) == peer) {
            *self.classic.waiting.get_mut(stack) = None;
            if stack == Stack::Host {
                self.classic.host_since = None;
            }
            self.create_gone(peer, stack);
            self.cancel_answered(stack, peer);
            self.send(
                stack.end(),
                failed_completion(hci::UNKNOWN_CONNECTION, peer),
            );
            return true;
        }
        let mine = self.classic.creating.as_mut();
        match mine.filter(|k| k.stack == stack && k.peer == peer) {
            Some(k) if k.cancelling => {
                k.dropped = true;
                self.cancel_answered(stack, peer);
                true
            }
            _ => false,
        }
    }

    /// Answers `stack`'s Create Connection Cancel toward `peer` with success, as R does.
    fn cancel_answered(&mut self, stack: Stack, peer: [u8; 6]) {
        let mut returns = vec![hci::SUCCESS];
        returns.extend_from_slice(&peer);
        let answer = hci::command_complete(CREATE_CONNECTION_CANCEL, &returns);
        self.send(stack.end(), answer);
    }

    /// When the guest's classic create on R yields to the host's waiting behind it:
    /// [`super::Config::preempt_ms`] after the host's began to wait.
    pub(super) fn classic_deadline(&self) -> Option<u64> {
        let k = self.classic.creating.as_ref()?;
        let guest_on_r = k.stack == Stack::Guest && k.on_r && !k.cancelling;
        let behind = self.classic.waiting.host.is_some();
        let since = self.classic.host_since.filter(|_| guest_on_r && behind)?;
        Some(since.saturating_add(self.config.preempt_ms))
    }

    /// What the stacks' classic creates do now, where there is one: the guest's create on R
    /// cancelled for the host's, or the next create onto R, the host's first. True where one
    /// was done.
    pub(super) fn classic_due(&mut self) -> bool {
        if self.classic_deadline().is_some_and(|d| self.now >= d) {
            let Some(k) = self.classic.creating.as_mut() else {
                return false;
            };
            k.cancelling = true;
            let cancel = Command {
                opcode: CREATE_CONNECTION_CANCEL,
                params: k.peer.to_vec(),
            };
            self.own_step(Step::new(cancel, Then::Preempt));
            return true;
        }
        if self.classic.creating.is_some() {
            return false;
        }
        for stack in [Stack::Host, Stack::Guest] {
            if let Some(c) = self.classic.waiting.get_mut(stack).take() {
                self.start_classic(stack, c);
                return true;
            }
        }
        false
    }

    /// `stack`'s create `c` goes onto R, which has none, behind the steps the BR/EDR state
    /// modules put ahead of it.
    fn start_classic(&mut self, stack: Stack, c: Command) {
        let peer = hci::peer_at(&c.params, 0);
        if stack == Stack::Host {
            self.classic.host_since = None;
        }
        let beside = self.beside();
        let mut steps = self.before_link(stack, CREATE_CONNECTION, peer);
        // It goes whatever became of the steps ahead of it, which are no part of its answer.
        steps.push(Step::new(c.clone(), Then::Classic(stack)).always());
        self.classic.creating = Some(Create {
            stack,
            peer,
            command: c,
            on_r: false,
            cancelling: false,
            dropped: false,
            reset: false,
            beside,
        });
        if !self.script(stack, steps) {
            self.classic_failed(stack, hci::COMMAND_DISALLOWED);
        }
    }

    /// R answered `stack`'s classic create with `status`: R has it, or it ended without a link.
    pub(super) fn classic_answered(&mut self, stack: Stack, status: u8) {
        if status != hci::SUCCESS {
            let of_guest = |k: &&Create| k.stack == Stack::Guest && stack == k.stack;
            if let Some(k) = self.classic.creating.as_ref().filter(of_guest) {
                self.connects.note(Ending::RefusedByR, status, k.beside);
            }
            return self.classic_failed(stack, status);
        }
        if let Some(k) = self.classic.creating.as_mut().filter(|k| k.stack == stack) {
            k.on_r = true;
        }
    }

    /// `stack`'s classic create ended without a link, with `status`: the stack hears a failed
    /// completion, but where its Reset cancelled it.
    fn classic_failed(&mut self, stack: Stack, status: u8) {
        let Some(k) = self.classic.creating.take_if(|k| k.stack == stack) else {
            return;
        };
        self.create_gone(k.peer, stack);
        if !k.reset {
            self.send(stack.end(), failed_completion(status, k.peer));
        }
        self.link_completed((!k.reset).then_some(stack), k.peer, None);
    }

    /// What `step`'s answer changed in the stacks' classic links: R refused an accept, which
    /// ended without a link, and its offer with it.
    pub(super) fn classic_effects(&mut self, step: &Step, failed: bool) {
        if step.command.opcode != ACCEPT_CONNECTION || !failed {
            return;
        }
        let Then::Answer(stack) = step.then else {
            return;
        };
        let peer = hci::peer_at(&step.command.params, 0);
        self.offer_gone(peer, stack);
        self.link_completed(Some(stack), peer, None);
    }

    /// R's Connection Complete (volume 4, part E, 7.7.3: the status, the handle, the peer's
    /// address, then the link type). An ACL link's goes to the stack whose create made it, or
    /// to the host where no create did; a SCO link's goes to the host.
    pub(super) fn classic_completed(&mut self, event: Event) {
        let p = &event.params;
        let status = hci::u8_at(p, 0);
        let handle = hci::handle_at(p, 1);
        let peer = hci::peer_at(p, 3);
        if hci::u8_at(p, 9) != ACL_LINK {
            return self.sco_link_completed(event);
        }
        let success = status == hci::SUCCESS;
        let made = success.then_some(handle);
        if success {
            self.opened(handle, false);
        }
        let Some(k) = self.classic.creating.take_if(|k| k.peer == peer && k.on_r) else {
            return self.link_without_create(event, peer, made);
        };
        let of = k.stack;
        if k.reset || self.resetting(of) {
            // Its stack's Reset cancelled it, or resets now: the stack hears nothing of it, and
            // a link it made ends ([`super::reset`]).
            self.create_ended(peer, of, made);
            if let Some(h) = made {
                self.forget(h, of);
            }
            return self.link_completed(None, peer, made);
        }
        if k.cancelling && status == hci::UNKNOWN_CONNECTION {
            // The arbiter's cancel: the guest's create waits again, unless the guest cancelled
            // it meanwhile.
            if k.dropped {
                self.create_gone(peer, of);
                self.send(of.end(), event.h4());
            } else {
                self.counts.note(PREEMPTED);
                self.connects.note(Ending::GaveWay, status, k.beside);
                *self.classic.waiting.get_mut(of) = Some(k.command);
            }
            return self.link_completed(Some(of), peer, None);
        }
        if !success && of == Stack::Guest {
            self.connects.note(Ending::Failed, status, k.beside);
        }
        self.create_ended(peer, of, made);
        self.send(of.end(), event.h4());
        self.link_completed(Some(of), peer, made);
    }

    /// R's Connection Complete for an ACL link no create made: the stack's whose accept made
    /// it or whose offered request it ends, or the host's where there was none, as the host's
    /// suspend filter accepts a request itself; neither stack's where that stack resets, a link
    /// it made then forgotten, or where it ends the arbiter's reject.
    fn link_without_create(&mut self, event: Event, peer: [u8; 6], made: Option<u16>) {
        let entry = self.classic.peers.get(&peer);
        if made.is_none() && entry.is_some_and(|p| p.link == Link::Refused) {
            // The arbiter's reject: its completion goes to no stack.
            self.classic.peers.remove(&peer);
            return;
        }
        let owner = match self.classic.peers.get(&peer) {
            Some(p) if p.link != Link::Creating => p.owner,
            _ => Stack::Host,
        };
        match made {
            Some(h) => self.peer_linked(peer, owner, h, false),
            None => self.offer_gone(peer, owner),
        }
        if self.resetting(owner) {
            if let Some(h) = made {
                self.forget(h, owner);
            }
            return self.link_completed(None, peer, made);
        }
        self.send(owner.end(), event.h4());
        self.link_completed(Some(owner), peer, made);
    }

    /// R's Connection Complete for a SCO link: one of its synchronous links where it succeeded
    /// ([`crate::sco`]), the host's, or neither stack's where the host resets, the link then
    /// forgotten.
    fn sco_link_completed(&mut self, event: Event) {
        let p = &event.params;
        let handle = hci::handle_at(p, 1);
        let sco = hci::u8_at(p, 0) == hci::SUCCESS && hci::u8_at(p, 9) == SCO_LINK;
        if sco {
            self.sco_opened(handle, self.sco.legacy_air());
        }
        if self.resetting(Stack::Host) {
            if sco {
                self.sco.forget(handle);
            }
            return;
        }
        self.send(End::Host, event.h4());
    }

    /// `stack`'s create toward `peer` ended, with a link on `made` where R made one: the link is
    /// the stack's, from its own create; else the peer has none.
    fn create_ended(&mut self, peer: [u8; 6], stack: Stack, made: Option<u16>) {
        match made {
            Some(handle) => self.peer_linked(peer, stack, handle, true),
            None => self.create_gone(peer, stack),
        }
    }

    /// `peer`'s link on `handle` is `stack`'s, from its own create where `created` says, its
    /// handle given to the guest where it is the guest's; `stack` holds a link to the peer
    /// now, for the bridge ([`Arbiter::link_held`]).
    fn peer_linked(&mut self, peer: [u8; 6], stack: Stack, handle: u16, created: bool) {
        if stack == Stack::Guest && self.owners.give(handle, stack).is_err() {
            self.counts.note(HANDLE_NOT_GIVEN);
        }
        let entry = Peer {
            created,
            ..Peer::new(stack, Link::Linked(handle))
        };
        if self.classic.peers.insert(peer, entry).is_err() {
            self.counts.note(LINK_NOT_KEPT);
        }
        self.link_held(peer, stack);
    }

    /// The handle of the host's link to `peer`, where it has one.
    pub(super) fn host_link(&self, peer: [u8; 6]) -> Option<u16> {
        let p = self.classic.peers.get(&peer)?;
        match p.link {
            Link::Linked(handle) if p.owner == Stack::Host => Some(handle),
            _ => None,
        }
    }

    /// Whether `stack` has the link to `peer`, from its own create.
    pub(super) fn created_by(&self, peer: [u8; 6], stack: Stack) -> bool {
        let entry = self.classic.peers.get(&peer);
        entry.is_some_and(|p| p.owner == stack && p.created && p.linked())
    }

    /// Whether `peer`'s link uses a key the guest and the host share.
    pub(super) fn peer_bridged(&self, peer: [u8; 6]) -> bool {
        self.classic.peers.get(&peer).is_some_and(|p| p.bridged)
    }

    /// The guest's link to `peer` uses a key the guest and the host share now.
    pub(super) fn bridge_link(&mut self, peer: [u8; 6]) {
        let entry = self.classic.peers.get_mut(&peer);
        if let Some(p) = entry.filter(|p| p.owner == Stack::Guest && p.linked()) {
            p.bridged = true;
        }
    }

    /// R's Connection Request (volume 4, part E, 7.7.4: the peer's address, its class of
    /// device, then the link type). One for an ACL link from a peer a stack has a link or
    /// pending link to goes where an event about the peer goes ([`Arbiter::peer_event_to`]),
    /// and is offered to that stack; to no stack where that stack's Reset cancelled its create,
    /// R's timeout then ending it. One from another peer is decided by whose key the peer's is
    /// ([`super::pairing`]). One for a synchronous link goes to the host.
    pub(super) fn classic_requested(&mut self, event: Event) {
        let p = &event.params;
        let peer = hci::peer_at(p, 0);
        if hci::u8_at(p, 9) != ACL_LINK {
            self.send(End::Host, event.h4());
            return;
        }
        if !self.classic.peers.contains_key(&peer) {
            return self.inbound(event, peer);
        }
        let Some(to) = self.peer_event_to(peer) else {
            return;
        };
        if let Some(e) = self.classic.peers.get_mut(&peer)
            && e.link == Link::Creating
        {
            e.link = Link::Offered;
        }
        self.send(to.end(), event.h4());
    }

    /// R's Connection Request `event` from `peer`, which no stack has a link or pending link
    /// to, offered to `to`: kept while the offers have room. Past them, one for the host goes
    /// to it untracked, counted, as every request did before, and one for the guest is
    /// rejected.
    pub(super) fn offer_to(&mut self, to: Stack, peer: [u8; 6], event: Event) {
        let peers = self.classic.peers.iter();
        let offers = peers.filter(|(_, p)| p.link.offer()).count();
        let entry = Peer::new(to, Link::Offered);
        let kept = offers < MAX_OFFERS && self.classic.peers.insert(peer, entry).is_ok();
        if !kept {
            match to {
                Stack::Host => self.counts.note(OFFERS_FULL),
                Stack::Guest => return self.reject(peer, GUEST_OFFERS_FULL),
            }
        }
        self.send(to.end(), event.h4());
    }

    /// The arbiter rejects R's request from `peer`: the peer's entry is kept, the host's, until
    /// R's Connection Complete for the reject, and no event about the peer goes to a stack
    /// meanwhile. Where the peers table has no room, the completion goes to the host.
    pub(super) fn refuse_peer(&mut self, peer: [u8; 6]) {
        let entry = Peer::new(Stack::Host, Link::Refused);
        let _ = self.classic.peers.insert(peer, entry);
    }

    /// The peer of R's classic link on `handle`, where the peers table has it.
    pub(super) fn peer_by_handle(&self, handle: u16) -> Option<[u8; 6]> {
        let mut peers = self.classic.peers.iter();
        let linked = peers.find(|(_, p)| p.link == Link::Linked(handle));
        linked.map(|(peer, _)| *peer)
    }

    /// `stack`'s Accept Connection Request toward `peer`, going to R: the request offered to
    /// it is accepted, and its create toward the peer still waiting ends unheard, the accept's
    /// completion being the one it hears.
    fn classic_accept(&mut self, stack: Stack, peer: [u8; 6]) {
        let waiting = self.classic.waiting.get(stack).as_ref();
        if waiting.is_some_and(|w| hci::peer_at(&w.params, 0) == peer) {
            *self.classic.waiting.get_mut(stack) = None;
            if stack == Stack::Host {
                self.classic.host_since = None;
            }
        }
        if let Some(p) = self.classic.peers.get_mut(&peer)
            && p.link.offer()
        {
            p.link = Link::Accepting;
        }
    }

    /// `stack`'s create toward `peer` ended without a link: the peer's entry goes where it is
    /// that create's, and stays where it is a link, or a request offered to the stack.
    fn create_gone(&mut self, peer: [u8; 6], stack: Stack) {
        let entry = self.classic.peers.get(&peer);
        if entry.is_some_and(|p| p.owner == stack && p.link == Link::Creating) {
            self.classic.peers.remove(&peer);
        }
    }

    /// R's request from `peer` offered to `stack` ended without a link: the peer's entry goes,
    /// unless the stack's create toward the peer still waits or runs, whose entry it is again.
    fn offer_gone(&mut self, peer: [u8; 6], stack: Stack) {
        let waiting = self.classic.waiting.get(stack).as_ref();
        let waits = waiting.is_some_and(|w| hci::peer_at(&w.params, 0) == peer);
        let creating = self.classic.creating.as_ref();
        let runs = creating.is_some_and(|k| k.stack == stack && k.peer == peer);
        let Some(p) = self.classic.peers.get_mut(&peer) else {
            return;
        };
        if p.owner != stack || !p.link.offer() {
            return;
        }
        if waits || runs {
            p.link = Link::Creating;
        } else {
            self.classic.peers.remove(&peer);
        }
    }

    /// R's link on `handle` ended: its peer has no link, and the key bridge's packets on it are
    /// gone ([`Arbiter::bridge_closed`]).
    pub(super) fn classic_closed(&mut self, handle: u16) {
        let gone = Link::Linked(handle);
        self.classic.peers.retain(|_, p| p.link != gone);
        self.bridge_closed(handle);
    }

    /// `stack`'s Reset, as it starts: its create still waiting ends, unheard, and so does what
    /// the pairing module and the key bridge keep for it ([`Arbiter::pairing_reset`],
    /// [`Arbiter::bridge_reset`]).
    pub(super) fn classic_reset(&mut self, stack: Stack) {
        if let Some(c) = self.classic.waiting.get_mut(stack).take() {
            self.create_gone(hci::peer_at(&c.params, 0), stack);
        }
        if stack == Stack::Host {
            self.classic.host_since = None;
        }
        self.pairing_reset(stack);
        self.bridge_reset(stack);
    }

    /// The peer of `stack`'s classic create on R, for its Reset to cancel; its completion then
    /// goes to neither stack. None where it has none, or where the arbiter's own cancel of it
    /// already runs.
    pub(super) fn reset_classic_create(&mut self, stack: Stack) -> Option<[u8; 6]> {
        let mine = self.classic.creating.as_mut();
        let k = mine.filter(|k| k.stack == stack && k.on_r && !k.reset)?;
        k.reset = true;
        (!k.cancelling).then_some(k.peer)
    }
}

#[cfg(test)]
mod tests;

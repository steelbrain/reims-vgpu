//! The LE state the stacks share: their LE event masks, R's random address, connections'
//! creation, and advertising by set.
//!
//! - **Event masks.** R's LE event mask is the union of both stacks' and, on R with LE extended
//!   advertising, the extended advertising reports, which the arbiter gives each stack in the
//!   form it scans in, and Advertising Set Terminated, by which it routes a peripheral
//!   connection that names no set. Each stack gets R's LE events as its own mask asks for them
//!   ([`conn::for_mask`]), and a guest that uses advertising sets those of the extended commands
//!   whatever its mask ([`EXTENDED_EVENTS`]).
//! - **Creates.** R has one create at a time (volume 4, part E, 7.8.12 and 7.8.66). A stack's
//!   create gets its Command Status at once and waits for R; R takes the host's first. The
//!   guest's create on R yields after [`super::Config::preempt_ms`] to the host's create
//!   waiting behind it, and to the host's scan, which it pauses: the cancel's failed completion
//!   goes to no stack, and the guest's create is made again after the host's create, or after
//!   the host's scan has had as long again (R1). A stack's cancel of a create still waiting
//!   ends it here, as R would. A create on the filter accept list is carried as a scan for the
//!   stack's own entries ([`super::scanning`]) until one advertises, then as a create to it, so
//!   R never connects one stack to the other's entry. Where R fails LE Extended Create
//!   Connection as unknown, as some chips do that claim it, the arbiter makes its creates with
//!   LE Create Connection from then on.
//! - **Addresses.** A create's own address is R's random address when its type says random.
//!   The guest's create borrows it: the arbiter pauses R's scan (and, on R without extended
//!   advertising, the host's legacy advertising), which R requires before LE Set Random
//!   Address (7.8.4), gives R the guest's address, creates, and puts the host's address, scan
//!   and advertising back once the create ends. Meanwhile the host's own writes of them are
//!   answered here and kept for then. The guest's random address never reaches R otherwise.
//!   The host's LE Set Random Address while R scans for the guest alone pauses that scan for it.
//!   Any other own address type of the guest's create goes as R's public address, which is the
//!   guest's too ([`crate::claims`]): an LE pairing's check values are made by each side's host
//!   from both devices' addresses (volume 3, part H, 2.2), so a link under another address than
//!   the guest's host knows as its own never pairs.
//! - **The guest's identity.** The guest's advertising never carries R's public address, under
//!   which the host advertises (R12): its own address types that name the public address or a
//!   resolvable private one are carried as random with the guest's identity address (the one its
//!   model names, [`Arbiter::attach_guest`], or else [`super::Config::guest_address`]), and the
//!   guest's random addresses naming R's public one are refused with Invalid HCI Command
//!   Parameters.
//! - **Advertising.** On R with LE extended advertising, the stacks' sets are mapped onto R's
//!   ([`crate::adv`]), and the guest's legacy advertising goes on a set of its own. R's
//!   peripheral connections go to the set's owner, under its handle: by the set LE Enhanced
//!   Connection Complete v2 names, or, for v1 and the legacy form, which name none, by the
//!   Advertising Set Terminated that names the connection's handle, in whichever order R sends
//!   the two (R2).

use reims_vgpu_wireless::bluetooth::h4;

use super::{
    ADVERTISING_WITHOUT_EXTENDED, Arbiter, Creating, HOLD_CREATE, NO_GUEST_SET, NO_IDENTITY,
    PREEMPTED, PUBLIC_ADDRESS, Stack, Step, Sync, Then, Use,
};
use crate::adv::{self, Address, FILTER_AT, LEGACY, OWN_AT, Onto};
use crate::claims::{self, take};
use crate::conn::{self, CREATE, EXT_CREATE, SET_AT};
use crate::hci::{self, Command, handle_at, u8_at, u16_at};
use crate::scan;

/// LE Set Event Mask.
pub(super) const SET_EVENT_MASK: u16 = 0x2001;
/// LE Set Random Address.
const SET_RANDOM_ADDRESS: u16 = 0x2005;
/// LE Set Advertising Parameters.
const LEGACY_PARAMS: u16 = 0x2006;
/// LE Set Advertising Data.
const LEGACY_DATA: u16 = 0x2008;
/// LE Set Scan Response Data.
const LEGACY_SCAN_RESPONSE: u16 = 0x2009;
/// LE Set Advertising Enable.
const LEGACY_ENABLE: u16 = 0x200a;
/// LE Create Connection Cancel.
pub(super) const CREATE_CANCEL: u16 = 0x200e;
/// LE Set Default PHY.
const DEFAULT_PHY: u16 = 0x2031;
/// LE Set Advertising Set Random Address.
const SET_ADDRESS: u16 = 0x2035;
/// LE Set Extended Advertising Parameters.
const SET_PARAMS: u16 = 0x2036;
/// LE Set Extended Advertising Data.
const SET_DATA: u16 = 0x2037;
/// LE Set Extended Scan Response Data.
const SET_SCAN_RESPONSE: u16 = 0x2038;
/// LE Set Extended Advertising Enable.
const SET_ENABLE: u16 = 0x2039;
/// LE Remove Advertising Set.
const SET_REMOVE: u16 = 0x203c;
/// LE Clear Advertising Sets.
const SET_CLEAR: u16 = 0x203d;

/// The own address type that names R's public address.
const PUBLIC: u8 = 0x00;
/// The own address type that names R's random address (or a set's).
const RANDOM: u8 = 0x01;

/// LE Advertising Set Terminated.
const SET_TERMINATED: u8 = 0x12;
/// LE Scan Request Received.
const SCAN_REQUEST: u8 = 0x13;
/// What the arbiter asks R for in its LE event mask, beside what the stacks do, on R with LE
/// extended advertising: LE Extended Advertising Report (subevent 0x0d, bit 12) and LE Advertising
/// Set Terminated (0x12, bit 17).
const OWN_EVENTS: u64 = 1 << 12 | 1 << 17;

/// The LE events a guest that uses advertising sets gets whatever its LE event mask: LE Extended
/// Advertising Report, LE Scan Timeout (subevent 0x11), LE Advertising Set Terminated and LE Scan
/// Request Received (0x13). They come only of the extended commands: a guest that scans or
/// advertises with the legacy ones gets none of them. A macOS guest scans with the extended commands
/// and still asks for the subevents 1 to 5 alone (measured on macOS 26.7.2), so by its mask it would
/// hear no advertiser.
const EXTENDED_EVENTS: u64 = 1 << 12 | 1 << 16 | 1 << 17 | 1 << 18;

/// The status Advertising Timeout, which ends high duty cycle directed advertising without a
/// link; it is no create's.
const ADVERTISING_TIMEOUT: u8 = 0x3c;

/// LE Remote Connection Parameter Request's subevent.
const PARAMETER_REQUEST: u8 = 0x06;
/// LE Remote Connection Parameter Request Negative Reply.
const REFUSE_PARAMETERS: u16 = 0x2021;
/// The status Unsupported Remote Feature.
const UNSUPPORTED_REMOTE_FEATURE: u8 = 0x1a;

/// The kind counted where R refused the LE event mask the arbiter gave it.
pub(super) const MASK_REFUSED: &str = "R refused the LE event mask the stacks' masks make";
/// The kind counted where R refused the arbiter's refusal of a peer's connection parameters.
const PARAMETERS_REFUSED: &str = "R refused the refusal of a peer's connection parameters";
/// The kind counted where R refused a pause of its scan or advertising, for the guest's create
/// or a list's write.
pub(super) const PAUSE_REFUSED: &str = "R refused a pause of its scan or advertising";
/// The kind counted where R refused what a pause put back: the host's address, R's scan or
/// advertising.
pub(super) const RESTORE_REFUSED: &str = "R refused H's address, a scan or advertising put back";
/// The kind counted where R failed LE Extended Create Connection as unknown, so that the
/// arbiter makes its creates with LE Create Connection from then on.
const EXT_CREATE_FAILED: &str = "R failed LE Extended Create Connection as unknown: legacy creates";
/// The kind counted where R refused the guest's address for one of its sets.
const ADDRESS_REFUSED: &str = "R refused the guest's address for one of its sets";
/// The kind counted where R refused the guest's identity for one of its sets, by which a step that
/// gives one is known too ([`Arbiter::effects`]).
const IDENTITY_REFUSED: &str = "R refused the guest's identity for one of its sets";
/// The kind counted where a connection's handle could not be given its owner.
const HANDLE_NOT_GIVEN: &str = "a connection's handle past the owners table, not given";
/// The kind counted where a peripheral connection's completion could not be held for its set.
const HELD_FULL: &str = "a peripheral connection's completion past the held ones, to H";
/// The kind counted where an Advertising Set Terminated could not be kept for its connection.
const ENDED_FULL: &str = "an Advertising Set Terminated past the kept ones, not kept";
/// The kind counted for an LE Scan Timeout from R, which no scan of the arbiter's asks for (R
/// scans without a duration; the stacks' durations are kept here).
pub(super) const SCAN_TIMEOUT: &str =
    "an LE Scan Timeout from R, dropped: R's scans have no duration";

/// Whether the guest may send `opcode`, an LE command without a handle: its event mask, its
/// random address, its creates, advertising (which the arbiter refuses later on an R that
/// cannot share it), scanning, its entries in the filter accept list and the resolving list
/// with address resolution, its default PHY, and what changes nothing in R (LE Encrypt, LE
/// Rand, and the reads of its states, data length and transmit power).
pub(super) fn guest_may(opcode: u16) -> bool {
    matches!(
        opcode,
        SET_EVENT_MASK
            | SET_RANDOM_ADDRESS
            | LEGACY_PARAMS
            | LEGACY_DATA
            | LEGACY_SCAN_RESPONSE
            | LEGACY_ENABLE
            | CREATE
            | CREATE_CANCEL
            | EXT_CREATE
            | 0x2035..=0x203d
            | 0x200b
            | 0x200c
            | 0x2041
            | 0x2042
            | 0x2010..=0x2012
            | 0x2027..=0x2029
            | 0x202b..=0x202d
            | 0x204e
            | DEFAULT_PHY
            | 0x2017
            | 0x2018
            | 0x201c
            | 0x202f
            | 0x204b
    )
}

/// A command of `opcode` with `params`.
pub(super) fn command(opcode: u16, params: Vec<u8>) -> Command {
    Command { opcode, params }
}

/// LE Set Advertising Set Random Address's parameters: R's set `r` and `address`.
fn set_address(r: u8, address: [u8; 6]) -> Command {
    let mut params = vec![r];
    params.extend_from_slice(&address);
    command(SET_ADDRESS, params)
}

/// Whether LE Set Extended Advertising Enable's parameters `p` turn R's set `r` on.
fn enables(p: &[u8], r: u8) -> bool {
    let named = p.get(2..).unwrap_or(&[]).chunks(4);
    u8_at(p, 0) != 0
        && named
            .take(usize::from(u8_at(p, 1)))
            .any(|s| u8_at(s, 0) == r)
}

impl Arbiter {
    /// Whether R has LE extended advertising.
    pub(super) fn r_extended(&self) -> bool {
        let known = self.claims.as_ref();
        known.is_some_and(|c| c.extended_advertising())
    }

    /// Whose create R has or is about to have.
    pub(super) fn creating_of(&self) -> Option<Stack> {
        self.creating.as_ref().map(|k| k.stack)
    }

    /// R's LE event mask as the stacks' make it: theirs, and [`OWN_EVENTS`] on R with LE extended
    /// advertising.
    pub(super) fn wanted_mask(&self) -> u64 {
        let own = if self.r_extended() { OWN_EVENTS } else { 0 };
        self.masks.host | self.masks.guest | own
    }

    /// When the guest's create on R yields: [`super::Config::preempt_ms`] after the host's
    /// create began to wait behind it, or after it went onto R while the host scans.
    pub(super) fn preempt_at(&self) -> Option<u64> {
        let guest_on_r = |c: &Creating| c.stack == Stack::Guest && c.on_r && !c.cancelling;
        self.creating.as_ref().filter(|c| guest_on_r(c))?;
        let wait = self.config.preempt_ms;
        let behind = self.waiting.host.as_ref().and(self.host_since);
        let scanning = self.scans.host.share.running || self.seeking.host.is_some();
        let beside = self.guest_since.filter(|_| scanning);
        [behind, beside]
            .into_iter()
            .flatten()
            .map(|t| t.saturating_add(wait))
            .min()
    }

    /// Whether the guest's create on R yields now.
    pub(super) fn preempt_due(&self) -> bool {
        self.preempt_at().is_some_and(|d| self.now >= d)
    }

    /// The address the guest's legacy advertising with own address type `own`, or its create
    /// with a random one, puts on the air: its random address for a random type (its identity
    /// where it set none), its identity for the others.
    fn guest_address_for(&self, own: u8) -> Option<[u8; 6]> {
        if own & RANDOM != 0 {
            self.guest_random.or(self.identity())
        } else {
            self.identity()
        }
    }

    /// Answers `stack`'s `opcode` with `status`, as a controller does.
    pub(super) fn reply(&mut self, stack: Stack, opcode: u16, status: u8) {
        self.send(stack.end(), hci::refusal(opcode, status));
    }

    /// Refuses `stack`'s `opcode` with `status`, counted under `kind`.
    pub(super) fn refuse(&mut self, stack: Stack, opcode: u16, status: u8, kind: &'static str) {
        self.counts.note(kind);
        self.reply(stack, opcode, status);
    }

    /// Plans `stack`'s LE command `c` where the arbiter does more than send it: true where it
    /// did.
    pub(super) fn plan_le(&mut self, stack: Stack, c: &Command) -> bool {
        let Some(known) = self.claims.as_ref() else {
            return false;
        };
        let extended = known.extended_advertising();
        let share = known.sets_for(stack);
        let public = known.address;
        let op = c.opcode;
        let host = stack == Stack::Host;
        if !host && claims::advertising(op) {
            let kind = if !extended {
                ADVERTISING_WITHOUT_EXTENDED
            } else if share == 0 {
                NO_GUEST_SET
            } else {
                ""
            };
            if !kind.is_empty() {
                self.refuse(stack, op, hci::COMMAND_DISALLOWED, kind);
                return true;
            }
        }
        if self.plan_scan(stack, c) || self.plan_lists(stack, c) {
            return true;
        }
        match op {
            SET_EVENT_MASK => {
                *self.masks.get_mut(stack) = u64::from_le_bytes(take(&c.params));
                // R is given the union when the step goes ([`Arbiter::put`]).
                let step = Step::new(c.clone(), Then::Answer(stack));
                self.steps(stack, op, vec![step]);
            }
            SET_RANDOM_ADDRESS => self.random_address(stack, c, public),
            LEGACY_ENABLE if host && self.borrowed => {
                let on = u8_at(&c.params, 0) != 0;
                self.host_adv = on.then(|| c.clone());
                self.reply(stack, op, hci::SUCCESS);
            }
            // A preference for links to come, which R has one of: the host's.
            DEFAULT_PHY if !host => self.reply(stack, op, hci::SUCCESS),
            CREATE | EXT_CREATE => self.create(stack, c),
            CREATE_CANCEL => self.cancel(stack),
            LEGACY_PARAMS | LEGACY_DATA | LEGACY_SCAN_RESPONSE | LEGACY_ENABLE if !host => {
                self.legacy(c, share);
            }
            _ if extended && adv::extended(op) => self.extended(stack, c, share, public),
            _ => return false,
        }
        true
    }

    /// LE Set Random Address: the guest's is kept for its creates, and refused where it names
    /// R's public address; the host's goes to R, or while the guest borrows R's is kept for
    /// after.
    fn random_address(&mut self, stack: Stack, c: &Command, public: [u8; 6]) {
        let op = c.opcode;
        if stack == Stack::Guest {
            let address: [u8; 6] = take(&c.params);
            if address == public {
                self.refuse(stack, op, adv::INVALID, PUBLIC_ADDRESS);
            } else {
                self.guest_random = Some(address);
                self.reply(stack, op, hci::SUCCESS);
            }
        } else if self.borrowed {
            self.host_random = Some(c.clone());
            self.reply(stack, op, hci::SUCCESS);
        } else if self.own_view_uses(stack, Use::Random) {
            // The host's own scan, create or advertising: R's own answer.
            let step = Step::new(c.clone(), Then::Answer(stack));
            self.steps(stack, op, vec![step]);
        } else {
            // R may scan for the guest: paused for the write.
            let step = Step::new(c.clone(), Then::Answer(stack));
            self.held(stack, op, Use::Random, vec![step]);
        }
    }

    /// A stack's create: refused where it has one already, as R would; else answered with
    /// Command Status at once, and kept until R is free, or, on the filter accept list, until
    /// one of the stack's entries advertises.
    fn create(&mut self, stack: Stack, c: &Command) {
        let op = c.opcode;
        let has_one = self.waiting.get(stack).is_some()
            || self.seeking.get(stack).is_some()
            || self.creating_of() == Some(stack);
        if has_one {
            self.reply(stack, op, hci::COMMAND_DISALLOWED);
            return;
        }
        let (policy, own) = conn::policy_and_own(c);
        let random = own & RANDOM != 0;
        if stack == Stack::Guest && random && self.guest_address_for(own).is_none() {
            self.refuse(stack, op, hci::COMMAND_DISALLOWED, NO_IDENTITY);
            return;
        }
        if policy & 0x01 != 0 {
            if !super::scanning::seeks_validly(c) {
                self.reply(stack, op, hci::INVALID_PARAMETERS);
                return;
            }
            self.reply(stack, op, hci::SUCCESS);
            *self.seeking.get_mut(stack) = Some(c.clone());
            self.rescan();
            return;
        }
        self.reply(stack, op, hci::SUCCESS);
        self.wait_create(stack, c.clone());
    }

    /// `stack`'s create `c` waits for R.
    pub(super) fn wait_create(&mut self, stack: Stack, c: Command) {
        *self.waiting.get_mut(stack) = Some(c);
        if stack == Stack::Host && self.creating_of() == Some(Stack::Guest) {
            self.host_since = Some(self.now);
        }
    }

    /// `stack`'s create `c` goes onto R, which has none: the guest's with R's scan and the
    /// host's legacy advertising held off meanwhile, and where its own address type is random,
    /// after R's random address is its own.
    pub(super) fn start_create(&mut self, stack: Stack, c: Command) {
        let extended = self.r_extended() && self.ext_create;
        let mut steps = Vec::new();
        if stack == Stack::Host {
            self.host_since = None;
            let create = conn::create_on_r(extended, &c, None);
            steps.push(Step::new(create, Then::Create(stack)));
        } else {
            let (_, own) = conn::policy_and_own(&c);
            let random = own & RANDOM != 0;
            let address = self.guest_address_for(own).filter(|_| random);
            if random && address.is_none() {
                self.counts.note(NO_IDENTITY);
                let failed = conn::failure(hci::COMMAND_DISALLOWED);
                self.deliver_le(stack, &failed);
                return;
            }
            self.holds |= HOLD_CREATE;
            let pause = Then::Quiet(PAUSE_REFUSED);
            steps.push(Step::sync(Sync::ScanOff(false), pause));
            steps.push(Step::sync(Sync::HostAdv, pause));
            if let Some(address) = address {
                let set = command(SET_RANDOM_ADDRESS, address.to_vec());
                steps.push(Step::new(set, Then::Prefix(stack)));
            }
            let own = if random { RANDOM } else { PUBLIC };
            let create = conn::create_on_r(extended, &c, Some(own));
            steps.push(Step::new(create, Then::Create(stack)));
        }
        self.creating = Some(Creating {
            stack,
            command: c,
            on_r: false,
            cancelling: false,
            dropped: false,
            reset: false,
        });
        if !self.script(stack, steps) {
            self.create_failed(stack, hci::COMMAND_DISALLOWED);
            return;
        }
        if stack == Stack::Guest {
            self.borrowed = true;
        }
    }

    /// `stack`'s create ended without a link, with `status`.
    pub(super) fn create_failed(&mut self, stack: Stack, status: u8) {
        if self.creating_of() == Some(stack) {
            self.deliver_le(stack, &conn::failure(status));
            self.finish_create();
        }
    }

    /// R refused `stack`'s create, `opcode`, with `status`: where it failed LE Extended Create
    /// Connection as unknown, the create waits again, to go as LE Create Connection; else it
    /// ended.
    pub(super) fn create_refused(&mut self, stack: Stack, opcode: u16, status: u8) {
        let unknown = status == hci::UNKNOWN_COMMAND && opcode == EXT_CREATE && self.ext_create;
        let mine = self.creating.clone().filter(|k| k.stack == stack);
        if unknown && let Some(k) = mine {
            self.ext_create = false;
            self.counts.note(EXT_CREATE_FAILED);
            *self.waiting.get_mut(stack) = Some(k.command);
            return self.finish_create();
        }
        self.create_failed(stack, status);
    }

    /// The create R had ended: R is free for the next, and where the guest borrowed R's random
    /// address the host's address goes back first, then the hold ends and R's scan and the
    /// host's legacy advertising come back.
    fn finish_create(&mut self) {
        self.creating = None;
        self.guest_since = None;
        if !self.borrowed {
            return;
        }
        self.borrowed = false;
        if let Some(c) = self.host_random.clone() {
            self.own_step(Step::new(c, Then::Quiet(RESTORE_REFUSED)));
        }
        let back = Then::Quiet(RESTORE_REFUSED);
        self.own_step(Step::sync(Sync::Release, back).always());
        if self.host_adv.is_some() {
            self.own_step(Step::sync(Sync::HostAdv, back).always());
        }
        self.rescan();
    }

    /// A stack's LE Create Connection Cancel: a create still waiting ends here; one R has, R
    /// cancels; with none, Command Disallowed, as R answers.
    fn cancel(&mut self, stack: Stack) {
        let op = CREATE_CANCEL;
        if self.seeking.get_mut(stack).take().is_some() {
            self.reply(stack, op, hci::SUCCESS);
            let cancelled = conn::failure(hci::UNKNOWN_CONNECTION);
            self.deliver_le(stack, &cancelled);
            return self.rescan();
        }
        if self.waiting.get_mut(stack).take().is_some() {
            if stack == Stack::Host {
                self.host_since = None;
            }
            self.reply(stack, op, hci::SUCCESS);
            let cancelled = conn::failure(hci::UNKNOWN_CONNECTION);
            self.deliver_le(stack, &cancelled);
            return;
        }
        let mine = self.creating.as_mut().filter(|k| k.stack == stack);
        match mine {
            Some(k) if k.cancelling => {
                // The arbiter's own cancel runs: its failed completion is the stack's.
                k.dropped = true;
                self.reply(stack, op, hci::SUCCESS);
            }
            Some(_) => {
                let step = Step::new(command(op, Vec::new()), Then::Answer(stack));
                self.steps(stack, op, vec![step]);
            }
            None => self.reply(stack, op, hci::COMMAND_DISALLOWED),
        }
    }

    /// A stack's extended advertising command, on R with it: onto R's handles. Where the guest uses
    /// advertising sets, one of its own with a random own address, which it gave none by LE Set
    /// Advertising Set Random Address, is enabled under the address its LE Set Random Address named:
    /// macOS sends the latter alone, and R refuses to enable a set without an address.
    fn extended(&mut self, stack: Stack, c: &Command, share: u8, public: [u8; 6]) {
        let op = c.opcode;
        let guest = stack == Stack::Guest;
        if guest && op == SET_ADDRESS {
            let address: [u8; 6] = take(c.params.get(1..).unwrap_or(&[]));
            if address == public {
                self.refuse(stack, op, adv::INVALID, PUBLIC_ADDRESS);
                return;
            }
        }
        let handle = u8_at(&c.params, 0);
        let new = op == SET_PARAMS && self.sets.get(stack, handle).is_none();
        let mut command = match adv::onto_r(&mut self.sets, stack, share, c) {
            Onto::Answer(status) => return self.reply(stack, op, status),
            Onto::Clear(sets) => return self.clear(stack, &sets),
            Onto::Send(command) => command,
        };
        let made = new.then_some((stack, handle));
        let r = u8_at(&command.params, 0);
        let own = u8_at(&command.params, OWN_AT);
        let mut after = None;
        if guest && op == SET_PARAMS && own != RANDOM {
            let Some(identity) = self.identity() else {
                if let Some((s, h)) = made {
                    self.sets.remove(s, h);
                }
                self.refuse(stack, op, hci::COMMAND_DISALLOWED, NO_IDENTITY);
                return;
            };
            if let Some(own) = command.params.get_mut(OWN_AT) {
                *own = RANDOM;
            }
            let then = Then::Quiet(IDENTITY_REFUSED);
            after = Some(Step::new(set_address(r, identity), then));
        }
        let mut steps = Vec::new();
        let gives = guest && op == SET_ENABLE && self.uses_sets;
        if let Some(address) = self.guest_random.filter(|_| gives) {
            for (_, r) in self.sets.of(stack) {
                let unset = self.sets.address(r) == Address::Unset && !self.sets.enabled(r);
                if unset && enables(&command.params, r) {
                    let quiet = Then::Quiet(ADDRESS_REFUSED);
                    steps.push(Step::new(set_address(r, address), quiet));
                }
            }
        }
        steps.push(Step::new(command, Then::Answer(stack)).made(made));
        steps.extend(after);
        self.steps(stack, op, steps);
    }

    /// A stack's LE Clear Advertising Sets: its own sets removed one by one, refused where R
    /// advertises on one, as R refuses its own Clear.
    fn clear(&mut self, stack: Stack, sets: &[u8]) {
        let op = SET_CLEAR;
        if self.sets.any_enabled(stack) {
            return self.reply(stack, op, hci::COMMAND_DISALLOWED);
        }
        if sets.is_empty() {
            return self.reply(stack, op, hci::SUCCESS);
        }
        let last = sets.len().saturating_sub(1);
        let mut steps = Vec::new();
        for (i, &r) in sets.iter().enumerate() {
            let then = if i == last {
                Then::AnswerAs(stack, op)
            } else {
                Then::Needed(stack, op)
            };
            steps.push(Step::new(command(SET_REMOVE, vec![r]), then));
        }
        self.steps(stack, op, steps);
    }

    /// The guest's legacy advertising, carried on a set of its own ([`LEGACY`]).
    fn legacy(&mut self, c: &Command, share: u8) {
        let stack = Stack::Guest;
        let op = c.opcode;
        let p = &c.params;
        let on = u8_at(p, 0) != 0;
        let existing = self.sets.get(stack, LEGACY);
        // What is refused is refused before a set is made.
        let mut address = None;
        match op {
            LEGACY_PARAMS if adv::legacy_params(0, p).is_none() => {
                return self.reply(stack, op, adv::INVALID);
            }
            LEGACY_PARAMS if self.guest_address_for(u8_at(p, 5)).is_none() => {
                return self.refuse(stack, op, hci::COMMAND_DISALLOWED, NO_IDENTITY);
            }
            LEGACY_ENABLE if !on && existing.is_none() => {
                return self.reply(stack, op, hci::SUCCESS);
            }
            LEGACY_ENABLE if on && existing.is_some_and(|r| self.sets.enabled(r)) => {
                return self.reply(stack, op, hci::SUCCESS);
            }
            LEGACY_ENABLE if on => {
                address = self.guest_address_for(self.guest_legacy_own);
                if address.is_none() {
                    return self.refuse(stack, op, hci::COMMAND_DISALLOWED, NO_IDENTITY);
                }
            }
            _ => {}
        }
        let mut steps = Vec::new();
        let r = match existing {
            Some(r) => r,
            None => {
                let Some(r) = self.sets.make(stack, LEGACY, share) else {
                    return self.reply(stack, op, adv::NO_ROOM);
                };
                if op != LEGACY_PARAMS {
                    let mut params = adv::legacy_default(r);
                    if let Some(own) = params.get_mut(OWN_AT) {
                        *own = RANDOM;
                    }
                    let make = Step::new(command(SET_PARAMS, params), Then::Needed(stack, op));
                    steps.push(make.made(Some((stack, LEGACY))));
                }
                r
            }
        };
        let made = existing.is_none() && op == LEGACY_PARAMS;
        let made = made.then_some((stack, LEGACY));
        let then = Then::AnswerAs(stack, op);
        match op {
            LEGACY_PARAMS => {
                let mut params = adv::legacy_params(r, p).unwrap_or_default();
                if let Some(own) = params.get_mut(OWN_AT) {
                    *own = RANDOM;
                }
                self.guest_legacy_own = u8_at(p, 5);
                steps.push(Step::new(command(SET_PARAMS, params), then).made(made));
            }
            LEGACY_DATA => {
                let data = command(SET_DATA, adv::legacy_data(r, p));
                steps.push(Step::new(data, then));
            }
            LEGACY_SCAN_RESPONSE => {
                let data = command(SET_SCAN_RESPONSE, adv::legacy_data(r, p));
                steps.push(Step::new(data, then));
            }
            _ => {
                if let Some(address) = address {
                    let quiet = Then::Quiet(ADDRESS_REFUSED);
                    steps.push(Step::new(set_address(r, address), quiet));
                }
                let enable = command(SET_ENABLE, adv::legacy_enable(r, p));
                steps.push(Step::new(enable, then));
            }
        }
        self.steps(stack, op, steps);
    }

    /// What `step`'s answer changed in R, for the arbiter's view of it: a set made or
    /// removed, sets enabled or disabled (for their stack, or paused by the arbiter), R's LE
    /// event mask, its scan, lists and legacy advertising, and the host's address and legacy
    /// advertising it gave R.
    pub(super) fn effects(&mut self, step: &Step, failed: bool) {
        self.scan_effects(step, failed);
        self.list_effects(step, failed);
        self.classic_effects(step, failed);
        let c = &step.command;
        let p = &c.params;
        let on = u8_at(p, 0) != 0;
        match c.opcode {
            SET_PARAMS if failed => {
                if let Some((s, h)) = step.made {
                    self.sets.remove(s, h);
                }
            }
            SET_PARAMS => {
                let r = u8_at(p, 0);
                self.sets.set_filter(r, u8_at(p, FILTER_AT));
                // The guest's identity goes on again after parameters of a public own address type,
                // and is off with those of a random one. An address the guest gave the set itself is
                // lost where parameters of the public type came between, though a radio keeps it: no
                // guest is known to go back to it.
                if self.sets.address(r) == Address::Identity {
                    self.sets.set_address(r, Address::Unset);
                }
            }
            SET_ADDRESS if !failed => match step.then {
                Then::Answer(Stack::Guest) => self.sets.set_address(u8_at(p, 0), Address::Given),
                Then::Quiet(IDENTITY_REFUSED) => {
                    self.sets.set_address(u8_at(p, 0), Address::Identity);
                }
                _ => {}
            },
            SET_REMOVE if !failed => {
                if let Some((s, h)) = self.sets.owner(u8_at(p, 0)) {
                    self.sets.remove(s, h);
                }
            }
            SET_ENABLE if !failed => {
                for i in 0..usize::from(u8_at(p, 1)) {
                    let at = i.saturating_mul(4).saturating_add(2);
                    let r = u8_at(p, at);
                    if step.sync.is_some() {
                        self.sets.set_on_r(r, on);
                    } else {
                        self.sets.set_enabled(r, on);
                        let duration = u16_at(p, at.saturating_add(1));
                        let events = u8_at(p, at.saturating_add(3));
                        self.sets.set_timing(r, duration, events);
                    }
                }
            }
            SET_EVENT_MASK if !failed => self.real_mask = u64::from_le_bytes(take(p)),
            LEGACY_ENABLE if !failed => self.real_adv = on,
            _ => {}
        }
        if failed || step.then != Then::Answer(Stack::Host) {
            return;
        }
        match c.opcode {
            SET_RANDOM_ADDRESS => self.host_random = Some(c.clone()),
            LEGACY_PARAMS => self.host_adv_filter = u8_at(p, 14),
            LEGACY_ENABLE => self.host_adv = on.then(|| c.clone()),
            _ => {}
        }
    }

    /// Sends `stack` the LE event `params` (its subevent first) in the form its mask asks for,
    /// or nothing where its mask has none of it; a guest that uses advertising sets gets
    /// [`EXTENDED_EVENTS`] all the same.
    pub(super) fn deliver_le(&mut self, stack: Stack, params: &[u8]) {
        let always = match stack {
            Stack::Guest if self.uses_sets => EXTENDED_EVENTS,
            _ => 0,
        };
        let mask = *self.masks.get(stack) | always;
        if let Some(p) = conn::for_mask(mask, params) {
            self.send(stack.end(), h4::event(hci::LE_META, &p));
        }
    }

    /// Gives `handle` to `stack`, counting a handle that cannot be given; a link made for a
    /// stack that resets is forgotten ([`super::reset`]).
    fn give(&mut self, handle: u16, stack: Stack) {
        if self.owners.give(handle, stack).is_err() {
            self.counts.note(HANDLE_NOT_GIVEN);
        }
        if self.resetting(stack) {
            self.forget(handle, stack);
        }
    }

    /// An LE Meta event from R, its parameters `params` (its subevent first).
    pub(super) fn le_event(&mut self, params: Vec<u8>) {
        let subevent = u8_at(&params, 0);
        if conn::completion(subevent) {
            return self.connection(params);
        }
        match subevent {
            SET_TERMINATED => self.terminated(params),
            SCAN_REQUEST => self.scan_request(params),
            scan::REPORT | scan::DIRECTED_REPORT | scan::EXT_REPORT => self.reports(&params),
            scan::TIMEOUT => self.counts.note(SCAN_TIMEOUT),
            _ => {
                let event = hci::Event {
                    code: hci::LE_META,
                    params,
                };
                let handle = super::handle_of(&event);
                if let Some(to) = handle.map_or(Some(Stack::Host), |h| self.to_of(h)) {
                    if subevent == PARAMETER_REQUEST && !conn::allows(*self.masks.get(to), subevent)
                    {
                        return self.refuse_parameters(handle_at(&event.params, 1));
                    }
                    self.deliver_le(to, &event.params);
                }
            }
        }
    }

    /// Refuses the connection parameters that the peer on `handle` asks for, where the link's
    /// stack does not ask for LE Remote Connection Parameter Request: a controller whose host
    /// masks that event refuses for it, with Unsupported Remote Feature, and the peer then asks
    /// by L2CAP (volume 6, part B, 5.1.7). R sends the event where the other stack's mask has it,
    /// and waits for an answer, without which the link ends at its procedure's timeout.
    fn refuse_parameters(&mut self, handle: u16) {
        let [lo, hi] = handle.to_le_bytes();
        let refuse = command(REFUSE_PARAMETERS, vec![lo, hi, UNSUPPORTED_REMOTE_FEATURE]);
        self.own_step(Step::new(refuse, Then::Quiet(PARAMETERS_REFUSED)));
    }

    /// The create a connection's completion with `status` and role `central` ends: R's create,
    /// where it has one, for a failure or a central's link.
    fn ends_create(&self, status: u8, central: bool) -> Option<Creating> {
        let k = self.creating.as_ref().filter(|k| k.on_r)?;
        let ends = status != ADVERTISING_TIMEOUT && (status != hci::SUCCESS || central);
        ends.then(|| k.clone())
    }

    /// A connection's completion, in any form: a create's goes to its stack; a peripheral one
    /// to its set's owner; the rest to the host.
    fn connection(&mut self, mut params: Vec<u8>) {
        let status = u8_at(&params, 1);
        let handle = handle_at(&params, 2);
        let central = u8_at(&params, conn::ROLE_AT) == 0;
        if status == hci::SUCCESS {
            self.opened(handle, true);
        }
        if let Some(k) = self.ends_create(status, central) {
            if k.reset {
                // Its stack's Reset cancelled it: the stack hears nothing of it, and a link it
                // made ends ([`super::reset`]).
                if status == hci::SUCCESS {
                    self.give(handle, k.stack);
                    self.forget(handle, k.stack);
                }
                return self.finish_create();
            }
            if k.cancelling && status == hci::UNKNOWN_CONNECTION {
                // The arbiter's cancel: the stack's create waits again, unless the stack
                // cancelled it meanwhile.
                if k.dropped {
                    self.deliver_le(k.stack, &params);
                } else {
                    self.counts.note(PREEMPTED);
                    *self.waiting.get_mut(k.stack) = Some(k.command);
                }
                return self.finish_create();
            }
            if status == hci::SUCCESS {
                self.give(handle, k.stack);
            }
            self.deliver_le(k.stack, &params);
            return self.finish_create();
        }
        if status != hci::SUCCESS || central || !self.r_extended() {
            return self.deliver_le(Stack::Host, &params);
        }
        if u8_at(&params, 0) == conn::V2 {
            let Some((stack, h)) = self.sets.owner(u8_at(&params, SET_AT)) else {
                return self.deliver_le(Stack::Host, &params);
            };
            if let Some(set) = params.get_mut(SET_AT) {
                *set = h;
            }
            self.give(handle, stack);
            self.ended_first.remove(&handle);
            return self.deliver_le(stack, &params);
        }
        if let Some((stack, _)) = self.ended_first.remove(&handle) {
            self.give(handle, stack);
            return self.deliver_le(stack, &params);
        }
        if self.held.insert(handle, params.clone()).is_err() {
            self.counts.note(HELD_FULL);
            self.deliver_le(Stack::Host, &params);
        }
    }

    /// LE Advertising Set Terminated: the set is off; it goes to the set's owner under its
    /// handle, after the connection's completion it pairs with, where that came first.
    fn terminated(&mut self, mut params: Vec<u8>) {
        let r = u8_at(&params, 2);
        self.sets.set_enabled(r, false);
        let Some((stack, h)) = self.sets.owner(r) else {
            return self.deliver_le(Stack::Host, &params);
        };
        let handle = handle_at(&params, 3);
        if u8_at(&params, 1) == hci::SUCCESS {
            if let Some(held) = self.held.remove(&handle) {
                self.give(handle, stack);
                self.deliver_le(stack, &held);
            } else if self.owners.given(handle).is_none() {
                // Its completion is still to come.
                if self.ended_first.insert(handle, (stack, h)).is_err() {
                    self.counts.note(ENDED_FULL);
                }
            }
        }
        if (stack, h) == (Stack::Guest, LEGACY) {
            // Legacy advertising has no such event.
            return;
        }
        if let Some(set) = params.get_mut(2) {
            *set = h;
        }
        self.deliver_le(stack, &params);
    }

    /// LE Scan Request Received: to the set's owner, under its handle.
    fn scan_request(&mut self, mut params: Vec<u8>) {
        let Some((stack, h)) = self.sets.owner(u8_at(&params, 1)) else {
            return self.deliver_le(Stack::Host, &params);
        };
        if (stack, h) == (Stack::Guest, LEGACY) {
            return;
        }
        if let Some(set) = params.get_mut(1) {
            *set = h;
        }
        self.deliver_le(stack, &params);
    }
}

#[cfg(test)]
mod tests;

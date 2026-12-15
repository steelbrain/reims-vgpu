//! The arbiter's core: the three ends' streams, R's one command in flight, the stacks' queued
//! commands, the handles' owners, and the packets waiting for each end.
//!
//! Commands go onto R one at a time, whatever credit R allows, so R's every Command Complete or
//! Command Status answers the one command in flight and goes back to the stack that sent it.
//! Each stack is given one command credit: every answer the arbiter forwards or makes allows one
//! more command (its Num_HCI_Command_Packets is 1), so a stack has at most one command queued
//! here, and one past that is refused at once ([`Config::stack_commands`]). When R can take a
//! command, the host's goes first: the host's stack gives each command 2 seconds before it
//! takes the controller for dead, so a guest that floods commands may hold the host's back by
//! one command on R at most.
//!
//! The arbiter starts by initialising R itself ([`crate::init`]); the stacks' commands wait
//! until it is done, and their reads of R's identity and capabilities are then answered from
//! what it learned ([`crate::claims`]), without a trip to R. An R the arbiter cannot share (one
//! without LE, or one failing a read the stacks need) is refused: every stack command is
//! refused with Command Disallowed, and the caller gives R back to the kernel
//! ([`Arbiter::refused`]).
//!
//! A stack's command becomes a plan: the arbiter's own answer, or the steps it puts onto R, one
//! command each, whose last answers the stack. Most commands are one step, R's answer theirs;
//! the LE state the stacks share takes more ([`le`]). The arbiter keeps steps of its own (R's
//! LE event mask, and putting back the host's state after the guest borrowed R's random
//! address), which go onto R ahead of the stacks'. A stack's next command is planned once its
//! plan's steps have all gone onto R and been answered, so a stack that keeps to its credit
//! never has more than one plan.
//!
//! Time is the caller's: [`Arbiter::at`] tells the arbiter the time, and
//! [`Arbiter::deadline`] says when it next needs to be told.

use reims_vgpu_wireless::bluetooth::h4::{self, Limits, Split, Splitter};

use crate::adv::Sets;
use crate::bounded::{Fifo, Packets, Table};
use crate::claims::{self, Claims, MAX_SETS};
use crate::classify::{self, Class};
use crate::conn;
use crate::counts::Counts;
use crate::hci::{self, Command, Event};
use crate::init::Init;
use crate::owners::{MAX_OWNED, Owners};

mod le;

/// One of the arbiter's three ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum End {
    /// R, the real controller.
    Real,
    /// H, the host's stack.
    Host,
    /// G, the guest's stack.
    Guest,
}

impl End {
    /// The three ends.
    pub const ALL: [End; 3] = [End::Real, End::Host, End::Guest];
}

/// One of the two stacks the arbiter answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stack {
    /// The host's.
    Host,
    /// The guest's.
    Guest,
}

impl Stack {
    /// The end the stack is at.
    pub fn end(self) -> End {
        match self {
            Stack::Host => End::Host,
            Stack::Guest => End::Guest,
        }
    }
}

/// One value for each end.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PerEnd<T> {
    real: T,
    host: T,
    guest: T,
}

impl<T> PerEnd<T> {
    fn get(&self, end: End) -> &T {
        match end {
            End::Real => &self.real,
            End::Host => &self.host,
            End::Guest => &self.guest,
        }
    }

    fn get_mut(&mut self, end: End) -> &mut T {
        match end {
            End::Real => &mut self.real,
            End::Host => &mut self.host,
            End::Guest => &mut self.guest,
        }
    }
}

/// One value for each stack.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PerStack<T> {
    host: T,
    guest: T,
}

impl<T: Clone> PerStack<T> {
    /// `value` for both stacks.
    fn both(value: T) -> PerStack<T> {
        PerStack {
            host: value.clone(),
            guest: value,
        }
    }
}

impl<T> PerStack<T> {
    fn get(&self, stack: Stack) -> &T {
        match stack {
            Stack::Host => &self.host,
            Stack::Guest => &self.guest,
        }
    }

    fn get_mut(&mut self, stack: Stack) -> &mut T {
        match stack {
            Stack::Host => &mut self.host,
            Stack::Guest => &mut self.guest,
        }
    }
}

/// The command credits the arbiter gives each stack: one, in every answer's
/// Num_HCI_Command_Packets. A stack that keeps to its credits has at most this many commands
/// queued here.
pub const STACK_CREDITS: usize = 1;

/// The most bytes of packets that wait for one end: two of the longest H4 packets the
/// specification allows (an ACL packet's kind byte, 4-byte header and 65535-byte payload:
/// volume 4, part E, 5.4.2), so one whole packet always fits behind another. A packet that does
/// not fit is dropped whole and counted.
pub const OUT_BYTES: usize = 2 * (1 + 4 + 0xffff);

/// The most steps a stack's plans hold at once: a Clear's, one removal for each of R's sets, at
/// most [`MAX_SETS`] (R's own answer's bound), and a create's four, which may be queued behind
/// it. A plan past them is refused with Command Disallowed, and a create's ends in a failed
/// completion.
pub const SCRIPT_STEPS: usize = MAX_SETS as usize + 8;

/// The most steps of the arbiter's own at once: putting back the host's random address, its
/// scan and its legacy advertising after the guest's create, and the cancel of a guest's create
/// that holds the host's back. A step past them is dropped and counted.
pub const OWN_STEPS: usize = 4;

/// How long the host's create waits behind the guest's before the arbiter cancels the guest's
/// and makes it again after the host's: 1 second, which keeps the host's reconnection of a
/// bonded device (its keyboard among them) within a second of the guest's longest create.
pub const PREEMPT_MS: u64 = 1000;

/// What the arbiter is made with: its bounds, the guest's identity and the host's wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The most handles with an owner ([`MAX_OWNED`]).
    pub owners: usize,
    /// The most commands queued for each stack ([`STACK_CREDITS`]).
    pub stack_commands: usize,
    /// The most bytes of packets waiting for each end ([`OUT_BYTES`]).
    pub out_bytes: usize,
    /// The most steps of each stack's plans ([`SCRIPT_STEPS`]).
    pub script_steps: usize,
    /// The most steps of the arbiter's own ([`OWN_STEPS`]).
    pub own_steps: usize,
    /// How long the host's create waits behind the guest's, in milliseconds ([`PREEMPT_MS`]).
    pub preempt_ms: u64,
    /// The guest's identity address, a static random address: what the air carries for the
    /// guest's advertising and connections whose own address type names the public address or
    /// a resolvable private one, as R's public address is the host's. None: the guest's
    /// commands that need it are refused ([`NO_IDENTITY`]).
    pub guest_address: Option<[u8; 6]>,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            owners: MAX_OWNED,
            stack_commands: STACK_CREDITS,
            out_bytes: OUT_BYTES,
            script_steps: SCRIPT_STEPS,
            own_steps: OWN_STEPS,
            preempt_ms: PREEMPT_MS,
            guest_address: None,
        }
    }
}

/// The kind counted, and logged once, for each advertising command of the guest's refused on an
/// R without LE extended advertising: a typed refusal, since legacy advertising's one random
/// address and its connections, which name no set, cannot be shared with the host's scanning
/// and links.
pub const ADVERTISING_WITHOUT_EXTENDED: &str =
    "an advertising command from G, refused: R has no LE extended advertising";

/// The kind counted for each command of the guest's refused for being of the host's state.
pub const HOST_STATE: &str = "a command from G of the host's state, refused";

/// The kind counted for each stack command refused because R could not be shared.
pub const NOT_SHARED: &str = "a command from a stack, refused: R could not be shared";

/// The kind counted for each of the guest's commands refused for want of its identity
/// ([`Config::guest_address`]): an advertising set, legacy advertising or a create whose own
/// address type names the public address or a resolvable private one.
pub const NO_IDENTITY: &str = "an LE command from G that needs its identity, refused: none given";

/// The kind counted for each advertising command of the guest's refused on an R with one
/// advertising set, which is the host's.
pub const NO_GUEST_SET: &str = "an advertising command from G, refused: R's one set is the host's";

/// The kind counted for each address of the guest's refused for naming R's public address,
/// which is the host's identity (R12).
pub const PUBLIC_ADDRESS: &str = "an address from G naming R's public address, refused";

/// The kind counted for each guest's create cancelled for the host's, which had waited
/// [`Config::preempt_ms`] behind it; it is made again after the host's.
pub const PREEMPTED: &str = "G's create cancelled for H's, to be made again after it";

/// The kind counted for each create of the guest's on the filter accept list, refused: the
/// lists are the host's.
pub const GUEST_ACCEPT_LIST: &str = "a create from G on the filter accept list, refused";

/// What becomes of R's answer to a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Then {
    /// The arbiter's init of R takes it.
    Init,
    /// It goes to the stack; a failure drops the rest of the plan.
    Answer(Stack),
    /// Its status goes to the stack as a Command Complete of this opcode, the command the stack
    /// sent; a failure drops the rest of the plan.
    AnswerAs(Stack, u16),
    /// A step the plan needs: on success nothing goes to the stack; a failure goes to it as the
    /// answer to this opcode, and drops the rest of the plan.
    Needed(Stack, u16),
    /// The arbiter's own: a failure is counted under this kind.
    Quiet(&'static str),
    /// The stack's create, which it had Command Status for: a failure ends it with a failed
    /// completion.
    Create(Stack),
    /// A step the stack's create needs: a failure drops the create and ends it as above.
    Prefix(Stack),
    /// The arbiter's cancel of the guest's create, for the host's.
    Preempt,
}

/// One command of a plan, for R.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Step {
    command: Command,
    then: Then,
    /// Whether it is its plan's first: the steps after it, to the next first, are its plan's.
    starts: bool,
    /// The advertising set the step's LE Set Extended Advertising Parameters made, to take
    /// out again where R refuses it.
    made: Option<(Stack, u8)>,
    /// Whose plans it is in: a stack's, or the arbiter's own.
    of: Option<Stack>,
}

impl Step {
    fn new(command: Command, then: Then) -> Step {
        Step {
            command,
            then,
            starts: true,
            made: None,
            of: None,
        }
    }

    fn made(mut self, made: Option<(Stack, u8)>) -> Step {
        self.made = made;
        self
    }
}

/// The create R has or is about to have.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Creating {
    /// Whose it is.
    stack: Stack,
    /// The stack's own command.
    command: Command,
    /// Whether R took it (its Command Status of success came).
    on_r: bool,
    /// Whether the arbiter cancelled it for the host's.
    cancelling: bool,
    /// Whether the stack cancelled it while the arbiter's cancel ran.
    dropped: bool,
}

/// The arbiter.
#[derive(Clone, Debug)]
pub struct Arbiter {
    config: Config,
    splitters: PerEnd<Splitter>,
    out: PerEnd<Packets>,
    owners: Owners,
    queued: PerStack<Fifo<Command>>,
    /// Each stack's plans' steps, at most [`Config::script_steps`].
    scripts: PerStack<Fifo<Step>>,
    /// The arbiter's own steps, at most [`Config::own_steps`].
    own: Fifo<Step>,
    in_flight: Option<Step>,
    /// The commands R said it can take, in its last Command Complete or Command Status
    /// (Num_HCI_Command_Packets). A controller can take one after its reset (volume 4, part E,
    /// 4.4).
    real_credits: u8,
    /// The arbiter's init of R, while it runs.
    init: Option<Init>,
    /// What the init learned of R, once it ended.
    claims: Option<Claims>,
    /// Why R could not be shared, if it could not.
    refused: Option<&'static str>,
    counts: Counts,
    /// The time, in milliseconds, as the caller last told it.
    now: u64,
    /// Each stack's LE event mask.
    masks: PerStack<u64>,
    /// R's LE event mask, as its last answer to one left it.
    real_mask: u64,
    /// The advertising sets, at most R's.
    sets: Sets,
    /// The create R has or is about to have.
    creating: Option<Creating>,
    /// Each stack's create that waits for R's: one at most, as a controller takes one.
    waiting: PerStack<Option<Command>>,
    /// Since when the host's create has waited behind the guest's.
    host_since: Option<u64>,
    /// The guest's random address, which R is given only for its creates.
    guest_random: Option<[u8; 6]>,
    /// The own address type of the guest's legacy advertising.
    guest_legacy_own: u8,
    /// The host's last LE Set Random Address R took, its scan's enable and its legacy
    /// advertising's, to put back after the guest borrowed R's random address.
    host_random: Option<Command>,
    host_scan: Option<Command>,
    host_adv: Option<Command>,
    /// Whether R's random address is the guest's, for its create.
    borrowed: bool,
    /// Peripheral connections' completions without a set, each held until R's Advertising Set
    /// Terminated names its handle: at most one for each of R's sets.
    held: Table<u16, Vec<u8>>,
    /// Advertising Set Terminated's that came before their connection's completion, by
    /// handle: at most one for each of R's sets.
    ended_first: Table<u16, (Stack, u8)>,
}

impl Arbiter {
    /// An arbiter with nothing queued and no handle owned, its init's first command (a Reset)
    /// waiting for R.
    pub fn new(config: Config) -> Arbiter {
        let splitter = Splitter::new(Limits::SPEC);
        let mut a = Arbiter {
            config,
            splitters: PerEnd {
                real: splitter.clone(),
                host: splitter.clone(),
                guest: splitter,
            },
            out: PerEnd {
                real: Packets::new(config.out_bytes),
                host: Packets::new(config.out_bytes),
                guest: Packets::new(config.out_bytes),
            },
            owners: Owners::new(config.owners),
            queued: PerStack::both(Fifo::new(config.stack_commands)),
            scripts: PerStack::both(Fifo::new(config.script_steps)),
            own: Fifo::new(config.own_steps),
            in_flight: None,
            real_credits: 1,
            init: Some(Init::new()),
            claims: None,
            refused: None,
            counts: Counts::default(),
            now: 0,
            masks: PerStack::both(conn::DEFAULT_MASK),
            real_mask: conn::DEFAULT_MASK,
            sets: Sets::new(0),
            creating: None,
            waiting: PerStack::both(None),
            host_since: None,
            guest_random: None,
            guest_legacy_own: 0,
            host_random: None,
            host_scan: None,
            host_adv: None,
            borrowed: false,
            held: Table::new(0),
            ended_first: Table::new(0),
        };
        a.pump();
        a
    }

    /// The time is `now_ms` milliseconds (from any start, never going back): what waits for a
    /// time moves.
    pub fn at(&mut self, now_ms: u64) {
        self.now = self.now.max(now_ms);
        self.pump();
    }

    /// When the arbiter next needs [`Arbiter::at`], if it waits for a time: the host's create
    /// behind the guest's.
    pub fn deadline(&self) -> Option<u64> {
        let since = self.host_since?;
        self.creating
            .as_ref()
            .filter(|c| c.stack == Stack::Guest && c.on_r && !c.cancelling)?;
        Some(since.saturating_add(self.config.preempt_ms))
    }

    /// Whether the arbiter's init of R has ended and R is shared.
    pub fn ready(&self) -> bool {
        self.claims.is_some()
    }

    /// Why R could not be shared, once the arbiter's init found it could not; the caller then
    /// gives R back to the kernel.
    pub fn refused(&self) -> Option<&'static str> {
        self.refused
    }

    /// What the arbiter learned of R, once its init ended.
    pub fn claims(&self) -> Option<&Claims> {
        self.claims.as_ref()
    }

    /// The bytes `end` sent, in order: their whole packets are acted on at once, one after
    /// another as if each came alone (R takes a command as soon as it can, before the next packet
    /// is read), and what they make waits for [`Arbiter::next_packet`].
    pub fn input(&mut self, end: End, bytes: &[u8]) {
        let splits = self.splitters.get_mut(end).feed(bytes);
        for split in splits {
            self.split(end, split);
            self.pump();
        }
    }

    /// The oldest packet waiting for `end`, in H4 framing (one packet, as a packet-at-a-time
    /// end such as an HCI socket takes it).
    pub fn next_packet(&mut self, end: End) -> Option<Vec<u8>> {
        self.out.get_mut(end).pop()
    }

    /// How many bytes of packets wait for `end`.
    pub fn waiting(&self, end: End) -> usize {
        self.out.get(end).bytes()
    }

    /// How many of `kind` the arbiter has counted.
    pub fn count(&self, kind: &str) -> u64 {
        self.counts.get(kind)
    }

    /// Every kind the arbiter has counted, with its count.
    pub fn counts(&self) -> Vec<(&'static str, u64)> {
        self.counts.all()
    }

    /// One thing `end`'s splitter gave.
    fn split(&mut self, end: End, split: Split) {
        match split {
            Split::Packet { kind, bytes } => match end {
                End::Real => self.real_packet(kind, &bytes),
                End::Host => self.stack_packet(Stack::Host, kind, &bytes),
                End::Guest => self.stack_packet(Stack::Guest, kind, &bytes),
            },
            Split::Oversize { .. } => self.counts.note(match end {
                End::Real => "a packet from R past its kind's limit, skipped",
                End::Host => "a packet from H past its kind's limit, skipped",
                End::Guest => "a packet from G past its kind's limit, skipped",
            }),
            Split::Unframed(_) => self.counts.note(match end {
                End::Real => "a byte from R that names no packet kind, dropped",
                End::Host => "a byte from H that names no packet kind, dropped",
                End::Guest => "a byte from G that names no packet kind, dropped",
            }),
        }
    }

    /// Queues `packet` for `end`, or drops it whole and counts it where it does not fit.
    fn send(&mut self, end: End, packet: Vec<u8>) -> bool {
        if self.out.get_mut(end).push(packet).is_ok() {
            return true;
        }
        self.counts.note(match end {
            End::Real => "a packet for R dropped: its queue was full",
            End::Host => "a packet for H dropped: its queue was full",
            End::Guest => "a packet for G dropped: its queue was full",
        });
        false
    }

    /// A packet from a stack.
    fn stack_packet(&mut self, stack: Stack, kind: u8, bytes: &[u8]) {
        match kind {
            hci::COMMAND => self.command(stack, Command::parse(bytes)),
            hci::ACL => {
                if self.owners.may_name(stack, hci::handle_at(bytes, 0)) {
                    self.send(End::Real, h4::packet(kind, bytes));
                } else {
                    self.counts.note(match stack {
                        Stack::Host => "ACL data from H on a handle not its own, dropped",
                        Stack::Guest => "ACL data from G on a handle not its own, dropped",
                    });
                }
            }
            hci::SCO | hci::ISO => match stack {
                Stack::Host => {
                    self.send(End::Real, h4::packet(kind, bytes));
                }
                Stack::Guest => self
                    .counts
                    .note("SCO or ISO data from G, dropped: the host's alone"),
            },
            _ => self.counts.note(match stack {
                Stack::Host => "an event from H, dropped",
                Stack::Guest => "an event from G, dropped",
            }),
        }
    }

    /// A command from a stack: refused at once by its class, or queued for R or for the
    /// arbiter's own answer.
    fn command(&mut self, stack: Stack, command: Command) {
        let opcode = command.opcode;
        let refusal = match classify::class(opcode) {
            Class::Never => Some((
                hci::UNKNOWN_COMMAND,
                match stack {
                    Stack::Host => "a vendor or stored-key command from H, refused",
                    Stack::Guest => "a vendor or stored-key command from G, refused",
                },
            )),
            _ if self.refused.is_some() => Some((hci::COMMAND_DISALLOWED, NOT_SHARED)),
            _ if Claims::reads(stack, opcode) => None,
            Class::Handle(at) => {
                let handle = hci::handle_at(&command.params, at);
                (!self.owners.may_name(stack, handle)).then_some((
                    hci::UNKNOWN_CONNECTION,
                    match stack {
                        Stack::Host => "a command from H on a handle not its own, refused",
                        Stack::Guest => "a command from G on a handle not its own, refused",
                    },
                ))
            }
            Class::Le
                if stack == Stack::Guest
                    && claims::advertising(opcode)
                    && self
                        .claims
                        .as_ref()
                        .is_some_and(|c| !c.extended_advertising()) =>
            {
                Some((hci::COMMAND_DISALLOWED, ADVERTISING_WITHOUT_EXTENDED))
            }
            Class::Le => (stack == Stack::Guest && !le::guest_may(opcode))
                .then_some((hci::COMMAND_DISALLOWED, HOST_STATE)),
            Class::HostOwned => {
                (stack == Stack::Guest).then_some((hci::COMMAND_DISALLOWED, HOST_STATE))
            }
        };
        if let Some((status, kind)) = refusal {
            self.counts.note(kind);
            self.send(stack.end(), hci::refusal(opcode, status));
            return;
        }
        if self.queued.get_mut(stack).push(command).is_err() {
            self.counts.note(match stack {
                Stack::Host => "a command from H past its credit, refused",
                Stack::Guest => "a command from G past its credit, refused",
            });
            self.send(stack.end(), hci::refusal(opcode, hci::COMMAND_DISALLOWED));
        }
    }

    /// Moves what can move: the init's next command onto R while the init runs; then what the
    /// arbiter does itself (a cancel the host's create waited for, a create R is free for, and
    /// each stack's next command planned), and one step onto R where R can take one: the
    /// arbiter's own first, then the host's, then the guest's.
    fn pump(&mut self) {
        loop {
            if let Some(init) = self.init.as_mut() {
                if self.in_flight.is_some() || self.real_credits == 0 {
                    return;
                }
                let Some(command) = init.next_command() else {
                    let claims = self.init.take().map(Init::claims);
                    self.ready_up(claims);
                    continue;
                };
                let step = Step::new(command, Then::Init);
                if self.send(End::Real, step.command.h4()) {
                    self.in_flight = Some(step);
                } else {
                    self.refuse_r("R's queue had no room for the arbiter's init");
                    continue;
                }
                return;
            }
            if self.local() {
                continue;
            }
            if self.in_flight.is_some() || self.real_credits == 0 {
                return;
            }
            let Some(step) = self
                .own
                .pop()
                .or_else(|| self.scripts.host.pop())
                .or_else(|| self.scripts.guest.pop())
            else {
                return;
            };
            self.put(step);
        }
    }

    /// The init ended with `claims`: the arbiter's maps are made to R's sizes, and R's LE event
    /// mask is given the events the arbiter routes by.
    fn ready_up(&mut self, claims: Option<Claims>) {
        if let Some(c) = &claims {
            self.sets = Sets::new(c.sets);
            self.held = Table::new(usize::from(c.sets));
            self.ended_first = Table::new(usize::from(c.sets));
        }
        self.claims = claims;
        if self.wanted_mask() != self.real_mask {
            let mask = le::command(le::SET_EVENT_MASK, Vec::new());
            self.own_step(Step::new(mask, Then::Quiet(le::MASK_REFUSED)));
        }
    }

    /// One thing the arbiter does without R, where there is one: true where it did one.
    fn local(&mut self) -> bool {
        if self.preempt_due() {
            if let Some(c) = self.creating.as_mut() {
                c.cancelling = true;
            }
            let cancel = le::command(le::CREATE_CANCEL, Vec::new());
            self.own_step(Step::new(cancel, Then::Preempt));
            return true;
        }
        if self.creating.is_none() {
            for stack in [Stack::Host, Stack::Guest] {
                if let Some(c) = self.waiting.get_mut(stack).take() {
                    self.start_create(stack, c);
                    return true;
                }
            }
        }
        for stack in [Stack::Host, Stack::Guest] {
            let busy = !self.scripts.get(stack).is_empty()
                || self.in_flight.as_ref().is_some_and(|f| f.of == Some(stack));
            if busy {
                continue;
            }
            if let Some(c) = self.queued.get_mut(stack).pop() {
                self.plan(stack, c);
                return true;
            }
        }
        false
    }

    /// `stack`'s command, planned: the arbiter's own answer, or its steps for R.
    fn plan(&mut self, stack: Stack, command: Command) {
        if let Some(reply) = self.own_answer(stack, &command) {
            self.send(stack.end(), reply);
            return;
        }
        if hci::group(command.opcode) == hci::LE_GROUP && self.plan_le(stack, &command) {
            return;
        }
        let opcode = command.opcode;
        self.steps(stack, opcode, vec![Step::new(command, Then::Answer(stack))]);
    }

    /// Puts `steps`, one plan, after `stack`'s; where they do not fit, none is kept and the
    /// stack's `opcode` is refused with Command Disallowed.
    fn steps(&mut self, stack: Stack, opcode: u16, steps: Vec<Step>) {
        if !self.script(stack, steps) {
            self.send(stack.end(), hci::refusal(opcode, hci::COMMAND_DISALLOWED));
        }
    }

    /// Puts `steps`, one plan, after `stack`'s: false, keeping none, where they do not fit.
    fn script(&mut self, stack: Stack, steps: Vec<Step>) -> bool {
        let q = self.scripts.get_mut(stack);
        if q.capacity().saturating_sub(q.len()) < steps.len() {
            for s in &steps {
                if let Some((st, h)) = s.made {
                    self.sets.remove(st, h);
                }
            }
            self.counts.note(match stack {
                Stack::Host => "a plan of H's past its steps' room, refused",
                Stack::Guest => "a plan of G's past its steps' room, refused",
            });
            return false;
        }
        for (i, mut step) in steps.into_iter().enumerate() {
            step.starts = i == 0;
            step.of = Some(stack);
            let _ = q.push(step);
        }
        true
    }

    /// Puts `step` after the arbiter's own, or drops and counts it where they are full.
    fn own_step(&mut self, step: Step) {
        if self.own.push(step).is_err() {
            self.counts
                .note("a step of the arbiter's own past its room, dropped");
        }
    }

    /// Sends R `step`: R's LE event mask as the stacks' masks now make it.
    fn put(&mut self, mut step: Step) {
        if step.command.opcode == le::SET_EVENT_MASK {
            step.command.params = self.wanted_mask().to_le_bytes().to_vec();
        }
        if self.send(End::Real, step.command.h4()) {
            self.in_flight = Some(step);
        } else {
            self.done(step, hci::COMMAND_DISALLOWED, None);
        }
    }

    /// `step` was answered with `status` (`answer`: R's answer for the stack, if R gave one):
    /// what it changed in R, and where its answer goes.
    fn done(&mut self, step: Step, status: u8, answer: Option<Vec<u8>>) {
        let failed = status != hci::SUCCESS;
        self.effects(&step, failed);
        let opcode = step.command.opcode;
        match step.then {
            Then::Init => {}
            Then::Answer(stack) => {
                let reply = answer.unwrap_or_else(|| hci::refusal(opcode, status));
                self.send(stack.end(), reply);
                if failed {
                    self.drop_rest(step.of);
                }
            }
            Then::AnswerAs(stack, sent) => {
                self.send(stack.end(), hci::command_complete(sent, &[status]));
                if failed {
                    self.drop_rest(step.of);
                }
            }
            Then::Needed(stack, sent) => {
                if failed {
                    self.send(stack.end(), hci::refusal(sent, status));
                    self.drop_rest(step.of);
                }
            }
            Then::Quiet(kind) => {
                if failed {
                    self.counts.note(kind);
                }
            }
            Then::Create(stack) => {
                if failed {
                    self.create_failed(stack, status);
                } else if let Some(c) = self.creating.as_mut().filter(|c| c.stack == stack) {
                    c.on_r = true;
                }
            }
            Then::Prefix(stack) => {
                if failed {
                    self.drop_rest(step.of);
                    self.create_failed(stack, status);
                }
            }
            Then::Preempt => {}
        }
    }

    /// Drops the rest of the plan whose step failed, from the plans `of` names.
    fn drop_rest(&mut self, of: Option<Stack>) {
        let q = match of {
            Some(stack) => self.scripts.get_mut(stack),
            None => &mut self.own,
        };
        while q.front().is_some_and(|s| !s.starts) {
            q.pop();
        }
    }

    /// The arbiter's own answer to `stack`'s queued `command`, where R is not needed for it: a
    /// refusal once R could not be shared, an answer from R's claims, or Unknown HCI Command to
    /// a read of a claim R did not give.
    fn own_answer(&self, stack: Stack, command: &Command) -> Option<Vec<u8>> {
        if self.refused.is_some() {
            return Some(hci::refusal(command.opcode, hci::COMMAND_DISALLOWED));
        }
        let claims = self.claims.as_ref()?;
        if let Some(returns) = claims.answer(stack, command) {
            return Some(hci::command_complete(command.opcode, &returns));
        }
        Claims::reads(stack, command.opcode)
            .then(|| hci::refusal(command.opcode, hci::UNKNOWN_COMMAND))
    }

    /// Ends the init: R cannot be shared, for `why`.
    fn refuse_r(&mut self, why: &'static str) {
        self.init = None;
        self.refused = Some(why);
        self.counts.note(why);
    }

    /// A packet from R.
    fn real_packet(&mut self, kind: u8, bytes: &[u8]) {
        match kind {
            hci::EVENT => self.event(Event::parse(bytes)),
            hci::ACL => {
                let owner = self.owners.owner(hci::handle_at(bytes, 0));
                self.send(owner.end(), h4::packet(kind, bytes));
            }
            hci::SCO | hci::ISO => {
                self.send(End::Host, h4::packet(kind, bytes));
            }
            _ => self.counts.note("a command from R, dropped"),
        }
    }

    /// An event from R.
    fn event(&mut self, event: Event) {
        match event.code {
            hci::COMMAND_COMPLETE => self.answered(event, 0, 1),
            hci::COMMAND_STATUS => self.answered(event, 1, 2),
            hci::LE_META => self.le_event(event.params),
            _ => {
                let handle = handle_of(&event);
                let to = handle.map_or(Stack::Host, |h| self.owners.owner(h));
                if event.code == hci::DISCONNECTION_COMPLETE
                    && hci::u8_at(&event.params, 0) == hci::SUCCESS
                    && let Some(h) = handle
                {
                    self.owners.free(h);
                    self.held.remove(&h);
                    self.ended_first.remove(&h);
                }
                self.send(to.end(), event.h4());
            }
        }
    }

    /// R's Command Complete or Command Status, whose Num_HCI_Command_Packets is at `num_at` of
    /// its parameters and whose opcode at `opcode_at`: R's credit, and the answer of the step in
    /// flight, which goes where its plan says, a stack's allowing it one more command.
    fn answered(&mut self, mut event: Event, num_at: usize, opcode_at: usize) {
        self.real_credits = hci::u8_at(&event.params, num_at);
        let opcode = hci::u16_at(&event.params, opcode_at);
        if opcode == 0 {
            // Credit alone, as a controller says after its reset: no command answered.
            return;
        }
        let Some(step) = self.in_flight.take_if(|f| f.command.opcode == opcode) else {
            self.counts
                .note("an answer from R to no command in flight, dropped");
            return;
        };
        // A Command Complete's status follows its opcode; a Command Status is its status alone.
        let (status, returns) = if event.code == hci::COMMAND_COMPLETE {
            (
                hci::u8_at(&event.params, 3),
                event.params.get(4..).unwrap_or(&[]),
            )
        } else {
            (hci::u8_at(&event.params, 0), &[][..])
        };
        if step.then == Then::Init {
            if let Some(init) = self.init.as_mut()
                && let Err(why) = init.answered(status, returns)
            {
                self.refuse_r(why);
            }
            return;
        }
        if let Some(num) = event.params.get_mut(num_at) {
            *num = 1;
        }
        self.done(step, status, Some(event.h4()));
    }
}

/// The connection handle an event of R's is about, where it names one (volume 4, part E, 7.7:
/// each event's parameters): the events of a link the guest may own, BR/EDR's own left to the
/// host.
fn handle_of(event: &Event) -> Option<u16> {
    let at = match event.code {
        hci::DISCONNECTION_COMPLETE
        | hci::ENCRYPTION_CHANGE
        | hci::ENCRYPTION_CHANGE_V2
        | hci::READ_REMOTE_FEATURES_COMPLETE
        | hci::READ_REMOTE_VERSION_COMPLETE
        | hci::ENCRYPTION_KEY_REFRESH_COMPLETE => 1,
        hci::AUTHENTICATED_PAYLOAD_TIMEOUT_EXPIRED => 0,
        hci::LE_META => match hci::u8_at(&event.params, 0) {
            // Connection Update Complete, Read Remote Features Complete, PHY Update Complete,
            // Request Peer SCA Complete, Transmit Power Reporting, Subrate Change: a status,
            // then the handle.
            0x03 | 0x04 | 0x0c | 0x21 | 0x23 | 0x26 => 2,
            // Long Term Key Request, Remote Connection Parameter Request, Data Length Change,
            // Channel Selection Algorithm, Path Loss Threshold: the handle first.
            0x05 | 0x06 | 0x07 | 0x14 | 0x22 => 1,
            _ => return None,
        },
        _ => return None,
    };
    Some(hci::handle_at(&event.params, at))
}

#[cfg(test)]
mod tests;

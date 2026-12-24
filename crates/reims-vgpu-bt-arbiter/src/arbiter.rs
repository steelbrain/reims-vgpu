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
//! Some steps are made when they go to R, from what R and the stacks then have ([`Sync`]): R's
//! one scan, made from both stacks' ([`scanning`]), and the pauses a list's write needs of
//! what R does for the other stack ([`holding`]). A step that then needs no command is done at
//! once. A plan that holds R (its write needs R's scan or advertising paused) goes onto R
//! before any other stack's steps, so the host's command may wait behind the guest's held
//! write and its pause, a few steps, besides R's one in flight. A plan's last steps, which put
//! back what it paused, go onto R even where an earlier step failed.
//!
//! BR/EDR is kept by modules of its own: whose each classic link is ([`classic`]), who an inbound
//! link is for and whose each peer's key is ([`pairing`]), the key the guest and the host share for
//! a peer ([`bridge`]), R's single-valued state ([`bredr_state`]), and inquiry and remote names
//! ([`inquiry`]). The arbiter calls them at fixed points, the hooks: a guest's command of the
//! host's state is refused unless one of them takes it ([`guest_may_bredr`]); a stack's command is
//! planned by them before LE's ([`Arbiter::plan_bredr`]); they hear each step's answer, each event
//! of R's routed no other way, the time, each classic create's or accept's start and end, and each
//! link's end; and the packets for a stack pass its event masks ([`Arbiter::send`]).
//!
//! Time is the caller's: [`Arbiter::at`] tells the arbiter the time, and
//! [`Arbiter::deadline`] says when it next needs to be told.

use reims_vgpu_wireless::bluetooth::h4::{self, Limits, Split, Splitter};
use reims_vgpu_wireless::bluetooth::sharing;

use crate::adv::Sets;
use crate::bounded::{Fifo, Packets, Table};
use crate::buffers::{self, Buffers, Refusal, Shares};
use crate::claims::{self, Claims};
use crate::classify::{self, Class};
use crate::conn;
use crate::connects::{Beside, Connects, Ending};
use crate::counts::Counts;
use crate::drv::{self, Driver};
use crate::hci::{self, Command, Event};
use crate::init::Init;
use crate::lists::{List, MAX_LIST};
use crate::owners::{MAX_OWNED, Owners};
use crate::scan;
use crate::sco::Sco;

mod bredr_state;
mod bridge;
mod classic;
mod holding;
mod inquiry;
mod le;
mod pairing;
mod reset;
mod scanning;
mod sco;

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

/// The most steps a stack's plans hold at once: the longest plan, a Clear of a full list, one
/// removal for each of R's entries ([`MAX_LIST`], more than R's advertising sets, at most
/// [`claims::MAX_SETS`]), inside its pause and the steps putting back what it paused (11), and
/// a create's four and a scan's three, which may be queued behind it. A plan past them is
/// refused with Command Disallowed, and a create's ends in a failed completion.
pub const SCRIPT_STEPS: usize = MAX_LIST + 18;

/// The most steps of the arbiter's own at once: R's LE event mask; the cancel of an LE create
/// for the other stack, and of the guest's classic create for the host's ([`classic`]); after
/// the guest's create, the host's random address, the hold's end and its legacy advertising put
/// back; R's scan made again (three); one for each of BR/EDR's state modules ([`bredr_state`],
/// [`inquiry`]), which may each keep one queued; a reject of R's connection request and a
/// negative reply for a refused pairing ([`pairing`]); and the key bridge's link key reply and
/// its authentication request after a refused key, for a guest's link and for a host's
/// ([`bridge`]); and a refusal of a peer's connection parameters ([`le`]). A step past them is dropped and counted, but for a hold's end, which is done
/// at once.
pub const OWN_STEPS: usize = 19;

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
    /// guest's advertising whose own address type names the public address or a resolvable
    /// private one, as the host advertises under R's public address, and for its creates of a
    /// random type before it set a random address. None: the guest's commands that need it are
    /// refused ([`NO_IDENTITY`]).
    pub guest_address: Option<[u8; 6]>,
    /// The most advertisers each stack's duplicate filter remembers ([`scan::SEEN`]).
    pub seen: usize,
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
            seen: scan::SEEN,
        }
    }
}

/// The kind counted, and logged once, for each advertising command of the guest's refused on an
/// R without LE extended advertising: a typed refusal, since legacy advertising's one random
/// address and its connections, which name no set, cannot be shared with the host's scanning
/// and links.
pub const ADVERTISING_WITHOUT_EXTENDED: &str =
    "an advertising command from G, refused: R has no LE extended advertising";

/// The kind counted for each of the guest's creates and connectable advertising refused because
/// its share of R's ACL data buffers is none ([`buffers`]).
pub const NO_GUEST_BUFFERS: &str =
    "a connection of G's, refused: R has too few ACL data buffers to share with G";

/// The kind counted for each of R's links past the links table ([`buffers`]), whose data then
/// never reaches R.
pub const LINKS_FULL: &str = "a link of R's past the links table, not kept";

/// The kind counted for each packet a stack's Reset left held ([`buffers`]) whose link ended
/// before R had room for it: it went with its link.
pub const HELD_LINK_ENDED: &str = "a held ACL packet whose link ended, dropped";

/// The kind counted for each of G's inputs while the view of a guest that went still resets
/// ([`Arbiter::detach_guest`]), dropped: no guest is attached then.
pub const GUEST_GONE: &str = "bytes from G while a gone guest's view resets, dropped";

/// The kind counted for each command of the guest's refused for being of the host's state.
pub const HOST_STATE: &str = "a command from G of the host's state, refused";

/// The kind counted for each of the guest's SCO and ISO packets, dropped: R's synchronous and
/// isochronous links are the host's.
const GUEST_SYNC_DATA: &str = "SCO or ISO data from G, dropped: the host's alone";

/// The kind counted for each stack command refused because R could not be shared.
pub const NOT_SHARED: &str = "a command from a stack, refused: R could not be shared";

/// The kind counted for each of the guest's commands refused for want of its identity
/// ([`Config::guest_address`]): an advertising set or legacy advertising whose own address type
/// names the public address or a resolvable private one, or a create of a random type before a
/// random address was set.
pub const NO_IDENTITY: &str = "an LE command from G that needs its identity, refused: none given";

/// The kind counted for each advertising command of the guest's refused on an R with one
/// advertising set, which is the host's.
pub const NO_GUEST_SET: &str = "an advertising command from G, refused: R's one set is the host's";

/// The kind counted for each address of the guest's refused for naming R's public address,
/// which its own address types name (R12).
pub const PUBLIC_ADDRESS: &str = "an address from G naming R's public address, refused";

/// The kind counted for each create the arbiter cancelled on R for the other stack: the
/// guest's after the host's create or scan waited [`Config::preempt_ms`] for it, or either's
/// for the other's write of the resolving list, and the guest's classic create after the
/// host's classic create waited as long ([`classic`]). It is made again after.
pub const PREEMPTED: &str = "a create cancelled for the other stack, to be made again after";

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
    /// The stack's classic create, which it had Command Status for: a failure ends it with a
    /// failed Connection Complete ([`classic`]).
    Classic(Stack),
    /// The arbiter's cancel of a create on R, for the other stack.
    Preempt,
}

/// What a plan's write needs R not to use while it goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Use {
    /// The filter accept list (volume 4, part E, 7.8.15 to 7.8.17): R's scan with a filter
    /// policy that uses it, and advertising whose filter policy does.
    AcceptList,
    /// The resolving list (7.8.38 to 7.8.40, 7.8.77): while address resolution is on, anything
    /// R advertises, scans or initiates.
    Resolving,
    /// Address resolution's switch (7.8.44): anything R advertises, scans or initiates.
    Resolution,
    /// R's random address (7.8.4): its scan and legacy advertising.
    Random,
}

/// A step whose command the arbiter makes when the step goes to R, from what R and the stacks
/// then have; a step that then needs none is done at once, with success.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sync {
    /// The plan holds R for its write: its steps go first, no create starts, and where R's
    /// scan or the host's legacy advertising uses what the write needs, they stay off.
    Hold(Use),
    /// The plan's hold ends.
    Release,
    /// R's scan off where it is on and not as wanted; with `true` also where R filters
    /// duplicates, so that its filter starts afresh for a stack starting to scan.
    ScanOff(bool),
    /// R's scan's parameters, where R is off and is wanted on with other ones.
    ScanParams,
    /// R's scan on, where it is off and wanted.
    ScanOn,
    /// R's advertising sets that use what the write needs, off until the plan's end.
    SetsOff(Use),
    /// The sets the plan paused, on again.
    SetsOn,
    /// The host's legacy advertising on or off as wanted.
    HostAdv,
    /// The create on R cancelled, where it uses what the write needs; it waits again.
    CreateOff(Use),
    /// R's address resolution on where either stack wants it.
    Resolution,
}

/// The hold bit of the guest's create, which borrows R's random address: R's scan and the
/// host's legacy advertising stay off.
const HOLD_CREATE: u8 = 0x01;

/// A stack's plan's hold bit, which keeps R's scan and the host's legacy advertising off.
fn hold_bit(stack: Stack) -> u8 {
    match stack {
        Stack::Host => 0x02,
        Stack::Guest => 0x04,
    }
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
    /// Where its command is made when it goes ([`Sync`]).
    sync: Option<Sync>,
    /// Whether it goes even after an earlier step of its plan failed: a plan's last steps,
    /// which put back what it paused.
    always: bool,
    /// The stack's scan as it was before the plan, to put back where R refuses the plan.
    revert: Option<(Stack, scanning::Share)>,
}

impl Step {
    fn new(command: Command, then: Then) -> Step {
        Step {
            command,
            then,
            starts: true,
            made: None,
            of: None,
            sync: None,
            always: false,
            revert: None,
        }
    }

    /// A step made when it goes ([`Sync`]).
    fn sync(sync: Sync, then: Then) -> Step {
        let none = Command {
            opcode: 0,
            params: Vec::new(),
        };
        let mut step = Step::new(none, then);
        step.sync = Some(sync);
        step
    }

    fn made(mut self, made: Option<(Stack, u8)>) -> Step {
        self.made = made;
        self
    }

    /// The step goes even after an earlier step of its plan failed.
    fn always(mut self) -> Step {
        self.always = true;
        self
    }

    /// Where the step fails, `stack`'s scan goes back to `share`.
    fn reverting(mut self, stack: Stack, share: scanning::Share) -> Step {
        self.revert = Some((stack, share));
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
    /// Whether its stack's Reset cancelled it: its completion goes to neither stack.
    reset: bool,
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
    /// R's driver, as its answers to the arbiter's questions left it.
    driver: Driver,
    /// What the init learned of R, once it ended.
    claims: Option<Claims>,
    /// R's links and the packets each stack has on R for them, its buffers split as the claims
    /// say once the init ended; at most [`Config::owners`] links.
    buffers: Buffers,
    /// R's synchronous links, its voice setting and the alternate setting last asked of its
    /// driver ([`crate::sco`]); at most [`Config::owners`] links.
    sco: Sco,
    /// Why R could not be shared, if it could not.
    refused: Option<&'static str>,
    counts: Counts,
    /// How the guest's classic connects and pairings that came to nothing ended.
    connects: Connects,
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
    /// The host's last LE Set Random Address R took, to put back after the guest borrowed R's
    /// random address.
    host_random: Option<Command>,
    /// The host's legacy advertising's enable, while it has it on, and its filter policy.
    host_adv: Option<Command>,
    host_adv_filter: u8,
    /// Whether R does legacy advertising, as its last answer said.
    real_adv: bool,
    /// Whether R's random address is the guest's, for its create.
    borrowed: bool,
    /// What keeps R's scan and the host's legacy advertising off: the guest's create's
    /// [`HOLD_CREATE`], and a holding plan's bit ([`hold_bit`]).
    holds: u8,
    /// The stack whose plan holds R, its steps going first.
    holding: Option<Stack>,
    /// R's sets the holding plan paused, at most R's sets.
    paused: Vec<u8>,
    /// Each stack's scan.
    scans: PerStack<scanning::StackScan>,
    /// R's scan, as its last answers left it.
    real_scan: scanning::RealScan,
    /// Each stack's accept-list create, which the arbiter carries as a scan for the peers on
    /// the stack's accept list until one advertises, then as a create to it.
    seeking: PerStack<Option<Command>>,
    /// When the guest's create went onto R, and when its create may next go (after the host's
    /// scan had its turn).
    guest_since: Option<u64>,
    guest_after: Option<u64>,
    /// Whether R takes LE Extended Create Connection: false once it failed one as unknown.
    ext_create: bool,
    /// R's filter accept list and resolving list, by entry.
    accept: List,
    resolving: List,
    /// Each stack's address resolution, and R's.
    resolution: PerStack<bool>,
    real_resolution: bool,
    /// Peripheral connections' completions without a set, each held until R's Advertising Set
    /// Terminated names its handle: at most one for each of R's sets.
    held: Table<u16, Vec<u8>>,
    /// Each stack's Reset while it runs: its next phase ([`reset`]).
    resets: PerStack<Option<usize>>,
    /// The stacks' classic creates ([`classic`]).
    classic: classic::Classic,
    /// BR/EDR's single-valued state ([`bredr_state`]).
    bredr: bredr_state::BredrState,
    /// The stacks' inquiries and remote name requests ([`inquiry`]).
    inquiry: inquiry::Inquiry,
    /// The probes of H's keys, the guests' pairings and whose each peer's key is ([`pairing`]).
    pairing: pairing::Pairing,
    /// The key bridge's random bytes ([`bridge`]).
    bridge: bridge::Bridge,
    /// Advertising Set Terminated's that came before their connection's completion, by
    /// handle: at most one for each of R's sets.
    ended_first: Table<u16, (Stack, u8)>,
    /// Whether the guest went and its view still resets ([`reset`]): nothing goes to G, and no
    /// guest attaches, until the Reset ends.
    detached: bool,
    /// Whether A ends ([`Arbiter::end`]): neither stack is heard or told anything.
    ending: bool,
    /// Whether the host's view is still to be reset for A's end.
    host_leaves: bool,
    /// Whether the attached guest's first command is still to come, which may name its identity
    /// ([`Arbiter::attach_guest`]).
    hello_due: bool,
    /// The identity the attached guest's model named, until the guest goes.
    named: Option<[u8; 6]>,
    /// Whether the attached guest's model named it as one that uses advertising sets, until the
    /// guest goes ([`Arbiter::guest_uses_sets`]).
    uses_sets: bool,
}

impl Arbiter {
    /// An arbiter with nothing queued and no handle owned, its first question to R's driver and
    /// its init's first command (a Reset) waiting for R.
    pub fn new(config: Config) -> Arbiter {
        let splitter = Splitter::new(Limits::SPEC);
        let (driver, ask) = Driver::start();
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
            driver,
            claims: None,
            buffers: Buffers::new(Shares::default(), 0),
            sco: Sco::new(config.owners),
            refused: None,
            counts: Counts::default(),
            connects: Connects::default(),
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
            host_adv: None,
            host_adv_filter: 0,
            real_adv: false,
            borrowed: false,
            holds: 0,
            holding: None,
            paused: Vec::new(),
            scans: PerStack::both(scanning::StackScan::new(config.seen)),
            real_scan: scanning::RealScan::default(),
            seeking: PerStack::both(None),
            guest_since: None,
            guest_after: None,
            ext_create: true,
            accept: List::new(false, 0),
            resolving: List::new(true, 0),
            resolution: PerStack::both(false),
            real_resolution: false,
            held: Table::new(0),
            ended_first: Table::new(0),
            detached: false,
            ending: false,
            host_leaves: false,
            hello_due: false,
            named: None,
            uses_sets: false,
            resets: PerStack::both(None),
            classic: classic::Classic::new(config.owners),
            bredr: bredr_state::BredrState::default(),
            inquiry: inquiry::Inquiry::default(),
            pairing: pairing::Pairing::new(),
            bridge: bridge::Bridge::new(),
        };
        if !a.send(End::Real, ask) {
            a.refuse_r("R's queue had no room for the arbiter's init");
        }
        a.pump();
        a
    }

    /// The time is `now_ms` milliseconds (from any start, never going back): what waits for a
    /// time moves.
    pub fn at(&mut self, now_ms: u64) {
        self.now = self.now.max(now_ms);
        self.pump();
    }

    /// When the arbiter next needs [`Arbiter::at`], if it waits for a time: the guest's create
    /// yielding to the host's create or scan, the guest's create waiting for its next turn,
    /// the stacks' scan durations and periods, the guest's classic create yielding to the
    /// host's, the probes of H's keys, and BR/EDR's modules' times
    /// ([`Arbiter::state_deadline`]).
    pub fn deadline(&self) -> Option<u64> {
        let turn = self
            .guest_after
            .filter(|_| self.waiting.guest.is_some() && self.creating.is_none());
        let times = [
            self.preempt_at(),
            turn,
            self.scan_deadline(),
            self.classic_deadline(),
            self.pairing_deadline(),
            self.state_deadline(),
        ];
        times.into_iter().flatten().min()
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
        if self.ending && end != End::Real {
            return;
        }
        if end == End::Guest && self.detached {
            return self.counts.note(GUEST_GONE);
        }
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

    /// Counts `kind`, a degradation of what runs the arbiter (the module `runner`, on Unix).
    pub fn note(&mut self, kind: &'static str) {
        self.counts.note(kind);
    }

    /// How many of `kind` the arbiter has counted.
    pub fn count(&self, kind: &str) -> u64 {
        self.counts.get(kind)
    }

    /// Every kind the arbiter has counted, with its count.
    pub fn counts(&self) -> Vec<(&'static str, u64)> {
        self.counts.all()
    }

    /// How the guest's classic connects and pairings that came to nothing ended, each in words, with
    /// its count.
    pub fn connects(&self) -> Vec<(String, u64)> {
        self.connects.all()
    }

    /// What the adapter does now beside a connect of the guest's.
    fn beside(&self) -> Beside {
        if self.host_searches() {
            Beside::HostSearches
        } else if self.reads_names() {
            Beside::Name
        } else if self.creating.as_ref().is_some_and(|c| c.on_r) {
            Beside::LeConnect
        } else {
            Beside::Nothing
        }
    }

    /// Notes that a connect of the guest's, or its pairing, ended so now.
    fn guest_ended(&mut self, ending: Ending, status: u8) {
        self.connects.note(ending, status, self.beside());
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

    /// Queues `packet` for `end`, or drops it whole and counts it where it does not fit. A
    /// stack that resets hears nothing until its Reset is answered, and a guest that went
    /// nothing ever ([`reset`]); a stack hears only what its event masks let through
    /// ([`Arbiter::mask_allows`]).
    fn send(&mut self, end: End, packet: Vec<u8>) -> bool {
        let unheard = match end {
            End::Real => false,
            _ if self.ending => true,
            End::Host => self.resetting(Stack::Host) || !self.mask_allows(Stack::Host, &packet),
            End::Guest => {
                self.resetting(Stack::Guest)
                    || self.detached
                    || !self.mask_allows(Stack::Guest, &packet)
            }
        };
        if unheard || self.out.get_mut(end).push(packet).is_ok() {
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
        if stack == Stack::Guest && kind == hci::COMMAND && std::mem::take(&mut self.hello_due) {
            let command = Command::parse(bytes);
            if command.opcode == sharing::HELLO {
                // The model's, never the guest's: it names the guest's identity, unanswered.
                self.named = sharing::named(&command.params);
                self.guest_uses_sets(sharing::named_with_sets(&command.params));
                return;
            }
        }
        match kind {
            hci::COMMAND => self.command(stack, Command::parse(bytes)),
            hci::ACL => self.stack_data(stack, bytes),
            hci::SCO => self.stack_sco(stack, bytes),
            hci::ISO => match stack {
                Stack::Host => {
                    self.send(End::Real, h4::packet(kind, bytes));
                }
                Stack::Guest => self.counts.note(GUEST_SYNC_DATA),
            },
            // R's driver is the arbiter's to ask; neither stack's kernel side sends one.
            h4::DRV => self.counts.note(match stack {
                Stack::Host => "a driver packet from H, dropped",
                Stack::Guest => "a driver packet from G, dropped",
            }),
            _ => self.counts.note(match stack {
                Stack::Host => "an event from H, dropped",
                Stack::Guest => "an event from G, dropped",
            }),
        }
    }

    /// ACL data from a stack: to R on a link of its own, within its share of R's buffers, or
    /// held while links its Reset ended have packets on R ([`buffers`]). The guest's SMP on a
    /// bridged link is answered by the key bridge, and its packets wait while the bridge's own
    /// take its room on R ([`bridge`]).
    fn stack_data(&mut self, stack: Stack, bytes: &[u8]) {
        let handle = hci::handle_at(bytes, 0);
        if !self.may_name(stack, handle) {
            return self.counts.note(match stack {
                Stack::Host => "ACL data from H on a handle not its own, dropped",
                Stack::Guest => "ACL data from G on a handle not its own, dropped",
            });
        }
        if stack == Stack::Guest && self.smp_from_guest(handle, bytes) {
            return;
        }
        if stack == Stack::Guest && self.guest_data_waits(bytes) {
            return;
        }
        let sent = match self.buffers.send(&self.owners, stack, handle) {
            Ok(()) => return self.data_to_r(handle, bytes),
            Err(Refusal::Full) if stack == Stack::Guest && self.bridge_on_r() => {
                return self.wait_for_answers(bytes);
            }
            Err(Refusal::Full) => self.buffers.hold(stack, handle, bytes.to_vec()),
            Err(refusal) => Err(refusal),
        };
        match sent {
            Ok(()) => {}
            Err(Refusal::NoLink) => self.counts.note(match stack {
                Stack::Host => "ACL data from H on no link of R's, dropped",
                Stack::Guest => "ACL data from G on no link of R's, dropped",
            }),
            Err(Refusal::Full) => self.counts.note(match stack {
                Stack::Host => "ACL data from H past its share of R's buffers, dropped",
                Stack::Guest => "ACL data from G past its share of R's buffers, dropped",
            }),
            Err(Refusal::PastHold) => self.counts.note(match stack {
                Stack::Host => "ACL data from H past its hold after its Reset, dropped",
                Stack::Guest => "ACL data from G past its hold after its Reset, dropped",
            }),
        }
    }

    /// A stack's ACL packet `bytes` on `handle`, counted on R, goes to R.
    fn data_to_r(&mut self, handle: u16, bytes: &[u8]) {
        if !self.send(End::Real, h4::packet(hci::ACL, bytes)) {
            // Not on R: its room is the stack's again.
            self.buffers.completed(handle, 1);
        }
    }

    /// The held packets R now has room for go to it, oldest first ([`buffers`]).
    fn release_held(&mut self) {
        for packet in self.buffers.release(&self.owners) {
            self.data_to_r(hci::handle_at(&packet, 0), &packet);
        }
    }

    /// Counts `gone` held packets whose link ended, dropped with it.
    fn held_packets_gone(&mut self, gone: usize) {
        for _ in 0..gone {
            self.counts.note(HELD_LINK_ENDED);
        }
    }

    /// A command from a stack: refused at once by its class or by the key bridge, taken by the
    /// key bridge, or queued for R or for the arbiter's own answer.
    fn command(&mut self, stack: Stack, command: Command) {
        if stack == Stack::Host && self.probe_answered(&command) {
            return;
        }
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
            _ if Claims::reads(opcode) => None,
            // Each stack's Reset is its own view's ([`reset`]).
            _ if opcode == hci::RESET => None,
            Class::Link(_) if stack == Stack::Guest && !guest_may_bredr(opcode) => {
                Some((hci::COMMAND_DISALLOWED, HOST_STATE))
            }
            Class::Handle(at) | Class::Link(at) => {
                let handle = hci::handle_at(&command.params, at);
                (!self.may_name(stack, handle)).then_some((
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
            Class::Le
                if stack == Stack::Guest
                    && buffers::connects(opcode, &command.params)
                    && self
                        .claims
                        .as_ref()
                        .is_some_and(|c| !c.shares().guest_connects()) =>
            {
                Some((hci::COMMAND_DISALLOWED, NO_GUEST_BUFFERS))
            }
            Class::Le => (stack == Stack::Guest && !le::guest_may(opcode))
                .then_some((hci::COMMAND_DISALLOWED, HOST_STATE)),
            Class::Peer(at) => {
                let peer = hci::peer_at(&command.params, at);
                self.peer_refusal(stack, opcode, peer)
            }
            Class::HostOwned => (stack == Stack::Guest && !guest_may_bredr(opcode))
                .then_some((hci::COMMAND_DISALLOWED, HOST_STATE)),
        };
        let refusal = refusal.or_else(|| self.bridge_refusal(stack, &command));
        if let Some((status, kind)) = refusal {
            self.counts.note(kind);
            self.connect_refused(stack, &command, status);
            self.send(stack.end(), hci::refusal_of(&command, status));
            return;
        }
        let replied = match stack {
            Stack::Host => self.host_replied(command),
            Stack::Guest => self.guest_replied(command),
        };
        let Some(command) = replied else {
            return;
        };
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
                    if !self.driver.known() {
                        // R's driver answers each question as the kernel takes it, ahead of R's
                        // answers to the commands after it: its answers come before the init's
                        // last, and the init ends with them.
                        return;
                    }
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
            let Some(step) = self.next_step() else {
                return;
            };
            self.put(step);
        }
    }

    /// The next step for R: the arbiter's own, then the holding plan's, then the host's, then
    /// the guest's.
    fn next_step(&mut self) -> Option<Step> {
        if let Some(step) = self.own.pop() {
            return Some(step);
        }
        if let Some(stack) = self.holding
            && let Some(step) = self.scripts.get_mut(stack).pop()
        {
            return Some(step);
        }
        self.scripts.host.pop().or_else(|| self.scripts.guest.pop())
    }

    /// The init ended with `claims`: what R's driver told is taken into them, the arbiter's maps
    /// are made to R's sizes, and R's LE event mask is given the events the arbiter routes by.
    fn ready_up(&mut self, mut claims: Option<Claims>) {
        if let Some(c) = claims.as_mut() {
            c.uses_sets = self.uses_sets;
            if drv::narrowband(self.driver.alts()) {
                c.narrowband();
            }
            self.buffers = Buffers::new(c.shares(), self.config.owners);
            self.sets = Sets::new(c.sets);
            self.held = Table::new(usize::from(c.sets));
            self.ended_first = Table::new(usize::from(c.sets));
            self.accept = List::new(false, c.accept_list.unwrap_or(0));
            self.resolving = List::new(true, c.resolving_list.unwrap_or(0));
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
            if self.waiting.host.is_none() {
                // The host's scan's turn: the guest's create waits as long as it had R.
                let turn = self.now.saturating_add(self.config.preempt_ms);
                self.guest_after = Some(turn);
            }
            let cancel = le::command(le::CREATE_CANCEL, Vec::new());
            self.own_step(Step::new(cancel, Then::Preempt));
            return true;
        }
        if self.scan_timers() || self.state_timers() || self.classic_due() || self.pairing_due() {
            return true;
        }
        if self.creating.is_none() && self.holds == 0 && self.holding.is_none() {
            if let Some(c) = self.waiting.host.take() {
                self.start_create(Stack::Host, c);
                return true;
            }
            let turn = self.guest_after.is_none_or(|t| self.now >= t);
            if turn && let Some(c) = self.waiting.guest.take() {
                self.guest_after = None;
                self.start_create(Stack::Guest, c);
                return true;
            }
        }
        for stack in [Stack::Host, Stack::Guest] {
            let busy = !self.scripts.get(stack).is_empty()
                || self.in_flight.as_ref().is_some_and(|f| f.of == Some(stack));
            if busy {
                continue;
            }
            if self.disconnect_forgotten(stack) {
                return true;
            }
            if self.resetting(stack) {
                self.reset_step(stack);
                return true;
            }
            if self.leaving(stack) {
                self.start_reset(stack);
                return true;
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
        if command.opcode == hci::RESET {
            return self.start_reset(stack);
        }
        if self.plan_bredr(stack, &command) {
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

    /// Whether `n` more steps fit `stack`'s plans; where not, the refusal is counted.
    fn fits(&mut self, stack: Stack, n: usize) -> bool {
        let q = self.scripts.get(stack);
        if q.capacity().saturating_sub(q.len()) >= n {
            return true;
        }
        self.counts.note(match stack {
            Stack::Host => "a plan of H's past its steps' room, refused",
            Stack::Guest => "a plan of G's past its steps' room, refused",
        });
        false
    }

    /// Puts `steps`, one plan, after `stack`'s: false, keeping none, where they do not fit.
    fn script(&mut self, stack: Stack, steps: Vec<Step>) -> bool {
        if !self.fits(stack, steps.len()) {
            for s in &steps {
                if let Some((st, h)) = s.made {
                    self.sets.remove(st, h);
                }
            }
            return false;
        }
        let q = self.scripts.get_mut(stack);
        for (i, mut step) in steps.into_iter().enumerate() {
            step.starts = i == 0;
            step.of = Some(stack);
            let _ = q.push(step);
        }
        true
    }

    /// Puts `step` after the arbiter's own, or drops and counts it where they are full; a
    /// hold's end is done at once instead, so that no hold outlives its plan.
    fn own_step(&mut self, step: Step) {
        let release = step.sync == Some(Sync::Release);
        let of = step.of;
        if self.own.push(step).is_err() {
            if release {
                self.release(of);
                return;
            }
            self.counts
                .note("a step of the arbiter's own past its room, dropped");
        }
    }

    /// Sends R `step`: R's LE event mask as the stacks' masks now make it, and a step made
    /// when it goes as R and the stacks now have it, done at once where it needs no command.
    fn put(&mut self, mut step: Step) {
        if let Some(sync) = step.sync {
            match self.resolve(sync, step.of) {
                Some(command) => step.command = command,
                None => return self.done(step, hci::SUCCESS, None),
            }
        }
        if step.command.opcode == le::SET_EVENT_MASK {
            step.command.params = self.wanted_mask().to_le_bytes().to_vec();
        }
        if self.send(End::Real, step.command.h4()) {
            self.in_flight = Some(step);
        } else {
            self.done(step, hci::COMMAND_DISALLOWED, None);
        }
    }

    /// The command a step made when it goes makes now, if any ([`Sync`]), for the plan of
    /// `of`.
    fn resolve(&mut self, sync: Sync, of: Option<Stack>) -> Option<Command> {
        match sync {
            Sync::ScanOff(_) | Sync::ScanParams | Sync::ScanOn => self.scan_sync(sync),
            _ => self.hold_sync(sync, of),
        }
    }

    /// `step` was answered with `status` (`answer`: R's answer for the stack, if R gave one):
    /// what it changed in R, and where its answer goes.
    fn done(&mut self, step: Step, status: u8, answer: Option<Vec<u8>>) {
        let failed = status != hci::SUCCESS;
        self.effects(&step, failed);
        self.state_effects(&step, failed);
        if failed {
            if let Some((stack, share)) = step.revert {
                self.scans.get_mut(stack).share = share;
            }
            if step.sync.is_some() && step.of.is_some() {
                // A stack's scan R refused: R's scan is made again for what is left.
                self.rescan();
            }
        }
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
                    self.create_refused(stack, opcode, status);
                } else if let Some(c) = self.creating.as_mut().filter(|c| c.stack == stack) {
                    c.on_r = true;
                    if stack == Stack::Guest {
                        self.guest_since = Some(self.now);
                    }
                }
            }
            Then::Prefix(stack) => {
                if failed {
                    self.drop_rest(step.of);
                    self.create_failed(stack, status);
                }
            }
            Then::Classic(stack) => self.classic_answered(stack, status),
            Then::Preempt => {}
        }
    }

    /// Drops the rest of the plan whose step failed, from the plans `of` names, up to its last
    /// steps, which go whatever failed (a plan has them last).
    fn drop_rest(&mut self, of: Option<Stack>) {
        let q = match of {
            Some(stack) => self.scripts.get_mut(stack),
            None => &mut self.own,
        };
        while q.front().is_some_and(|s| !s.starts && !s.always) {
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
        Claims::reads(command.opcode).then(|| hci::refusal(command.opcode, hci::UNKNOWN_COMMAND))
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
                let handle = hci::handle_at(bytes, 0);
                let to = self.to_of(handle);
                if to == Some(Stack::Guest) && self.smp_from_r(handle, bytes) {
                    return;
                }
                if let Some(to) = to {
                    self.send(to.end(), h4::packet(kind, bytes));
                }
            }
            hci::SCO => self.real_sco(bytes),
            hci::ISO => {
                self.send(End::Host, h4::packet(kind, bytes));
            }
            h4::DRV => match self.driver.answered(bytes) {
                Ok(Some(ask)) => {
                    if !self.send(End::Real, ask) {
                        self.driver = Driver::Known(None);
                    }
                }
                Ok(None) => {}
                Err(why) => self.counts.note(why),
            },
            _ => self.counts.note("a command from R, dropped"),
        }
    }

    /// An event from R.
    fn event(&mut self, event: Event) {
        match event.code {
            hci::COMMAND_COMPLETE => self.answered(event, 0, 1),
            hci::COMMAND_STATUS => self.answered(event, 1, 2),
            hci::LE_META => self.le_event(event.params),
            hci::NUMBER_OF_COMPLETED_PACKETS => self.completed(&event.params),
            hci::CONNECTION_COMPLETE => self.classic_completed(event),
            hci::SYNC_CONNECTION_COMPLETE => self.sync_completed(event),
            _ => {
                if self.state_event(&event) {
                    return;
                }
                if event.code == hci::CONNECTION_REQUEST {
                    return self.classic_requested(event);
                }
                let handle = handle_of(&event);
                let to = match classic::peer_of(&event) {
                    Some(peer) => self.peer_event_to(peer),
                    None => handle.map_or(Some(Stack::Host), |h| self.to_of(h)),
                };
                if self.pairing_event(&event, handle, to) {
                    return;
                }
                if event.code == hci::DISCONNECTION_COMPLETE
                    && hci::u8_at(&event.params, 0) == hci::SUCCESS
                    && let Some(h) = handle
                {
                    self.owners.free(h);
                    let gone = self.buffers.closed(h);
                    self.held_packets_gone(gone);
                    self.release_held();
                    self.held.remove(&h);
                    self.ended_first.remove(&h);
                    if self.sco.closed(h) {
                        self.switch_setting();
                    }
                    if self.guest_pairs(h) {
                        self.guest_ended(Ending::LinkEnded, hci::u8_at(&event.params, 3));
                    }
                    self.classic_closed(h);
                    self.link_closed(h);
                }
                if let Some(to) = to {
                    self.send(to.end(), event.h4());
                }
            }
        }
    }

    /// R made a link on `handle`, LE's where `le` says: its data counts against its stack's share
    /// of R's buffers.
    fn opened(&mut self, handle: u16, le: bool) {
        // A link R makes on a handle it holds ends the link it held, whose held packets never
        // reach the new one.
        let gone = self.buffers.closed(handle);
        self.held_packets_gone(gone);
        if self.buffers.opened(handle, le).is_err() {
            self.counts.note(LINKS_FULL);
        }
    }

    /// R's Number Of Completed Packets (volume 4, part E, 7.7.19): each handle's count gives its
    /// stack's room on R back and goes to the handle's owner, in an event of its own handles
    /// alone, but for the key bridge's own packets' ([`bridge`]). A count past the handles the
    /// event carries reads only those.
    fn completed(&mut self, params: &[u8]) {
        let n = usize::from(hci::u8_at(params, 0));
        let mut host = vec![0u8];
        let mut guest = vec![0u8];
        let (pairs, _) = params.get(1..).unwrap_or(&[]).as_chunks::<4>();
        for &[lo, hi, a, b] in pairs.iter().take(n) {
            let handle = hci::handle_at(&[lo, hi], 0);
            let count = u16::from_le_bytes([a, b]);
            self.buffers.completed(handle, count);
            let theirs = self.answers_completed(handle, count);
            if theirs == 0 && count != 0 {
                continue;
            }
            let to = match self.to_of(handle) {
                Some(Stack::Host) => &mut host,
                Some(Stack::Guest) => &mut guest,
                None => continue,
            };
            to.extend_from_slice(&[lo, hi]);
            to.extend_from_slice(&theirs.to_le_bytes());
            if let Some(k) = to.first_mut() {
                *k = k.saturating_add(1);
            }
        }
        for (stack, p) in [(Stack::Host, host), (Stack::Guest, guest)] {
            if p.len() > 1 {
                let event = h4::event(hci::NUMBER_OF_COMPLETED_PACKETS, &p);
                self.send(stack.end(), event);
            }
        }
        self.release_held();
        self.release_waiting();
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
        if status == hci::SUCCESS {
            // R's voice setting, which the setting for its synchronous links follows.
            self.sco.answered(opcode, &step.command.params, returns);
        }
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

/// Whether the guest may send `opcode`, a command of R's single-valued state or BR/EDR's
/// ([`Class::HostOwned`], [`Class::Link`], [`Class::Peer`]): where a BR/EDR module carries it
/// for the guest.
fn guest_may_bredr(opcode: u16) -> bool {
    classic::guest_may(opcode)
        || bredr_state::guest_may(opcode)
        || inquiry::guest_may(opcode)
        || sco::guest_may(opcode)
}

/// The hooks by which the arbiter calls BR/EDR's modules ([`classic`], [`bredr_state`],
/// [`inquiry`], [`sco`]), each module's in turn.
impl Arbiter {
    /// Plans `stack`'s command `c` where a BR/EDR module answers it or makes its steps: true
    /// where one did.
    fn plan_bredr(&mut self, stack: Stack, c: &Command) -> bool {
        self.plan_bredr_state(stack, c)
            || self.plan_inquiry(stack, c)
            || self.plan_sco(stack, c)
            || self.plan_classic(stack, c)
    }

    /// What `step`'s answer changed, for BR/EDR's state modules; `failed` where R refused it.
    fn state_effects(&mut self, step: &Step, failed: bool) {
        self.bredr_state_effects(step, failed);
        self.inquiry_effects(step, failed);
    }

    /// An event of R's that the arbiter routes no other way, offered to BR/EDR's state
    /// modules: true where one took it.
    fn state_event(&mut self, event: &Event) -> bool {
        self.inquiry_event(event) || self.sco_event(event) || self.bredr_state_event(event)
    }

    /// When BR/EDR's state modules next need [`Arbiter::at`].
    fn state_deadline(&self) -> Option<u64> {
        [self.bredr_state_deadline(), self.inquiry_deadline()]
            .into_iter()
            .flatten()
            .min()
    }

    /// What BR/EDR's state modules do at the time now, where there is one: true where one did.
    fn state_timers(&mut self) -> bool {
        self.bredr_state_timers() || self.inquiry_timers()
    }

    /// The steps BR/EDR's state modules put onto R ahead of `stack`'s classic create or
    /// accept, `opcode`, toward `peer`, in their order.
    fn before_link(&mut self, stack: Stack, opcode: u16, peer: [u8; 6]) -> Vec<Step> {
        let mut steps = self.bredr_state_before_link(stack, opcode, peer);
        steps.extend(self.inquiry_before_link(stack, opcode, peer));
        steps
    }

    /// A classic create or accept toward `peer` ended, for BR/EDR's state modules: with a link
    /// on `handle` where R made one, of `stack`, or of neither stack where its stack's Reset
    /// ended it. A create or accept R refused ends so too, with no link.
    fn link_completed(&mut self, stack: Option<Stack>, peer: [u8; 6], handle: Option<u16>) {
        self.bredr_state_link_completed(stack, peer, handle);
        self.inquiry_link_completed(stack, peer, handle);
    }

    /// R's link on `handle` ended (its Disconnection Complete of success), whichever kind it
    /// was, for BR/EDR's state modules.
    fn link_closed(&mut self, handle: u16) {
        self.bredr_state_link_closed(handle);
        self.inquiry_link_closed(handle);
    }

    /// Why `stack`'s classic create or accept, `opcode`, is refused before it is queued, where
    /// R has no room for its link: the status it is answered with and the kind counted, which
    /// the caller counts and answers.
    fn link_refusal(&self, stack: Stack, opcode: u16) -> Option<(u8, &'static str)> {
        self.bredr_state_link_refusal(stack, opcode)
    }

    /// The stack that wants inquiry scan, the one that turned it on last where both do, for the
    /// inbound decision ([`pairing`]): none where neither does.
    fn discoverable(&self) -> Option<Stack> {
        self.bredr_state_discoverable()
    }

    /// Whether `stack` wants page scan, for the inbound decision ([`pairing`]).
    fn connectable(&self, stack: Stack) -> bool {
        self.bredr_state_connectable(stack)
    }
}

/// The connection handle an event of R's is about, where it names one (volume 4, part E, 7.7:
/// each event's parameters): the events of a link either stack may own, LE's and BR/EDR's.
fn handle_of(event: &Event) -> Option<u16> {
    let at = match event.code {
        hci::DISCONNECTION_COMPLETE
        | hci::ENCRYPTION_CHANGE
        | hci::ENCRYPTION_CHANGE_V2
        | hci::READ_REMOTE_FEATURES_COMPLETE
        | hci::READ_REMOTE_VERSION_COMPLETE
        | hci::ENCRYPTION_KEY_REFRESH_COMPLETE
        | hci::AUTHENTICATION_COMPLETE
        | hci::CHANGE_LINK_KEY_COMPLETE
        | hci::LINK_KEY_TYPE_CHANGED
        | hci::QOS_SETUP_COMPLETE
        | hci::MODE_CHANGE
        | hci::CLOCK_OFFSET_COMPLETE
        | hci::PACKET_TYPE_CHANGED
        | hci::FLOW_SPECIFICATION_COMPLETE
        | hci::REMOTE_EXTENDED_FEATURES_COMPLETE
        | hci::SYNC_CONNECTION_CHANGED
        | hci::SNIFF_SUBRATING => 1,
        hci::AUTHENTICATED_PAYLOAD_TIMEOUT_EXPIRED
        | hci::FLUSH_OCCURRED
        | hci::MAX_SLOTS_CHANGE
        | hci::QOS_VIOLATION
        | hci::SUPERVISION_TIMEOUT_CHANGED
        | hci::ENHANCED_FLUSH_COMPLETE => 0,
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

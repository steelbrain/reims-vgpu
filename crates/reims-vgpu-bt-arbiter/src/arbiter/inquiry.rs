//! BR/EDR's inquiry and remote name requests for both stacks: one inquiry on R, each stack's
//! results in its own mode and its Inquiry Complete at its own length, R's inquiry paused for a
//! create, periodic inquiry as timed inquiries, and one name request on R for each peer.
//!
//! - **One inquiry on R.** A stack's Inquiry (volume 4, part E, 7.1.1) goes to R as it is where
//!   R runs no inquiry, no create pauses it and the other stack has none: R's Command Status,
//!   results and Inquiry Complete are that stack's. Where R's inquiry runs for the other stack
//!   already, the stack's is answered here with Command Status of success, and R's serves both:
//!   each stack gets R's results while its inquiry lasts, and its Inquiry Complete at its own
//!   length (Inquiry_Length units of 1.28 s) or once it has its Num_Responses, here. A stack whose
//!   inquiry joins R's running one hears first of the devices R told of since that one started, as
//!   R may tell of each once an inquiry (INFERRED: the controllers' own filter, which the
//!   specification leaves to them). Where R's
//!   inquiry ends before a stack's has, R runs again as the arbiter's own for the time left,
//!   with no limit on its responses, and with GIAC where the stacks ask for different access
//!   codes; a stack that asked only for LIAC then gets only the results whose class of device
//!   has the limited-discoverable bit (bit 13).
//! - **Each stack's mode.** R's inquiry mode is the host's ([`super::bredr_state`]). The guest
//!   gets each result in its own mode (Write Inquiry Mode; the standard mode, 0, where it wrote
//!   none): an Extended Inquiry Result or an Inquiry Result with RSSI is cut to the form its mode
//!   takes (7.7.38, 7.7.33, 7.7.2). An event of several responses that is cut or sorted is read
//!   a response at a time, each response's fields together, as the Linux host stack reads one
//!   (struct inquiry_info, include/net/bluetooth/hci.h).
//! - **Inquiry Cancel** ends the stack's own inquiry, with no Inquiry Complete (7.1.2): answered
//!   here while the other stack's goes on, else it goes to R.
//! - **Periodic inquiry** (7.1.3, 7.1.4) is answered here and carried as timed inquiries, one
//!   each Min_Period_Length from the start of the last; Exit Periodic Inquiry Mode ends them, the
//!   one running with no Inquiry Complete.
//! - **A create pauses R's inquiry.** Ahead of a classic Create Connection, R's inquiry is
//!   cancelled, as the Linux host stack cancels its own inquiry before each create, since many
//!   controllers refuse a create while they inquire (net/bluetooth/hci_sync.c), and one a stack
//!   asks for while the create runs waits; it runs again for the time left once the create ends.
//!   Where the guest's create made a link, the pause goes on over the guest's pairing on it, as
//!   BlueZ keeps its searches off until a pairing of its own ends (src/adapter.c): until R's
//!   Authentication Complete or Encryption Change for the link goes to the guest, the link ends,
//!   or [`PAIRING_MS`] pass. Neither stack is told.
//! - **Remote names.** A stack's Remote Name Request (7.1.19) goes to R where R reads no name of
//!   that peer; where it does, the stack is answered here with Command Status of success. R's
//!   Remote Name Request Complete goes to each stack that asked, as do the remote host's
//!   features that come with it (7.7.50). A stack's Remote Name Request Cancel while the other
//!   stack waits for the same name is answered here, and the stack hears its request end with
//!   Unknown Connection Identifier, as a cancelled request ends (7.1.20).
//! - **Reset.** A stack's Reset ends its inquiry, periodic inquiry and name requests, unheard.
//!   The host's own Inquiry Cancel and Exit Periodic Inquiry Mode, which its Reset sends
//!   ([`super::reset`]), stop R's inquiry where it ran for the host alone; where it ran for the
//!   guest alone, the guest's Reset stops it here.
//!
//! The guest may send all of these, and Read Inquiry Response Transmit Power Level, a read of
//! R's own value, which goes to R.

use super::{Arbiter, PerStack, Stack, Step, Then};
use crate::claims::take;
use crate::hci::{self, Command, Event, u8_at, u16_at};

/// Inquiry.
const INQUIRY: u16 = 0x0401;
/// Inquiry Cancel.
const INQUIRY_CANCEL: u16 = 0x0402;
/// Periodic Inquiry Mode.
const PERIODIC: u16 = 0x0403;
/// Exit Periodic Inquiry Mode.
const EXIT_PERIODIC: u16 = 0x0404;
/// Create Connection.
const CREATE_CONNECTION: u16 = 0x0405;
/// Remote Name Request.
const REMOTE_NAME: u16 = 0x0419;
/// Remote Name Request Cancel.
const REMOTE_NAME_CANCEL: u16 = 0x041a;
/// Read Inquiry Response Transmit Power Level.
const READ_INQUIRY_POWER: u16 = 0x0c58;

/// Inquiry Complete (volume 4, part E, 7.7.1).
const INQUIRY_COMPLETE: u8 = 0x01;
/// Inquiry Result (7.7.2).
const RESULT: u8 = 0x02;
/// Remote Name Request Complete (7.7.7).
const REMOTE_NAME_COMPLETE: u8 = 0x07;
/// Inquiry Result with RSSI (7.7.33).
const RESULT_RSSI: u8 = 0x22;
/// Extended Inquiry Result (7.7.38).
const RESULT_EXTENDED: u8 = 0x2f;

/// One unit of Inquiry_Length and of the periods, in milliseconds: 1.28 s.
const UNIT_MS: u64 = 1280;
/// The longest Inquiry_Length (61.44 s).
const LONGEST: u8 = 0x30;
/// The general inquiry access code.
const GIAC: u32 = 0x009e_8b33;
/// The limited inquiry access code.
const LIAC: u32 = 0x009e_8b00;
/// The inquiry access codes (Assigned Numbers: 0x9E8B00 to 0x9E8B3F).
const IACS: std::ops::RangeInclusive<u32> = 0x009e_8b00..=0x009e_8b3f;
/// The limited-discoverable bit of a class of device's second octet (bit 13).
const LIMITED: u8 = 0x20;
/// A remote name's length in Remote Name Request Complete.
const NAME_LEN: usize = 248;
/// The most peers whose names are read at once.
const NAMES_MOST: usize = 8;
/// The most devices kept that R's inquiry told of: past them, the first is forgotten, and a stack
/// that joins R's inquiry hears of it at its next one.
const HEARD_MOST: usize = 64;
/// The most creates pausing R's inquiry at once.
const PAUSES_MOST: usize = 4;

/// The kind counted for each inquiry of the arbiter's own that R refused: R is asked again a
/// unit later while a stack's inquiry lasts.
pub(super) const INQUIRY_REFUSED: &str =
    "an inquiry of the arbiter's own for the stacks, refused by R";
/// The kind counted for each cancel of R's inquiry by the arbiter that R refused, its inquiry
/// having ended first.
pub(super) const CANCEL_REFUSED: &str = "a cancel of R's inquiry by the arbiter, refused by R";
/// The kind counted for each name request past the ones kept, refused with Command Disallowed.
pub(super) const NAMES_FULL: &str = "a remote name request past the ones kept, refused";
/// The kind counted for each create past the ones kept that pause R's inquiry: R's inquiry may
/// start again before it ends.
pub(super) const PAUSES_FULL: &str = "a create past the ones pausing R's inquiry, not kept";

/// How long after the host's search it is still taken to look for devices: BlueZ, asked to look for
/// them, waits 5 s between two searches (INFERRED).
const SEARCH_GAP_MS: u64 = 10_000;
/// How long the guest's new link pauses R's inquiry at most, where nothing ends its pairing: 30 s,
/// in which a person compares and confirms a number (INFERRED: the time a link's two ends give
/// each other for an answer in a pairing, the LMP response timeout).
pub(super) const PAIRING_MS: u64 = 30_000;

/// The stacks, in the order the module serves them.
const STACKS: [Stack; 2] = [Stack::Host, Stack::Guest];

/// The other stack.
fn other(stack: Stack) -> Stack {
    match stack {
        Stack::Host => Stack::Guest,
        Stack::Guest => Stack::Host,
    }
}

/// The access code at the start of `params`.
fn lap_of(params: &[u8]) -> u32 {
    let [a, b, c] = take::<3>(params);
    u32::from_le_bytes([a, b, c, 0])
}

/// `n` units, in milliseconds.
fn units(n: u8) -> u64 {
    u64::from(n).saturating_mul(UNIT_MS)
}

/// The H4 bytes of an Inquiry Complete with `status`.
fn inquiry_complete(status: u8) -> Vec<u8> {
    Event {
        code: INQUIRY_COMPLETE,
        params: vec![status],
    }
    .h4()
}

/// A stack's inquiry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ask {
    /// The access code it asked for.
    lap: u32,
    /// When it ends.
    until: u64,
    /// Its Num_Responses: 0 for no limit.
    most: u8,
    /// The responses it has heard.
    heard: u8,
    /// Whether R runs it as the stack sent it, so that R's Inquiry Complete ends it.
    r_ends: bool,
    /// Whether its periodic inquiry made it.
    periodic: bool,
}

impl Ask {
    /// The inquiry Inquiry's `params` ask for at `now`, where they are valid: an access code,
    /// an Inquiry_Length of 1 to 0x30 units, and a Num_Responses.
    fn of(params: &[u8], now: u64) -> Option<Ask> {
        let lap = lap_of(params);
        let length = u8_at(params, 3);
        let valid = params.len() >= 5 && IACS.contains(&lap) && (1..=LONGEST).contains(&length);
        valid.then(|| Ask {
            lap,
            until: now.saturating_add(units(length)),
            most: u8_at(params, 4),
            heard: 0,
            r_ends: false,
            periodic: false,
        })
    }
}

/// A stack's periodic inquiry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Periodic {
    /// Its inquiries' access code.
    lap: u32,
    /// Their Inquiry_Length.
    length: u8,
    /// Their Num_Responses.
    most: u8,
    /// The time from one's start to the next's.
    period: u64,
    /// When the next starts.
    next: u64,
}

impl Periodic {
    /// The periodic inquiry Periodic Inquiry Mode's `params` ask for at `now`, where they are
    /// valid (7.1.3): Max_Period_Length greater than Min_Period_Length, greater than the
    /// Inquiry_Length of 1 to 0x30 units, and an access code. Its first inquiry starts at once.
    fn of(params: &[u8], now: u64) -> Option<Periodic> {
        let max = u16_at(params, 0);
        let min = u16_at(params, 2);
        let lap = lap_of(params.get(4..).unwrap_or(&[]));
        let length = u8_at(params, 7);
        let valid = params.len() >= 9
            && IACS.contains(&lap)
            && (1..=LONGEST).contains(&length)
            && min > u16::from(length)
            && max > min;
        valid.then(|| Periodic {
            lap,
            length,
            most: u8_at(params, 8),
            period: u64::from(min).saturating_mul(UNIT_MS),
            next: now,
        })
    }
}

/// Where R's inquiry is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Its command waits for R, or for R's Command Status.
    Starting,
    /// R runs it.
    Running,
    /// Its cancel waits for R, or for R's answer.
    Cancelling,
}

/// R's inquiry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OnR {
    /// Where it is.
    state: State,
    /// The access code R scans for.
    lap: u32,
    /// The stack whose inquiry R runs as the stack sent it, where one's does.
    for_one: Option<Stack>,
}

/// A peer whose name R reads, and the stacks that asked for it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Name {
    /// The peer.
    peer: [u8; 6],
    /// Whether each stack asked for it.
    asked: PerStack<bool>,
}

/// A create, or the guest's pairing on the link it made, that pauses R's inquiry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pause {
    /// The create's peer.
    peer: [u8; 6],
    /// The link the guest's create made and when its pause ends at the latest; none while the
    /// create runs.
    pairing: Option<(u16, u64)>,
}

/// What the module keeps of the stacks' inquiries and name requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Inquiry {
    /// Each stack's inquiry, while it lasts.
    asks: PerStack<Option<Ask>>,
    /// Each stack's periodic inquiry.
    periodic: PerStack<Option<Periodic>>,
    /// R's inquiry, where it has one.
    r: Option<OnR>,
    /// What R's inquiry told of, for a stack whose own joins it: the last response of each device,
    /// with its event's form, at most [`HEARD_MOST`].
    heard: Vec<(u8, Vec<u8>)>,
    /// The earliest R is asked for an inquiry of the arbiter's own again, after it refused one.
    retry_at: u64,
    /// Until when the host is taken to look for devices.
    host_until: u64,
    /// What pauses R's inquiry, at most [`PAUSES_MOST`].
    pauses: Vec<Pause>,
    /// The peers whose names R reads.
    names: Vec<Name>,
}

impl Default for Inquiry {
    fn default() -> Inquiry {
        Inquiry {
            asks: PerStack::both(None),
            periodic: PerStack::both(None),
            r: None,
            heard: Vec::new(),
            retry_at: 0,
            host_until: 0,
            pauses: Vec::new(),
            names: Vec::new(),
        }
    }
}

impl Inquiry {
    /// When the module next needs the time: a stack's inquiry ending here, its periodic
    /// inquiry's next start, or a pause's end while a stack inquires.
    fn deadline(&self) -> Option<u64> {
        let ends = STACKS.iter().filter_map(|&s| {
            let a = self.asks.get(s).as_ref()?;
            (!a.r_ends).then_some(a.until)
        });
        let starts = STACKS.iter().filter_map(|&s| {
            let p = self.periodic.get(s).as_ref()?;
            self.asks.get(s).is_none().then_some(p.next)
        });
        let pauses = self.pauses.iter().filter(|_| self.live());
        let resumes = pauses.filter_map(|p| p.pairing.map(|(_, until)| until));
        ends.chain(starts).chain(resumes).min()
    }

    /// Whether either stack's inquiry lasts.
    fn live(&self) -> bool {
        STACKS.iter().any(|&s| self.asks.get(s).is_some())
    }

    /// The access code R scans for the stacks' inquiries: the one they all ask for, else GIAC.
    fn wanted_lap(&self) -> u32 {
        let mut laps = STACKS
            .iter()
            .filter_map(|&s| self.asks.get(s).map(|a| a.lap));
        let first = laps.next().unwrap_or(GIAC);
        if laps.all(|l| l == first) {
            first
        } else {
            GIAC
        }
    }

    /// R is asked for the inquiry `on`, which has told of no device yet.
    fn start(&mut self, on: OnR) {
        self.r = Some(on);
        self.heard.clear();
    }

    /// Keeps the devices R's inquiry result `event` tells of.
    fn hear(&mut self, event: &Event) {
        for response in responses(event) {
            let device = response.get(..6);
            self.heard.retain(|(_, r)| r.get(..6) != device);
            if self.heard.len() >= HEARD_MOST {
                self.heard.remove(0);
            }
            self.heard.push((event.code, response.to_vec()));
        }
    }

    /// R's inquiry no longer ends any stack's: each stack's ends here, at its time.
    fn unbind(&mut self) {
        for s in STACKS {
            if let Some(a) = self.asks.get_mut(s).as_mut() {
                a.r_ends = false;
            }
        }
        if let Some(on) = self.r.as_mut() {
            on.for_one = None;
        }
    }
}

/// Whether the guest may send `opcode`: an inquiry or remote name command, or Read Inquiry
/// Response Transmit Power Level.
pub(super) fn guest_may(opcode: u16) -> bool {
    matches!(
        opcode,
        INQUIRY
            | INQUIRY_CANCEL
            | PERIODIC
            | EXIT_PERIODIC
            | REMOTE_NAME
            | REMOTE_NAME_CANCEL
            | READ_INQUIRY_POWER
    )
}

/// The form of an inquiry result event, by how much it carries: the standard form, with RSSI,
/// and extended. A stack in inquiry mode n takes the forms up to n (7.3.50).
fn rank(code: u8) -> u8 {
    match code {
        RESULT => 0,
        RESULT_RSSI => 1,
        _ => 2,
    }
}

/// The length of one response of the form `code`: an address, its page scan repetition mode,
/// reserved octets (two in the standard form, one in the others), its class of device and clock
/// offset, then an RSSI and, extended, its 240 octets of extended inquiry response.
fn response_len(code: u8) -> usize {
    match code {
        RESULT | RESULT_RSSI => 14,
        _ => 254,
    }
}

/// Where a response of the form `code` carries its class of device.
fn class_at(code: u8) -> usize {
    match code {
        RESULT => 9,
        _ => 8,
    }
}

/// `response`, one response of the form `code`, cut to the form `to` takes.
fn cut(code: u8, response: &[u8], to: u8) -> (u8, Vec<u8>) {
    let field = |from: usize, n: usize| response.get(from..from.saturating_add(n)).unwrap_or(&[]);
    if rank(code) <= to {
        return (code, response.to_vec());
    }
    if to == 1 {
        return (RESULT_RSSI, field(0, 14).to_vec());
    }
    let mut out = field(0, 7).to_vec();
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(field(8, 5));
    (RESULT, out)
}

/// The responses R's inquiry result `event` carries.
fn responses(event: &Event) -> impl Iterator<Item = &[u8]> {
    let n = usize::from(u8_at(&event.params, 0));
    let body = event.params.get(1..).unwrap_or(&[]);
    body.chunks_exact(response_len(event.code)).take(n)
}

/// R's inquiry result `event` as a stack hears it: whole where it takes the form and needs no
/// sorting; else a response at a time, each cut to the form `mode` takes (no cutting for None),
/// and only the limited-discoverable ones where `limited`. Each with its responses' count.
fn results_for(event: &Event, limited: bool, mode: Option<u8>) -> Vec<(Vec<u8>, u8)> {
    let code = event.code;
    let n = u8_at(&event.params, 0);
    let to = mode.map_or(2, |m| m.min(2));
    if !limited && rank(code) <= to {
        return vec![(event.h4(), n)];
    }
    let mut out = Vec::new();
    for response in responses(event) {
        let second = u8_at(response, class_at(code).saturating_add(1));
        if limited && second & LIMITED == 0 {
            continue;
        }
        let (form, fields) = cut(code, response, to);
        let mut params = vec![1];
        params.extend(fields);
        out.push((Event { code: form, params }.h4(), 1));
    }
    out
}

impl Arbiter {
    /// Plans `stack`'s command `c` where the module answers it or makes its steps: true where
    /// it did.
    pub(super) fn plan_inquiry(&mut self, stack: Stack, c: &Command) -> bool {
        match c.opcode {
            INQUIRY => self.inquiry_asked(stack, c),
            INQUIRY_CANCEL => self.inquiry_cancelled(stack, c),
            PERIODIC => self.periodic_asked(stack, c),
            EXIT_PERIODIC => self.periodic_exited(stack),
            REMOTE_NAME => self.name_asked(stack, c),
            REMOTE_NAME_CANCEL => self.name_cancelled(stack, c),
            _ => false,
        }
    }

    /// `stack`'s Inquiry: refused where its inquiry or periodic inquiry lasts, or its parameters
    /// are invalid; sent to R as it is where R is free for it alone; else answered here, R's
    /// inquiry serving it.
    fn inquiry_asked(&mut self, stack: Stack, c: &Command) -> bool {
        let busy =
            self.inquiry.asks.get(stack).is_some() || self.inquiry.periodic.get(stack).is_some();
        if busy {
            self.reply(stack, INQUIRY, hci::COMMAND_DISALLOWED);
            return true;
        }
        let Some(mut ask) = Ask::of(&c.params, self.now) else {
            self.reply(stack, INQUIRY, hci::INVALID_PARAMETERS);
            return true;
        };
        if stack == Stack::Host {
            self.inquiry.host_until = ask.until.saturating_add(SEARCH_GAP_MS);
        }
        let alone = self.inquiry.r.is_none()
            && self.inquiry.pauses.is_empty()
            && self.inquiry.asks.get(other(stack)).is_none();
        if !alone {
            *self.inquiry.asks.get_mut(stack) = Some(ask);
            self.reply(stack, INQUIRY, hci::SUCCESS);
            self.inquiry_joined(stack);
            return true;
        }
        if !self.script(stack, vec![Step::new(c.clone(), Then::Answer(stack))]) {
            self.reply(stack, INQUIRY, hci::COMMAND_DISALLOWED);
            return true;
        }
        ask.r_ends = true;
        *self.inquiry.asks.get_mut(stack) = Some(ask);
        self.inquiry.start(OnR {
            state: State::Starting,
            lap: ask.lap,
            for_one: Some(stack),
        });
        true
    }

    /// `stack`'s Inquiry Cancel: its inquiry ends, unheard. It goes to R where R's inquiry runs
    /// and serves no other stack; it is answered here where the other stack's inquiry goes on,
    /// R's is being cancelled or paused, or the stack's own ended here; else it goes to R as it
    /// did before the arbiter shared BR/EDR's inquiry.
    fn inquiry_cancelled(&mut self, stack: Stack, c: &Command) -> bool {
        if stack == Stack::Host {
            self.inquiry.host_until = 0;
        }
        let mine = self.inquiry.asks.get_mut(stack).take();
        let others = self.inquiry.asks.get(other(stack)).is_some();
        if let Some(on) = self.inquiry.r.as_mut()
            && on.for_one == Some(stack)
        {
            on.for_one = None;
        }
        let running = self
            .inquiry
            .r
            .is_some_and(|on| on.state != State::Cancelling);
        if running && !others {
            if !self.script(stack, vec![Step::new(c.clone(), Then::Answer(stack))]) {
                self.reply(stack, INQUIRY_CANCEL, hci::COMMAND_DISALLOWED);
                return true;
            }
            if let Some(on) = self.inquiry.r.as_mut() {
                on.state = State::Cancelling;
            }
            return true;
        }
        if mine.is_some() || others || self.inquiry.r.is_some() {
            self.reply(stack, INQUIRY_CANCEL, hci::SUCCESS);
            return true;
        }
        false
    }

    /// `stack`'s Periodic Inquiry Mode: refused where its inquiry or periodic inquiry lasts, or
    /// its parameters are invalid; else kept and answered with success.
    fn periodic_asked(&mut self, stack: Stack, c: &Command) -> bool {
        let busy =
            self.inquiry.asks.get(stack).is_some() || self.inquiry.periodic.get(stack).is_some();
        if busy {
            self.reply(stack, PERIODIC, hci::COMMAND_DISALLOWED);
            return true;
        }
        let Some(p) = Periodic::of(&c.params, self.now) else {
            self.reply(stack, PERIODIC, hci::INVALID_PARAMETERS);
            return true;
        };
        *self.inquiry.periodic.get_mut(stack) = Some(p);
        self.reply(stack, PERIODIC, hci::SUCCESS);
        true
    }

    /// `stack`'s Exit Periodic Inquiry Mode: its periodic inquiry ends, the inquiry it made
    /// unheard. Where it had none, it is answered here while R or the other stack inquires,
    /// else it goes to R.
    fn periodic_exited(&mut self, stack: Stack) -> bool {
        if self.inquiry.periodic.get_mut(stack).take().is_some() {
            if self.inquiry.asks.get(stack).is_some_and(|a| a.periodic) {
                *self.inquiry.asks.get_mut(stack) = None;
            }
            self.reply(stack, EXIT_PERIODIC, hci::SUCCESS);
            return true;
        }
        if self.inquiry.r.is_none() && !self.inquiry.live() {
            return false;
        }
        self.reply(stack, EXIT_PERIODIC, hci::SUCCESS);
        true
    }

    /// `stack`'s Remote Name Request: answered here where R reads the peer's name already;
    /// refused where the names kept are full; else it goes to R as it is.
    fn name_asked(&mut self, stack: Stack, c: &Command) -> bool {
        let peer = hci::peer_at(&c.params, 0);
        if let Some(n) = self.inquiry.names.iter_mut().find(|n| n.peer == peer) {
            *n.asked.get_mut(stack) = true;
            self.reply(stack, REMOTE_NAME, hci::SUCCESS);
            return true;
        }
        if self.inquiry.names.len() >= NAMES_MOST {
            self.refuse(stack, REMOTE_NAME, hci::COMMAND_DISALLOWED, NAMES_FULL);
            return true;
        }
        if !self.script(stack, vec![Step::new(c.clone(), Then::Answer(stack))]) {
            self.reply(stack, REMOTE_NAME, hci::COMMAND_DISALLOWED);
            return true;
        }
        let mut asked = PerStack::both(false);
        *asked.get_mut(stack) = true;
        self.inquiry.names.push(Name { peer, asked });
        true
    }

    /// `stack`'s Remote Name Request Cancel: it goes to R where R reads the name for this stack
    /// alone, R's completion then ending its request; it is answered here where the other stack
    /// waits for the name too, the stack hearing its request end; with no request for the peer,
    /// it goes to R.
    fn name_cancelled(&mut self, stack: Stack, c: &Command) -> bool {
        let peer = hci::peer_at(&c.params, 0);
        let Some(n) = self.inquiry.names.iter_mut().find(|n| n.peer == peer) else {
            return false;
        };
        let mine = *n.asked.get(stack);
        let others = *n.asked.get(other(stack));
        if mine && !others {
            return false;
        }
        *n.asked.get_mut(stack) = false;
        let status = if mine {
            hci::SUCCESS
        } else {
            hci::INVALID_PARAMETERS
        };
        let mut returns = vec![status];
        returns.extend_from_slice(&peer);
        self.send(
            stack.end(),
            hci::command_complete(REMOTE_NAME_CANCEL, &returns),
        );
        if mine {
            self.name_ended(stack, peer, hci::UNKNOWN_CONNECTION);
        }
        true
    }

    /// Tells `stack` its name request for `peer` ended with `status`, and no name.
    fn name_ended(&mut self, stack: Stack, peer: [u8; 6], status: u8) {
        let mut params = vec![status];
        params.extend_from_slice(&peer);
        params.resize(NAME_LEN.saturating_add(7), 0);
        let event = Event {
            code: REMOTE_NAME_COMPLETE,
            params,
        };
        self.send(stack.end(), event.h4());
    }

    /// What `step`'s answer changed in R's inquiry and name requests, `failed` where R refused
    /// it.
    pub(super) fn inquiry_effects(&mut self, step: &Step, failed: bool) {
        let op = step.command.opcode;
        match (op, step.then) {
            (INQUIRY, Then::Answer(s)) => {
                let ours = self.inquiry.r.is_some_and(|on| on.for_one == Some(s));
                if failed {
                    if ours {
                        self.inquiry.r = None;
                    }
                    if self.inquiry.asks.get(s).is_some_and(|a| a.r_ends) {
                        *self.inquiry.asks.get_mut(s) = None;
                    }
                    return;
                }
                if let Some(on) = self.inquiry.r.as_mut()
                    && on.state == State::Starting
                {
                    on.state = State::Running;
                }
                let length = u8_at(&step.command.params, 3);
                if let Some(a) = self.inquiry.asks.get_mut(s).as_mut() {
                    a.until = self.now.saturating_add(units(length));
                }
            }
            (INQUIRY, Then::Quiet(INQUIRY_REFUSED)) => {
                if failed {
                    self.inquiry.r = None;
                    self.inquiry.retry_at = self.now.saturating_add(UNIT_MS);
                } else if let Some(on) = self.inquiry.r.as_mut()
                    && on.state == State::Starting
                {
                    on.state = State::Running;
                }
            }
            (INQUIRY_CANCEL, Then::Answer(_) | Then::Quiet(CANCEL_REFUSED)) => {
                if self
                    .inquiry
                    .r
                    .is_some_and(|on| on.state == State::Cancelling)
                {
                    self.inquiry.r = None;
                }
            }
            (REMOTE_NAME, Then::Answer(s)) if failed => {
                let peer = hci::peer_at(&step.command.params, 0);
                let Some(i) = self.inquiry.names.iter().position(|n| n.peer == peer) else {
                    return;
                };
                let n = self.inquiry.names.swap_remove(i);
                // R's refusal reached `s`; a stack that joined its request hears it end. R's
                // status is not kept: Command Disallowed stands for it.
                let joined = other(s);
                if *n.asked.get(joined) {
                    self.name_ended(joined, peer, hci::COMMAND_DISALLOWED);
                }
            }
            _ => {}
        }
    }

    /// An event of R's that the arbiter routes no other way: true where the module took it.
    /// Inquiry results go to each stack whose inquiry lasts; Inquiry Complete ends R's
    /// inquiry; a name's completion and the remote host's features go to the stacks that asked
    /// for the name.
    pub(super) fn inquiry_event(&mut self, event: &Event) -> bool {
        match event.code {
            RESULT | RESULT_RSSI | RESULT_EXTENDED => self.inquiry_results(event),
            INQUIRY_COMPLETE => self.inquiry_ended(event),
            REMOTE_NAME_COMPLETE => {
                let peer = hci::peer_at(&event.params, 1);
                let Some(i) = self.inquiry.names.iter().position(|n| n.peer == peer) else {
                    return false;
                };
                let n = self.inquiry.names.swap_remove(i);
                for s in STACKS {
                    if *n.asked.get(s) {
                        self.send(s.end(), event.h4());
                    }
                }
                true
            }
            hci::REMOTE_HOST_FEATURES => {
                let peer = hci::peer_at(&event.params, 0);
                let Some(n) = self.inquiry.names.iter().find(|n| n.peer == peer) else {
                    return false;
                };
                let asked = n.asked.clone();
                for s in STACKS {
                    if *asked.get(s) {
                        self.send(s.end(), event.h4());
                    }
                }
                true
            }
            _ => false,
        }
    }

    /// R's inquiry result `event`, to each stack whose inquiry lasts, in its form; a stack that
    /// has its responses ends here. With no inquiry lasting, a result of R's inquiry reaches
    /// neither stack, as R's inquiry is then the arbiter's own or being cancelled; with none on
    /// R either, it goes as before the arbiter shared BR/EDR's inquiry.
    fn inquiry_results(&mut self, event: &Event) -> bool {
        if !self.inquiry.live() {
            return self.inquiry.r.is_some();
        }
        self.inquiry.hear(event);
        for s in STACKS {
            self.inquiry_told(s, event);
        }
        true
    }

    /// `stack`'s inquiry joined R's running one: it hears of the devices R told of since that one
    /// started. One R is asked for only now, or is to run again, tells of them itself.
    fn inquiry_joined(&mut self, stack: Stack) {
        if self.inquiry.r.is_none_or(|on| on.state != State::Running) {
            return;
        }
        for (code, response) in self.inquiry.heard.clone() {
            let mut params = vec![1];
            params.extend(response);
            self.inquiry_told(stack, &Event { code, params });
        }
    }

    /// The inquiry result `event` to `s`, where its inquiry lasts, in its form; its inquiry ends
    /// here where it then has its responses.
    fn inquiry_told(&mut self, s: Stack, event: &Event) {
        let Some(ask) = *self.inquiry.asks.get(s) else {
            return;
        };
        let r_lap = self.inquiry.r.map_or(GIAC, |on| on.lap);
        let limited = ask.lap == LIAC && r_lap != LIAC;
        let mode = match s {
            Stack::Host => None,
            Stack::Guest => Some(self.bredr.inquiry_mode(s).unwrap_or(0)),
        };
        let mut heard = ask.heard;
        for (packet, n) in results_for(event, limited, mode) {
            if ask.most != 0 && heard >= ask.most {
                break;
            }
            self.send(s.end(), packet);
            heard = heard.saturating_add(n);
        }
        if let Some(a) = self.inquiry.asks.get_mut(s).as_mut() {
            a.heard = heard;
        }
        if ask.most != 0 && heard >= ask.most && !ask.r_ends {
            *self.inquiry.asks.get_mut(s) = None;
            self.send(s.end(), inquiry_complete(hci::SUCCESS));
        }
    }

    /// R's Inquiry Complete: R's inquiry ended. The stack whose inquiry R ran as it sent it
    /// hears it; each other stack's ends with R's status where R failed, or where its time
    /// came, else R runs again for it.
    fn inquiry_ended(&mut self, event: &Event) -> bool {
        let Some(on) = self.inquiry.r.take() else {
            return self.inquiry.live();
        };
        if on.state == State::Cancelling {
            return true;
        }
        let status = u8_at(&event.params, 0);
        if let Some(s) = on.for_one
            && self.inquiry.asks.get(s).is_some_and(|a| a.r_ends)
        {
            *self.inquiry.asks.get_mut(s) = None;
            self.send(s.end(), event.h4());
        }
        for s in STACKS {
            let Some(a) = *self.inquiry.asks.get(s) else {
                continue;
            };
            if status != hci::SUCCESS || self.now >= a.until {
                *self.inquiry.asks.get_mut(s) = None;
                self.send(s.end(), inquiry_complete(status));
            }
        }
        true
    }

    /// When the module next needs [`Arbiter::at`].
    pub(super) fn inquiry_deadline(&self) -> Option<u64> {
        let retry = (self.inquiry.r.is_none()
            && self.inquiry.live()
            && self.inquiry.pauses.is_empty()
            && self.inquiry.retry_at > self.now)
            .then_some(self.inquiry.retry_at);
        self.inquiry.deadline().into_iter().chain(retry).min()
    }

    /// What the module does at the time now, where there is one: true where it did. A stack's
    /// inquiry that ends here ends at its time, and its periodic inquiry's next starts at its
    /// time; then R's inquiry starts where a stack's lasts and R runs none, and is cancelled
    /// where it serves no stack, or scans a narrower access code than the stacks ask for.
    pub(super) fn inquiry_timers(&mut self) -> bool {
        let now = self.now;
        let pauses = &mut self.inquiry.pauses;
        pauses.retain(|p| p.pairing.is_none_or(|(_, until)| now < until));
        for s in STACKS {
            if let Some(a) = *self.inquiry.asks.get(s)
                && !a.r_ends
                && now >= a.until
            {
                *self.inquiry.asks.get_mut(s) = None;
                self.send(s.end(), inquiry_complete(hci::SUCCESS));
                return true;
            }
            if self.inquiry.asks.get(s).is_some() {
                continue;
            }
            let Some(p) = self.inquiry.periodic.get_mut(s).as_mut() else {
                continue;
            };
            if now < p.next {
                continue;
            }
            p.next = now.saturating_add(p.period);
            let ask = Ask {
                lap: p.lap,
                until: now.saturating_add(units(p.length)),
                most: p.most,
                heard: 0,
                r_ends: false,
                periodic: true,
            };
            *self.inquiry.asks.get_mut(s) = Some(ask);
            self.inquiry_joined(s);
            return true;
        }
        if self.own.len() >= self.own.capacity() {
            return false;
        }
        let live = self.inquiry.live();
        match self.inquiry.r {
            None if live && self.inquiry.pauses.is_empty() && now >= self.inquiry.retry_at => {
                let lap = self.inquiry.wanted_lap();
                let last = STACKS
                    .iter()
                    .filter_map(|&s| self.inquiry.asks.get(s).map(|a| a.until))
                    .max()
                    .unwrap_or(now);
                let left = last.saturating_sub(now).div_ceil(UNIT_MS);
                let length = u8::try_from(left).unwrap_or(LONGEST).clamp(1, LONGEST);
                let [a, b, c, _] = lap.to_le_bytes();
                let command = Command {
                    opcode: INQUIRY,
                    params: vec![a, b, c, length, 0],
                };
                self.inquiry.start(OnR {
                    state: State::Starting,
                    lap,
                    for_one: None,
                });
                self.own_step(Step::new(command, Then::Quiet(INQUIRY_REFUSED)));
                true
            }
            Some(on) if on.state == State::Running => {
                let idle = !live && on.for_one.is_none();
                let narrow = live && on.lap != GIAC && self.inquiry.wanted_lap() != on.lap;
                if !(idle || narrow) {
                    return false;
                }
                self.inquiry.unbind();
                if let Some(on) = self.inquiry.r.as_mut() {
                    on.state = State::Cancelling;
                }
                let cancel = Command {
                    opcode: INQUIRY_CANCEL,
                    params: Vec::new(),
                };
                self.own_step(Step::new(cancel, Then::Quiet(CANCEL_REFUSED)));
                true
            }
            _ => false,
        }
    }

    /// The steps that go onto R ahead of `stack`'s classic create or accept, `opcode`, toward
    /// `peer`: from ahead of a create on, R's inquiry is paused, cancelled where R runs it, until
    /// the create ends, or the guest's pairing on its link ([`Arbiter::inquiry_link_completed`]).
    pub(super) fn inquiry_before_link(
        &mut self,
        _stack: Stack,
        opcode: u16,
        peer: [u8; 6],
    ) -> Vec<Step> {
        if opcode != CREATE_CONNECTION {
            return Vec::new();
        }
        if self.inquiry.pauses.len() < PAUSES_MOST {
            let pairing = None;
            self.inquiry.pauses.push(Pause { peer, pairing });
        } else {
            self.counts.note(PAUSES_FULL);
        }
        let cancelling = self
            .inquiry
            .r
            .is_none_or(|on| on.state == State::Cancelling);
        if cancelling {
            return Vec::new();
        }
        self.inquiry.unbind();
        if let Some(on) = self.inquiry.r.as_mut() {
            on.state = State::Cancelling;
        }
        let cancel = Command {
            opcode: INQUIRY_CANCEL,
            params: Vec::new(),
        };
        vec![Step::new(cancel, Then::Quiet(CANCEL_REFUSED))]
    }

    /// A classic create or accept toward `peer` ended: with a link on `handle` where R made
    /// one, of `stack`, or of neither stack where its stack's Reset ended it. The pause of the
    /// guest's create goes on over the guest's pairing on its link; any other's ends.
    pub(super) fn inquiry_link_completed(
        &mut self,
        stack: Option<Stack>,
        peer: [u8; 6],
        handle: Option<u16>,
    ) {
        let until = self.now.saturating_add(PAIRING_MS);
        let pauses = &mut self.inquiry.pauses;
        let creates = |p: &Pause| p.peer == peer && p.pairing.is_none();
        let Some(i) = pauses.iter().position(creates) else {
            return;
        };
        let link = handle.filter(|_| stack == Some(Stack::Guest));
        if let Some(handle) = link {
            let pairing = Some((handle, until));
            pauses.push(Pause { peer, pairing });
        }
        pauses.swap_remove(i);
    }

    /// Whether the host looks for devices, by its last search.
    pub(super) fn host_searches(&self) -> bool {
        self.now < self.inquiry.host_until
    }

    /// Whether R reads a name for a stack.
    pub(super) fn reads_names(&self) -> bool {
        !self.inquiry.names.is_empty()
    }

    /// Whether the guest's create made the link `handle`, and no authentication on it ended yet
    /// nor its time.
    pub(super) fn guest_pairs(&self, handle: u16) -> bool {
        let of = |p: &Pause| p.pairing.is_some_and(|(h, _)| h == handle);
        self.inquiry.pauses.iter().any(of)
    }

    /// The guest's pairing on the link `handle` ended, well or not, for the guest: it pauses R's
    /// inquiry no longer.
    pub(super) fn inquiry_pairing_ended(&mut self, handle: Option<u16>) {
        let of = |p: &Pause| p.pairing.is_some_and(|(h, _)| Some(h) == handle);
        self.inquiry.pauses.retain(|p| !of(p));
    }

    /// R's link on `handle` ended (its Disconnection Complete of success), whichever kind it
    /// was.
    pub(super) fn inquiry_link_closed(&mut self, handle: u16) {
        self.inquiry_pairing_ended(Some(handle));
    }

    /// `stack`'s Reset, as it starts: its inquiry, periodic inquiry and name requests end,
    /// unheard. R's inquiry, where it ran for the guest as the guest sent it, now ends here;
    /// where it ran for the host so, the host's Inquiry Cancel, which its Reset sends, stops it
    /// ([`super::reset`]).
    pub(super) fn inquiry_reset(&mut self, stack: Stack) {
        *self.inquiry.asks.get_mut(stack) = None;
        *self.inquiry.periodic.get_mut(stack) = None;
        for n in &mut self.inquiry.names {
            *n.asked.get_mut(stack) = false;
        }
        if stack == Stack::Guest
            && let Some(on) = self.inquiry.r.as_mut()
            && on.for_one == Some(stack)
        {
            on.for_one = None;
        }
    }
}

#[cfg(test)]
mod tests;

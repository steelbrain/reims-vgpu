//! BR/EDR's single-valued state on R: the scan enables, scan activity and type, the IAC LAPs,
//! the local name, class and EIR, the event masks, the default link policy, and the answers
//! kept for the stacks' writes that do not reach R (volume 4, part E, 7.3, each command's
//! text).
//!
//! R has one value of each, and each stack sees its own (R7). A stack's write of a setting R's
//! value is made from is answered here with success, kept, and read back to that stack alone;
//! R's value is made from the stacks' by the setting's rule, and the arbiter writes it to R, a
//! step of its own, one setting at a time, where it differs from what R has:
//! - **unions**: page scan is on while either stack wants it, and so is inquiry scan; R's event
//!   masks, page 1 and page 2, are the union of the stacks', page 1 with the events the arbiter
//!   routes R's links by ([`ROUTED`]);
//! - **scan activity and type**: R takes the shortest interval and the longest window (no
//!   longer than the interval) among the stacks that want that scan, and interlaced scan where
//!   one of them asks for it; a stack that wrote none has the specification's default;
//! - **IAC LAPs**: R answers the IACs of the stacks with inquiry scan on (GIAC for one that
//!   wrote none): GIAC, and LIAC while either is limited-discoverable;
//! - **the name, class and EIR**: R carries the host's, but the guest's in the guest's
//!   windows: while only the guest is discoverable, or both are and the guest turned
//!   discoverable last; and from the guest's classic create or accept until [`WINDOW_MS`] after
//!   its link completes, as a peer reads them at the link's setup (inferred).
//!
//! A setting no stack has written since its Reset, and a scan's settings while no stack wants
//! that scan, are left as R has them. But where a stack's write made R's scan enable, name,
//! class or EIR and no stack makes one now, R takes nobody's: no scans and an EIR of zeros, the
//! specification's defaults, and no class and an empty name, for which it gives none. A stack's
//! read of a setting it has not written goes to R, but for the scan enable, which it reads as
//! none.
//!
//! The other controller-wide settings are the host's on R: the host's writes and reads go to R
//! as before, and the guest's writes are kept and read back to it. The guest's default link
//! policy goes on each of its links instead, where it differs from R's: a Write Link Policy
//! Settings of the arbiter's own after the link's completion. The guest's voice setting and
//! erroneous data reporting are kept for its synchronous links ([`crate::sco`]). The guest's
//! simple pairing goes to R where no host has written R's, as where the host's stack has never
//! powered its controller on since the arbiter took R: R would else ask for a PIN on the guest's
//! links, which a device with simple pairing alone has none of. The host's write is R's from then
//! on, and nobody's Reset takes simple pairing back from R, as a host is not to turn it off
//! (volume 4, part E, 7.3.59). Secure Connections stays the host's alone. The guest's
//! Set Event Filter is kept where it clears every filter and refused otherwise, as R's filters
//! would filter the host's inquiry results and connections; its synchronous flow control is
//! kept off and refused on; its reads of R's local OOB data, one value for the controller and
//! carrying R's address, are refused.
//!
//! Each stack hears only the events its own masks let through ([`Arbiter::mask_allows`]). A
//! mask page a stack has not written since its Reset lets every event of that page through, as
//! R's masks were the host's alone before: both stacks write page 1 at their init, and a macOS
//! guest writes no page 2 (measured on a macOS 26.7.2 guest's bring-up).
//!
//! The arbiter calls the module through its hooks ([`Arbiter::plan_bredr`] and those beside
//! it): it plans the stacks' commands of this state, writes R from the hook for the time
//! ([`Arbiter::bredr_state_timers`]), which runs before each step goes to R, so that what the
//! stacks' writes make is on R before their next commands; it hears of the guest's classic
//! creates and accepts and of their ends, and filters each packet for a stack.

use std::collections::BTreeMap;

use super::{Arbiter, NO_GUEST_BUFFERS, PerStack, Stack, Step, Then};
use crate::buffers;
use crate::claims::take;
use crate::hci::{self, Command, Event, u8_at, u16_at};

/// How long R carries the guest's name, class and EIR after the guest's classic link
/// completes: 3 seconds, for a peer that reads them at the link's setup (inferred).
pub(super) const WINDOW_MS: u64 = 3000;

/// The most of the guest's classic creates and accepts in progress the module keeps, and of its
/// links waiting for their policy: its one create and R's eight offered inbound requests.
const LINKING_MOST: usize = 9;

/// Set Event Filter.
const SET_EVENT_FILTER: u16 = 0x0c05;
/// Set Event Filter's filter type that clears every filter (7.3.3).
const CLEAR_ALL_FILTERS: u8 = 0x00;
/// Read Local OOB Data and Read Local OOB Extended Data.
const READ_LOCAL_OOB: [u16; 2] = [0x0c57, 0x0c7d];
/// Write Link Policy Settings, a link's policy (7.2.10).
const WRITE_LINK_POLICY: u16 = 0x080d;

/// Write Scan Enable's inquiry scan bit (7.3.18).
const INQUIRY_SCAN: u8 = 0x01;
/// Write Scan Enable's page scan bit.
const PAGE_SCAN: u8 = 0x02;

/// The General Inquiry Access Code's LAP, 0x9E8B33, in HCI's byte order: the IAC of a stack that
/// wrote none.
const GIAC: [u8; 3] = [0x33, 0x8b, 0x9e];
/// The IACs' LAPs, 0x9E8B00 to 0x9E8B3F (Assigned Numbers, Baseband).
const IACS: std::ops::RangeInclusive<u32> = 0x009e_8b00..=0x009e_8b3f;
/// The most IACs Write Current IAC LAP takes (7.3.45).
const MAX_IACS: usize = 0x40;

/// The page scan activity of a stack that wrote none: interval 0x0800 and window 0x0012, the
/// specification's defaults (7.3.20).
const PAGE_ACTIVITY: [u8; 4] = [0x00, 0x08, 0x12, 0x00];
/// The inquiry scan activity of a stack that wrote none: interval 0x1000 and window 0x0012
/// (7.3.22).
const INQUIRY_ACTIVITY: [u8; 4] = [0x00, 0x10, 0x12, 0x00];

/// The events the arbiter routes R's links by, which R's page 1 mask keeps whatever the
/// stacks' masks: Connection Complete, Disconnection Complete, Synchronous Connection Complete
/// and LE Meta (bits 2, 4, 43 and 61).
const ROUTED: u64 = (1 << 2) | (1 << 4) | (1 << 43) | (1 << 61);

/// The kind counted where R refused a value the arbiter made from the stacks' for one of its
/// settings: not asked again until the stacks' writes make another.
pub(super) const STATE_REFUSED: &str = "R refused a BR/EDR setting the stacks' make";
/// The kind counted for each Set Event Filter of the guest's that clears not every filter,
/// refused: R's filters would filter the host's inquiry results and connections.
pub(super) const FILTER_REFUSED: &str = "a Set Event Filter from G but clear all, refused";
/// The kind counted for each read of R's local OOB data from the guest, refused: one value for
/// the controller, carrying R's address.
pub(super) const OOB_REFUSED: &str = "a read of R's local OOB data from G, refused";
/// The kind counted for each Write Synchronous Flow Control Enable of the guest's turning it
/// on, refused: R's is the host's, off.
pub(super) const SYNC_FLOW_REFUSED: &str = "synchronous flow control on from G, refused";
/// The kind counted where R refused the guest's link policy on a link of its own.
pub(super) const POLICY_REFUSED: &str = "R refused G's link policy on a link of its own";
/// The kind counted for each of the guest's classic creates, accepts or links past the ones the
/// module keeps ([`LINKING_MOST`]): its window, or its link's policy, not kept.
pub(super) const LINKING_FULL: &str =
    "a classic link of G's past the ones kept, its window or policy not kept";
/// The kind counted for each classic create or accept of the guest's refused while the host
/// sleeps.
pub(super) const ASLEEP: &str = "a classic create or accept of G's while the host sleeps, refused";

/// A controller-wide setting of BR/EDR's that the module keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Setting {
    /// The event mask (Set Event Mask).
    EventMask,
    /// The event mask's page 2 (Set Event Mask Page 2).
    EventMaskPage2,
    /// The IACs inquiry scan answers (Write Current IAC LAP).
    IacLap,
    /// Page scan's type, standard or interlaced.
    PageScanType,
    /// Inquiry scan's type, standard or interlaced.
    InquiryScanType,
    /// Page scan's interval and window.
    PageScanActivity,
    /// Inquiry scan's interval and window.
    InquiryScanActivity,
    /// The class of device.
    Class,
    /// The local name.
    Name,
    /// The extended inquiry response.
    Eir,
    /// Inquiry scan and page scan on or off.
    ScanEnable,
    /// The default link policy.
    LinkPolicy,
    /// The voice setting.
    Voice,
    /// The default erroneous data reporting.
    ErroneousData,
    /// The inquiry mode.
    InquiryMode,
    /// The page timeout.
    PageTimeout,
    /// The connection accept timeout.
    AcceptTimeout,
    /// Simple pairing mode.
    SimplePairing,
    /// Secure Connections host support.
    SecureConnections,
    /// Authentication enable.
    AuthEnable,
    /// The PIN type.
    PinType,
    /// The encryption mode.
    EncryptionMode,
    /// AFH channel assessment mode.
    AfhAssessment,
    /// AFH host channel classification.
    AfhClassification,
    /// Synchronous flow control enable.
    SyncFlowControl,
}

/// The settings whose value on R the arbiter makes from both stacks', in the order it writes
/// them: what a scan uses before the scan enable that turns it on.
const MADE: [Setting; 11] = [
    Setting::EventMask,
    Setting::EventMaskPage2,
    Setting::IacLap,
    Setting::PageScanType,
    Setting::InquiryScanType,
    Setting::PageScanActivity,
    Setting::InquiryScanActivity,
    Setting::Class,
    Setting::Name,
    Setting::Eir,
    Setting::ScanEnable,
];

/// The settings whose value on R is the host's: the host's commands go to R, and the guest's
/// writes are kept. The guest's simple pairing on goes to R too where the host wrote none
/// ([`BredrState::made_value`]).
const HOSTS: [Setting; 14] = [
    Setting::LinkPolicy,
    Setting::Voice,
    Setting::ErroneousData,
    Setting::InquiryMode,
    Setting::PageTimeout,
    Setting::AcceptTimeout,
    Setting::SimplePairing,
    Setting::SecureConnections,
    Setting::AuthEnable,
    Setting::PinType,
    Setting::EncryptionMode,
    Setting::AfhAssessment,
    Setting::AfhClassification,
    Setting::SyncFlowControl,
];

impl Setting {
    /// The value R takes for the setting where a stack's write made it and neither stack makes
    /// one now ([`BredrState::target`]): no scans and an EIR of zeros, the specification's
    /// defaults (volume 4, part E, 7.3.18 and 7.3.56); for the class and the name, for which it
    /// gives none, zeros: no class, and an empty name.
    fn default_value(self) -> Option<Vec<u8>> {
        match self {
            Setting::ScanEnable => Some(vec![0]),
            Setting::Class => Some(vec![0; 3]),
            Setting::Name => Some(vec![0; 248]),
            Setting::Eir => Some(vec![0; 241]),
            _ => None,
        }
    }

    /// Its write's opcode, and its read's where it has one (volume 4, part E, 7.2 and 7.3).
    fn opcodes(self) -> (u16, Option<u16>) {
        match self {
            Setting::EventMask => (0x0c01, None),
            Setting::EventMaskPage2 => (0x0c63, None),
            Setting::IacLap => (0x0c3a, Some(0x0c39)),
            Setting::PageScanType => (0x0c47, Some(0x0c46)),
            Setting::InquiryScanType => (0x0c43, Some(0x0c42)),
            Setting::PageScanActivity => (0x0c1c, Some(0x0c1b)),
            Setting::InquiryScanActivity => (0x0c1e, Some(0x0c1d)),
            Setting::Class => (0x0c24, Some(0x0c23)),
            Setting::Name => (0x0c13, Some(0x0c14)),
            Setting::Eir => (0x0c52, Some(0x0c51)),
            Setting::ScanEnable => (0x0c1a, Some(0x0c19)),
            Setting::LinkPolicy => (0x080f, Some(0x080e)),
            Setting::Voice => (0x0c26, Some(0x0c25)),
            Setting::ErroneousData => (0x0c5b, Some(0x0c5a)),
            Setting::InquiryMode => (0x0c45, Some(0x0c44)),
            Setting::PageTimeout => (0x0c18, Some(0x0c17)),
            Setting::AcceptTimeout => (0x0c16, Some(0x0c15)),
            Setting::SimplePairing => (0x0c56, Some(0x0c55)),
            Setting::SecureConnections => (0x0c7a, Some(0x0c79)),
            Setting::AuthEnable => (0x0c20, Some(0x0c1f)),
            Setting::PinType => (0x0c0a, Some(0x0c09)),
            Setting::EncryptionMode => (0x0c22, Some(0x0c21)),
            Setting::AfhAssessment => (0x0c49, Some(0x0c48)),
            Setting::AfhClassification => (0x0c3f, None),
            Setting::SyncFlowControl => (0x0c2f, Some(0x0c2e)),
        }
    }

    /// The setting `opcode` writes (true) or reads (false), where it is one the module keeps.
    fn of(opcode: u16) -> Option<(Setting, bool)> {
        MADE.iter().chain(&HOSTS).find_map(|&s| match s.opcodes() {
            (write, _) if write == opcode => Some((s, true)),
            (_, Some(read)) if read == opcode => Some((s, false)),
            _ => None,
        })
    }

    /// Whether R's value of it is made from both stacks'.
    fn made(self) -> bool {
        MADE.contains(&self)
    }

    /// The value a write's `params` give it, where they are in range (7.3: each command's
    /// parameters): its fixed length, a short write reading as zeros past its end.
    fn value(self, params: &[u8]) -> Option<Vec<u8>> {
        let fixed = |n: usize| (0..n).map(|i| u8_at(params, i)).collect::<Vec<u8>>();
        let first = u8_at(params, 0);
        match self {
            Setting::ScanEnable => (first <= (INQUIRY_SCAN | PAGE_SCAN)).then(|| fixed(1)),
            Setting::InquiryMode => (first <= 2).then(|| fixed(1)),
            Setting::PageScanType
            | Setting::InquiryScanType
            | Setting::ErroneousData
            | Setting::SimplePairing
            | Setting::SecureConnections
            | Setting::AuthEnable
            | Setting::PinType
            | Setting::AfhAssessment
            | Setting::SyncFlowControl => (first <= 1).then(|| fixed(1)),
            Setting::EncryptionMode => Some(fixed(1)),
            Setting::PageScanActivity | Setting::InquiryScanActivity => {
                let interval = u16_at(params, 0);
                let window = u16_at(params, 2);
                let valid = (0x0012..=0x1000).contains(&interval)
                    && interval & 1 == 0
                    && (0x0011..=0x1000).contains(&window)
                    && window <= interval;
                valid.then(|| fixed(4))
            }
            Setting::IacLap => iacs(params),
            Setting::EventMask | Setting::EventMaskPage2 => Some(fixed(8)),
            Setting::Class => Some(fixed(3)),
            Setting::Name => Some(fixed(248)),
            Setting::Eir => Some(fixed(241)),
            Setting::LinkPolicy
            | Setting::Voice
            | Setting::PageTimeout
            | Setting::AcceptTimeout => Some(fixed(2)),
            Setting::AfhClassification => Some(fixed(10)),
        }
    }
}

/// Write Current IAC LAP's parameters as kept, where valid: the count, 1 to [`MAX_IACS`], then
/// that many LAPs, each an IAC's ([`IACS`]).
fn iacs(params: &[u8]) -> Option<Vec<u8>> {
    let n = usize::from(u8_at(params, 0));
    let (laps, _) = params.get(1..).unwrap_or(&[]).as_chunks::<3>();
    let laps = laps.get(..n)?;
    let valid = (1..=MAX_IACS).contains(&n)
        && laps
            .iter()
            .all(|&[a, b, c]| IACS.contains(&u32::from_le_bytes([a, b, c, 0])));
    valid.then(|| {
        let mut out = vec![u8_at(params, 0)];
        out.extend(laps.iter().flatten());
        out
    })
}

/// What the module keeps of BR/EDR's single-valued state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BredrState {
    /// Each stack's value of each setting it wrote since its Reset: at most one for each
    /// setting.
    wants: PerStack<BTreeMap<Setting, Vec<u8>>>,
    /// R's value of each made setting, as the last of the arbiter's writes R took left it, and of
    /// simple pairing, as the last write R took left it, the host's or the arbiter's.
    real: BTreeMap<Setting, Vec<u8>>,
    /// Each made setting's value whose write R refused, not asked again until the stacks'
    /// writes make another.
    refused: BTreeMap<Setting, Vec<u8>>,
    /// The step of the module's own that R has or is about to have: one at a time.
    writing: Option<Writing>,
    /// The stack that turned inquiry scan on last.
    discoverable_last: Option<Stack>,
    /// The peers of the guest's classic creates and accepts not yet ended, at most
    /// [`LINKING_MOST`].
    linking: Vec<[u8; 6]>,
    /// When the guest's window after its last link's completion ends.
    window_until: Option<u64>,
    /// The guest's links waiting for its link policy, with it, at most [`LINKING_MOST`].
    policies: Vec<(u16, u16)>,
    /// R's default link policy: the host's last write R took, every mode off before one.
    host_policy: u16,
    /// Whether the host sleeps: from the sleep entry's classic part until the host resumes
    /// ([`super::reset`]).
    pub(super) asleep: bool,
    /// The guest's links the sleep entry ended that R has not closed.
    pub(super) sleep_ending: Vec<u16>,
}

/// A step of the module's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Writing {
    /// A setting's value, made from the stacks'.
    Setting(Setting),
    /// The guest's link policy on a link of its own.
    Policy,
}

impl Default for BredrState {
    fn default() -> BredrState {
        BredrState {
            wants: PerStack::both(BTreeMap::new()),
            real: BTreeMap::new(),
            refused: BTreeMap::new(),
            writing: None,
            discoverable_last: None,
            linking: Vec::new(),
            window_until: None,
            policies: Vec::new(),
            host_policy: 0,
            asleep: false,
            sleep_ending: Vec::new(),
        }
    }
}

impl BredrState {
    /// When the module next needs the time: the end of the guest's window after its link.
    fn deadline(&self) -> Option<u64> {
        self.window_until
    }

    /// `stack`'s value of `s`, where it wrote one since its Reset.
    fn want(&self, stack: Stack, s: Setting) -> Option<&Vec<u8>> {
        self.wants.get(stack).get(&s)
    }

    /// `stack`'s inquiry mode, where it wrote one since its Reset: the form it takes inquiry
    /// results in ([`super::inquiry`]).
    pub(super) fn inquiry_mode(&self, stack: Stack) -> Option<u8> {
        self.want(stack, Setting::InquiryMode).map(|v| u8_at(v, 0))
    }

    /// `stack`'s voice setting, where it wrote one since its Reset: the guest's synchronous
    /// links carry it ([`super::sco`]).
    pub(super) fn voice(&self, stack: Stack) -> Option<u16> {
        self.want(stack, Setting::Voice).map(|v| u16_at(v, 0))
    }

    /// Whether `stack` turned its erroneous data reporting on since its Reset: where not, the
    /// packet status bits of its SCO data are cleared ([`super::sco`]).
    pub(super) fn erroneous_reporting(&self, stack: Stack) -> bool {
        self.want(stack, Setting::ErroneousData)
            .is_some_and(|v| u8_at(v, 0) == 1)
    }

    /// The scans `stack` wants ([`INQUIRY_SCAN`], [`PAGE_SCAN`]).
    fn scans(&self, stack: Stack) -> u8 {
        self.want(stack, Setting::ScanEnable)
            .map_or(0, |v| u8_at(v, 0))
    }

    /// The stacks that want the scan of `bit`.
    fn scanners(&self, bit: u8) -> impl Iterator<Item = Stack> + '_ {
        [Stack::Host, Stack::Guest]
            .into_iter()
            .filter(move |&stack| self.scans(stack) & bit != 0)
    }

    /// `stack` wrote `value` of `s`.
    fn set(&mut self, stack: Stack, s: Setting, value: Vec<u8>) {
        let turned_on =
            self.scans(stack) & INQUIRY_SCAN == 0 && u8_at(&value, 0) & INQUIRY_SCAN != 0;
        if s == Setting::ScanEnable && turned_on {
            self.discoverable_last = Some(stack);
        }
        self.wants.get_mut(stack).insert(s, value);
    }

    /// `stack` reset: what it wrote goes, and for the guest its windows end.
    fn reset(&mut self, stack: Stack) {
        self.wants.get_mut(stack).clear();
        if self.discoverable_last == Some(stack) {
            self.discoverable_last = None;
        }
        if stack == Stack::Guest {
            self.linking.clear();
            self.window_until = None;
            self.policies.clear();
        }
    }

    /// The stack that wants inquiry scan, the one that turned it on last where both do: none
    /// where neither does.
    fn discoverable(&self) -> Option<Stack> {
        let host = self.scans(Stack::Host) & INQUIRY_SCAN != 0;
        let guest = self.scans(Stack::Guest) & INQUIRY_SCAN != 0;
        match (host, guest) {
            (false, false) => None,
            (true, false) => Some(Stack::Host),
            (false, true) => Some(Stack::Guest),
            (true, true) => Some(self.discoverable_last.unwrap_or(Stack::Host)),
        }
    }

    /// Whose name, class and EIR R carries at `now`: the guest's in its windows, else the
    /// discoverable stack's, else the host's.
    fn window_owner(&self, now: u64) -> Stack {
        let linking = !self.linking.is_empty() || self.window_until.is_some_and(|t| now < t);
        if linking {
            return Stack::Guest;
        }
        self.discoverable().unwrap_or(Stack::Host)
    }

    /// Whether either stack wrote `s` since its Reset.
    fn written(&self, s: Setting) -> bool {
        [Stack::Host, Stack::Guest]
            .into_iter()
            .any(|stack| self.want(stack, s).is_some())
    }

    /// The union of the stacks' values of `s`, a bit field of at most 8 octets, where either
    /// wrote one.
    fn union(&self, s: Setting) -> Option<u64> {
        let mut out: Option<u64> = None;
        for stack in [Stack::Host, Stack::Guest] {
            if let Some(v) = self.want(stack, s) {
                out = Some(out.unwrap_or(0) | u64::from_le_bytes(take(v)));
            }
        }
        out
    }

    /// R's value of `s` as the stacks' make it at `now`, where they make one ([`MADE`]); for
    /// the scan enable, the class, the name and the EIR, where they make none and R has a value
    /// the arbiter wrote, the value of nobody's ([`Setting::default_value`]): what a stack's
    /// write made goes with that stack's Reset.
    fn target(&self, s: Setting, now: u64) -> Option<Vec<u8>> {
        let made = self.made_value(s, now);
        if made.is_none() && self.real.contains_key(&s) {
            return s.default_value();
        }
        made
    }

    /// R's value of `s` as the stacks' make it at `now`, where they make one.
    fn made_value(&self, s: Setting, now: u64) -> Option<Vec<u8>> {
        match s {
            Setting::EventMask => self.union(s).map(|m| (m | ROUTED).to_le_bytes().to_vec()),
            Setting::EventMaskPage2 => self.union(s).map(|m| m.to_le_bytes().to_vec()),
            Setting::ScanEnable => {
                let scans = self.union(s)?;
                Some(vec![u8::try_from(scans & 0xff).unwrap_or(0)])
            }
            Setting::PageScanActivity => self.activity(s, PAGE_SCAN, PAGE_ACTIVITY),
            Setting::InquiryScanActivity => self.activity(s, INQUIRY_SCAN, INQUIRY_ACTIVITY),
            Setting::PageScanType => self.scan_type(s, PAGE_SCAN),
            Setting::InquiryScanType => self.scan_type(s, INQUIRY_SCAN),
            Setting::IacLap => self.iac_union(),
            Setting::Class | Setting::Name | Setting::Eir => {
                let owner = self.window_owner(now);
                let value = self.want(owner, s).or_else(|| self.want(Stack::Host, s));
                value.cloned()
            }
            // The host's write, or an earlier one of the guest's, stands.
            Setting::SimplePairing if !self.real.contains_key(&s) => {
                let on = |v: &&Vec<u8>| u8_at(v, 0) == 1;
                self.want(Stack::Guest, s).filter(on).cloned()
            }
            _ => None,
        }
    }

    /// The scan activity `s` of the scan of `bit`: the shortest interval and the longest window
    /// among the stacks that want the scan, the window no longer than the interval; `default`
    /// for a stack that wrote none. None where neither wrote one.
    fn activity(&self, s: Setting, bit: u8, default: [u8; 4]) -> Option<Vec<u8>> {
        if !self.written(s) {
            return None;
        }
        let mut best: Option<(u16, u16)> = None;
        for stack in self.scanners(bit) {
            let v = self
                .want(stack, s)
                .map_or(default.as_slice(), Vec::as_slice);
            let (interval, window) = (u16_at(v, 0), u16_at(v, 2));
            best = Some(best.map_or((interval, window), |(i, w)| {
                (i.min(interval), w.max(window))
            }));
        }
        best.map(|(interval, window)| {
            let window = window.min(interval);
            [interval.to_le_bytes(), window.to_le_bytes()].concat()
        })
    }

    /// The scan type `s` of the scan of `bit`: interlaced where a stack that wants the scan
    /// asks for it, standard for one that wrote none. None where neither wrote one.
    fn scan_type(&self, s: Setting, bit: u8) -> Option<Vec<u8>> {
        if !self.written(s) {
            return None;
        }
        let mut best: Option<u8> = None;
        for stack in self.scanners(bit) {
            let t = self.want(stack, s).map_or(0, |v| u8_at(v, 0));
            best = Some(best.unwrap_or(0).max(t));
        }
        best.map(|t| vec![t])
    }

    /// The IACs of the stacks with inquiry scan on, each once, in the order they wrote them,
    /// the host's first; GIAC for a stack that wrote none. None where neither wrote one.
    fn iac_union(&self) -> Option<Vec<u8>> {
        if !self.written(Setting::IacLap) {
            return None;
        }
        let mut laps: Vec<[u8; 3]> = Vec::new();
        let mut any = false;
        for stack in self.scanners(INQUIRY_SCAN) {
            any = true;
            let theirs = match self.want(stack, Setting::IacLap) {
                Some(v) => v.get(1..).unwrap_or(&[]).as_chunks::<3>().0.to_vec(),
                None => vec![GIAC],
            };
            for lap in theirs {
                if !laps.contains(&lap) && laps.len() < MAX_IACS {
                    laps.push(lap);
                }
            }
        }
        any.then(|| {
            let mut out = vec![u8::try_from(laps.len()).unwrap_or(u8::MAX)];
            out.extend(laps.iter().flatten());
            out
        })
    }

    /// Whether `stack` hears `packet`, which the arbiter sends it: an event that one of its
    /// masks it wrote has off is not heard (volume 4, part E, 7.3.1 and 7.3.69: event code n's
    /// bit is n - 1 on page 1, and n - 0x40 on page 2); Command Complete, Command Status,
    /// Number Of Completed Packets and data always are.
    fn allows(&self, stack: Stack, packet: &[u8]) -> bool {
        if packet.first() != Some(&hci::EVENT) {
            return true;
        }
        let code = u8_at(packet, 1);
        let unmasked = matches!(
            code,
            hci::COMMAND_COMPLETE | hci::COMMAND_STATUS | hci::NUMBER_OF_COMPLETED_PACKETS
        );
        let (page, bit) = match code {
            _ if unmasked => return true,
            0x01..=0x3e => (Setting::EventMask, code.wrapping_sub(1)),
            0x40..=0x7f => (Setting::EventMaskPage2, code.wrapping_sub(0x40)),
            _ => return true,
        };
        self.want(stack, page).is_none_or(|m| {
            let mask = u64::from_le_bytes(take(m));
            mask.checked_shr(u32::from(bit)).is_some_and(|m| m & 1 != 0)
        })
    }
}

/// Whether the guest may send `opcode`, a command of R's single-valued state or BR/EDR's
/// ([`crate::classify::Class::HostOwned`]): a setting the module keeps, its write or its read,
/// Set Event Filter, and the local OOB data's reads, which the module refuses with a kind of
/// their own.
pub(super) fn guest_may(opcode: u16) -> bool {
    Setting::of(opcode).is_some() || opcode == SET_EVENT_FILTER || READ_LOCAL_OOB.contains(&opcode)
}

impl Arbiter {
    /// Plans `stack`'s command `c` where the module answers it: a write of a setting it keeps
    /// from that stack, kept and answered with success (Invalid HCI Command Parameters where
    /// out of range); a read of one the stack wrote, answered from its value; and the guest's
    /// commands it refuses. True where it did; the host's commands of the settings that are its
    /// own on R, and reads of what the stack has not written, go to R.
    pub(super) fn plan_bredr_state(&mut self, stack: Stack, c: &Command) -> bool {
        let op = c.opcode;
        if stack == Stack::Guest && self.guest_refused(op, &c.params) {
            return true;
        }
        let Some((s, write)) = Setting::of(op) else {
            return false;
        };
        if stack == Stack::Host && !s.made() {
            return false;
        }
        if !write {
            let value = self.bredr.want(stack, s).cloned();
            let Some(value) = value.or_else(|| (s == Setting::ScanEnable).then(|| vec![0])) else {
                return false;
            };
            let mut returns = vec![hci::SUCCESS];
            returns.extend(value);
            self.send(stack.end(), hci::command_complete(op, &returns));
            return true;
        }
        let Some(value) = s.value(&c.params) else {
            self.reply(stack, op, hci::INVALID_PARAMETERS);
            return true;
        };
        if s == Setting::SyncFlowControl && u8_at(&value, 0) != 0 {
            self.refuse(stack, op, hci::COMMAND_DISALLOWED, SYNC_FLOW_REFUSED);
            return true;
        }
        self.bredr.set(stack, s, value);
        // What it makes goes to R from the hook for the time, before the stack's next step.
        self.reply(stack, op, hci::SUCCESS);
        true
    }

    /// The guest's `op` with `params` that the module refuses or keeps without R, answered:
    /// true where it was one. Its Set Event Filter is kept where it clears every filter.
    fn guest_refused(&mut self, op: u16, params: &[u8]) -> bool {
        if op == SET_EVENT_FILTER {
            if u8_at(params, 0) == CLEAR_ALL_FILTERS {
                self.reply(Stack::Guest, op, hci::SUCCESS);
            } else {
                self.refuse(Stack::Guest, op, hci::COMMAND_DISALLOWED, FILTER_REFUSED);
            }
            return true;
        }
        if READ_LOCAL_OOB.contains(&op) {
            self.refuse(Stack::Guest, op, hci::COMMAND_DISALLOWED, OOB_REFUSED);
            return true;
        }
        false
    }

    /// What `step`'s answer changed in BR/EDR's single-valued state, `failed` where R refused
    /// it: a write of the module's own ended, and R's value of its setting is the written one,
    /// or, refused, is not asked again; R took the host's default link policy or simple pairing.
    pub(super) fn bredr_state_effects(&mut self, step: &Step, failed: bool) {
        let op = step.command.opcode;
        let ended = match (self.bredr.writing, step.then) {
            (Some(Writing::Setting(s)), Then::Quiet(STATE_REFUSED)) if s.opcodes().0 == op => {
                Some(Writing::Setting(s))
            }
            (Some(Writing::Policy), Then::Quiet(POLICY_REFUSED)) if op == WRITE_LINK_POLICY => {
                Some(Writing::Policy)
            }
            _ => None,
        };
        if let Some(writing) = ended {
            self.bredr.writing = None;
            if let Writing::Setting(s) = writing {
                let value = step.command.params.clone();
                if failed {
                    self.bredr.refused.insert(s, value);
                } else {
                    self.bredr.refused.remove(&s);
                    self.bredr.real.insert(s, value);
                }
            }
            return;
        }
        if step.of != Some(Stack::Host) || failed {
            return;
        }
        if op == Setting::LinkPolicy.opcodes().0 {
            self.bredr.host_policy = u16_at(&step.command.params, 0);
        } else if op == Setting::SimplePairing.opcodes().0 {
            let value = vec![u8_at(&step.command.params, 0)];
            self.bredr.real.insert(Setting::SimplePairing, value);
        }
    }

    /// An event of R's that the arbiter routes no other way: true where the module took it.
    /// It takes none.
    pub(super) fn bredr_state_event(&mut self, _event: &Event) -> bool {
        false
    }

    /// When the module next needs [`Arbiter::at`]: the end of the guest's window after its
    /// link.
    pub(super) fn bredr_state_deadline(&self) -> Option<u64> {
        self.bredr.deadline()
    }

    /// What the module does at the time now, where there is one: true where it did. The guest's
    /// window after its link ends at its time; then, where no step of the module's own is on R
    /// or waiting for it, the next of: the guest's simple pairing where the host wrote none, a
    /// setting whose value as the stacks' now make it is not R's ([`MADE`]'s order), and the
    /// guest's policy for a link of its own.
    pub(super) fn bredr_state_timers(&mut self) -> bool {
        if self.bredr.window_until.is_some_and(|t| self.now >= t) {
            self.bredr.window_until = None;
        }
        if self.bredr.writing.is_some() || self.own.len() >= self.own.capacity() {
            return false;
        }
        for s in std::iter::once(Setting::SimplePairing).chain(MADE) {
            let Some(target) = self.bredr.target(s, self.now) else {
                continue;
            };
            let known = self.bredr.real.get(&s) == Some(&target)
                || self.bredr.refused.get(&s) == Some(&target);
            if known {
                continue;
            }
            self.bredr.writing = Some(Writing::Setting(s));
            let command = Command {
                opcode: s.opcodes().0,
                params: target,
            };
            self.own_step(Step::new(command, Then::Quiet(STATE_REFUSED)));
            return true;
        }
        if self.bredr.policies.is_empty() {
            return false;
        }
        let (handle, policy) = self.bredr.policies.remove(0);
        let [hl, hh] = handle.to_le_bytes();
        let [pl, ph] = policy.to_le_bytes();
        let command = Command {
            opcode: WRITE_LINK_POLICY,
            params: vec![hl, hh, pl, ph],
        };
        self.bredr.writing = Some(Writing::Policy);
        self.own_step(Step::new(command, Then::Quiet(POLICY_REFUSED)));
        true
    }

    /// The steps that go onto R ahead of `stack`'s classic create or accept, `opcode`, toward
    /// `peer`: none, the guest's window opening at the guest's, so that R carries its name,
    /// class and EIR from the hook for the time, ahead of the create or accept.
    pub(super) fn bredr_state_before_link(
        &mut self,
        stack: Stack,
        _opcode: u16,
        peer: [u8; 6],
    ) -> Vec<Step> {
        if stack == Stack::Guest && !self.bredr.linking.contains(&peer) {
            if self.bredr.linking.len() < LINKING_MOST {
                self.bredr.linking.push(peer);
            } else {
                self.counts.note(LINKING_FULL);
            }
        }
        Vec::new()
    }

    /// A classic create or accept toward `peer` ended: with a link on `handle` where R made
    /// one, of `stack`, or of neither stack where its stack's Reset ended it. The guest's
    /// window stays open [`WINDOW_MS`] after its link completes, and its link policy goes on
    /// the link where it differs from R's default.
    pub(super) fn bredr_state_link_completed(
        &mut self,
        stack: Option<Stack>,
        peer: [u8; 6],
        handle: Option<u16>,
    ) {
        if stack == Some(Stack::Host) {
            return;
        }
        let before = self.bredr.linking.len();
        self.bredr.linking.retain(|p| *p != peer);
        let was = self.bredr.linking.len() != before;
        let (Some(Stack::Guest), Some(handle)) = (stack, handle) else {
            return;
        };
        if self.bredr.asleep {
            self.sleep_end(handle);
        }
        if was {
            self.bredr.window_until = Some(self.now.saturating_add(WINDOW_MS));
        }
        let policy = self.bredr.want(Stack::Guest, Setting::LinkPolicy);
        let Some(policy) = policy.map(|v| u16_at(v, 0)) else {
            return;
        };
        if policy == self.bredr.host_policy {
            return;
        }
        if self.bredr.policies.len() < LINKING_MOST {
            self.bredr.policies.push((handle, policy));
        } else {
            self.counts.note(LINKING_FULL);
        }
    }

    /// R's link on `handle` ended (its Disconnection Complete of success), whichever kind it
    /// was: its policy, if still waiting, goes with it, and so does the sleep entry's wait for
    /// it.
    pub(super) fn bredr_state_link_closed(&mut self, handle: u16) {
        self.bredr.policies.retain(|&(h, _)| h != handle);
        self.bredr.sleep_ending.retain(|&h| h != handle);
    }

    /// Why `stack`'s classic create or accept, `opcode`, is refused before it is queued, where
    /// R has no room for its link: the status it is answered with and the kind counted. The
    /// guest's is refused with Command Disallowed where its share of R's BR/EDR buffers is none
    /// (R has fewer than 4, [`crate::buffers`]), as its LE creates are where its LE share is,
    /// and while the host sleeps ([`super::reset`]); the host's never.
    pub(super) fn bredr_state_link_refusal(
        &self,
        stack: Stack,
        opcode: u16,
    ) -> Option<(u8, &'static str)> {
        if stack == Stack::Guest && self.bredr.asleep && buffers::classic_connects(opcode) {
            return Some((hci::COMMAND_DISALLOWED, ASLEEP));
        }
        let refused = stack == Stack::Guest
            && buffers::classic_connects(opcode)
            && self
                .claims
                .as_ref()
                .is_some_and(|c| !c.shares().guest_classic());
        refused.then_some((hci::COMMAND_DISALLOWED, NO_GUEST_BUFFERS))
    }

    /// The stack that wants inquiry scan, by the scan enable it wrote since its Reset, the one
    /// that turned it on last where both do: none where neither does.
    pub(super) fn bredr_state_discoverable(&self) -> Option<Stack> {
        self.bredr.discoverable()
    }

    /// Whether `stack` wants page scan, by the scan enable it wrote since its Reset.
    pub(super) fn bredr_state_connectable(&self, stack: Stack) -> bool {
        self.bredr.scans(stack) & PAGE_SCAN != 0
    }

    /// Whether `stack` hears `packet`, which the arbiter sends it ([`Arbiter::send`]): an event
    /// its own masks let through, and anything else.
    pub(super) fn mask_allows(&self, stack: Stack, packet: &[u8]) -> bool {
        self.bredr.allows(stack, packet)
    }

    /// `stack`'s Reset, as it starts: what it wrote of BR/EDR's single-valued state goes, and R
    /// is made again from the other stack's ([`super::reset`]); for the guest, its windows end
    /// and its links' policies waiting go.
    pub(super) fn bredr_state_reset(&mut self, stack: Stack) {
        self.bredr.reset(stack);
    }
}

#[cfg(test)]
mod tests;

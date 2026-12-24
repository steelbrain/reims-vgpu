//! Advertising, partitioned by set.
//!
//! On R with LE extended advertising each stack has a handle space of its own, mapped onto R's
//! sets: the host is told one set and the guest the rest ([`crate::claims::Claims::sets_for`]),
//! each set with an address of its own (volume 4, part E, 7.8.52), so the stacks' addresses
//! partition with their sets. A stack's command naming a set is carried onto R's handle, and
//! R's events naming a set go to its owner under the owner's handle. A stack's Clear removes its
//! own sets alone.
//!
//! The guest's legacy advertising, which a controller must not mix with the extended commands
//! (3.1.1), is carried onto a set of the guest's own ([`LEGACY`]).
//!
//! The map holds at most R's sets: its bound is R's own answer, itself at most
//! [`crate::claims::MAX_SETS`].

use crate::arbiter::Stack;
use crate::bounded::Table;
use crate::hci::{Command, u8_at, u16_at};

/// The handle the arbiter gives the guest's legacy advertising: past every handle a command can
/// name (0x00 to 0xEF), so it never meets one of the guest's own.
pub const LEGACY: u8 = 0xff;

/// The highest advertising handle R takes (volume 4, part E, 7.8.53).
const HIGHEST: u8 = 0xef;

/// Unknown Advertising Identifier.
pub const UNKNOWN_SET: u8 = 0x42;

/// Memory Capacity Exceeded: a set past the stack's share.
pub const NO_ROOM: u8 = 0x07;

/// Invalid HCI Command Parameters.
pub const INVALID: u8 = 0x12;

/// One of R's sets, as the arbiter knows it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Set {
    /// R's handle.
    r: u8,
    /// Whether R advertises on it, as R last said.
    on_r: bool,
    /// Whether its stack has it enabled: on R, or paused by the arbiter for a list's write.
    wanted: bool,
    /// Its advertising filter policy: nonzero where it uses the filter accept list.
    filter: u8,
    /// Its last Enable's duration (10 ms units) and most advertising events, to enable it
    /// again with after a pause.
    duration: u16,
    events: u8,
    /// The random address it has on R.
    address: Address,
}

/// The random address one of R's sets has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Address {
    /// None its stack gave it: its stack's LE random address goes on it as it is enabled.
    #[default]
    Unset,
    /// The guest's identity, for an own address type that names the public address.
    Identity,
    /// Its stack's, by LE Set Advertising Set Random Address.
    Given,
}

/// Each stack's sets, by its own handle, onto R's, with whether R advertises on each.
#[derive(Clone, Debug)]
pub struct Sets {
    map: Table<(Stack, u8), Set>,
}

impl Sets {
    /// A map for R with `sets` advertising sets.
    pub fn new(sets: u8) -> Sets {
        Sets {
            map: Table::new(usize::from(sets)),
        }
    }

    /// R's handle for `stack`'s `handle`.
    pub fn get(&self, stack: Stack, handle: u8) -> Option<u8> {
        self.map.get(&(stack, handle)).map(|s| s.r)
    }

    /// R's handle for `stack`'s `handle`, a new one where it has none and `stack` holds fewer
    /// than `share` sets; None past its share or R's sets.
    pub fn make(&mut self, stack: Stack, handle: u8, share: u8) -> Option<u8> {
        if let Some(r) = self.get(stack, handle) {
            return Some(r);
        }
        let held = self.map.iter().filter(|((s, _), _)| *s == stack).count();
        if held >= usize::from(share) {
            return None;
        }
        let free = (0..=HIGHEST).find(|r| !self.map.iter().any(|(_, s)| s.r == *r))?;
        let set = Set {
            r: free,
            ..Set::default()
        };
        self.map.insert((stack, handle), set).ok()?;
        Some(free)
    }

    /// The stack and its handle for R's handle `r`.
    pub fn owner(&self, r: u8) -> Option<(Stack, u8)> {
        self.map
            .iter()
            .find(|(_, s)| s.r == r)
            .map(|(&(stack, handle), _)| (stack, handle))
    }

    /// Takes `stack`'s `handle` out, returning R's.
    pub fn remove(&mut self, stack: Stack, handle: u8) -> Option<u8> {
        self.map.remove(&(stack, handle)).map(|s| s.r)
    }

    /// `stack`'s sets: its handle and R's.
    pub fn of(&self, stack: Stack) -> Vec<(u8, u8)> {
        self.map
            .iter()
            .filter(|((s, _), _)| *s == stack)
            .map(|(&(_, handle), s)| (handle, s.r))
            .collect()
    }

    /// Whether R advertises on its set `r`, as its last answers said.
    pub fn enabled(&self, r: u8) -> bool {
        self.map.iter().any(|(_, s)| s.r == r && s.on_r)
    }

    /// Whether `stack` has any of its sets enabled, R advertising on it or the arbiter having
    /// paused it.
    pub fn any_enabled(&self, stack: Stack) -> bool {
        self.map.iter().any(|(&(st, _), s)| st == stack && s.wanted)
    }

    /// Whether `stack` has a set enabled whose advertising uses the filter accept list.
    pub fn any_filtered(&self, stack: Stack) -> bool {
        let filtered = |s: &Set| s.wanted && s.filter != 0;
        self.map
            .iter()
            .any(|(&(st, _), s)| st == stack && filtered(s))
    }

    /// R's set `r` was enabled or disabled for its stack (its Enable's success, or its end).
    pub fn set_enabled(&mut self, r: u8, on: bool) {
        if let Some(s) = self.by_r(r) {
            s.on_r = on;
            s.wanted = on;
        }
    }

    /// R's set `r` was turned on or off by the arbiter, its stack's wish unchanged.
    pub fn set_on_r(&mut self, r: u8, on: bool) {
        if let Some(s) = self.by_r(r) {
            s.on_r = on;
        }
    }

    /// R's set `r`'s advertising filter policy.
    pub fn set_filter(&mut self, r: u8, filter: u8) {
        if let Some(s) = self.by_r(r) {
            s.filter = filter;
        }
    }

    /// R's set `r`'s Enable: its duration and most events.
    pub fn set_timing(&mut self, r: u8, duration: u16, events: u8) {
        if let Some(s) = self.by_r(r) {
            s.duration = duration;
            s.events = events;
        }
    }

    /// The address R's set `r` has.
    pub fn address(&self, r: u8) -> Address {
        let set = self.map.iter().find(|(_, s)| s.r == r);
        set.map(|(_, s)| s.address).unwrap_or_default()
    }

    /// R's set `r` has `address`.
    pub fn set_address(&mut self, r: u8, address: Address) {
        if let Some(s) = self.by_r(r) {
            s.address = address;
        }
    }

    /// R's sets R advertises on: all of them, or (`filtered`) those using the filter accept
    /// list.
    pub fn on_r(&self, filtered: bool) -> Vec<u8> {
        self.map
            .iter()
            .filter(|(_, s)| s.on_r && (!filtered || s.filter != 0))
            .map(|(_, s)| s.r)
            .collect()
    }

    /// Of R's sets `rs`, those their stacks have enabled and R does not advertise on, each with
    /// its Enable's duration and most events.
    pub fn to_resume(&self, rs: &[u8]) -> Vec<(u8, u16, u8)> {
        self.map
            .iter()
            .filter(|(_, s)| rs.contains(&s.r) && s.wanted && !s.on_r)
            .map(|(_, s)| (s.r, s.duration, s.events))
            .collect()
    }

    /// R's set `r`.
    fn by_r(&mut self, r: u8) -> Option<&mut Set> {
        let key = self.owner(r)?;
        self.map.get_mut(&key)
    }

    /// How many sets are held.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether no set is held.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// What the arbiter does with a stack's extended advertising command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Onto {
    /// Sends R this command, whose answer is the stack's.
    Send(Command),
    /// Answers the stack at once with this status.
    Answer(u8),
    /// Removes these sets of R's, then answers the stack: its Clear.
    Clear(Vec<u8>),
}

/// `stack`'s extended advertising command `c` onto R's handles, making a set for LE Set
/// Extended Advertising Parameters where `stack` has room in its `share`.
pub fn onto_r(sets: &mut Sets, stack: Stack, share: u8, c: &Command) -> Onto {
    let mut params = c.params.clone();
    let handle = u8_at(&c.params, 0);
    // A handle past the range a command may name never reaches R: it would name a set of
    // another kind (the guest's legacy advertising's, [`LEGACY`]).
    if handle > HIGHEST && matches!(c.opcode, 0x2035..=0x2038 | 0x203c | 0x203e..=0x2040) {
        let status = if c.opcode == 0x2036 {
            INVALID
        } else {
            UNKNOWN_SET
        };
        return Onto::Answer(status);
    }
    match c.opcode {
        // Parameters make a set.
        0x2036 => match sets.make(stack, handle, share) {
            Some(r) => {
                if let Some(h) = params.first_mut() {
                    *h = r;
                }
            }
            None => return Onto::Answer(NO_ROOM),
        },
        // Commands on one set, its handle first.
        0x2035 | 0x2037 | 0x2038 | 0x203c | 0x203e | 0x203f | 0x2040 => {
            match sets.get(stack, handle) {
                Some(r) => {
                    if let Some(h) = params.first_mut() {
                        *h = r;
                    }
                }
                None => return Onto::Answer(UNKNOWN_SET),
            }
        }
        // Enable: each named set; none named with Enable off is every set of the stack's.
        0x2039 => {
            let enable = u8_at(&c.params, 0);
            let count = u8_at(&c.params, 1);
            // A set not named whole would read as one with the handle 0.
            let named = usize::from(count).saturating_mul(4).saturating_add(2);
            if c.params.len() != named {
                return Onto::Answer(INVALID);
            }
            if count == 0 && enable == 0 {
                let mine = sets.of(stack);
                if mine.is_empty() {
                    return Onto::Answer(0);
                }
                let mut p = vec![0, u8::try_from(mine.len()).unwrap_or(u8::MAX)];
                for (_, r) in mine {
                    p.extend_from_slice(&[r, 0, 0, 0]);
                }
                params = p;
            } else {
                for i in 0..usize::from(count) {
                    let at = i.saturating_mul(4).saturating_add(2);
                    let named = u8_at(&c.params, at);
                    let Some(r) = sets.get(stack, named).filter(|_| named <= HIGHEST) else {
                        return Onto::Answer(UNKNOWN_SET);
                    };
                    if let Some(h) = params.get_mut(at) {
                        *h = r;
                    }
                }
            }
        }
        0x203d => return Onto::Clear(sets.of(stack).into_iter().map(|(_, r)| r).collect()),
        _ => {}
    }
    Onto::Send(Command {
        opcode: c.opcode,
        params,
    })
}

/// Whether `opcode` is one of the extended advertising sets' commands.
pub fn extended(opcode: u16) -> bool {
    matches!(opcode, 0x2035..=0x2040)
}

/// LE Set Extended Advertising Parameters' parameters for legacy advertising's (LE Set
/// Advertising Parameters, 7.8.5) on set `handle`, its event properties those of the legacy
/// type (7.8.53, Table 7.2); None for a type the specification does not name.
pub fn legacy_params(handle: u8, p: &[u8]) -> Option<Vec<u8>> {
    let properties: u16 = match u8_at(p, 4) {
        0x00 => 0x0013, // ADV_IND
        0x01 => 0x001d, // ADV_DIRECT_IND, high duty cycle
        0x02 => 0x0012, // ADV_SCAN_IND
        0x03 => 0x0010, // ADV_NONCONN_IND
        0x04 => 0x0015, // ADV_DIRECT_IND, low duty cycle
        _ => return None,
    };
    let [p0, p1] = properties.to_le_bytes();
    let [a0, a1] = u16_at(p, 0).to_le_bytes();
    let [b0, b1] = u16_at(p, 2).to_le_bytes();
    let mut out = vec![handle, p0, p1, a0, a1, 0, b0, b1, 0];
    out.push(u8_at(p, 13)); // channel map
    out.push(u8_at(p, 5)); // own address type
    out.push(u8_at(p, 6)); // peer address type
    for i in 7..13 {
        out.push(u8_at(p, i)); // peer address
    }
    out.push(u8_at(p, 14)); // filter policy
    // Tx power: no preference; 1M primary and secondary PHYs; set 0; no scan request events.
    out.extend_from_slice(&[0x7f, 0x01, 0x00, 0x01, 0x00, 0x00]);
    Some(out)
}

/// The default legacy advertising parameters, as a controller has them after its reset
/// (7.8.5): connectable undirected every 1.28 s, all three channels.
pub fn legacy_default(handle: u8) -> Vec<u8> {
    let mut p = vec![0x00, 0x08, 0x00, 0x08, 0x00, 0x00, 0x00];
    p.extend_from_slice(&[0; 6]);
    p.extend_from_slice(&[0x07, 0x00]);
    legacy_params(handle, &p).unwrap_or_default()
}

/// LE Set Extended Advertising Data's (or Scan Response Data's) parameters for legacy data on
/// set `handle`: one complete fragment, no fragmenting by R.
pub fn legacy_data(handle: u8, p: &[u8]) -> Vec<u8> {
    let len = u8_at(p, 0).min(31);
    let mut out = vec![handle, 0x03, 0x01, len];
    for i in 1..=usize::from(len) {
        out.push(u8_at(p, i));
    }
    out
}

/// LE Set Extended Advertising Enable's parameters for legacy advertising's enable on set
/// `handle`: no duration and no limit on events.
pub fn legacy_enable(handle: u8, p: &[u8]) -> Vec<u8> {
    vec![u8_at(p, 0), 1, handle, 0, 0, 0]
}

/// LE Set Extended Advertising Enable.
pub const SET_ENABLE: u16 = 0x2039;

/// LE Set Extended Advertising Enable's parameters turning R's `sets` on or off, each with its
/// duration and most advertising events.
pub fn set_enables(on: bool, sets: impl Iterator<Item = (u8, u16, u8)>) -> Vec<u8> {
    let mut p = vec![u8::from(on), 0];
    let mut n = 0u8;
    for (r, duration, events) in sets {
        p.push(r);
        p.extend_from_slice(&duration.to_le_bytes());
        p.push(events);
        n = n.saturating_add(1);
    }
    if let Some(count) = p.get_mut(1) {
        *count = n;
    }
    p
}

/// The offset of the own address type in LE Set Extended Advertising Parameters' parameters.
pub const OWN_AT: usize = 10;

/// The offset of the advertising filter policy in LE Set Extended Advertising Parameters'
/// parameters.
pub const FILTER_AT: usize = 18;

#[cfg(test)]
mod tests;

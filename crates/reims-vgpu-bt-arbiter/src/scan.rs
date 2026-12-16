//! Scanning, merged: each stack's scan as it asked for it, R's one scan made from both, and R's
//! advertising reports sorted out for each stack.
//!
//! R scans once for both stacks (volume 4, part E, 7.8.10 to 7.8.12 and 7.8.64 to 7.8.65):
//! - on the union of the stacks' PHYs, each PHY with the higher duty cycle (window over
//!   interval) the stacks asked of it, and actively where either asked so;
//! - with the stacks' filter policy where they asked the same one, and unfiltered where they
//!   did not, each stack's own policy then applied here with its own accept list entries;
//! - filtering duplicates only where every stack scanning asked R to, while each stack that
//!   asked for it has its own duplicate filter here, as R's one filter cannot start afresh for
//!   one stack alone;
//! - with the host's own address type, as R's random address is the host's: the guest's active
//!   scan requests carry the host's address (a divergence the arbiter keeps, tested).
//!
//! Each stack gets R's reports in the form its own commands asked for: the legacy LE
//! Advertising Report (and LE Directed Advertising Report) for a stack that enabled scanning
//! with the legacy command, the LE Extended Advertising Report for one that used the extended
//! command, whatever form R sends.

use crate::hci::{Command, u8_at, u16_at};

/// LE Set Scan Parameters.
pub const PARAMS: u16 = 0x200b;
/// LE Set Scan Enable.
pub const ENABLE: u16 = 0x200c;
/// LE Set Extended Scan Parameters.
pub const EXT_PARAMS: u16 = 0x2041;
/// LE Set Extended Scan Enable.
pub const EXT_ENABLE: u16 = 0x2042;

/// LE Advertising Report.
pub const REPORT: u8 = 0x02;
/// LE Directed Advertising Report.
pub const DIRECTED_REPORT: u8 = 0x0b;
/// LE Extended Advertising Report.
pub const EXT_REPORT: u8 = 0x0d;
/// LE Scan Timeout.
pub const TIMEOUT: u8 = 0x11;

/// The LE 1M PHY's bit in a PHY set.
pub const PHY_1M: u8 = 0x01;
/// The LE Coded PHY's bit in a PHY set.
pub const PHY_CODED: u8 = 0x04;

/// Invalid HCI Command Parameters.
pub const INVALID: u8 = 0x12;
/// Unsupported Feature or Parameter Value.
pub const UNSUPPORTED: u8 = 0x11;

/// A legacy PDU's bit in an extended report's event type.
const LEGACY_PDU: u16 = 0x0010;
/// A scan response's bit in an extended report's event type.
const SCAN_RESPONSE: u16 = 0x0008;
/// Directed advertising's bit in an extended report's event type.
const DIRECTED: u16 = 0x0004;
/// Connectable advertising's bit in an extended report's event type.
const CONNECTABLE: u16 = 0x0001;
/// The direct address type of a report whose target is a resolvable private address R could
/// not resolve (7.7.65.13).
const UNRESOLVED: u8 = 0xfe;

/// One PHY's scan: active or passive, its interval and window in units of 0.625 ms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Phy {
    /// Whether it scans actively (sending scan requests).
    pub active: bool,
    /// The scan interval.
    pub interval: u16,
    /// The scan window.
    pub window: u16,
}

impl Phy {
    /// The one of `self` and `other` with the higher duty cycle (window over interval; the
    /// shorter interval where they are even), active where either is.
    fn busier(self, other: Phy) -> Phy {
        let mine = u32::from(self.window).saturating_mul(u32::from(other.interval));
        let theirs = u32::from(other.window).saturating_mul(u32::from(self.interval));
        let mut out = if mine > theirs || (mine == theirs && self.interval <= other.interval) {
            self
        } else {
            other
        };
        out.active = self.active || other.active;
        out
    }
}

/// A scan's parameters: its own address type, filter policy and PHYs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// The own address type.
    pub own: u8,
    /// The scanning filter policy (7.8.10): bit 0, the accept list; bit 1, directed advertising
    /// to an unresolved private address reported.
    pub policy: u8,
    /// The LE 1M PHY's scan, where it scans on it.
    pub one_m: Option<Phy>,
    /// The LE Coded PHY's scan, where it scans on it.
    pub coded: Option<Phy>,
}

impl Params {
    /// A controller's after its reset (7.8.10): passive on LE 1M, 10 ms every 10 ms, public,
    /// unfiltered.
    pub const DEFAULT: Params = Params {
        own: 0,
        policy: 0,
        one_m: Some(Phy {
            active: false,
            interval: 0x0010,
            window: 0x0010,
        }),
        coded: None,
    };

    /// Whether it scans actively on any PHY.
    pub fn active(&self) -> bool {
        [self.one_m, self.coded].iter().flatten().any(|p| p.active)
    }
}

/// Whether `window` and `interval` are a scan's, each at least 4 and the window no longer than
/// the interval, the interval at most `most`.
fn timing(interval: u16, window: u16, most: u16) -> bool {
    (0x0004..=most).contains(&interval) && (0x0004..=interval).contains(&window)
}

/// LE Set Scan Parameters' `p` as a scan's parameters, or the status a controller refuses them
/// with (7.8.10).
pub fn legacy_params(p: &[u8]) -> Result<Params, u8> {
    let kind = u8_at(p, 0);
    let interval = u16_at(p, 1);
    let window = u16_at(p, 3);
    let own = u8_at(p, 5);
    let policy = u8_at(p, 6);
    if p.len() < 7 || kind > 1 || !timing(interval, window, 0x4000) || own > 3 || policy > 3 {
        return Err(INVALID);
    }
    let phy = Phy {
        active: kind == 1,
        interval,
        window,
    };
    Ok(Params {
        own,
        policy,
        one_m: Some(phy),
        coded: None,
    })
}

/// LE Set Extended Scan Parameters' `p` as a scan's parameters, or the status a controller
/// refuses them with (7.8.64); `coded` is whether R scans on LE Coded.
pub fn ext_params(p: &[u8], coded: bool) -> Result<Params, u8> {
    let own = u8_at(p, 0);
    let policy = u8_at(p, 1);
    let phys = u8_at(p, 2);
    if phys & !(PHY_1M | PHY_CODED) != 0 || (phys & PHY_CODED != 0 && !coded) {
        return Err(UNSUPPORTED);
    }
    if phys == 0 || own > 3 || policy > 3 {
        return Err(INVALID);
    }
    let mut out = Params {
        own,
        policy,
        one_m: None,
        coded: None,
    };
    let mut at = 3usize;
    for bit in [PHY_1M, PHY_CODED] {
        if phys & bit == 0 {
            continue;
        }
        if p.len() < at.saturating_add(5) {
            return Err(INVALID);
        }
        let kind = u8_at(p, at);
        let interval = u16_at(p, at.saturating_add(1));
        let window = u16_at(p, at.saturating_add(3));
        if kind > 1 || !timing(interval, window, 0xffff) {
            return Err(INVALID);
        }
        let phy = Some(Phy {
            active: kind == 1,
            interval,
            window,
        });
        if bit == PHY_1M {
            out.one_m = phy;
        } else {
            out.coded = phy;
        }
        at = at.saturating_add(5);
    }
    Ok(out)
}

/// A scan's enable: on or off, its duplicate filter (0 off, 1 on, 2 on and reset each period),
/// and for the extended command its duration (10 ms units) and period (1.28 s units).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Enable {
    /// Whether scanning is on.
    pub on: bool,
    /// The duplicate filter.
    pub dups: u8,
    /// How long each scan lasts; 0 until disabled.
    pub duration: u16,
    /// How often a scan starts; 0 once.
    pub period: u16,
}

impl Enable {
    /// The duration in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        u64::from(self.duration).saturating_mul(10)
    }

    /// The period in milliseconds.
    pub fn period_ms(&self) -> u64 {
        u64::from(self.period).saturating_mul(1280)
    }
}

/// LE Set Scan Enable's `p`, or the status a controller refuses it with (7.8.11).
pub fn legacy_enable(p: &[u8]) -> Result<Enable, u8> {
    let on = u8_at(p, 0);
    let dups = u8_at(p, 1);
    if p.len() < 2 || on > 1 || dups > 1 {
        return Err(INVALID);
    }
    Ok(Enable {
        on: on == 1,
        dups,
        duration: 0,
        period: 0,
    })
}

/// LE Set Extended Scan Enable's `p`, or the status a controller refuses it with (7.8.65).
pub fn ext_enable(p: &[u8]) -> Result<Enable, u8> {
    let e = Enable {
        on: u8_at(p, 0) == 1,
        dups: u8_at(p, 1),
        duration: u16_at(p, 2),
        period: u16_at(p, 4),
    };
    if p.len() < 6 || u8_at(p, 0) > 1 || e.dups > 2 {
        return Err(INVALID);
    }
    if e.on {
        let once = e.duration == 0 || e.period == 0;
        if e.dups == 2 && once {
            return Err(INVALID);
        }
        if !once && e.duration_ms() >= e.period_ms() {
            return Err(INVALID);
        }
    }
    Ok(e)
}

/// One stack's part in R's scan: its parameters and filter policy, and whether it asked R to
/// filter duplicates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    /// Its parameters.
    pub params: Params,
    /// Whether it asked for duplicates filtered once per scan (1), the one filter R keeps.
    pub dups_once: bool,
}

/// R's scan, made from the stacks' parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Merged {
    /// R's parameters.
    pub params: Params,
    /// Whether R filters duplicates.
    pub dups: bool,
}

/// R's scan for `parts`, under the host's own address type `own`; None where no part scans.
pub fn merge(own: u8, parts: &[Part]) -> Option<Merged> {
    let first = parts.first()?;
    let mut params = first.params;
    params.own = own;
    let same_policy = parts.iter().all(|p| p.params.policy == first.params.policy);
    if !same_policy {
        let directed = parts.iter().any(|p| p.params.policy & 0x02 != 0);
        params.policy = if directed { 0x02 } else { 0x00 };
    }
    for part in parts.iter().skip(1) {
        params.one_m = join(params.one_m, part.params.one_m);
        params.coded = join(params.coded, part.params.coded);
    }
    Some(Merged {
        params,
        dups: parts.iter().all(|p| p.dups_once),
    })
}

/// Two parts' scans of one PHY, joined.
fn join(a: Option<Phy>, b: Option<Phy>) -> Option<Phy> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.busier(b)),
        (a, b) => a.or(b),
    }
}

/// R's command setting `m`'s parameters: the extended command on R scanning with them, else
/// the legacy one, which scans LE 1M alone (on the Coded PHY's timing where only it was asked).
pub fn params_command(extended: bool, m: &Merged) -> Command {
    let p = m.params;
    if extended {
        let mut phys = 0u8;
        let mut each = Vec::new();
        for (bit, phy) in [(PHY_1M, p.one_m), (PHY_CODED, p.coded)] {
            if let Some(phy) = phy {
                phys |= bit;
                each.push(u8::from(phy.active));
                each.extend_from_slice(&phy.interval.to_le_bytes());
                each.extend_from_slice(&phy.window.to_le_bytes());
            }
        }
        let mut params = vec![p.own, p.policy, phys];
        params.extend(each);
        return Command {
            opcode: EXT_PARAMS,
            params,
        };
    }
    let phy = p.one_m.or(p.coded).unwrap_or(Phy {
        active: false,
        interval: 0x0010,
        window: 0x0010,
    });
    let mut params = vec![u8::from(phy.active)];
    params.extend_from_slice(&phy.interval.to_le_bytes());
    params.extend_from_slice(&phy.window.to_le_bytes());
    params.extend_from_slice(&[p.own, p.policy]);
    Command {
        opcode: PARAMS,
        params,
    }
}

/// R's command turning its scan on (with `dups`) or off: no duration or period, which the
/// arbiter keeps for each stack itself.
pub fn enable_command(extended: bool, on: bool, dups: bool) -> Command {
    let (opcode, mut params) = if extended {
        (EXT_ENABLE, vec![0; 6])
    } else {
        (ENABLE, vec![0; 2])
    };
    if let Some(e) = params.get_mut(0) {
        *e = u8::from(on);
    }
    if let Some(d) = params.get_mut(1) {
        *d = u8::from(on && dups);
    }
    Command { opcode, params }
}

/// An advertising report, in the extended report's terms (7.7.65.13), whichever form R sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// The event type's bits.
    pub event_type: u16,
    /// The advertiser's address type.
    pub kind: u8,
    /// The advertiser's address.
    pub address: [u8; 6],
    /// The primary PHY.
    pub primary: u8,
    /// The secondary PHY.
    pub secondary: u8,
    /// The advertising SID.
    pub sid: u8,
    /// The transmit power.
    pub tx_power: u8,
    /// The RSSI.
    pub rssi: u8,
    /// The periodic advertising interval.
    pub interval: u16,
    /// The direct address type.
    pub direct_kind: u8,
    /// The direct address.
    pub direct: [u8; 6],
    /// The data.
    pub data: Vec<u8>,
}

/// The extended event type of the legacy report type `kind` (7.7.65.13: the legacy PDUs'
/// event types); a scan response is reported as one to an ADV_IND.
fn extended_type(kind: u8) -> u16 {
    match kind {
        0x00 => 0x0013,
        0x01 => 0x0015,
        0x02 => 0x0012,
        0x03 => 0x0010,
        _ => 0x001b,
    }
}

/// The legacy report type of an extended report's event type, where it is a legacy PDU's.
fn legacy_type(event_type: u16) -> Option<u8> {
    match event_type & 0x1f {
        0x13 => Some(0x00),
        0x15 | 0x1d => Some(0x01),
        0x12 => Some(0x02),
        0x10 => Some(0x03),
        0x1b | 0x1a => Some(0x04),
        _ => None,
    }
}

/// Six bytes of `p` from `at`.
fn address_at(p: &[u8], at: usize) -> [u8; 6] {
    let mut a = [0u8; 6];
    for (i, b) in a.iter_mut().enumerate() {
        *b = u8_at(p, at.saturating_add(i));
    }
    a
}

/// The reports in the LE Meta event `params` (subevent first) of R's, in any of the three
/// forms; an empty list for any other subevent. A report cut short by the event's end is not
/// taken, nor any after it.
pub fn reports(params: &[u8]) -> Vec<Report> {
    let subevent = u8_at(params, 0);
    let count = usize::from(u8_at(params, 1));
    let mut out = Vec::new();
    let mut at = 2usize;
    for _ in 0..count {
        let report = match subevent {
            REPORT => {
                let len = usize::from(u8_at(params, at.saturating_add(8)));
                let data_at = at.saturating_add(9);
                let end = data_at.saturating_add(len);
                if params.len() <= end {
                    break;
                }
                let r = Report {
                    event_type: extended_type(u8_at(params, at)),
                    kind: u8_at(params, at.saturating_add(1)),
                    address: address_at(params, at.saturating_add(2)),
                    primary: 0x01,
                    secondary: 0x00,
                    sid: 0xff,
                    tx_power: 0x7f,
                    rssi: u8_at(params, end),
                    interval: 0,
                    direct_kind: 0,
                    direct: [0; 6],
                    data: params.get(data_at..end).unwrap_or(&[]).to_vec(),
                };
                at = end.saturating_add(1);
                r
            }
            DIRECTED_REPORT => {
                let end = at.saturating_add(16);
                if params.len() < end {
                    break;
                }
                let r = Report {
                    event_type: 0x0015,
                    kind: u8_at(params, at.saturating_add(1)),
                    address: address_at(params, at.saturating_add(2)),
                    primary: 0x01,
                    secondary: 0x00,
                    sid: 0xff,
                    tx_power: 0x7f,
                    rssi: u8_at(params, at.saturating_add(15)),
                    interval: 0,
                    direct_kind: UNRESOLVED,
                    direct: address_at(params, at.saturating_add(9)),
                    data: Vec::new(),
                };
                at = end;
                r
            }
            EXT_REPORT => {
                let len = usize::from(u8_at(params, at.saturating_add(23)));
                let data_at = at.saturating_add(24);
                let end = data_at.saturating_add(len);
                if params.len() < end {
                    break;
                }
                let r = Report {
                    event_type: u16_at(params, at),
                    kind: u8_at(params, at.saturating_add(2)),
                    address: address_at(params, at.saturating_add(3)),
                    primary: u8_at(params, at.saturating_add(9)),
                    secondary: u8_at(params, at.saturating_add(10)),
                    sid: u8_at(params, at.saturating_add(11)),
                    tx_power: u8_at(params, at.saturating_add(12)),
                    rssi: u8_at(params, at.saturating_add(13)),
                    interval: u16_at(params, at.saturating_add(14)),
                    direct_kind: u8_at(params, at.saturating_add(16)),
                    direct: address_at(params, at.saturating_add(17)),
                    data: params.get(data_at..end).unwrap_or(&[]).to_vec(),
                };
                at = end;
                r
            }
            _ => break,
        };
        out.push(report);
    }
    out
}

impl Report {
    /// Whether it is a scan response.
    pub fn scan_response(&self) -> bool {
        self.event_type & SCAN_RESPONSE != 0
    }

    /// Whether its advertising takes connections.
    pub fn connectable(&self) -> bool {
        self.event_type & CONNECTABLE != 0
    }

    /// Whether it is directed advertising to a private address R could not resolve, which
    /// only a filter policy with bit 1 reports.
    pub fn unresolved_target(&self) -> bool {
        self.event_type & DIRECTED != 0 && self.direct_kind == UNRESOLVED
    }

    /// Whether a stack scanning with `policy`, `active` or not, whose accept list `accepts`
    /// the advertiser, takes it.
    pub fn taken(&self, policy: u8, active: bool, accepts: bool) -> bool {
        if self.scan_response() && !active {
            return false;
        }
        if self.unresolved_target() && policy & 0x02 == 0 {
            return false;
        }
        policy & 0x01 == 0 || (self.kind != 0xff && accepts)
    }

    /// The LE Meta event parameters of the report alone in the extended form.
    pub fn extended(&self) -> Vec<u8> {
        let mut p = vec![EXT_REPORT, 1];
        p.extend_from_slice(&self.event_type.to_le_bytes());
        p.push(self.kind);
        p.extend_from_slice(&self.address);
        p.extend_from_slice(&[
            self.primary,
            self.secondary,
            self.sid,
            self.tx_power,
            self.rssi,
        ]);
        p.extend_from_slice(&self.interval.to_le_bytes());
        p.push(self.direct_kind);
        p.extend_from_slice(&self.direct);
        p.push(u8::try_from(self.data.len()).unwrap_or(u8::MAX));
        p.extend(self.data.iter().take(usize::from(u8::MAX)));
        p
    }

    /// The LE Meta event parameters of the report alone in the legacy form: an LE Directed
    /// Advertising Report for directed advertising to an unresolved private address, else an
    /// LE Advertising Report; None for an extended PDU's, which a legacy scan never reports.
    pub fn legacy(&self) -> Option<Vec<u8>> {
        if self.event_type & LEGACY_PDU == 0 {
            return None;
        }
        let kind = legacy_type(self.event_type)?;
        if self.unresolved_target() {
            let mut p = vec![DIRECTED_REPORT, 1, 0x01, self.kind];
            p.extend_from_slice(&self.address);
            p.push(0x01);
            p.extend_from_slice(&self.direct);
            p.push(self.rssi);
            return Some(p);
        }
        let mut p = vec![REPORT, 1, kind, self.kind];
        p.extend_from_slice(&self.address);
        let data: Vec<u8> = self.data.iter().take(31).copied().collect();
        p.push(u8::try_from(data.len()).unwrap_or(31));
        p.extend(data);
        p.push(self.rssi);
        Some(p)
    }

    /// What the duplicate filter tells reports of one advertiser apart by: its address and
    /// whether it is a scan response.
    fn key(&self) -> [u8; 8] {
        let [a0, a1, a2, a3, a4, a5] = self.address;
        [
            self.kind,
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            u8::from(self.scan_response()),
        ]
    }

    /// A digest of what a stack sees change in a report: its event type, data and RSSI.
    fn digest(&self) -> u64 {
        // FNV-1a, 64 bits.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let [t0, t1] = self.event_type.to_le_bytes();
        for b in [t0, t1, self.rssi].iter().chain(self.data.iter()) {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }
}

/// The most advertisers a stack's duplicate filter remembers: a cap chosen for memory (16 bytes
/// each), as the specification leaves the filter's size to the controller (7.8.11: it
/// "should" filter). Past it the oldest is forgotten and may be reported again, which a
/// duplicate filter allows.
pub const SEEN: usize = 512;

/// A stack's duplicate filter: each advertiser it was told of, with what it saw last. A report
/// is a duplicate only where nothing it shows changed: an advertiser whose data or RSSI changed
/// is reported again, the lenient filtering the host's stack assumes of a controller without
/// the kernel's strict-filter quirk (mgmt.c, the RSSI-threshold discovery).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seen {
    entries: Vec<([u8; 8], u64)>,
    capacity: usize,
}

impl Seen {
    /// A filter that remembers at most `capacity` advertisers ([`SEEN`] in use).
    pub fn new(capacity: usize) -> Seen {
        Seen {
            entries: Vec::new(),
            capacity,
        }
    }

    /// Whether `r` is news to the stack, remembering it: false for a duplicate.
    pub fn fresh(&mut self, r: &Report) -> bool {
        let key = r.key();
        let digest = r.digest();
        if let Some(e) = self.entries.iter_mut().find(|(k, _)| *k == key) {
            let changed = e.1 != digest;
            e.1 = digest;
            return changed;
        }
        if self.capacity == 0 {
            return true;
        }
        if self.entries.len() >= self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, digest));
        true
    }

    /// Forgets every advertiser: a scan starting afresh.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// How many advertisers it remembers.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether it remembers none.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests;

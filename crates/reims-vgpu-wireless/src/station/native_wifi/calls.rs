//! What the radio asks of Windows and hears from it, in this crate's own types: `wlan` carries it
//! out on wlanapi.dll, and the tests play a Windows of their own behind it.

use std::time::Duration;

use super::super::Secret;

/// A Wi-Fi radio, by its interface's GUID.
pub(super) type Id = u128;

/// An error of Windows', by its number.
pub(super) type Code = u32;

/// `ERROR_ACCESS_DENIED`: of the calls that tell where the host is, Windows' location setting
/// says no.
pub(super) const DENIED: Code = 5;
/// `ERROR_INVALID_STATE`: the radio is on no network.
pub(super) const NOT_CONNECTED: Code = 5023;
/// `ERROR_NOT_FOUND`: there is no such radio or profile.
pub(super) const NOT_FOUND: Code = 1168;
/// `ERROR_BAD_PROFILE`: Windows cannot read the profile, or not use it with this radio.
pub(super) const BAD_PROFILE: Code = 1206;

/// Whether an error says that Windows' Wi-Fi service is gone, and the handle with it:
/// `ERROR_INVALID_HANDLE`, `ERROR_SERVICE_NOT_ACTIVE`, `RPC_S_UNKNOWN_IF`,
/// `RPC_S_SERVER_UNAVAILABLE`, `RPC_S_CALL_FAILED` and `RPC_S_CALL_FAILED_DNE`.
pub(super) fn is_gone(code: Code) -> bool {
    matches!(code, 6 | 1062 | 1717 | 1722 | 1726 | 1727)
}

pub(super) struct Adapter {
    pub(super) id: Id,
    pub(super) connected: bool,
}

/// An access point the radio hears, as its beacon has it.
#[derive(Clone)]
pub(super) struct Point {
    pub(super) name: Vec<u8>,
    pub(super) bssid: [u8; 6],
    /// In dBm.
    pub(super) signal: i32,
    /// In units of 1024 µs.
    pub(super) beacon: u16,
    /// The capability field's Privacy bit: frames are encrypted, whichever way.
    pub(super) privacy: bool,
    /// The primary channel's middle in kHz.
    pub(super) khz: u32,
    /// The information elements: any bytes an access point likes to send.
    pub(super) elements: Vec<u8>,
}

/// How a connection came to be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    /// By a saved profile somebody chose.
    Saved,
    /// By a profile given with the call and not saved.
    Given,
    /// By Windows itself.
    Auto,
    Other,
}

/// The connection of a radio.
#[derive(Clone)]
pub(super) struct Link {
    pub(super) mode: Mode,
    pub(super) profile: String,
    pub(super) name: Vec<u8>,
    pub(super) bssid: [u8; 6],
    /// `DOT11_PHY_TYPE`.
    pub(super) phy: i32,
    /// `DOT11_AUTH_ALGORITHM`.
    pub(super) auth: i32,
    /// Percent, of -100 to -50 dBm.
    pub(super) signal: u32,
    pub(super) receive_kbps: u32,
    pub(super) transmit_kbps: u32,
}

/// Which connection a notice is about.
#[derive(Clone)]
pub(super) struct Attempt {
    pub(super) mode: Mode,
    pub(super) profile: String,
    pub(super) name: Vec<u8>,
    /// `WLAN_REASON_CODE`. Documented to be told with [`Notice::Completed`] alone.
    pub(super) reason: u32,
}

/// What Windows is to do with a radio's connection.
pub(super) enum Act {
    /// Connect by a saved profile.
    By(String),
    /// Connect by the profile of this XML, which Windows does not save.
    ByNew(Secret),
    /// End the connection, or the try of one that runs.
    End,
}

impl Act {
    /// What the log calls it.
    pub(super) fn name(&self) -> &'static str {
        match self {
            Act::By(_) => "a join by a saved profile",
            Act::ByNew(_) => "a join by a new profile",
            Act::End => "the end of a connection",
        }
    }
}

/// What came of an [`Act`].
#[derive(Clone)]
pub(super) struct Acted {
    /// The number [`Calls::act`] was given.
    pub(super) number: u32,
    /// Its [`Act::name`].
    pub(super) name: &'static str,
    /// How long Windows' call took.
    pub(super) took: Duration,
    pub(super) result: Result<(), Code>,
}

/// What Windows tells of a radio.
#[derive(Clone)]
pub(super) enum Notice {
    Scanned,
    /// A scan failed, for this `WLAN_REASON_CODE`.
    ScanFailed(u32),
    /// Windows starts to connect.
    Started(Attempt),
    /// One try of a connection failed, of which Windows may make more.
    TryFailed(Attempt),
    /// A connection is up, or has failed for good, by its reason.
    Completed(Attempt),
    Disconnected(Attempt),
    Came,
    Went,
    /// Windows has done, or refused, what [`Calls::act`] asked.
    Acted(Acted),
}

/// Windows' Wi-Fi service. It tells its notices until it is dropped.
pub(super) trait Calls {
    fn adapters(&mut self) -> Result<Vec<Adapter>, Code>;
    /// Starts a scan, for a network of this name too where it hides it.
    fn scan(&mut self, radio: Id, name: Option<&[u8]>) -> Result<(), Code>;
    /// What the radio heard last, of the networks with access points.
    fn points(&mut self, radio: Id) -> Result<Vec<Point>, Code>;
    fn link(&mut self, radio: Id) -> Result<Link, Code>;
    /// The connection's signal in dBm.
    fn signal(&mut self, radio: Id) -> Result<i32, Code>;
    /// The connection's primary channel, by its number alone.
    fn channel(&mut self, radio: Id) -> Result<u32, Code>;
    /// The profiles this user may use, the one Windows likes best first.
    fn profiles(&mut self, radio: Id) -> Result<Vec<String>, Code>;
    /// A profile's XML, its key encrypted.
    fn profile(&mut self, radio: Id, profile: &str) -> Result<String, Code>;
    /// Has Windows do `act`, and returns at once: Windows' own calls for it may wait until it is
    /// done with the try before. One that Windows has not begun is dropped for this one. Answered
    /// by [`Notice::Acted`] with `number`, where it is not dropped.
    fn act(&mut self, radio: Id, act: Act, number: u32);
    /// Saves the profile of the connection made by [`Act::ByNew`], for this user alone.
    fn keep(&mut self, radio: Id, profile: &str) -> Result<(), Code>;
    /// Deletes a temporary user profile created by [`Act::ByNew`] after a failed join.
    fn forget(&mut self, _radio: Id, _profile: &str) -> Result<(), Code> {
        Ok(())
    }
}

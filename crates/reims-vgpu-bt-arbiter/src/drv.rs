//! R's driver, which a Linux HCI user channel lets its user ask: HCI Drv (Linux v7.2,
//! include/net/bluetooth/hci_drv.h and net/bluetooth/hci_drv.c). The kernel answers a driver
//! packet ([`h4::DRV`]) itself as it takes it from the channel, in the channel's order and
//! without one of R's command credits (net/bluetooth/hci_core.c:3027-3033): its answer comes
//! ahead of R's answers to the commands sent after it. A driver with no such command, or with no
//! HCI Drv at all, is answered Unknown Command.
//!
//! At its init the arbiter asks R's driver its name (Read Info), and where it is btusb, the USB
//! alternate settings of R's isochronous interface, which SCO's audio runs on (btusb's Supported
//! Altsettings, drivers/bluetooth/btusb.c:3997-4027). The driver-specific commands mean what each
//! driver makes them mean (hci_drv.h), so only btusb is asked btusb's. Where R has alternate
//! settings and not wideband speech's, the stacks are told R has no transparent SCO
//! ([`narrowband`]). As R's synchronous links come and go, btusb is asked to switch R's
//! isochronous interface to the setting they want ([`crate::sco`]).
//!
//! What the arbiter keeps of the answers has a fixed size: the driver's state and a set of at
//! most seven settings in a byte.

use reims_vgpu_wireless::bluetooth::h4;

use crate::hci::{u8_at, u16_at};

/// Read Info (HCI_DRV_OP_READ_INFO), which every driver with HCI Drv answers: its name in
/// [`NAME`] bytes, then its commands.
pub const READ_INFO: u16 = 0x0000;
/// btusb's Supported Altsettings: the driver-specific group's (0x01) command 0x0000
/// (btusb.c:3936-3937), with no parameters.
pub const SUPPORTED_ALTSETTINGS: u16 = 0x0400;
/// btusb's Switch Altsetting: the driver-specific group's command 0x0001 (btusb.c:3944-3945),
/// whose one parameter is the setting.
pub const SWITCH_ALTSETTING: u16 = 0x0401;
/// HCI Drv's Command Status event: the command's opcode and its status.
const COMMAND_STATUS: u16 = 0x0000;
/// HCI Drv's Command Complete event: the command's opcode, its status and its return data.
const COMMAND_COMPLETE: u16 = 0x0001;
/// HCI Drv's status Success.
const SUCCESS: u8 = 0x00;
/// The length of a driver's name in Read Info's answer (HCI_DRV_MAX_DRIVER_NAME_LENGTH), padded
/// with zeros.
pub const NAME: usize = 32;
/// The name btusb answers Read Info with: its USB driver's (btusb.c:4686).
pub const BTUSB: &[u8] = b"btusb";
/// The highest alternate setting btusb tells: it looks for settings 0 to 6 alone
/// (btusb.c:4006-4018).
pub const MAX_ALT: u8 = 6;
/// Wideband speech's alternate setting, 6 (btusb.c:2435-2445, "Bluetooth USB spec recommends
/// alt 6"), as its bit in a set of settings.
pub const WIDEBAND: u8 = 1 << 6;

/// What a driver packet from R that answered no question in flight is counted as.
pub const NO_QUESTION: &str = "a driver packet from R to no question, dropped";

/// What btusb's failure of a Switch Altsetting is counted as.
pub const SWITCH_FAILED: &str = "a Switch Altsetting R's driver failed";

/// The H4 bytes of the driver command `opcode` with `params`: its opcode and its parameters'
/// length, two bytes each, then the parameters.
pub fn command(opcode: u16, params: &[u8]) -> Vec<u8> {
    let len = u16::try_from(params.len()).unwrap_or(u16::MAX);
    let mut out = Vec::with_capacity(params.len().saturating_add(4));
    out.extend_from_slice(&opcode.to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend(params.iter().take(usize::from(len)));
    h4::packet(h4::DRV, &out)
}

/// A driver's answer: the command it answers, its status, and its return data (none for a
/// Command Status).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Answer<'a> {
    /// The command's opcode.
    pub opcode: u16,
    /// Its status.
    pub status: u8,
    /// Its return data.
    pub data: &'a [u8],
}

/// The answer a driver packet carries (its bytes after the kind byte: the event's opcode and
/// length, then its payload), or None for an event HCI Drv does not have. Bytes past the packet's
/// end read as zero.
pub fn answer(bytes: &[u8]) -> Option<Answer<'_>> {
    let payload = bytes.get(4..).unwrap_or(&[]);
    let opcode = u16_at(payload, 0);
    let status = u8_at(payload, 2);
    match u16_at(bytes, 0) {
        COMMAND_STATUS => Some(Answer {
            opcode,
            status,
            data: &[],
        }),
        COMMAND_COMPLETE => Some(Answer {
            opcode,
            status,
            data: payload.get(3..).unwrap_or(&[]),
        }),
        _ => None,
    }
}

/// Whether Read Info's return data names `name`: its name field, up to its first zero.
pub fn named(data: &[u8], name: &[u8]) -> bool {
    let field = data.get(..NAME).unwrap_or(data);
    field.split(|&b| b == 0).next() == Some(name)
}

/// Supported Altsettings' return data as a set, bit n for setting n: its count, then that many
/// settings; a setting past [`MAX_ALT`] is left out, and a count past the data reads what is
/// there.
pub fn alts(data: &[u8]) -> u8 {
    let n = usize::from(u8_at(data, 0));
    let mut set = 0;
    for &alt in data.iter().skip(1).take(n) {
        if alt <= MAX_ALT {
            set |= 1u8.checked_shl(u32::from(alt)).unwrap_or(0);
        }
    }
    set
}

/// Whether the stacks are told R has no transparent SCO, by R's alternate settings as its driver
/// told them: R has some, and none is wideband speech's. Such an R would carry wideband speech on
/// another setting (btusb runs it on 1, or on Realtek's 3; btusb.c:2435-2451), framed by the
/// host's audio server for setting 6, as the host's stack sees a controller not on USB: the
/// speech can garble (inferred, not measured). Without transparent SCO the host's stack refuses
/// wideband speech (net/bluetooth/sco.c:344), and calls run on narrowband speech (CVSD), whose
/// settings R has. An R whose driver told no settings (not btusb, or no isochronous interface)
/// keeps it.
pub fn narrowband(alts: Option<u8>) -> bool {
    alts.is_some_and(|set| set != 0 && set & WIDEBAND == 0)
}

/// What the arbiter knows of R's driver, as its answers come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Driver {
    /// Asked its name (Read Info).
    Naming,
    /// btusb, asked its alternate settings.
    Btusb,
    /// Every answer came: the alternate settings of R's isochronous interface where its driver
    /// is btusb ([`alts`]; 0 for no such interface), None for any other driver or a failed
    /// answer.
    Known(Option<u8>),
}

impl Driver {
    /// The arbiter's first question to R's driver, Read Info, and the state it leaves.
    pub fn start() -> (Driver, Vec<u8>) {
        (Driver::Naming, command(READ_INFO, &[]))
    }

    /// Whether every answer came.
    pub fn known(self) -> bool {
        matches!(self, Driver::Known(_))
    }

    /// R's alternate settings, once its driver told them.
    pub fn alts(self) -> Option<u8> {
        match self {
            Driver::Known(alts) => alts,
            Driver::Naming | Driver::Btusb => None,
        }
    }

    /// The driver packet `bytes` from R: the next question for R's driver, if there is one. Err
    /// names what is counted, which changes nothing: a packet that answers no question in
    /// flight, or btusb's failure of a Switch Altsetting.
    pub fn answered(&mut self, bytes: &[u8]) -> Result<Option<Vec<u8>>, &'static str> {
        let Some(a) = answer(bytes) else {
            return Err(NO_QUESTION);
        };
        match (*self, a.opcode) {
            (Driver::Naming, READ_INFO) => {
                if a.status == SUCCESS && named(a.data, BTUSB) {
                    *self = Driver::Btusb;
                    return Ok(Some(command(SUPPORTED_ALTSETTINGS, &[])));
                }
                *self = Driver::Known(None);
                Ok(None)
            }
            (Driver::Btusb, SUPPORTED_ALTSETTINGS) => {
                *self = Driver::Known((a.status == SUCCESS).then(|| alts(a.data)));
                Ok(None)
            }
            (Driver::Known(Some(_)), SWITCH_ALTSETTING) if a.status == SUCCESS => Ok(None),
            (Driver::Known(Some(_)), SWITCH_ALTSETTING) => Err(SWITCH_FAILED),
            _ => Err(NO_QUESTION),
        }
    }
}

#[cfg(test)]
mod tests;

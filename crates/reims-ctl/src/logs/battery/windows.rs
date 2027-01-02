//! What Windows says of the computer's power, as the library's battery on Windows reads it.

use super::PowerStatus;
use std::io;
use windows_sys::Win32::System::Power::{
    GetPwrCapabilities, GetSystemPowerStatus, SYSTEM_POWER_CAPABILITIES, SYSTEM_POWER_STATUS,
};

/// The status now.
pub(super) fn status() -> io::Result<PowerStatus> {
    let mut status = SYSTEM_POWER_STATUS::default();
    // SAFETY: the pointer is to a local, which the call writes.
    if unsafe { GetSystemPowerStatus(&mut status) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let mut can = SYSTEM_POWER_CAPABILITIES::default();
    // SAFETY: as above.
    let ups = unsafe { GetPwrCapabilities(&mut can) } && can.BatteriesAreShortTerm;
    Ok(PowerStatus {
        line: status.ACLineStatus,
        flag: status.BatteryFlag,
        percent: status.BatteryLifePercent,
        seconds: status.BatteryLifeTime,
        ups,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn this_computer_s_status_can_be_read() {
        let status = super::status().unwrap();
        assert!(status.percent <= 100 || status.percent == 255, "{status:?}");
    }
}

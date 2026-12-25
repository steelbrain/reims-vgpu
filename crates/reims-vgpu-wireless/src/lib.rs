//! The host side of the guest's Wi-Fi and Bluetooth, which are two devices,
//! the first with two parts:
//! - the Wi-Fi station ([`station`]) behind the reims-wlan device, whose guest driver is this
//!   repository's own kext: it carries out the guest's scans, joins and leaves on a radio, a Linux
//!   or Windows host's own or one with made-up networks;
//! - the same device's AWDL ([`awdl`]), Apple's direct Wi-Fi link, on a radio that a service of
//!   the host's has;
//! - the controller ([`bluetooth`]) of the USB Bluetooth adapter that the guest's own Bluetooth
//!   stack drives.
//!
//! QEMU has each device's guest side, `reims-wlan` and `usb-reims-bt`, and drives this side through
//! the C API (`rvg_station_*`, `rvg_awdl_*`,
//! `rvg_bluetooth_device_*`).

pub mod awdl;
pub mod bluetooth;
mod requests;
pub mod station;
#[cfg(test)]
mod test_log;
#[cfg(test)]
#[cfg(unix)]
mod test_socket;

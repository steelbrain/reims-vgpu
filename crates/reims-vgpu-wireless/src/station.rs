//! The host side of the reims-wlan device: the Wi-Fi station the guest's own kext gives macOS.
//!
//! Nothing of 802.11 runs in the guest or here. The host's radio scans, joins and holds the
//! connection; the guest sees it as its own Wi-Fi, and the guest's requests are carried out on
//! it. The frames go by another way, QEMU's network backend.
//!
//! - [`wire`]: the device's wire format, shared with the kext and QEMU.

pub mod wire;

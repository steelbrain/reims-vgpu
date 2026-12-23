//! The Wi-Fi chip model: a PCIe Wi-Fi chip of the full-MAC kind, made for the guest's own Wi-Fi
//! driver to attach to, download its firmware into and then drive over message rings. The chip's
//! 802.11 work (scans, joins, keys) is its firmware's, so a full-MAC chip's host interface carries
//! requests and Ethernet frames, not 802.11 frames: the model is the chip's firmware side, and
//! answers those requests itself.
//!
//! What the guest sees is the chip's identity ([`identity`]) and three surfaces:
//! - BAR 0, the chip's registers ([`backplane`]): two windows into the chip's internal bus, whose
//!   bases two PCI config registers set, and the PCIe core's own registers. On that bus sit the
//!   chip's cores, which an enumeration ROM lists, each with a wrapper that holds its reset; the
//!   ARM core's wrapper is what the driver releases to start the firmware it downloaded.
//! - BAR 2, the chip's RAM ([`memory`]). The driver downloads its firmware image and settings
//!   there. The model keeps none of those bytes: it counts them, by range, and logs the sizes.
//!   Once the driver starts the ARM core, the model lays out its own shared structure in RAM and
//!   writes its address into RAM's last word, which the driver waits for ("firmware up").
//! - The rings ([`rings`]): rings of fixed-size items in the guest's memory, which the driver
//!   describes in the shared structure. The driver rings a doorbell register after it writes a
//!   ring; the model reads the items by DMA, answers them ([`firmware`]), writes its completions
//!   into the completion rings by DMA, and raises the interrupt through the PCIe core's mailbox
//!   status and mask registers.
//!
//! Every request the driver makes of the firmware side is counted by its name ([`requests`]):
//! the control requests by number, the variables it gets and sets by name, the ring messages by
//! type, the frames it hands down by their Ethernet type. No payload is logged or kept.
//!
//! Not done yet: the guest's driver binds the chip but does not start it. It stops before the
//! chip's firmware comes up, so the guest has no Wi-Fi interface, and no guest has yet driven the
//! rings or the firmware side's answers.
//!
//! The model runs on the caller's thread, inside each call, under the device's one lock; it calls
//! the host back ([`Host`]) synchronously, on that thread, inside the call. A doorbell's work is
//! the longest such call: it walks every submission ring the driver set up, each at most once
//! around (its item count, which the driver gives, up to 65535), reading each item by DMA and
//! answering it, all under the lock and inside the guest's register write. That is bounded, by
//! the rings' sizes, but not short for a driver that fills every ring; the device holds no more
//! than its bounds afterwards ([`Device`]).
//!
//! Beside the Wi-Fi chip, the crate models the controller of the USB Bluetooth adapter a guest's
//! own Bluetooth stack drives ([`bluetooth`]): a device of its own, with its own lock; and the
//! host side of the reims-wlan device ([`station`]), whose guest driver is this repository's.

pub mod backplane;
pub mod bluetooth;
mod bytes;
mod device;
pub mod firmware;
pub mod identity;
pub mod memory;
pub mod messages;
pub mod requests;
pub mod rings;
pub mod station;
#[cfg(test)]
mod test_log;

pub use device::{Bar, Config, Device, Host};

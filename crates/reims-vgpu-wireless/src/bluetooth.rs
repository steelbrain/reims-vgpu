//! The Bluetooth controller model: the controller of the USB adapter a guest's own Bluetooth
//! stack finds, speaking the Core specification's host controller interface (volume 4, part E).
//! The adapter's USB side is the host's: QEMU's `usb-reims-bt` passes on each packet the guest's
//! stack sends ([`Device::write`]) and takes the controller's packets back ([`Device::read`]),
//! each in the H4 form, after one byte naming its kind (volume 4, part A).
//!
//! The model answers as a controller with no radio, from itself:
//! - it acts on its resets (HCI Reset, and the adapter's own), and answers the reads of its
//!   identity ([`identity`]) the same way each time;
//! - it answers the standard commands a host's bring-up sends ([`commands`]) with fixed values or
//!   what the host last wrote, and refuses any other as unknown, every vendor command among them;
//! - it runs an inquiry for its length, with nothing found.
//!
//! Every command is counted by its opcode. The first ask of each command the model does not know
//! is logged, where a guest's stack can part from the model: with the parameter bytes, at most
//! 32, for a vendor command and one outside the standard groups, and only their count for a
//! standard command. No data payload, address or name is logged.
//!
//! Where the host's own adapter is shared with the guest, the model is the sharing arbiter's
//! guest end ([`sharing`]): it links to the arbiter, and the guest's commands, BR/EDR's and
//! LE's, and its ACL and SCO data go to the host's adapter through it, while the model keeps its
//! identity, answers the few commands it keeps ([`sharing::KEPT`]) and refuses the vendor
//! commands itself.
//!
//! The model runs on the caller's thread, inside each call, under the device's one lock, and
//! the host reads the controller's bytes after each call that can make some. Two kinds of bytes
//! come on their own, each from a thread that takes them under the same lock and then tells the
//! host ([`sharing::Host`]): the arbiter's while linked, from the link's thread, and an inquiry's
//! end, from the inquiries' thread, which the first inquiry the model runs itself starts. The
//! model calls nothing else back.

#[cfg(target_os = "linux")]
pub mod bluez;
pub mod commands;
mod device;
pub mod h4;
pub mod identity;
pub mod sharing;

pub use device::{Config, Device, MAX_PENDING};
pub use sharing::{Host, Sharing};

#[cfg(test)]
mod tests;

//! The Bluetooth controller model: the controller a guest's own Bluetooth stack finds behind a
//! serial port, speaking HCI over an H4 byte stream: each packet of the Core specification's host
//! controller interface (volume 4, part E) after one byte naming its kind (volume 4, part A).
//! The port is the host's: QEMU passes on each byte the guest's driver sends ([`Device::write`])
//! and takes the controller's bytes back as the port can hold them ([`Device::read`]). The port's
//! registers, its interrupt and its modem lines are QEMU's, as is the ACPI node the port sits
//! under.
//!
//! The model answers as a controller with no radio, from itself:
//! - it acts on its resets (HCI Reset; the vendor command that starts a downloaded patch, after
//!   which a chip restarts; and the BTRS method of its ACPI node, the power line's reset), and
//!   answers the reads of its identity ([`identity`]) the same way each time;
//! - it acknowledges the guest's patch download, counting its bytes and keeping none, and every
//!   other vendor command, acting on none of them;
//! - it answers the standard commands a host's bring-up sends ([`commands`]) with fixed values or
//!   what the host last wrote, and refuses any other as unknown.
//!
//! Every command is counted by its opcode, and every vendor command the model acknowledges
//! without acting on it is counted again under its opcode: that list is what a model with a
//! radio behind it has to carry. The calls the guest makes to the methods of the port's ACPI
//! node are counted by name and arguments through the same PCI config registers as the Wi-Fi
//! chip's ([`crate::backplane::CONFIG_METHOD_ARGC`]). The first ask of each command the model
//! does not know and of each vendor command is logged with what it sent and was answered, where
//! a guest's stack can part from the model: the parameter bytes, at most 32, for a vendor command
//! and one outside the standard groups, and only their count for a standard command and the
//! address the host writes. No data payload, address or name is logged.
//!
//! The model runs on the caller's thread, inside each call, under the device's one lock. It calls
//! nothing back: the host reads the controller's bytes after each call that can make some.

pub mod commands;
mod device;
pub mod h4;
pub mod identity;

pub use device::{Config, Device, MAX_PENDING};

#[cfg(test)]
mod tests;

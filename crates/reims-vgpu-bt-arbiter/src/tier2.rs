//! Tier 2: the arbiter inside a throwaway Linux guest, between that guest kernel's own Bluetooth
//! stack and a scripted guest, on one controller the kernel drives.
//!
//! The guest boots under KVM with no disk, its kernel and modules the host's own; the harness's
//! binary, `reims-vgpu-bt-tier2`, is its init. There:
//! - R is a controller of the guest kernel's, driven by the virtual controller ([`crate::virt`])
//!   as its radio, with [`peers`] on its air: a keyboard, an audio sink, the guest's peer;
//! - the arbiter binds R's user channel and makes H on /dev/vhci, as on a host; the kernel's
//!   stack drives H, as BlueZ would, through mgmt ([`mgmt`]): it powers H, reconnects the
//!   keyboard and streams to the sink;
//! - a scripted guest ([`guest`]) speaks to the arbiter's guests' socket as a guest's
//!   controller model does: its hello, then its commands and data;
//! - the kernel's monitor channel ([`monitor`]) stamps each packet on R and on H, so the hop
//!   through the arbiter is timed on the guest's one clock;
//! - each item's figures and verdict ([`figures`]) are printed on the guest's console.
//!
//! Tier 3, in the same binary, is the arbiter's own binary over a real adapter ([`air`]).
//!
//! Its Linux side (the module `linux`) is built only under the `testkit` feature; the rest,
//! plain data and its tests, also builds for tests on any host. No host's build turns the
//! feature on ([`product`]).

pub mod air;
pub mod figures;
pub mod guest;
pub mod headset;
pub mod mgmt;
pub mod monitor;
pub mod mouse;
pub mod peers;
pub mod product;

#[cfg(all(target_os = "linux", feature = "testkit"))]
pub mod linux;

#[cfg(test)]
mod tests;

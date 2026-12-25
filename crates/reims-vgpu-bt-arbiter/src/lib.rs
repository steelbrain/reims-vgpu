//! The Bluetooth sharing arbiter: one host Bluetooth adapter shared between the host's own
//! Bluetooth stack and a guest's, each seeing a controller of its own, so the host keeps every
//! link it has (its keyboard and mouse among them) while a guest scans, advertises and connects
//! over LE under an identity of its own, and pairs and connects over BR/EDR at the adapter's
//! address.
//!
//! The arbiter holds three ends, each an HCI packet stream in H4 framing (volume 4, part A):
//! - R ([`End::Real`]), the real controller, whose every command and data packet goes through
//!   the arbiter;
//! - H ([`End::Host`]), the controller the host's stack sees;
//! - G ([`End::Guest`]), the controller the guest's stack sees through its controller model.
//!
//! It initialises R itself ([`init`]), asking R's driver about R's USB alternate settings too
//! ([`drv`]), answers H and G as two controllers with R's features ([`claims`]), and arbitrates
//! R between them:
//! - commands go onto R one at a time, the host's first ([`arbiter`]), each stack given one
//!   command credit;
//! - every connection handle has one owner ([`owners`]): a stack's command or data naming
//!   another stack's handle never reaches R, and R's events and data for a handle go to its
//!   owner alone;
//! - BR/EDR is shared too: each classic link is the stack's whose create or accept made it, an
//!   inbound one going by who holds the peer's link key, and R's single-valued state (its scans,
//!   name and class among it) is made from both stacks' writes, or is the host's
//!   ([`arbiter`]);
//! - each stack's Reset resets that stack's view alone, and R never sees one: the stack's links
//!   end, and what else it has on R is undone, while the other stack's stays as it was; a
//!   guest that goes has its view reset so, with no one to hear it, before the next attaches;
//! - the LE state both stacks use is shared: R has one create at a time, the host's first and
//!   the guest's cancelled for it after a second; R's advertising sets are split between the
//!   stacks ([`adv`]), and R's peripheral connections go to the set's owner; each stack gets
//!   R's LE events in the form its own LE event mask asks for ([`conn`]); the guest's addresses
//!   on the air are its own, never R's public one;
//! - R scans once for both stacks ([`scan`]), each stack getting the reports its own scan takes
//!   in its own form, and R's filter accept list and resolving list hold both stacks' entries,
//!   each with its holders ([`lists`]); a stack's write of one pauses what R does with it for
//!   the other stack, and puts it back after;
//! - R's ACL data buffers are split between the stacks, each told its share and given its own
//!   handles' completions, so R never holds more than it has ([`buffers`]);
//! - R's synchronous links get the USB alternate setting btusb would take for them, asked of
//!   R's driver as they come and go ([`sco`]);
//! - what may never reach R from either stack, whatever it sends, is refused by class
//!   ([`classify`]): vendor commands (a patch download among them) and the writes of the
//!   controller's stored link keys.
//!
//! A known limit: R's data for a link can come before the event that tells of the link, as a USB
//! adapter sends the two over endpoints of their own. No stack owns the handle yet, so such a
//! packet goes to the host's stack, which drops it, also where the link becomes the guest's.
//! Linux drops it on an adapter of its own too.
//!
//! Every end is untrusted input: R's events and data as much as H's and G's commands. Nothing
//! any end sends makes the arbiter panic, and every queue, table and map it keeps is bounded,
//! each bound stated where it is kept with its source (a controller's answer or a size the
//! specification gives) and held by a test that fills it past capacity ([`bounded`]).
//!
//! The arbiter is plain state over bytes: it reads nothing, writes nothing and keeps no clock
//! or random source of its own. A caller passes in each end's bytes ([`Arbiter::input`]), the
//! time ([`Arbiter::at`]) and the random bytes it wants ([`Arbiter::give_random`]), and takes
//! out the packets for each end ([`Arbiter::next_packet`]); on Unix, the runner does so over
//! file descriptors until A dies, taking each guest's stream as G's end in turn (the module
//! `runner`). On a Linux host, the crate's binary opens R and H (the module `ends`) and runs
//! it, taking the guests' socket from systemd where systemd passed it (the module `service`).
//!
//! Tier 1's tests run the arbiter against a virtual controller (`virt`) and scripted stacks.
//! Tier 2 runs it inside a throwaway Linux guest, between the guest kernel's own stack and a
//! scripted guest, with that virtual controller as the radio behind R (`tier2`): both modules
//! are built only for tests and under the `testkit` feature, which no host's build turns on.

// Tests start threads of their own (`clippy.toml`).
#![cfg_attr(test, allow(clippy::disallowed_types))]
#![cfg_attr(
    not(test),
    deny(
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        clippy::unreachable
    )
)]

pub mod adv;
pub mod arbiter;
mod bits;
pub mod bounded;
pub mod buffers;
pub mod chosen;
pub mod claims;
pub mod classify;
pub mod conn;
pub mod connects;
mod counts;
pub mod drv;
#[cfg(target_os = "linux")]
pub mod ends;
pub mod hci;
pub mod init;
pub mod lists;
pub mod mend;
pub mod owners;
pub mod records;
#[cfg(test)]
mod rig;
#[cfg(unix)]
pub mod runner;
pub mod scan;
pub mod sco;
#[cfg(unix)]
pub mod service;
#[cfg(unix)]
pub mod switch;
/// Where the tests' sockets are, as reims-vgpu-wireless's tests have it.
#[cfg(test)]
#[cfg(unix)]
#[path = "../../reims-vgpu-wireless/src/test_socket.rs"]
mod test_socket;
#[cfg(any(test, feature = "testkit"))]
pub mod tier2;
#[cfg(any(test, feature = "testkit"))]
pub mod virt;

pub use arbiter::{Arbiter, Config, End, Stack};

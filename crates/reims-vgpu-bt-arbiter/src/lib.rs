//! The Bluetooth sharing arbiter: one host Bluetooth adapter shared between the host's own
//! Bluetooth stack and a guest's, each seeing a controller of its own, so the host keeps every
//! link it has (its keyboard and mouse among them) while a guest scans, advertises and connects
//! over LE under an identity of its own.
//!
//! The arbiter holds three ends, each an HCI packet stream in H4 framing (volume 4, part A):
//! - R ([`End::Real`]), the real controller, whose every command and data packet goes through
//!   the arbiter;
//! - H ([`End::Host`]), the controller the host's stack sees;
//! - G ([`End::Guest`]), the controller the guest's stack sees through its controller model.
//!
//! It initialises R itself ([`init`]), answers H and G as two controllers with R's features
//! ([`claims`]), and arbitrates R between them:
//! - commands go onto R one at a time, the host's first ([`arbiter`]), each stack given one
//!   command credit;
//! - every connection handle has one owner ([`owners`]): a stack's command or data naming
//!   another stack's handle never reaches R, and R's events and data for a handle go to its
//!   owner alone;
//! - the host owns R's single-valued state and all of BR/EDR; the guest gets LE alone;
//! - what may never reach R from either stack, whatever it sends, is refused by class
//!   ([`classify`]): vendor commands (a patch download among them) and the writes of the
//!   controller's stored link keys.
//!
//! Every end is untrusted input: R's events and data as much as H's and G's commands. Nothing
//! any end sends makes the arbiter panic, and every queue, table and map it keeps is bounded,
//! each bound stated where it is kept with its source (a controller's answer or a size the
//! specification gives) and held by a test that fills it past capacity ([`bounded`]).
//!
//! The arbiter is plain state over bytes: it reads nothing, writes nothing and keeps no clock
//! of its own. A caller passes in each end's bytes ([`Arbiter::input`]) and takes out the
//! packets for each end ([`Arbiter::next_packet`]).

#![cfg_attr(
    not(test),
    deny(
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        clippy::unreachable
    )
)]

pub mod arbiter;
mod bits;
pub mod bounded;
pub mod claims;
pub mod classify;
mod counts;
pub mod hci;
pub mod init;
pub mod owners;
#[cfg(test)]
mod rig;
#[cfg(test)]
mod virt;

pub use arbiter::{Arbiter, Config, End, Stack};

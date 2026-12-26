//! The radio's end of AWDL, Apple's direct Wi-Fi link, which AirDrop goes over.
//!
//! On a Mac the link is split between macOS and its Wi-Fi card. macOS elects the master, keeps
//! the peers and writes what its frames say; the card keeps the link's clock, sends each frame at
//! its time, and passes up what it hears. This crate is the card's part, for a guest whose macOS
//! does the rest:
//! - [`frame`] reads and writes the frames: action frames, which carry the link's state, and data
//!   frames, to and from the guest's Ethernet frames;
//! - [`element`] reads the elements an action frame is made of, and [`sequence`] the one that says
//!   which channel a node is on in each slot;
//! - [`clock`] is the link's time, windows of 16 TU by number, four to a slot, sixteen slots
//!   round, as the followed node's frames give it;
//! - [`template`] is a frame of the guest's, with its timers written as it is sent;
//! - [`peers`] is who was heard, and when each is on this radio's channel;
//! - `turns` is which of the guest's connections has the radio next;
//! - [`follow`] is which channel a radio that moves is best on, and [`flow`] whether a file goes;
//! - [`end`] is the whole: the guest's orders and the radio's frames in, frames for the radio and
//!   events for the guest out.
//!
//! [`election`] and [`station`] are a node with no macOS behind it, which elects and writes its own
//! frames, and [`air`] a made-up air between ends, so that the tests, and guests on one computer,
//! need no radio.
//!
//! [`service`] is what an end's owner and the service that has the radio say to each other. The
//! `testkit` feature's `hub` is such a service with the made-up air, and the program
//! `reims-vgpu-awdl-air` runs it.
//!
//! A radio on a Linux host is on one channel at a time, and can't change it from slot to slot. So an
//! end serves only the slots its radio is on that channel for, says so in every frame it sends, and
//! tells the guest. The radio may move, for a file, to the channel where the other node is most.
//!
//! Every frame heard, and every order of a guest, is untrusted input. Nothing in either makes this
//! crate panic, and every queue and table is bounded, each bound stated where it is kept. What is
//! refused is counted by its cause ([`end::Counts`]).
//!
//! The crate, but for that feature, is plain state over bytes: it reads nothing, writes nothing, starts
//! no thread and keeps no clock of its own. A caller passes in the time, in microseconds of any counter that
//! never steps back.
//!
//! The formats are from public sources: M. Stute, D. Kreitschmann and M. Hollick, "One Billion
//! Apples' Secret Sauce" (MobiCom 2018, arXiv 1808.03156), Wireshark's `packet-awdl.c`, and
//! owly's `docs/SPEC.md`. Where they differ or leave a field's meaning open, the comment there
//! says what decided it.

#![cfg_attr(
    not(test),
    deny(
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        clippy::unreachable
    )
)]

pub mod air;
pub mod airtime;
mod bytes;
pub mod clock;
pub mod election;
pub mod element;
pub mod end;
pub mod flow;
pub mod follow;
pub mod frame;
#[cfg(all(unix, any(test, feature = "testkit")))]
pub mod hub;
pub mod peers;
pub mod sequence;
pub mod service;
pub mod station;
pub mod template;
mod turns;

pub use bytes::Address;

//! The service that puts a guest's AWDL on a Linux host's own Wi-Fi card. A guest's process asks
//! it for the radio over a socket ([`reims_vgpu_awdl::service`]); everything about the link is
//! that process's, and the card's part alone is here:
//! - a hidden Wi-Fi Direct group owner at the guest's address, beside the host's connection, so
//!   that the card acknowledges what comes for the guest. No one can join it;
//! - a listener, which sends the guest's frames and hears the link's;
//! - each node the guest writes to, made known to the card first, as some cards' drivers send
//!   nothing to a node they don't know without a complaint in the kernel's log.
//!
//! **Data for a group** goes to each node near as a copy for it alone ([`near`]), as some cards send
//! none for a group. Action frames for all go as they are, by both antennas ([`radiotap`]).
//!
//! **Giving it back.** Both interfaces belong to the service's own netlink socket, and the kernel
//! deletes them as that socket closes, whatever ended the process (net/wireless/nl80211.c,
//! `nl80211_netlink_notify`). They hold every change the service makes, so nothing outlives it.
//!
//! **The host stays out of reach.** The group owner is an interface of the host's, and the nodes it
//! knows need no key. So it has no address, it passes nothing in or out, and the kernel hands
//! nothing on from one node to another (the module `kernel`). What does this belongs to
//! the interface and goes with it: the host's firewall is not touched, and can't open it.
//!
//! **The host's connection goes first.** The service asks nothing of the host's network manager.
//! It takes a channel the connection leaves free ([`card::place`]), and on a card with one
//! channel it gives the radio up as soon as the connection goes to another.
//!
//! **It goes where the guest's peer is.** The link starts on channel 6, where every node comes by,
//! though one may be there in few slots of a round. While data flows it goes to the meeting channel
//! where the node at its other end is most ([`reims_vgpu_awdl::follow`]), and then comes back. In a
//! session, as macOS has for AirPlay, no node comes by channel 6, and it goes where the guest's own
//! plan has it as soon as the guest says so. It goes only where the card may begin to send, by its
//! driver's word of the rules of the place ([`card::others`]), and nowhere beside a connection whose
//! channel it shares.
//!
//! **A card is tried first** (the module `trial`), and what came out is kept ([`memory`]): no driver
//! says whether its card stands this. A card that stops working, then or with a guest, is left alone
//! until the computer starts again, and one that fails twice until its kernel is another.
//!
//! **What a guest can send** is the link's own frames from its own address ([`gate`]), to no access
//! point, for half of the air's time at most while the host uses its own connection on the card
//! ([`busy`]) and for nine tenths else, every time that the card sends one counted. What it hears is
//! the link's own frames: the kernel's filter passes nothing else up.
//!
//! The service runs with CAP_NET_ADMIN and CAP_NET_RAW, and needs no other right. What there is on
//! every system but Linux is plain state over bytes, tested without a card.

#![cfg_attr(
    not(test),
    deny(
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        clippy::unreachable
    )
)]

pub mod attributes;
pub mod busy;
pub mod card;
#[cfg(target_os = "linux")]
pub mod check;
pub mod ends;
pub mod flights;
pub mod gate;
#[cfg(target_os = "linux")]
pub mod host;
pub mod joins;
#[cfg(target_os = "linux")]
pub mod kernel;
pub mod memory;
pub mod near;
#[cfg(target_os = "linux")]
pub mod netlink;
#[cfg(target_os = "linux")]
pub mod own_time;
#[cfg(target_os = "linux")]
pub mod owner;
pub mod pace;
#[cfg(target_os = "linux")]
pub mod packet;
#[cfg(target_os = "linux")]
pub mod radio;
pub mod radiotap;
pub mod searches;
#[cfg(target_os = "linux")]
pub mod serve;
pub mod session;
pub mod shown;
pub mod stamp;
pub mod transfer;
#[cfg(target_os = "linux")]
pub mod trial;

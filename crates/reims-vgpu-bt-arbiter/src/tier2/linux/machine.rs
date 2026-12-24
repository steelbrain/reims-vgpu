//! `reims-vgpu-bt-tier2 scripted --guests PATH`: the arbiter over the radio in one process, with
//! no controller of the kernel's, no /dev/vhci and no root, so that a virtual machine on the host
//! can turn its Bluetooth on, scan and find devices with no real one near. R is the radio with
//! [`peers::named`] on its air, H a host's stack that turns on what a host's does in its adapter
//! and says nothing more, and G whoever connects at PATH, as the arbiter's own binary serves it.
//! The mouse and the headset among them keep their pairings in PATH.mouse and PATH.headset, and A
//! whose keys they are in PATH.records, for the next run. It runs until SIGTERM, which ends it as
//! the binary's does, and then prints what the radio saw.

use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::process::ExitCode;

use super::{arbiter, radio};
use crate::arbiter::{Arbiter, Config};
use crate::runner::{self, Death, Ends};
use crate::service;
use crate::tier2::guest;
use crate::tier2::headset::Headset;
use crate::tier2::mouse::on_radio::OnRadio;
use crate::tier2::peers;
use crate::virt::Virt;

/// Runs A over the radio with the guests' socket at `guests`, until it is stopped.
pub fn main(guests: &str) -> ExitCode {
    arbiter::log_to_stderr();
    arbiter::ended(serve(guests))
}

/// The host's stack: it turns on simple pairing and secure connections, settings of the adapter's
/// that are the host's, each once the last one was answered, as a controller takes them; then it
/// hears the arbiter until its end closes.
fn turns_on(mut h: UnixStream) {
    let mut buf = [0u8; 4096];
    for opcode in [0x0c56u16, 0x0c7a] {
        if h.write_all(&guest::command(opcode, &[1])).is_err() {
            return;
        }
        loop {
            let Ok(n @ 1..) = h.read(&mut buf) else {
                return;
            };
            let heard = buf.get(..n).unwrap_or(&[]);
            if heard.windows(2).any(|w| w == opcode.to_le_bytes()) {
                break;
            }
        }
    }
    while matches!(h.read(&mut buf), Ok(1..)) {}
}

/// Makes the ends and runs A until it dies; its counts are then logged.
fn serve(guests: &str) -> io::Result<Death> {
    // Before the radio's thread, which would otherwise take the signals.
    let stop = service::stop_signals()?;
    let listener = UnixListener::bind(guests)?;
    let mut virt = Virt::new(peers::machine_caps());
    (virt.air.peers, virt.air.classic) = peers::named();
    let (real, r) = UnixStream::pair()?;
    let (host, h) = UnixStream::pair()?;
    #[expect(clippy::disallowed_types, reason = "the harness calls no driver")]
    std::thread::Builder::new()
        .name("t2-host".into())
        .spawn(move || turns_on(h))?;
    let mouse = OnRadio::new(peers::MOUSE, format!("{guests}.mouse").into());
    let headset = Headset::new(peers::SINK, format!("{guests}.headset").into());
    headset.wakes(&mut virt);
    let radio = radio::start_with(r.into(), "radio", virt, Some(mouse), Some(headset))?;
    log::info!("R is the radio, guests connect at {guests}");
    let mut a = Arbiter::new(Config::default());
    let ends = Ends {
        host: host.into(),
        real: real.into(),
        guest_uid: Some(runner::socket_owner(&listener)?),
        guests: listener,
        records: Some(format!("{guests}.records").into()),
        guest_sets: None,
        idle_ms: None,
        switch: None,
    };
    let death = runner::run(&mut a, ends, stop);
    fs::remove_file(guests)?;
    for (kind, n) in a.counts() {
        log::info!("{kind}: {n}");
    }
    // R's end went with the runner: the radio says what it saw and ends.
    radio.join();
    death
}
